from __future__ import annotations

import asyncio
import copy
import io
import json
import math
import threading
import time
from dataclasses import dataclass, is_dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from PIL import Image
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response

from ...loader import camera_loader
from ...loader import gaussian_loader
from ...rasterizer import bee_rasterizer_cuda as bee_cuda


@dataclass(frozen=True)
class ViewerDebugRequest:
    show_frustum: bool
    render_mode: str


@dataclass(frozen=True)
class ViewerCameraRequest:
    eye: tuple[float, float, float]
    target: tuple[float, float, float]
    up: tuple[float, float, float]
    width: int
    height: int
    fov_y_deg: float
    debug: ViewerDebugRequest


@dataclass(frozen=True)
class ViewerFrame:
    metadata: dict[str, Any]
    jpeg: bytes


@dataclass
class StaticScene:
    gaussians: gaussian_loader.Gaussian2D
    cameras: list[camera_loader.Camera]
    background: torch.Tensor
    raster_settings: Any
    step: int


def _finite_vec3(payload: dict[str, Any], name: str) -> tuple[float, float, float]:
    value = payload.get(name)
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name} must be a three-element array")
    result = tuple(float(component) for component in value)
    if not all(math.isfinite(component) for component in result):
        raise ValueError(f"{name} contains a non-finite value")
    return result


def parse_camera_request(payload: dict[str, Any], *, max_width: int, max_height: int, max_pixels: int) -> ViewerCameraRequest:
    width = int(payload["width"])
    height = int(payload["height"])
    fov_y_deg = float(payload["fov_y_deg"])
    assert 32 <= width <= max_width
    assert 32 <= height <= max_height
    assert width * height <= max_pixels
    assert 1.0 <= fov_y_deg <= 179.0

    eye = _finite_vec3(payload, "eye")
    target = _finite_vec3(payload, "target")
    up = _finite_vec3(payload, "up")
    assert np.linalg.norm(np.asarray(target) - np.asarray(eye)) >= 1e-8
    assert np.linalg.norm(np.asarray(up)) >= 1e-8

    debug = payload.get("debug", {})
    render_mode = str(debug.get("render_mode", "rgb")).lower()
    assert render_mode in {"rgb", "depth", "normal"}
    return ViewerCameraRequest(eye=eye, target=target, up=up, width=width, height=height, fov_y_deg=fov_y_deg, debug=ViewerDebugRequest(show_frustum=bool(debug.get("show_frustum", False)), render_mode=render_mode))


def _browser_camera_basis(request: ViewerCameraRequest) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eye = np.asarray(request.eye, dtype=np.float32)
    target = np.asarray(request.target, dtype=np.float32)
    up = np.asarray(request.up, dtype=np.float32)

    forward = target - eye
    forward_norm = np.linalg.norm(forward)
    assert forward_norm >= 1e-8
    forward /= forward_norm

    up_norm = np.linalg.norm(up)
    assert up_norm >= 1e-8
    up /= up_norm

    right = np.cross(forward, up)
    right_norm = np.linalg.norm(right)
    assert right_norm >= 1e-8
    right /= right_norm

    # Three.js camera +Y is screen-up. COLMAP/CUDA camera +Y is image-down.
    down = np.cross(forward, right)
    down_norm = np.linalg.norm(down)
    assert down_norm >= 1e-8
    down /= down_norm
    return right, down, forward


def viewer_camera_vp(request: ViewerCameraRequest, near: float = 1e-4, far: float = 1e4, *, depth_zero_to_one: bool = True) -> npt.NDArray[np.float32]:
    eye = np.asarray(request.eye, dtype=np.float32)
    right, down, forward = _browser_camera_basis(request)
    R_c2w = np.stack([right, down, forward], axis=1)
    R_w2c = R_c2w.T

    V = np.eye(4, dtype=np.float32)
    V[:3, :3] = R_w2c
    V[:3, 3] = -R_w2c @ eye

    width = float(request.width)
    height = float(request.height)
    fov_y = math.radians(request.fov_y_deg)
    assert width > 0.0 and height > 0.0
    assert 0.0 < fov_y < math.pi

    fy = 0.5 * height / math.tan(0.5 * fov_y)
    fx = fy
    cx = 0.5 * width
    cy = 0.5 * height

    # CUDA camera/image +Y is down, while NDC +Y is up.
    P = np.zeros((4, 4), dtype=np.float32)
    P[0, 0] = 2.0 * fx / width
    P[0, 2] = 2.0 * cx / width - 1.0
    P[1, 1] = -2.0 * fy / height
    P[1, 2] = 1.0 - 2.0 * cy / height
    P[3, 2] = 1.0

    if depth_zero_to_one:
        P[2, 2] = far / (far - near)
        P[2, 3] = -(far * near) / (far - near)
    else:
        P[2, 2] = (far + near) / (far - near)
        P[2, 3] = -(2.0 * far * near) / (far - near)
    return np.ascontiguousarray(P @ V, dtype=np.float32)


def browser_camera_to_tensor(request: ViewerCameraRequest, device: torch.device) -> camera_loader.CameraTensor:
    eye = np.asarray(request.eye, dtype=np.float32)
    right, down, forward = _browser_camera_basis(request)
    R_c2w = np.stack([right, down, forward], axis=1)
    focal = 0.5 * request.height / math.tan(0.5 * math.radians(request.fov_y_deg))
    return camera_loader.CameraTensor(
        R_c2w=torch.as_tensor(R_c2w[None, ...], dtype=torch.float32, device=device).contiguous(),
        t_c2w=torch.as_tensor(eye[None, ...], dtype=torch.float32, device=device).contiguous(),
        focal_length_x=torch.tensor([focal], dtype=torch.float32, device=device),
        focal_length_y=torch.tensor([focal], dtype=torch.float32, device=device),
        principal_x=torch.tensor([0.5 * request.width], dtype=torch.float32, device=device),
        principal_y=torch.tensor([0.5 * request.height], dtype=torch.float32, device=device)
    )


def _settings_with_size(settings: Any, width: int, height: int) -> Any:
    if is_dataclass(settings):
        return replace(settings, width=width, height=height)
    cloned = copy.copy(settings)
    cloned.width = width
    cloned.height = height
    return cloned


@torch.inference_mode()
def rasterize_gaussian2d_live(*, gaussians: Any, camera: camera_loader.CameraTensor, background: torch.Tensor, settings: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    xyz = gaussians.xyz.detach().contiguous()
    quat_unit = F.normalize(gaussians.quat.detach().contiguous(), dim=-1).contiguous()
    scale = torch.exp(gaussians.log_scale.detach().contiguous()).contiguous()
    sh_coeffs = gaussians.sh_coeffs.detach().contiguous()
    opacity_logits = gaussians.opacity_logits.detach().contiguous()

    n_cameras = int(camera.R_c2w.shape[0])
    device = xyz.device
    device_index = int(device.index) if device.index is not None else int(torch.cuda.current_device())
    shape = (n_cameras, int(settings.height), int(settings.width))

    out_rgb = torch.zeros((*shape, 3), dtype=torch.float32, device=device)
    final_transmittance = torch.zeros(shape, dtype=torch.float32, device=device)
    out_normal_map = torch.zeros((*shape, 3), dtype=torch.float32, device=device)
    depth_denominator = torch.zeros(shape, dtype=torch.float32, device=device)
    depth_numerator = torch.zeros_like(depth_denominator)
    depth_second_moment = torch.zeros_like(depth_denominator)
    out_radius = torch.zeros((n_cameras, int(xyz.shape[0])), dtype=torch.int32, device=device)
    processed_end = torch.zeros(shape, dtype=torch.uint32, device=device)
    n_contributors = torch.zeros_like(processed_end)

    stream = torch.cuda.current_stream(device)
    workspace_handle = 0
    try:
        workspace_handle = bee_cuda.rasterize_gaussian2d_forward(
            settings,
            int(xyz.shape[0]), xyz.data_ptr(), quat_unit.data_ptr(), scale.data_ptr(), sh_coeffs.data_ptr(), int(settings.max_sh_degree), int(settings.active_sh_degree), opacity_logits.data_ptr(),
            n_cameras, camera.R_c2w.data_ptr(), camera.t_c2w.data_ptr(), camera.focal_length_x.data_ptr(), camera.focal_length_y.data_ptr(), camera.principal_x.data_ptr(), camera.principal_y.data_ptr(),
            background.data_ptr(), out_rgb.data_ptr(), final_transmittance.data_ptr(), out_normal_map.data_ptr(), depth_denominator.data_ptr(), depth_numerator.data_ptr(), depth_second_moment.data_ptr(),
            out_radius.data_ptr(), processed_end.data_ptr(), n_contributors.data_ptr(), 0, device_index, stream.cuda_stream
        )
        if workspace_handle == 0:
            raise RuntimeError("CUDA live-view forward returned no workspace")
    finally:
        if workspace_handle != 0:
            bee_cuda.release_gaussian2d_workspace(workspace_handle, device_index, stream.cuda_stream)

    safe_denominator = depth_denominator.clamp_min(1e-8)
    depth = torch.where(depth_denominator > 1e-8, depth_numerator / safe_denominator, torch.zeros_like(depth_denominator))
    normal = F.normalize(out_normal_map / safe_denominator.unsqueeze(-1), dim=-1, eps=1e-8)
    normal = torch.where((depth_denominator > 1e-8).unsqueeze(-1), normal, torch.zeros_like(normal))
    return out_rgb, depth, normal, depth_denominator


def _rgb_to_jpeg(rgb: torch.Tensor, quality: int) -> bytes:
    array = rgb[0].clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).cpu().numpy()
    output = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(array), mode="RGB").save(output, format="JPEG", quality=quality, optimize=False)
    return output.getvalue()


def _depth_to_jpeg(depth: torch.Tensor, alpha: torch.Tensor, quality: int) -> bytes:
    depth_np = depth[0].float().cpu().numpy()
    alpha_np = alpha[0].float().cpu().numpy()
    valid = np.isfinite(depth_np) & (depth_np > 0.0) & (alpha_np > 1e-6)
    visualization = np.zeros_like(depth_np, dtype=np.float32)
    if np.any(valid):
        low, high = np.percentile(depth_np[valid], [2.0, 98.0])
        normalized = np.clip((depth_np - low) / max(float(high - low), 1e-8), 0.0, 1.0)
        visualization[valid] = 1.0 - normalized[valid]
    rgb_u8 = np.ascontiguousarray(np.clip(np.repeat(visualization[..., None], 3, axis=-1) * 255.0, 0.0, 255.0).astype(np.uint8))
    output = io.BytesIO()
    Image.fromarray(rgb_u8, mode="RGB").save(output, format="JPEG", quality=quality, optimize=False)
    return output.getvalue()


def _normal_to_jpeg(normal: torch.Tensor, alpha: torch.Tensor, quality: int) -> bytes:
    normal_vis = normal[0].float().clamp(-1.0, 1.0).mul(0.5).add(0.5)
    normal_vis = torch.where((alpha[0] > 1e-6).unsqueeze(-1), normal_vis, torch.zeros_like(normal_vis))
    array = normal_vis.mul(255.0).round().to(torch.uint8).cpu().numpy()
    output = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(array), mode="RGB").save(output, format="JPEG", quality=quality, optimize=False)
    return output.getvalue()


class TrainingViewer:
    def __init__(self, *, html_path: str | Path, host: str, port: int, width: int, height: int, fov_y_deg: float, initial_eye: list[float] | tuple[float, float, float], initial_target: list[float] | tuple[float, float, float], initial_up: list[float] | tuple[float, float, float], js_path: str | Path | None = None, mode: str = "training", checkpoint: str = "live training", jpeg_quality: int = 90, max_width: int = 2048, max_height: int = 2048, max_pixels: int = 4_194_304) -> None:
        if mode not in {"training", "static"}:
            raise ValueError("mode must be 'training' or 'static'")

        self.html_path = Path(html_path)
        self.js_path = Path(js_path) if js_path is not None else self.html_path.with_suffix(".js")
        self.host = host
        self.port = int(port)
        self.mode = mode
        self.jpeg_quality = int(jpeg_quality)
        self.max_width = int(max_width)
        self.max_height = int(max_height)
        self.max_pixels = int(max_pixels)

        initial_request = ViewerCameraRequest(
            eye=tuple(float(value) for value in initial_eye), target=tuple(float(value) for value in initial_target), up=tuple(float(value) for value in initial_up),
            width=int(width), height=int(height), fov_y_deg=float(fov_y_deg), debug=ViewerDebugRequest(show_frustum=False, render_mode="rgb")
        )

        self._camera_lock = threading.Lock()
        self._latest_request = initial_request
        self._camera_revision = 0

        self._state_lock = threading.Lock()
        self._training_start_event = threading.Event()
        self._rendering_enabled = True
        self._state: dict[str, Any] = {
            "checkpoint": checkpoint,
            "mode": mode,
            "step": 0,
            "n_gaussians": 0,
            "sh_degree": 0,
            "max_sh_degree": 0,
            "width": int(width),
            "height": int(height),
            "fov_y_deg": float(fov_y_deg),
            "eye": list(initial_request.eye),
            "target": list(initial_request.target),
            "world_up": list(initial_request.up),
            "training_started": False,
            "viewer_rendering": True
        }

        self._clients_lock = threading.Lock()
        self._client_count = 0
        self._event_loop: asyncio.AbstractEventLoop | None = None
        self._subscriber_queues: set[asyncio.Queue[ViewerFrame]] = set()

        self._static_scene_lock = threading.Lock()
        self._static_scene: StaticScene | None = None
        self._render_event = threading.Event()
        self._stop_event = threading.Event()
        self._static_render_thread: threading.Thread | None = None

        self._server = None
        self._server_thread: threading.Thread | None = None

    def _bootstrap_state(self) -> dict[str, Any]:
        with self._state_lock:
            return dict(self._state)

    def _set_latest_request(self, request: ViewerCameraRequest) -> None:
        with self._camera_lock:
            self._latest_request = request
            self._camera_revision += 1
        with self._state_lock:
            self._state.update(width=request.width, height=request.height, fov_y_deg=request.fov_y_deg, eye=list(request.eye), target=list(request.target), world_up=list(request.up))
        if self.mode == "static":
            self._render_event.set()

    def _get_latest_request(self) -> ViewerCameraRequest:
        with self._camera_lock:
            return self._latest_request

    def _has_clients(self) -> bool:
        with self._clients_lock:
            return self._client_count > 0

    def _is_rendering_enabled(self) -> bool:
        with self._state_lock:
            return self._rendering_enabled

    def wait_for_training_start(self) -> None:
        if self.mode != "training":
            return
        print("Waiting for Start Training button...")
        self._training_start_event.wait()
        print("Training started")

    def request_training_start(self) -> None:
        if self.mode != "training" or self._training_start_event.is_set():
            return
        self._training_start_event.set()
        with self._state_lock:
            self._state["training_started"] = True

    def pause(self) -> None:
        with self._state_lock:
            self._rendering_enabled = False
            self._state["viewer_rendering"] = False

    def resume(self) -> None:
        with self._state_lock:
            self._rendering_enabled = True
            self._state["viewer_rendering"] = True
        if self.mode == "static":
            self._render_event.set()

    def set_static_scene(self, *, gaussians: gaussian_loader.Gaussian2D, cameras: list[camera_loader.Camera], background: torch.Tensor, raster_settings: Any, step: int = 0, checkpoint: str | None = None) -> None:
        if self.mode != "static":
            raise RuntimeError("set_static_scene() requires mode='static'")
        with self._static_scene_lock:
            self._static_scene = StaticScene(gaussians=gaussians, cameras=cameras, background=background, raster_settings=raster_settings, step=int(step))
        with self._state_lock:
            if checkpoint is not None:
                self._state["checkpoint"] = checkpoint
            self._state.update(step=int(step), n_gaussians=int(gaussians.xyz.shape[0]), sh_degree=int(raster_settings.active_sh_degree), max_sh_degree=int(raster_settings.max_sh_degree))
        self._render_event.set()

    def update_training_state(self, *, step: int, n_gaussians: int, active_sh_degree: int, max_sh_degree: int) -> None:
        with self._state_lock:
            self._state.update(step=int(step), n_gaussians=int(n_gaussians), sh_degree=int(active_sh_degree), max_sh_degree=int(max_sh_degree))

    def _broadcast_frame_in_event_loop(self, frame: ViewerFrame) -> None:
        for outgoing in tuple(self._subscriber_queues):
            if outgoing.full():
                try:
                    outgoing.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                outgoing.put_nowait(frame)
            except asyncio.QueueFull:
                pass

    def _publish_frame(self, frame: ViewerFrame) -> bool:
        event_loop = self._event_loop
        if event_loop is None or not self._has_clients():
            return False
        try:
            event_loop.call_soon_threadsafe(self._broadcast_frame_in_event_loop, frame)
        except RuntimeError:
            return False
        return True

    def _static_render_loop(self) -> None:
        while not self._stop_event.is_set():
            self._render_event.wait(timeout=0.25)
            if self._stop_event.is_set():
                return
            if not self._render_event.is_set():
                continue
            self._render_event.clear()
            if not self._is_rendering_enabled() or not self._has_clients():
                continue
            with self._static_scene_lock:
                scene = self._static_scene
            if scene is None:
                continue
            self._render_request(gaussians=scene.gaussians, cameras=scene.cameras, background=scene.background, raster_settings=scene.raster_settings, step=scene.step)

    def start(self) -> None:
        if self._server_thread is not None:
            return
        html = self.html_path.read_text(encoding="utf-8")
        js = self.js_path.read_text(encoding="utf-8")
        app = FastAPI()

        @app.get("/")
        async def index() -> HTMLResponse:
            return HTMLResponse(html)

        @app.get("/training_viewer.js")
        async def javascript() -> Response:
            return Response(content=js, media_type="text/javascript", headers={"Cache-Control": "no-store"})

        @app.get("/api/bootstrap")
        async def bootstrap() -> dict[str, Any]:
            return self._bootstrap_state()

        @app.post("/api/start-training")
        async def start_training() -> dict[str, Any]:
            self.request_training_start()
            return {"ok": True, "training_started": self._training_start_event.is_set()}

        @app.post("/api/viewer/pause")
        async def pause_viewer() -> dict[str, Any]:
            self.pause()
            return {"ok": True, "viewer_rendering": False}

        @app.post("/api/viewer/resume")
        async def resume_viewer() -> dict[str, Any]:
            self.resume()
            return {"ok": True, "viewer_rendering": True}

        @app.websocket("/ws/render")
        async def render_socket(websocket: WebSocket) -> None:
            await websocket.accept()
            self._event_loop = asyncio.get_running_loop()
            outgoing: asyncio.Queue[ViewerFrame] = asyncio.Queue(maxsize=1)
            self._subscriber_queues.add(outgoing)
            with self._clients_lock:
                self._client_count += 1
            if self.mode == "static":
                self._render_event.set()

            async def receive_camera_updates() -> None:
                while True:
                    payload = json.loads(await websocket.receive_text())
                    self._set_latest_request(parse_camera_request(payload, max_width=self.max_width, max_height=self.max_height, max_pixels=self.max_pixels))

            async def send_frames() -> None:
                while True:
                    frame = await outgoing.get()
                    await websocket.send_json({"type": "frame_metadata", **frame.metadata})
                    await websocket.send_bytes(frame.jpeg)

            receiver = asyncio.create_task(receive_camera_updates())
            sender = asyncio.create_task(send_frames())
            try:
                done, pending = await asyncio.wait({receiver, sender}, return_when=asyncio.FIRST_COMPLETED)
                for task in pending:
                    task.cancel()
                results = await asyncio.gather(*done, *pending, return_exceptions=True)
                for result in results:
                    if isinstance(result, WebSocketDisconnect):
                        continue
                    if isinstance(result, Exception):
                        raise result
            except WebSocketDisconnect:
                pass
            finally:
                receiver.cancel()
                sender.cancel()
                self._subscriber_queues.discard(outgoing)
                with self._clients_lock:
                    self._client_count = max(0, self._client_count - 1)

        config = uvicorn.Config(app, host=self.host, port=self.port, log_level="info", access_log=True, ws="websockets", lifespan="off")
        self._server = uvicorn.Server(config)
        self._server_thread = threading.Thread(target=self._server.run, name="training-viewer-server", daemon=True)
        self._server_thread.start()

        if self.mode == "static":
            self._static_render_thread = threading.Thread(target=self._static_render_loop, name="static-viewer-renderer", daemon=True)
            self._static_render_thread.start()

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and self._server_thread.is_alive() and not bool(getattr(self._server, "started", False)):
            time.sleep(0.01)
        if not self._server_thread.is_alive():
            raise RuntimeError("Viewer server exited during startup")
        print(f"Viewer: http://{self.host}:{self.port}")

    def stop(self) -> None:
        self._stop_event.set()
        self._render_event.set()
        if self._server is not None:
            self._server.should_exit = True
        if self._server_thread is not None:
            self._server_thread.join(timeout=3.0)
        if self._static_render_thread is not None:
            self._static_render_thread.join(timeout=3.0)
        with self._clients_lock:
            self._client_count = 0
        self._server = None
        self._server_thread = None
        self._static_render_thread = None
        self._event_loop = None

    @torch.inference_mode()
    def _render_request(self, *, gaussians: gaussian_loader.Gaussian2D, cameras: list[camera_loader.Camera], background: torch.Tensor, raster_settings: Any, step: int) -> bool:
        if not self._is_rendering_enabled() or not self._has_clients():
            return False
        request = self._get_latest_request()
        started = time.perf_counter()

        try:
            device = gaussians.xyz.device
            stream = torch.cuda.current_stream(device)
            request_settings = _settings_with_size(raster_settings, request.width, request.height)
            camera_tensor = browser_camera_to_tensor(request, device)
            rgb, depth, normal, alpha = rasterize_gaussian2d_live(gaussians=gaussians, camera=camera_tensor, background=background, settings=request_settings)

            if request.debug.show_frustum and cameras:
                frustums = [camera.get_camera_frustum_lines(far=1.0) for camera in cameras]
                starts_np = np.concatenate([starts for starts, _ in frustums], axis=0).astype(np.float32, copy=False)
                ends_np = np.concatenate([ends for _, ends in frustums], axis=0).astype(np.float32, copy=False)
                starts = torch.from_numpy(starts_np).to(device=device, non_blocking=True).contiguous()
                ends = torch.from_numpy(ends_np).to(device=device, non_blocking=True).contiguous()
                color = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device=device)
                VP = torch.from_numpy(viewer_camera_vp(request)).to(device=device, non_blocking=True).contiguous()
                bee_cuda.draw_lines(starts.shape[0], starts.data_ptr(), ends.data_ptr(), VP.data_ptr(), request_settings.width, request_settings.height, color.data_ptr(), rgb.data_ptr(), device.index, stream.cuda_stream)

            mode = request.debug.render_mode
            if mode == "depth":
                jpeg = _depth_to_jpeg(depth, alpha, self.jpeg_quality)
            elif mode == "normal":
                jpeg = _normal_to_jpeg(normal, alpha, self.jpeg_quality)
            else:
                mode = "rgb"
                jpeg = _rgb_to_jpeg(rgb, self.jpeg_quality)

            elapsed_ms = (time.perf_counter() - started) * 1000.0
            metadata = {
                "step": int(step),
                "n_gaussians": int(gaussians.xyz.shape[0]),
                "sh_degree": int(request_settings.active_sh_degree),
                "max_sh_degree": int(request_settings.max_sh_degree),
                "mode": mode,
                "render_ms": elapsed_ms,
                "width": request.width,
                "height": request.height
            }
            self.update_training_state(step=step, n_gaussians=int(gaussians.xyz.shape[0]), active_sh_degree=int(request_settings.active_sh_degree), max_sh_degree=int(request_settings.max_sh_degree))
            return self._publish_frame(ViewerFrame(metadata=metadata, jpeg=jpeg))
        except Exception as error:
            print(f"Viewer render failed: {type(error).__name__}: {error}")
            return False

    def render_latest_and_publish(self, *, gaussians: gaussian_loader.Gaussian2D, cameras: list[camera_loader.Camera], background: torch.Tensor, raster_settings: Any, step: int) -> bool:
        if self.mode != "training":
            raise RuntimeError("render_latest_and_publish() is for mode='training'; use set_static_scene() in static mode")
        return self._render_request(gaussians=gaussians, cameras=cameras, background=background, raster_settings=raster_settings, step=step)

    def render_one_if_requested(self, *, gaussians: gaussian_loader.Gaussian2D, cameras: list[camera_loader.Camera], background: torch.Tensor, raster_settings: Any, step: int) -> bool:
        return self.render_latest_and_publish(gaussians=gaussians, cameras=cameras, background=background, raster_settings=raster_settings, step=step)
