from __future__ import annotations

import copy
import math
import threading
from dataclasses import is_dataclass, replace
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .loader import config_loader
from .loader.camera_loader import get_cameras_from_colmap
from .loader.gaussian_loader import Gaussian2D
from .debug.viewer import training_viewer
from ..utils.types import NamedDict


def _get(config: Any, name: str, default: Any) -> Any:
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


def _resolve_checkpoint_path(config: Any) -> Path:
    viewer_config = config.base.data_viewer
    checkpoint_value = _get(viewer_config, "checkpoint", "")
    if not checkpoint_value:
        raise ValueError("Set [data_viewer].checkpoint in the TOML config")

    checkpoint_path = Path(checkpoint_value).expanduser()
    if checkpoint_path.is_absolute():
        candidates = [checkpoint_path]
    else:
        workspace = Path(str(config.base.workspace)).expanduser()
        candidates = [Path.cwd() / checkpoint_path, workspace / checkpoint_path]

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    formatted = "\n".join(f"  - {candidate}" for candidate in candidates)
    raise FileNotFoundError(f"Checkpoint was not found. Checked:\n{formatted}")


def _load_checkpoint(path: Path, device: torch.device) -> tuple[Gaussian2D, dict[str, Any]]:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")

    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must contain a dictionary")

    state = checkpoint.get("gaussians", checkpoint)
    if not isinstance(state, dict):
        raise TypeError("Checkpoint field 'gaussians' must be a dictionary")

    required = ("xyz", "quat", "log_scale", "sh_coeffs", "opacity_logits")
    missing = [name for name in required if name not in state]
    if missing:
        raise KeyError(f"Checkpoint is missing fields: {', '.join(missing)}")

    xyz = torch.as_tensor(state["xyz"], dtype=torch.float32, device=device).contiguous()
    quat = torch.as_tensor(state["quat"], dtype=torch.float32, device=device).contiguous()
    log_scale = torch.as_tensor(state["log_scale"], dtype=torch.float32, device=device).contiguous()
    sh_coeffs = torch.as_tensor(state["sh_coeffs"], dtype=torch.float32, device=device).contiguous()
    opacity_logits = torch.as_tensor(state["opacity_logits"], dtype=torch.float32, device=device).contiguous()

    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("Checkpoint xyz must have shape [N, 3]")

    n_gaussians = int(xyz.shape[0])
    if quat.shape != (n_gaussians, 4):
        raise ValueError("Checkpoint quat must have shape [N, 4]")
    if log_scale.shape != (n_gaussians, 2):
        raise ValueError("Checkpoint log_scale must have shape [N, 2]")
    if sh_coeffs.ndim != 3 or sh_coeffs.shape[0] != n_gaussians or sh_coeffs.shape[2] != 3:
        raise ValueError("Checkpoint sh_coeffs must have shape [N, K, 3]")
    if opacity_logits.numel() != n_gaussians:
        raise ValueError("Checkpoint opacity_logits must contain one value per Gaussian")

    n_coefficients = int(sh_coeffs.shape[1])
    inferred_degree = int(round(n_coefficients ** 0.5)) - 1
    if (inferred_degree + 1) ** 2 != n_coefficients:
        raise ValueError("Checkpoint SH coefficient count must be a perfect square")

    sh_degree = int(checkpoint.get("sh_degree", state.get("sh_degree", inferred_degree)))
    if sh_degree != inferred_degree:
        raise ValueError(f"Checkpoint sh_degree={sh_degree} does not match K={n_coefficients}")
    if not 0 <= sh_degree <= 3:
        raise ValueError("The current CUDA viewer supports SH degrees 0, 1, 2, and 3")

    step = int(checkpoint.get("step", 0))
    stored_active_sh_degree = checkpoint.get("active_sh_degree")
    if stored_active_sh_degree is None:
        if step <= 3000:
            active_sh_degree = 0
        elif step <= 4500:
            active_sh_degree = 1
        elif step <= 6000:
            active_sh_degree = 2
        else:
            active_sh_degree = sh_degree
    else:
        active_sh_degree = int(stored_active_sh_degree)
    active_sh_degree = max(0, min(active_sh_degree, sh_degree))

    gaussians = Gaussian2D()
    gaussians._n = n_gaussians
    gaussians._max_sh_degree = sh_degree
    gaussians._xyz = nn.Parameter(xyz, requires_grad=False)
    gaussians._quat = nn.Parameter(quat, requires_grad=False)
    gaussians._log_scale = nn.Parameter(log_scale, requires_grad=False)
    gaussians._sh_coeffs = nn.Parameter(sh_coeffs, requires_grad=False)
    gaussians._opacity_logits = nn.Parameter(opacity_logits.reshape(n_gaussians, 1), requires_grad=False)

    metadata = {
        "checkpoint": str(path),
        "checkpoint_name": path.name,
        "step": step,
        "sh_degree": sh_degree,
        "active_sh_degree": active_sh_degree,
        "n_gaussians": n_gaussians
    }
    return gaussians, metadata


def _raster_settings_for_checkpoint(config: Any, sh_degree: int, active_sh_degree: int) -> Any:
    raster_settings = config.base.settings.raster
    if is_dataclass(raster_settings):
        return replace(raster_settings, active_sh_degree=active_sh_degree, max_sh_degree=sh_degree)

    raster_settings = copy.copy(raster_settings)
    raster_settings.active_sh_degree = active_sh_degree
    raster_settings.max_sh_degree = sh_degree
    return raster_settings


def _initial_view(cameras: list[Any]) -> tuple[list[float], list[float], list[float]]:
    camera = cameras[0]
    eye = camera.t_vec_c2w
    forward = camera.R_c2w[:, 2]
    up = -camera.R_c2w[:, 1]
    target = eye + forward
    return eye.tolist(), target.tolist(), up.tolist()


def run(config: NamedDict) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("The checkpoint viewer requires CUDA")

    device = torch.device("cuda")
    checkpoint_path = _resolve_checkpoint_path(config)
    gaussians, checkpoint_metadata = _load_checkpoint(checkpoint_path, device)

    viewer_config = config.base.data_viewer

    dataset_dir = config_loader.get_use_dataset_dir(config)
    cameras = get_cameras_from_colmap(dataset_dir)
    if not cameras:
        raise RuntimeError("No cameras were loaded")

    raster_settings = _raster_settings_for_checkpoint(
        config,
        checkpoint_metadata["sh_degree"],
        checkpoint_metadata["active_sh_degree"],
    )
    width = int(_get(viewer_config, "width", raster_settings.width))
    height = int(_get(viewer_config, "height", raster_settings.height))
    eye, target, up = _initial_view(cameras)

    background = torch.as_tensor(config.base.train.background, dtype=torch.float32, device=device).reshape(3).contiguous()
    viewer_dir = Path(training_viewer.__file__).resolve().parent
    viewer = training_viewer.TrainingViewer(
        html_path=viewer_dir / "training_viewer.html",
        js_path=viewer_dir / "training_viewer.js",
        host=str(_get(viewer_config, "ip", "0.0.0.0")),
        port=int(_get(viewer_config, "port", 8080)),
        width=width,
        height=height,
        fov_y_deg=math.degrees(float(cameras[0].fov_y)),
        initial_eye=eye,
        initial_target=target,
        initial_up=up,
        mode="static",
        checkpoint=checkpoint_metadata["checkpoint_name"],
        jpeg_quality=int(_get(viewer_config, "jpeg_quality", 90)),
        max_width=int(_get(viewer_config, "max_width", 2048)),
        max_height=int(_get(viewer_config, "max_height", 2048)),
        max_pixels=int(_get(viewer_config, "max_pixels", 4_194_304))
    )
    viewer.set_static_scene(
        gaussians=gaussians,
        cameras=cameras,
        background=background,
        raster_settings=raster_settings,
        step=checkpoint_metadata["step"],
        checkpoint=checkpoint_metadata["checkpoint_name"]
    )
    viewer.start()

    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        viewer.stop()
