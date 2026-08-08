from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from PIL import Image

from ...utils import transform as bee3d
from .colmap_loader import (
    read_extrinsics_binary,
    read_intrinsics_binary,
    read_extrinsics_text,
    read_intrinsics_text,
)


class Camera(NamedTuple):
    image_id: int
    camera_id: int

    # 완전한 camera-to-world pose
    t_vec_c2w: npt.NDArray  # 카메라 중심의 world-space 위치, shape (3,)
    q_vec_c2w: npt.NDArray  # [qw, qx, qy, qz], camera -> world 회전

    focal_length_x: float
    focal_length_y: float
    
    principal_x : float
    principal_y : float

    fov_x: float
    fov_y: float

    width: int
    height: int

    image: Image.Image
    image_path: str
    image_name: str

    @property
    def R_c2w(self) -> npt.NDArray:
        return bee3d.quaternion_to_matrix_np(self.q_vec_c2w)

    @property
    def R_w2c(self) -> npt.NDArray:
        return self.R_c2w.T

    @property
    def t_vec_w2c(self) -> npt.NDArray:
        return -self.R_w2c @ self.t_vec_c2w

    @property
    def world_to_camera(self) -> npt.NDArray:
        R = self.R_w2c
        t = self.t_vec_w2c

        matrix = np.eye(4, dtype=np.float32)
        matrix[:3, :3] = R
        matrix[:3, 3] = t
        return matrix

    @property
    def camera_to_world(self) -> npt.NDArray:
        R = self.R_c2w
        t = self.t_vec_c2w

        matrix = np.eye(4, dtype=np.float32)
        matrix[:3, :3] = R
        matrix[:3, 3] = t
        return matrix

    @property
    def fx(self) -> float:
        return self.focal_length_x / self.width

    @property
    def fy(self) -> float:
        return self.focal_length_y / self.height

    @property
    def cx(self) -> float:
        return self.principal_x / self.width

    @property
    def cy(self) -> float:
        return self.principal_y / self.height

    @property
    def projection(
        self,
        render_width: int,
        render_height: int,
        near: float,
        far: float) -> npt.NDArray:
        # COLMAP calibration resolution -> render resolution
        sx = float(render_width) / float(self.width)
        sy = float(render_height) / float(self.height)

        fx = self.focal_length_x * sx
        fy = self.focal_length_y * sy
        cx = self.principal_x * sx
        cy = self.principal_y * sy

        matrix = np.zeros((4, 4), dtype=np.float32)

        # ---------------------------------------------------------
        # Pixel projection:
        #
        # u = fx * X / Z + cx
        # v = fy * Y / Z + cy
        #
        # Pixel -> NDC:
        #
        # x_ndc = 2u / render_width  - 1
        # y_ndc = 2v / render_height - 1
        #
        # 여기서는 +Y down NDC를 사용.
        # ---------------------------------------------------------

        matrix[0, 0] = 2.0 * fx / render_width
        matrix[0, 2] = 2.0 * cx / render_width - 1.0

        matrix[1, 1] = 2.0 * fy / render_height
        matrix[1, 2] = 2.0 * cy / render_height - 1.0

        # ---------------------------------------------------------
        # Z mapping
        #
        # camera space:
        #   Z = near -> z_ndc = -1
        #   Z = far  -> z_ndc = +1
        #
        # w_clip = Z
        # ---------------------------------------------------------

        matrix[2, 2] = (far + near) / (far - near)
        matrix[2, 3] = -(2.0 * far * near) / (far - near)

        # Perspective divide denominator
        matrix[3, 2] = 1.0

        return matrix

    def get_camera_frustum_lines(
        self,
        near: float = 1e-4,
        far: float = 1e4,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """
        Returns
        -------
        starts : (12, 3) float32
        ends   : (12, 3) float32

        Camera convention:
            +X right
            +Y down
            +Z forward
        """

        assert near > 0.0
        assert far > near

        fx = self.focal_length_x
        fy = self.focal_length_y
        cx = self.principal_x
        cy = self.principal_y

        # Pixel-center convention:
        # first pixel center = 0
        # last pixel center  = width - 1
        # image boundary     = [-0.5, width - 0.5]
        left   = -0.5
        right  = self.width - 0.5
        top    = -0.5
        bottom = self.height - 0.5

        def unproject(
            u: float,
            v: float,
            z: float,
        ) -> npt.NDArray:
            return np.array(
                [
                    (u - cx) * z / fx,
                    (v - cy) * z / fy,
                    z,
                ],
                dtype=np.float32,
            )

        # camera-space corners
        corners_camera = np.stack(
            [
                # near plane
                unproject(left,  top,    near),  # 0 near TL
                unproject(right, top,    near),  # 1 near TR
                unproject(right, bottom, near),  # 2 near BR
                unproject(left,  bottom, near),  # 3 near BL

                # far plane
                unproject(left,  top,    far),   # 4 far TL
                unproject(right, top,    far),   # 5 far TR
                unproject(right, bottom, far),   # 6 far BR
                unproject(left,  bottom, far),   # 7 far BL
            ],
            axis=0,
        )

        # Camera -> World
        R = self.R_c2w
        t = self.t_vec_c2w

        corners_world = (
            corners_camera @ R.T + t[None, :]
        ).astype(np.float32)

        edges = np.array(
            [
                # near rectangle
                [0, 1],
                [1, 2],
                [2, 3],
                [3, 0],

                # far rectangle
                [4, 5],
                [5, 6],
                [6, 7],
                [7, 4],

                # near -> far
                [0, 4],
                [1, 5],
                [2, 6],
                [3, 7],
            ],
            dtype=np.int32,
        )

        starts = np.ascontiguousarray(
            corners_world[edges[:, 0]],
            dtype=np.float32,
        )

        ends = np.ascontiguousarray(
            corners_world[edges[:, 1]],
            dtype=np.float32,
        )

        return starts, ends

class CameraExtent(NamedTuple):
    center : npt.NDArray
    translate : npt.NDArray
    radius : float

class CameraTensor(NamedTuple):
    R_c2w : torch.Tensor
    t_c2w : torch.Tensor
    focal_length_x : torch.Tensor
    focal_length_y : torch.Tensor
    principal_x : torch.Tensor
    principal_y : torch.Tensor

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def camera_image(
    camera: Camera,
    width: int,
    height: int,
    device: torch.device,
    *,
    apply_alpha: bool = False,
    background: Sequence[float] | np.ndarray | torch.Tensor = (0.0, 0.0, 0.0),
    return_alpha: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:

    value = None
    for name in ("image", "rgb", "image_tensor", "image_path", "path"):
        if hasattr(camera, name):
            value = getattr(camera, name)
            if value is not None:
                break

    if value is None:
        raise AttributeError("Camera must expose image, rgb, image_tensor, image_path, or path")

    if isinstance(value, (str, Path)):
        image = Image.open(value)
        array = np.array(image.convert("RGBA" if "A" in image.getbands() else "RGB"), dtype=np.float32, copy=True)
        tensor = torch.from_numpy(array)
    elif isinstance(value, Image.Image):
        array = np.array(value.convert("RGBA" if "A" in value.getbands() else "RGB"), dtype=np.float32, copy=True)
        tensor = torch.from_numpy(array)
    elif isinstance(value, np.ndarray):
        tensor = torch.from_numpy(np.ascontiguousarray(value))
    elif isinstance(value, torch.Tensor):
        tensor = value.detach()
    else:
        raise TypeError(f"Unsupported camera image type: {type(value)!r}")

    if tensor.ndim != 3:
        raise ValueError(f"Camera image must be HWC or CHW, got {tuple(tensor.shape)}")

    if tensor.shape[0] in (1, 3, 4) and tensor.shape[-1] not in (1, 3, 4):
        tensor = tensor.permute(1, 2, 0)

    channels = int(tensor.shape[-1])
    if channels not in (1, 3, 4):
        raise ValueError(f"Camera image must have 1, 3, or 4 channels, got {tuple(tensor.shape)}")

    tensor = tensor.to(torch.float32)
    if tensor.numel() > 0 and tensor.max().item() > 1.0:
        tensor = tensor / 255.0
    tensor = tensor.clamp(0.0, 1.0)

    has_alpha = channels == 4
    if channels == 1:
        rgb = tensor.expand(-1, -1, 3)
        alpha = torch.ones((*tensor.shape[:2], 1), dtype=tensor.dtype, device=tensor.device)
    elif channels == 3:
        rgb = tensor
        alpha = torch.ones((*tensor.shape[:2], 1), dtype=tensor.dtype, device=tensor.device)
    else:
        rgb = tensor[..., :3]
        alpha = tensor[..., 3:4]

    needs_resize = rgb.shape[0] != height or rgb.shape[1] != width
    if needs_resize and has_alpha:
        packed = torch.cat((rgb * alpha, alpha), dim=-1)
        packed = F.interpolate(packed.permute(2, 0, 1).unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False)
        packed = packed.squeeze(0).permute(1, 2, 0)

        premultiplied_rgb = packed[..., :3]
        alpha = packed[..., 3:4].clamp(0.0, 1.0)

        if apply_alpha:
            rgb = premultiplied_rgb
        else:
            rgb = torch.where(alpha > 1e-8, premultiplied_rgb / alpha.clamp_min(1e-8), 0.0)

    elif needs_resize:
        rgb = F.interpolate(rgb.permute(2, 0, 1).unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False)
        rgb = rgb.squeeze(0).permute(1, 2, 0)
        alpha = torch.ones((height, width, 1), dtype=rgb.dtype, device=rgb.device)

    elif apply_alpha and has_alpha:
        rgb = rgb * alpha

    if apply_alpha and has_alpha:
        background_tensor = torch.as_tensor(background, dtype=rgb.dtype, device=rgb.device)
        assert background_tensor.numel() == 3, "background must contain exactly 3 RGB values"

        rgb = rgb + background_tensor.reshape(1, 1, 3) * (1.0 - alpha)

    rgb = rgb.clamp(0.0, 1.0).to(device=device).contiguous()
    alpha = alpha[..., 0].clamp(0.0, 1.0).to(device=device).contiguous()

    return (rgb, alpha) if return_alpha else rgb

def camera_tensors(
    cameras: list[Camera],
    indices: list[int],
    device: torch.device,
    output_width: int,
    output_height: int,
) -> CameraTensor:
    selected = [cameras[index] for index in indices]

    R_c2w = torch.as_tensor(np.asarray([camera.R_c2w for camera in selected]), dtype=torch.float32, device=device).contiguous()
    t_c2w = torch.as_tensor(np.asarray([camera.t_vec_c2w for camera in selected]), dtype=torch.float32, device=device).contiguous()

    focal_x = []
    focal_y = []
    principal_x = []
    principal_y = []

    for camera in selected:
        scale_x = output_width / camera.width
        scale_y = output_height / camera.height

        focal_x.append(camera.focal_length_x * scale_x)
        focal_y.append(camera.focal_length_y * scale_y)

        principal_x.append((camera.principal_x + 0.5) * scale_x - 0.5)
        principal_y.append((camera.principal_y + 0.5) * scale_y - 0.5)

    return CameraTensor(
        R_c2w,
        t_c2w,
        torch.tensor(focal_x, device=device),
        torch.tensor(focal_y, device=device),
        torch.tensor(principal_x, device=device),
        torch.tensor(principal_y, device=device),
    )


# load
def _assemble_cameras(
    cam_intrinsics,
    cam_extrinsics,
    images_folder: Path,
) -> list[Camera]:
    cameras: list[Camera] = []

    for idx, extr in enumerate(cam_extrinsics.values(), start=1):
        print(
            f"\rReading camera {idx}/{len(cam_extrinsics)}",
            end="",
            flush=True,
        )

        intr = cam_intrinsics[extr.camera_id]

        # COLMAP: X_camera = R_w2c @ X_world + t_w2c
        R_w2c = bee3d.quaternion_to_matrix_np(extr.qvec)
        t_w2c = np.asarray(extr.tvec, dtype=np.float32)

        # camera-to-world
        R_c2w = R_w2c.T
        t_c2w = -R_c2w @ t_w2c

        # unit quaternion이면 inverse = conjugate
        q_c2w = np.asarray(extr.qvec, dtype=np.float32).copy()
        q_c2w[1:] *= -1

        if intr.model == "SIMPLE_PINHOLE":
            focal_length_x = float(intr.params[0])
            focal_length_y = float(intr.params[0])
            principal_x = float(intr.params[1])
            principal_y = float(intr.params[2])

        elif intr.model == "PINHOLE":
            focal_length_x = float(intr.params[0])
            focal_length_y = float(intr.params[1])
            principal_x = float(intr.params[2])
            principal_y = float(intr.params[3])

        else:
            raise ValueError(
                f"Unsupported COLMAP camera model: {intr.model}. "
                "Use undistorted SIMPLE_PINHOLE or PINHOLE data."
            )

        fov_x = bee3d.focal_to_fov_np(focal_length_x, intr.width)
        fov_y = bee3d.focal_to_fov_np(focal_length_y, intr.height)

        # COLMAP 이름에 하위 폴더가 있어도 보존
        image_path = images_folder / extr.name
        image_name = image_path.stem
        image = Image.open(image_path)

        cameras.append(
            Camera(
                image_id=extr.id,
                camera_id=intr.id,
                t_vec_c2w=t_c2w,
                q_vec_c2w=q_c2w,
                focal_length_x=focal_length_x,
                focal_length_y=focal_length_y,
                principal_x=principal_x,
                principal_y=principal_y,
                fov_x=fov_x,
                fov_y=fov_y,
                width=intr.width,
                height=intr.height,
                image=image,
                image_path=str(image_path),
                image_name=image_name,
            )
        )

    print()
    return cameras

def get_cameras_from_colmap(path: Path) -> list[Camera]:
    candidates: list[tuple[Path, Path, Path]] = [
        # images_file, cameras_file, images_folder
        (
            path / "undistorted" / "sparse" / "images.bin",
            path / "undistorted" / "sparse" / "cameras.bin",
            path / "undistorted" / "images",
        ),
        (
            path / "undistorted" / "sparse" / "images.txt",
            path / "undistorted" / "sparse" / "cameras.txt",
            path / "undistorted" / "images",
        ),
        (
            path / "sparse" / "0" / "images.bin",
            path / "sparse" / "0" / "cameras.bin",
            path / "images",
        ),
        (
            path / "sparse" / "0" / "images.txt",
            path / "sparse" / "0" / "cameras.txt",
            path / "images",
        ),
        (
            path / "sparse" / "images.bin",
            path / "sparse" / "cameras.bin",
            path / "images",
        ),
        (
            path / "sparse" / "images.txt",
            path / "sparse" / "cameras.txt",
            path / "images",
        ),
    ]

    errors: list[str] = []

    for images_file, cameras_file, images_folder in candidates:
        if not (images_file.is_file() and cameras_file.is_file()):
            continue

        try:
            if images_file.suffix == ".bin":
                cam_extrinsics = read_extrinsics_binary(images_file)
                cam_intrinsics = read_intrinsics_binary(cameras_file)
            else:
                cam_extrinsics = read_extrinsics_text(images_file)
                cam_intrinsics = read_intrinsics_text(cameras_file)

            cameras = _assemble_cameras(
                cam_intrinsics=cam_intrinsics,
                cam_extrinsics=cam_extrinsics,
                images_folder=images_folder,
            )

            print(f"Using COLMAP model: {images_file.parent}")
            return cameras

        except ValueError as error:
            errors.append(f"{images_file.parent}: {error}")
            continue

    error_text = "\n".join(f"  - {error}" for error in errors)

    raise RuntimeError(
        "No usable COLMAP camera model was found.\n"
        f"Tried models:\n{error_text}"
    )
def get_camera_extent(cameras: list[Camera]) -> CameraExtent:
    cam_centers = np.stack([cam.t_vec_c2w for cam in cameras], axis=0)
    center = cam_centers.mean(axis=0)

    distances = np.linalg.norm(cam_centers - center, axis=1)
    diagonal = float(distances.max())
    radius = max(diagonal * 1.1, 1e-6)

    return CameraExtent(
        center=center,
        translate=-center,
        radius=radius
    )