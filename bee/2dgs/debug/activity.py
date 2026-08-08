"""
Visibility Test

This test is needed to find cameras' visibility.
The figures are a fraction of projected primitives onto a camera's image space.
Unseen objects are out of the camera frustum.
"""

from pathlib import Path
from typing import Any, Mapping, Sequence
from ...utils.types import NamedDict
import json
import time
import torch
import torch.nn.functional as F
from ..rasterizer import bee_rasterizer_cuda as bee_cuda

GAUSSIAN_ACTIVITY_BITS = NamedDict({
    "projected": 1 << 0,
    "image_aabb_overlap": 1 << 1,
    "tile_inserted": 1 << 2,
    "reached_before_termination": 1 << 3,
    "pixel_bbox_reached": 1 << 4,
    "valid_intersection": 1 << 5,
    "support_passed": 1 << 6,
    "alpha_passed": 1 << 7,
    "contributed": 1 << 8,
})

def make_gaussian_activity_flags(n_gaussians: int, device: torch.device) -> torch.Tensor:
    return torch.zeros(n_gaussians, dtype=torch.int32, device=device)

def extract_active_mask(flags: torch.Tensor, flag_bit: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mask = (flags & flag_bit) != 0

    active_indices = torch.nonzero(mask, as_tuple=False).squeeze(1)
    inactive_indices = torch.nonzero(~mask, as_tuple=False).squeeze(1)

    return mask, active_indices, inactive_indices


def summarize_gaussian_activity(activity_flags: torch.Tensor) -> dict[str, dict[str, float | int]]:
    flags = activity_flags.detach().to(device="cpu", dtype=torch.int32)

    n_gaussians = int(flags.numel())
    summary: dict[str, dict[str, float | int]] = {}

    for name, bit in GAUSSIAN_ACTIVITY_BITS.items():
        count = int(((flags & bit) != 0).sum().item())
        summary[name] = {
            "count": count,
            "fraction": count / max(n_gaussians, 1),
        }

    return summary


def print_gaussian_activity(
    activity_flags: torch.Tensor,
) -> None:
    summary = summarize_gaussian_activity(
        activity_flags
    )

    for name, values in summary.items():
        print(
            f"{name:30s} "
            f"{int(values['count']):8d} "
            f"{100.0 * float(values['fraction']):8.3f}%"
        )


"""
gaussian id
# of observing cameras
# of non_observing cameras
# of total cameras
observability (a fraction of observing cameras)
unobservability (1.0 - observability)
observing camera ids
non_observing camera ids
"""

"""
image-AABB overlap     -> overlapping_camera_ids
inside camera frustum  -> frustum_camera_ids
passes visibility test -> visible_camera_ids
actually adds weight   -> contributing_camera_ids
generic observation    -> observing_camera_ids
"""

def print_overlap_summary(activity_flags: torch.Tensor, max_indices: int = 20) -> None:
    overlap_mask, overlap_indices, non_overlap_indices = extract_active_mask(activity_flags, GAUSSIAN_ACTIVITY_BITS.image_aabb_overlap)

    n_total = int(overlap_mask.numel())
    n_overlap = int(overlap_indices.numel())
    n_non_overlap = int(non_overlap_indices.numel())

    overlap_fraction = (n_overlap / n_total) if n_total > 0 else 0.0

    print("Gaussian image-AABB overlap")
    print(f"  total:       {n_total}")
    print(
        f"  overlap:     {n_overlap} "
        f"({100.0 * overlap_fraction:.3f}%)"
    )
    print(
        f"  non-overlap: {n_non_overlap} "
        f"({100.0 * (1.0 - overlap_fraction):.3f}%)"
    )

    print(
        "  first overlap indices:",
        overlap_indices[:max_indices]
            .detach()
            .cpu()
            .tolist(),
    )

    print(
        "  first non-overlap indices:",
        non_overlap_indices[:max_indices]
            .detach()
            .cpu()
            .tolist(),
    )

@torch.no_grad()
def find_observable_gaussians(gaussian_tensor: torch.Tensor, 
                              camera_tensor: torch.Tensor, 
                              raster_settings: NamedDict, 
                              device: torch.device, 
                              camera_batch_size:int = 1):
    n_gaussians = int(gaussian_tensor.xyz.shape[0])
    n_cameras = int(camera_tensor.R_c2w.shape[0])

    device_index = device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    stream = torch.cuda.current_stream(device_index)

    xyz = gaussian_tensor.xyz.contiguous()
    quat = gaussian_tensor.quat.contiguous()
    log_scale = gaussian_tensor.log_scale.contiguous()

    R_c2w = camera_tensor.R_c2w.contiguous()
    t_c2w = camera_tensor.t_c2w.contiguous()
    focal_length_x = camera_tensor.focal_length_x.contiguous()
    focal_length_y = camera_tensor.focal_length_y.contiguous()
    principal_x = camera_tensor.principal_x.contiguous()
    principal_y = camera_tensor.principal_y.contiguous()

    gaussian_activity_flags = torch.zeros(n_gaussians, dtype=torch.int32, device=device_index)

    for camera_start in range(0, n_cameras, camera_batch_size):
        camera_end = min(camera_start + camera_batch_size, n_cameras)
        camera_count = camera_end - camera_start

        R_c2w_batch = R_c2w[camera_start:camera_end]
        t_c2w_batch = t_c2w[camera_start:camera_end]
        focal_length_x_batch = focal_length_x[camera_start:camera_end]
        focal_length_y_batch = focal_length_y[camera_start:camera_end]
        principal_x_batch = principal_x[camera_start:camera_end]
        principal_y_batch = principal_y[camera_start:camera_end]

        bee_cuda.is_in_frustum(
            raster_settings,

            n_gaussians,
            xyz.data_ptr(),
            quat.data_ptr(),
            log_scale.data_ptr(),

            camera_count,
            R_c2w_batch.data_ptr(),
            t_c2w_batch.data_ptr(),
            focal_length_x_batch.data_ptr(),
            focal_length_y_batch.data_ptr(),
            principal_x_batch.data_ptr(),
            principal_y_batch.data_ptr(),

            gaussian_activity_flags.data_ptr(),

            device_index,
            stream.cuda_stream,
        )

    stream.synchronize()

    print_gaussian_activity(gaussian_activity_flags)
    print_overlap_summary(gaussian_activity_flags)

    overlap_mask, overlap_indices, non_overlap_indices = extract_active_mask(gaussian_activity_flags, GAUSSIAN_ACTIVITY_BITS.image_aabb_overlap)

    return overlap_mask, overlap_indices, non_overlap_indices

class GaussianVisibilityLogger:
    def __init__(self, path: str | Path, *, log_every: int = 1, flush_every: int = 1, append: bool = False) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        self.file = self.path.open("a" if append else "w", encoding="utf-8")

        self.log_every = max(int(log_every), 1)
        self.flush_every = max(int(flush_every), 1)

    def should_log(self, step: int) -> bool:
        return int(step) % self.log_every == 0
    
    def should_flush(self, step: int) -> bool:
        return int(step) % self.flush_every == 0

    def flush(self) -> None:
        self.file.flush()

    def close(self) -> None:
        if not self.file.closed:
            self.file.flush()
            self.file.close()

    def __enter__(self) -> "GaussianVisibilityLogger":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    @torch.no_grad()
    def log(self, 
            gaussian_tensor_ids, 
            gaussian_tensor: torch.Tensor,  
            camera_tensor_ids, 
            camera_tensor: torch.Tensor,  
            raster_settings: NamedDict,  
            device: torch.device) -> NamedDict:
        """
        camera id
        # of visible gaussians
        # of invisible gaussians
        # of total gaussians
        visibility (a fraction of visible gaussians)
        invisibility (1.0 - visibility)
        visible gaussian ids
        invisible gaussian ids
        """

        n_gaussians = int(gaussian_tensor.xyz.shape[0])
        n_cameras = int(camera_tensor.R_c2w.shape[0])

        device_index = device.index
        if device_index is None:
            device_index = torch.cuda.current_device()
        stream = torch.cuda.current_stream(device_index)

        xyz = gaussian_tensor.xyz.contiguous()
        quat_unit = F.normalize(gaussian_tensor.quat, dim=-1).contiguous()
        scale = torch.exp(gaussian_tensor.log_scale).contiguous()
        R_c2w = camera_tensor.R_c2w.contiguous()
        t_c2w = camera_tensor.t_c2w.contiguous()
        focal_length_x = camera_tensor.focal_length_x.contiguous()
        focal_length_y = camera_tensor.focal_length_y.contiguous()
        principal_x = camera_tensor.principal_x.contiguous()
        principal_y = camera_tensor.principal_y.contiguous()

        gaussian_activity_flags = torch.zeros(n_gaussians, dtype=torch.int32, device=device_index)
        background = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device=device_index).clamp(0.0, 1.0).contiguous()

        record_list = []
        for camera_start in range(0, n_cameras, 1):
            gaussian_activity_flags.zero_()

            camera_end = min(camera_start + 1, n_cameras)
            camera_count = camera_end - camera_start

            R_c2w_batch = R_c2w[camera_start:camera_end]
            t_c2w_batch = t_c2w[camera_start:camera_end]
            focal_length_x_batch = focal_length_x[camera_start:camera_end]
            focal_length_y_batch = focal_length_y[camera_start:camera_end]
            principal_x_batch = principal_x[camera_start:camera_end]
            principal_y_batch = principal_y[camera_start:camera_end]

            # from ..loader import camera_loader
            # cam_ten = camera_loader.CameraTensor(R_c2w_batch, t_c2w_batch, focal_length_x_batch, focal_length_y_batch, principal_x_batch, principal_y_batch)

            # from ..gaussian2d_autograd import rasterize_gaussian2d
            # rendered, depth, rendered_normal, distortion_map, accumulated_alpha = rasterize_gaussian2d(gaussian_tensor, cam_ten, background, raster_settings)

            bee_cuda.is_in_frustum(
                raster_settings,

                n_gaussians,
                xyz.data_ptr(),
                quat_unit.data_ptr(),
                scale.data_ptr(),

                camera_count,
                R_c2w_batch.data_ptr(),
                t_c2w_batch.data_ptr(),
                focal_length_x_batch.data_ptr(),
                focal_length_y_batch.data_ptr(),
                principal_x_batch.data_ptr(),
                principal_y_batch.data_ptr(),

                gaussian_activity_flags.data_ptr(),

                device_index,
                stream.cuda_stream,
            )

            stream.synchronize()
            visible_mask, visible_indices, invisible_indices = extract_active_mask(gaussian_activity_flags, GAUSSIAN_ACTIVITY_BITS.image_aabb_overlap)
            n_total = n_gaussians
            n_visible_gaussians = int(visible_indices.numel())
            n_invisible_gaussians = int(invisible_indices.numel())

            visible_indices = visible_indices.cpu().tolist()
            invisible_indices = invisible_indices.cpu().tolist()

            record = NamedDict({})
            record.camera_id = int(camera_tensor_ids[camera_start])
            record.total = n_gaussians
            record.n_visible_gaussians = n_visible_gaussians
            record.n_invisible_gaussians = n_invisible_gaussians
            record.visible_fraction = n_visible_gaussians / n_total
            record.visible_gaussian_ids = [int(gaussian_tensor_ids[i]) for i in visible_indices]
            record.invisible_gaussian_ids = [int(gaussian_tensor_ids[i]) for i in invisible_indices]

            self.file.write(
                json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
            )

            record_list.append(record)

        return record_list