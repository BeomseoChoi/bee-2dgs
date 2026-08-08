from __future__ import annotations

import math

import numpy as np
import torch
from torch.nn import functional as F


# -----------------------------------------------------------------------------
# Translation matrix
# -----------------------------------------------------------------------------


def translation_torch(
    x: float | torch.Tensor,
    y: float | torch.Tensor,
    z: float | torch.Tensor,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    mat = torch.eye(4, device=device, dtype=dtype)
    mat[:3, 3] = torch.stack(
        [
            torch.as_tensor(x, device=device, dtype=dtype),
            torch.as_tensor(y, device=device, dtype=dtype),
            torch.as_tensor(z, device=device, dtype=dtype),
        ]
    )
    return mat


def translation_np(
    x: float,
    y: float,
    z: float,
    *,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    mat = np.eye(4, dtype=dtype)
    mat[:3, 3] = np.asarray([x, y, z], dtype=dtype)
    return mat


# -----------------------------------------------------------------------------
# Quaternion basics
# Quaternion order: [w, x, y, z]
# -----------------------------------------------------------------------------


def quaternion_identity_torch(
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    return torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=dtype)


def quaternion_identity_np(
    *,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    return np.array([1.0, 0.0, 0.0, 0.0], dtype=dtype)


def normalize_quaternion_torch(q: torch.Tensor) -> torch.Tensor:
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def normalize_quaternion_np(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q)

    if not np.issubdtype(q.dtype, np.floating):
        q = q.astype(np.float32)

    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.maximum(norm, 1e-8)


# -----------------------------------------------------------------------------
# Axis-angle -> quaternion
# -----------------------------------------------------------------------------


def quaternion_from_axis_angle_torch(
    axis: torch.Tensor,
    angle_rad: torch.Tensor | float,
) -> torch.Tensor:
    """
    axis: [3] or [..., 3]
    angle_rad: scalar or [...]
    return: [..., 4], quaternion [w, x, y, z]
    """
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    angle = torch.as_tensor(
        angle_rad,
        device=axis.device,
        dtype=axis.dtype,
    )

    half = angle * 0.5
    w = torch.cos(half)
    xyz = axis * torch.sin(half)[..., None]

    return torch.cat([w[..., None], xyz], dim=-1)


def quaternion_from_axis_angle_np(
    axis: np.ndarray,
    angle_rad: np.ndarray | float,
    *,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """
    axis: [3] or [..., 3]
    angle_rad: scalar or [...]
    return: [..., 4], quaternion [w, x, y, z]
    """
    axis = np.asarray(axis, dtype=dtype)
    axis = axis / np.maximum(
        np.linalg.norm(axis, axis=-1, keepdims=True),
        1e-8,
    )

    angle = np.asarray(angle_rad, dtype=dtype)
    half = angle * 0.5

    w = np.cos(half)
    xyz = axis * np.sin(half)[..., None]

    return np.concatenate([w[..., None], xyz], axis=-1)


def quaternion_from_x_angle_torch(
    angle_rad: torch.Tensor | float,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    axis = torch.tensor([1.0, 0.0, 0.0], device=device, dtype=dtype)
    return quaternion_from_axis_angle_torch(axis, angle_rad)


def quaternion_from_y_angle_torch(
    angle_rad: torch.Tensor | float,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    axis = torch.tensor([0.0, 1.0, 0.0], device=device, dtype=dtype)
    return quaternion_from_axis_angle_torch(axis, angle_rad)


def quaternion_from_z_angle_torch(
    angle_rad: torch.Tensor | float,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    axis = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype)
    return quaternion_from_axis_angle_torch(axis, angle_rad)


def quaternion_from_x_angle_np(
    angle_rad: np.ndarray | float,
    *,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    return quaternion_from_axis_angle_np(
        np.array([1.0, 0.0, 0.0], dtype=dtype),
        angle_rad,
        dtype=dtype,
    )


def quaternion_from_y_angle_np(
    angle_rad: np.ndarray | float,
    *,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    return quaternion_from_axis_angle_np(
        np.array([0.0, 1.0, 0.0], dtype=dtype),
        angle_rad,
        dtype=dtype,
    )


def quaternion_from_z_angle_np(
    angle_rad: np.ndarray | float,
    *,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    return quaternion_from_axis_angle_np(
        np.array([0.0, 0.0, 1.0], dtype=dtype),
        angle_rad,
        dtype=dtype,
    )


# -----------------------------------------------------------------------------
# Quaternion multiply
# -----------------------------------------------------------------------------


def quaternion_multiply_torch(
    a: torch.Tensor,
    b: torch.Tensor,
) -> torch.Tensor:
    """a, b: [..., 4], order [w, x, y, z]."""
    aw, ax, ay, az = a.unbind(dim=-1)
    bw, bx, by, bz = b.unbind(dim=-1)

    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def quaternion_multiply_np(
    a: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """a, b: [..., 4], order [w, x, y, z]."""
    a = np.asarray(a)
    b = np.asarray(b)

    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)

    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


# -----------------------------------------------------------------------------
# Quaternion -> rotation matrix
# -----------------------------------------------------------------------------


def quaternion_to_matrix_torch(q: torch.Tensor) -> torch.Tensor:
    """
    q: [..., 4]
    return: [..., 3, 3]
    """
    q = F.normalize(q, dim=-1, eps=1e-8)
    w, x, y, z = q.unbind(dim=-1)

    matrix_flat = torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    )

    return matrix_flat.reshape(q.shape[:-1] + (3, 3))


def quaternion_to_matrix_np(q: np.ndarray) -> np.ndarray:
    """
    q: [..., 4]
    return: [..., 3, 3]
    """
    q = normalize_quaternion_np(q)
    w, x, y, z = np.moveaxis(q, -1, 0)

    matrix_flat = np.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ],
        axis=-1,
    )

    return matrix_flat.reshape(q.shape[:-1] + (3, 3))


# -----------------------------------------------------------------------------
# Focal length <-> FOV
# -----------------------------------------------------------------------------


def focal_to_fov_torch(
    focal: torch.Tensor | float,
    pixels: torch.Tensor | float,
) -> torch.Tensor:
    if isinstance(focal, torch.Tensor):
        pixels = torch.as_tensor(
            pixels,
            device=focal.device,
            dtype=focal.dtype,
        )
    elif isinstance(pixels, torch.Tensor):
        focal = torch.as_tensor(
            focal,
            device=pixels.device,
            dtype=pixels.dtype,
        )
    else:
        focal = torch.as_tensor(focal, dtype=torch.float32)
        pixels = torch.as_tensor(pixels, dtype=torch.float32)

    return 2 * torch.atan(pixels / (2 * focal))


def focal_to_fov_np(
    focal: np.ndarray | float,
    pixels: np.ndarray | float,
) -> np.ndarray:
    focal = np.asarray(focal)
    pixels = np.asarray(pixels)
    return 2 * np.arctan(pixels / (2 * focal))


def fov_to_focal_torch(
    fov: torch.Tensor | float,
    pixels: torch.Tensor | float,
) -> torch.Tensor:
    if isinstance(fov, torch.Tensor):
        pixels = torch.as_tensor(
            pixels,
            device=fov.device,
            dtype=fov.dtype,
        )
    elif isinstance(pixels, torch.Tensor):
        fov = torch.as_tensor(
            fov,
            device=pixels.device,
            dtype=pixels.dtype,
        )
    else:
        fov = torch.as_tensor(fov, dtype=torch.float32)
        pixels = torch.as_tensor(pixels, dtype=torch.float32)

    return pixels / (2 * torch.tan(fov * 0.5))


def fov_to_focal_np(
    fov: np.ndarray | float,
    pixels: np.ndarray | float,
) -> np.ndarray:
    fov = np.asarray(fov)
    pixels = np.asarray(pixels)
    return pixels / (2 * np.tan(fov * 0.5))

