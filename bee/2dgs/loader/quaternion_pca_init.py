from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch


def estimate_point_normals_pca(
    xyz: npt.NDArray[np.float32],
    camera_positions: npt.NDArray[np.float32] | None,
    *,
    k: int = 16,
) -> npt.NDArray[np.float32]:
    """
    Estimate one surface normal per point using local PCA.

    Args:
        xyz:
            Point positions with shape [N, 3].
        camera_positions:
            Camera origins with shape [C, 3]. When provided, each normal is
            flipped toward its nearest camera. Pass None when normal sign does
            not matter.
        k:
            Number of neighboring points used by PCA.

    Returns:
        normals:
            Unit normals with shape [N, 3].
    """
    from scipy.spatial import cKDTree

    xyz = np.ascontiguousarray(xyz, dtype=np.float32)

    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz must have shape [N, 3]")

    n_points = int(xyz.shape[0])

    if n_points < 3:
        raise ValueError("At least three points are required for PCA normals")

    k = min(max(int(k), 2), n_points - 1)
    tree = cKDTree(xyz)
    _, neighbor_indices = tree.query(xyz, k=k + 1, workers=-1)
    neighbors = xyz[neighbor_indices[:, 1:]]
    centered = neighbors - neighbors.mean(axis=1, keepdims=True)
    covariance = np.einsum("nki,nkj->nij", centered, centered, optimize=True) / float(k)
    _, eigenvectors = np.linalg.eigh(covariance)
    normals = eigenvectors[:, :, 0]

    if camera_positions is not None:
        camera_positions = np.ascontiguousarray(camera_positions, dtype=np.float32)

        if camera_positions.ndim != 2 or camera_positions.shape[1] != 3:
            raise ValueError("camera_positions must have shape [C, 3]")

        if camera_positions.shape[0] == 0:
            raise ValueError("camera_positions must contain at least one camera")

        camera_tree = cKDTree(camera_positions)
        _, nearest_camera_indices = camera_tree.query(xyz, k=1, workers=-1)
        to_camera = camera_positions[nearest_camera_indices] - xyz
        flip = np.einsum("ni,ni->n", normals, to_camera) < 0.0
        normals[flip] *= -1.0

    normal_length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(normal_length, 1e-12)
    return np.ascontiguousarray(normals, dtype=np.float32)


def normals_to_rotation_matrices(
    normals: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    """
    Build right-handed row-major rotation matrices.

    Matrix columns are:
        column 0: tangent_0
        column 1: tangent_1
        column 2: normal
    """
    normals = np.ascontiguousarray(normals, dtype=np.float32)

    if normals.ndim != 2 or normals.shape[1] != 3:
        raise ValueError("normals must have shape [N, 3]")

    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    absolute_normals = np.abs(normals)
    reference_axis_indices = np.argmin(absolute_normals, axis=1)
    reference = np.zeros_like(normals)
    reference[np.arange(normals.shape[0]), reference_axis_indices] = 1.0
    tangent_0 = np.cross(reference, normals)
    tangent_0 = tangent_0 / np.maximum(np.linalg.norm(tangent_0, axis=1, keepdims=True), 1e-12)
    tangent_1 = np.cross(normals, tangent_0)
    tangent_1 = tangent_1 / np.maximum(np.linalg.norm(tangent_1, axis=1, keepdims=True), 1e-12)
    rotation = np.stack((tangent_0, tangent_1, normals), axis=2)
    return np.ascontiguousarray(rotation, dtype=np.float32)


def rotation_matrices_to_quaternions_wxyz(
    rotation: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    """
    Convert row-major rotation matrices [N, 3, 3] to scalar-first
    quaternions [w, x, y, z].
    """
    rotation = np.ascontiguousarray(rotation, dtype=np.float32)

    if rotation.ndim != 3 or rotation.shape[1:] != (3, 3):
        raise ValueError("rotation must have shape [N, 3, 3]")

    quaternions = np.empty((rotation.shape[0], 4), dtype=np.float32)

    for index, matrix in enumerate(rotation):
        trace = float(matrix[0, 0] + matrix[1, 1] + matrix[2, 2])

        if trace > 0.0:
            scale = np.sqrt(trace + 1.0) * 2.0
            w = 0.25 * scale
            x = (matrix[2, 1] - matrix[1, 2]) / scale
            y = (matrix[0, 2] - matrix[2, 0]) / scale
            z = (matrix[1, 0] - matrix[0, 1]) / scale
        elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
            scale = np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
            w = (matrix[2, 1] - matrix[1, 2]) / scale
            x = 0.25 * scale
            y = (matrix[0, 1] + matrix[1, 0]) / scale
            z = (matrix[0, 2] + matrix[2, 0]) / scale
        elif matrix[1, 1] > matrix[2, 2]:
            scale = np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
            w = (matrix[0, 2] - matrix[2, 0]) / scale
            x = (matrix[0, 1] + matrix[1, 0]) / scale
            y = 0.25 * scale
            z = (matrix[1, 2] + matrix[2, 1]) / scale
        else:
            scale = np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
            w = (matrix[1, 0] - matrix[0, 1]) / scale
            x = (matrix[0, 2] + matrix[2, 0]) / scale
            y = (matrix[1, 2] + matrix[2, 1]) / scale
            z = 0.25 * scale

        quaternion = np.array([w, x, y, z], dtype=np.float32)
        quaternion /= max(float(np.linalg.norm(quaternion)), 1e-12)

        if quaternion[0] < 0.0:
            quaternion *= -1.0

        quaternions[index] = quaternion

    return quaternions


def initialize_quaternions_from_pca(
    xyz: npt.NDArray[np.float32],
    camera_positions: npt.NDArray[np.float32] | None,
    *,
    k: int = 16,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """
    Complete PCA-to-quaternion initialization.

    Returns:
        Tensor with shape [N, 4], scalar-first [w, x, y, z].
    """
    normals = estimate_point_normals_pca(xyz, camera_positions, k=k)
    rotation = normals_to_rotation_matrices(normals)
    quaternions = rotation_matrices_to_quaternions_wxyz(rotation)
    return torch.from_numpy(quaternions).to(device=device)


def quaternion_normals_wxyz(quaternions: torch.Tensor) -> torch.Tensor:
    """
    Return rotation column 2 for scalar-first quaternions.
    Useful for checking the initialized normal directions.
    """
    quaternions = torch.nn.functional.normalize(quaternions, dim=-1)
    w, x, y, z = quaternions.unbind(dim=-1)

    return torch.stack(
        (
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            1.0 - 2.0 * (x * x + y * y),
        ),
        dim=-1,
    )
