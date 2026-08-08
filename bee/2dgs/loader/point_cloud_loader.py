import os
from pathlib import Path
from typing import NamedTuple
import numpy as np
from plyfile import PlyData, PlyElement

from .colmap_loader import (
    read_points3D_binary,
    read_points3D_text
)

class PointCloud(NamedTuple):
    points : np.ndarray
    colors : np.ndarray
    normals : np.ndarray

class PointCloudExtent(NamedTuple):
    center : np.ndarray
    diagonal : float

def fetch_ply(path):
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
    normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    return PointCloud(points=positions, colors=colors, normals=normals)

def store_ply(path, xyz, rgb):
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    
    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)

def get_point_cloud_from_colmap(path: Path):
    candidate_dirs: list[Path] = [
        path / "undistorted" / "sparse",
        path / "sparse" / "0",
        path / "sparse",
    ]

    errors: list[str] = []

    for sparse_path in candidate_dirs:
        ply_path = sparse_path / "points3D.ply"
        bin_path = sparse_path / "points3D.bin"
        txt_path = sparse_path / "points3D.txt"

        try:
            # 이미 변환된 PLY가 있으면 우선 로드
            if ply_path.is_file():
                point_cloud = fetch_ply(ply_path)
                print(f"Using COLMAP point cloud: {ply_path}")
                return point_cloud

            # PLY가 없으면 COLMAP point cloud를 읽어 PLY 생성
            if bin_path.is_file():
                print(
                    f"Converting {bin_path.name} to {ply_path.name} "
                    f"in {sparse_path}"
                )
                xyz, rgb, _ = read_points3D_binary(bin_path)

            elif txt_path.is_file():
                print(
                    f"Converting {txt_path.name} to {ply_path.name} "
                    f"in {sparse_path}"
                )
                xyz, rgb, _ = read_points3D_text(txt_path)

            else:
                errors.append(
                    f"{sparse_path}: no points3D.ply/.bin/.txt found"
                )
                continue

            store_ply(ply_path, xyz, rgb)

            # 방금 만든 PLY까지 실제로 읽혀야 성공
            point_cloud = fetch_ply(ply_path)

            print(f"Using COLMAP point cloud: {ply_path}")
            return point_cloud

        except Exception as error:
            errors.append(f"{sparse_path}: {type(error).__name__}: {error}")
            continue

    error_text = "\n".join(f"  - {error}" for error in errors)

    raise RuntimeError(
        "No usable COLMAP point cloud was found.\n"
        f"Tried:\n{error_text}"
    )

def get_point_cloud_extent(point_cloud : PointCloud) -> PointCloudExtent:
    center = point_cloud.points.mean(axis=0)
    diagonal = float(np.linalg.norm(point_cloud.points.max(axis=0) - point_cloud.points.min(axis=0)))
    diagonal = max(diagonal, 1e-3)

    point_cloud_extent : PointCloudExtent = PointCloudExtent(
        center=center,
        diagonal=diagonal
    )

    return point_cloud_extent