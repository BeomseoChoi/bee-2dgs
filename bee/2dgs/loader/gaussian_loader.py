import math
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
import torch.nn.functional as F
from .quaternion_pca_init import initialize_quaternions_from_pca

SH_C0 = 0.28209479177387814


def knn(xyz: npt.NDArray, k: int) -> tuple[npt.NDArray, npt.NDArray]:
    from scipy.spatial import cKDTree

    xyz = np.ascontiguousarray(xyz, dtype=np.float32)
    n = xyz.shape[0]

    if not 1 <= k < n:
        raise ValueError(f"k must satisfy 1 <= k < {n}, got {k}")

    tree = cKDTree(xyz)
    distances, indices = tree.query(xyz, k=k + 1, workers=-1)
    return indices[:, 1:], distances[:, 1:]

class Gaussian2D:
    def __init__(self) -> None:
        self._n = 0
        self._xyz: nn.Parameter | None = None
        self._quat: nn.Parameter | None = None
        self._log_scale: nn.Parameter | None = None
        self._opacity_logits: nn.Parameter | None = None
        self._sh_coeffs: nn.Parameter | None = None
        self._max_sh_degree = 0

    @property
    def n(self) -> int:
        return self._n

    @property
    def xyz(self) -> torch.Tensor:
        assert self._xyz is not None
        return self._xyz

    @property
    def quat(self) -> torch.Tensor:
        assert self._quat is not None
        return self._quat

    @property
    def log_scale(self) -> torch.Tensor:
        assert self._log_scale is not None
        return self._log_scale

    @property
    def opacity_logits(self) -> torch.Tensor:
        assert self._opacity_logits is not None
        return self._opacity_logits

    @property
    def sh_coeffs(self) -> torch.Tensor:
        assert self._sh_coeffs is not None
        return self._sh_coeffs
    
    @property
    def max_sh_degree(self) -> int:
        return self._max_sh_degree

    @property
    def scale(self) -> torch.Tensor:
        return torch.exp(self.log_scale)

    @property
    def opacity(self) -> torch.Tensor:
        return torch.sigmoid(self.opacity_logits)

    @property
    def rotation(self) -> torch.Tensor:
        return F.normalize(self.quat, dim=-1)

    @property
    def rgb(self) -> torch.Tensor:
        return (self.sh_coeffs[:, 0, :] * SH_C0 + 0.5).clamp_min(0.0)
    
    def init_from_point_cloud(
        self,
        xyz: npt.NDArray,
        rgb: npt.NDArray,
        max_sh_degree: int,
        camera_positions: npt.NDArray,
        *,
        normal_knn: int = 16,
        device: torch.device | str) -> None:
        xyz = np.ascontiguousarray(xyz, dtype=np.float32)
        rgb = np.ascontiguousarray(rgb, dtype=np.float32)
        camera_positions = np.ascontiguousarray(camera_positions, dtype=np.float32)

        n = xyz.shape[0]
        xyz_tensor = torch.from_numpy(xyz)
        rgb_tensor = torch.from_numpy(rgb)

        self._n = n
        self._max_sh_degree = max_sh_degree
        self._xyz = nn.Parameter(xyz_tensor.to(device))
        self._quat = nn.Parameter(initialize_quaternions_from_pca(xyz, camera_positions, k=normal_knn, device=device))
        self._log_scale = nn.Parameter(self._init_log_scale_by_knn(xyz, device=device))
        self._opacity_logits = nn.Parameter(self._init_opacity(n, 0.1).to(device))
        self._sh_coeffs = nn.Parameter(self._init_sh_coeffs(rgb_tensor, max_sh_degree).to(device))

    @staticmethod
    def _init_log_scale_by_knn(
        xyz: npt.NDArray, 
        k: int = 3, 
        *, 
        device: torch.device | str
    ) -> torch.Tensor:
        _, neighbor_dist = knn(xyz, k=k)
        mean_dist = np.mean(neighbor_dist, axis=1).astype(np.float32)

        scale = torch.from_numpy(mean_dist).to(device=device, dtype=torch.float32)
        scale = scale.clamp_min(1e-7)

        median_scale = torch.median(scale)
        lower_scale = torch.quantile(scale, 0.01)
        upper_scale = torch.minimum(torch.quantile(scale, 0.99), median_scale * 16.0)

        scale = scale.clamp(min=lower_scale, max=upper_scale)
        log_scale = torch.log(scale)

        return log_scale[:, None].repeat(1, 2)
    
    @staticmethod
    def _init_log_scale_by_scale(xyz: npt.NDArray, init_scale: float = 0.01, *, device: torch.device | str) -> torch.Tensor:
        return torch.full((xyz.shape[0], 2), math.log(init_scale), dtype=torch.float32, device=device)

    @staticmethod
    def _init_quat(n: int) -> torch.Tensor:
        quat = torch.zeros((n, 4), dtype=torch.float32)
        quat[:, 0] = 1.0
        return quat

    @staticmethod
    def _init_opacity(n: int, init_value: float) -> torch.Tensor:
        if not 0.0 < init_value < 1.0:
            raise ValueError("init_value must be in (0, 1)")

        logit = math.log(init_value / (1.0 - init_value))
        return torch.full((n, 1), logit, dtype=torch.float32)

    @staticmethod
    def _init_sh_coeffs(rgb: torch.Tensor, max_sh_degree: int) -> torch.Tensor:
        n_coefficients = (max_sh_degree + 1) ** 2
        coefficients = torch.zeros((rgb.shape[0], n_coefficients, 3), dtype=torch.float32)
        coefficients[:, 0, :] = (rgb.clamp(0.0, 1.0) - 0.5) / SH_C0
        return coefficients

    def one_up_sh_degree(self) -> None:
        if self._active_sh_degree < self._max_sh_degree:
            self._active_sh_degree += 1

class GaussianTensor(NamedTuple):
    xyz : torch.Tensor
    quat : torch.Tensor
    log_scale : torch.Tensor
    sh_coeffs : torch.Tensor
    opacity_logits : torch.Tensor

def gaussian_tensors(gaussians: Gaussian2D):
    return GaussianTensor(gaussians.xyz, gaussians.quat, gaussians.log_scale, gaussians.sh_coeffs, gaussians.opacity_logits)

@torch.no_grad()
def cull_gaussian_tensor(gaussian_tensor: GaussianTensor, gaussian_tensor_ids: list[int], keep: torch.Tensor, max_sh_degree: int) -> tuple[Gaussian2D, list[int]]:
    n_gaussians = int(gaussian_tensor.xyz.shape[0])

    if len(gaussian_tensor_ids) != n_gaussians:
        raise ValueError(f"Expected {n_gaussians} Gaussian IDs, got {len(gaussian_tensor_ids)}")

    if keep.dtype == torch.bool:
        if keep.ndim != 1 or keep.numel() != n_gaussians:
            raise ValueError("Boolean keep mask must have shape [n_gaussians]")
        keep_indices = torch.nonzero(keep, as_tuple=False).squeeze(1)
    else:
        keep_indices = keep.to(dtype=torch.int64).reshape(-1)

    keep_indices_cpu = keep_indices.detach().cpu().tolist()

    def select_parameter(tensor: torch.Tensor) -> nn.Parameter:
        indices = keep_indices.to(device=tensor.device)
        selected = tensor.index_select(0, indices).detach().clone().contiguous()
        return nn.Parameter(selected, requires_grad=tensor.requires_grad)

    culled = Gaussian2D()
    culled._n = len(keep_indices_cpu)
    culled._max_sh_degree = int(max_sh_degree)
    culled._xyz = select_parameter(gaussian_tensor.xyz)
    culled._quat = select_parameter(gaussian_tensor.quat)
    culled._log_scale = select_parameter(gaussian_tensor.log_scale)
    culled._sh_coeffs = select_parameter(gaussian_tensor.sh_coeffs)
    culled._opacity_logits = select_parameter(gaussian_tensor.opacity_logits)

    culled_gaussian_ids = [int(gaussian_tensor_ids[i]) for i in keep_indices_cpu]

    return culled, culled_gaussian_ids