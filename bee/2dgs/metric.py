from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from ..utils.types import NamedDict


_LPIPS_MODELS: dict[str, Any] = {}


def _lpips_image(image: torch.Tensor) -> torch.Tensor:
    if image.ndim == 3:
        if image.shape[-1] == 3:
            image = image.permute(2, 0, 1)
        if image.shape[0] != 3:
            raise ValueError(f"Expected 3 RGB channels, got shape {tuple(image.shape)}")
        image = image.unsqueeze(0)
    elif image.ndim == 4:
        if image.shape[-1] == 3:
            image = image.permute(0, 3, 1, 2)
        if image.shape[1] != 3:
            raise ValueError(f"Expected 3 RGB channels, got shape {tuple(image.shape)}")
    else:
        raise ValueError(f"Expected 3D or 4D image, got shape {tuple(image.shape)}")

    return image.contiguous()


def _get_lpips_model(device: torch.device) -> Any:
    key = str(device)
    model = _LPIPS_MODELS.get(key)
    if model is not None:
        return model

    try:
        import lpips as lpips_module
    except ImportError as error:
        raise RuntimeError(
            "LPIPS is not installed. Install the project requirements before computing LPIPS."
        ) from error

    model = lpips_module.LPIPS(net="alex").to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    _LPIPS_MODELS[key] = model
    return model


@torch.no_grad()
def lpips(rendered: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    rendered = _lpips_image(rendered)
    target = _lpips_image(target)
    if rendered.device != target.device:
        raise ValueError("rendered and target must be on the same device")

    model = _get_lpips_model(rendered.device)
    return model(rendered * 2.0 - 1.0, target * 2.0 - 1.0).mean()


def ssim(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if prediction.ndim != 4 or target.ndim != 4:
        raise ValueError("SSIM expects NHWC tensors")

    prediction_nchw = prediction.permute(0, 3, 1, 2)
    target_nchw = target.permute(0, 3, 1, 2)
    mu_x = F.avg_pool2d(prediction_nchw, 3, stride=1, padding=1)
    mu_y = F.avg_pool2d(target_nchw, 3, stride=1, padding=1)
    sigma_x = (
        F.avg_pool2d(prediction_nchw * prediction_nchw, 3, stride=1, padding=1)
        - mu_x * mu_x
    )
    sigma_y = (
        F.avg_pool2d(target_nchw * target_nchw, 3, stride=1, padding=1)
        - mu_y * mu_y
    )
    sigma_xy = (
        F.avg_pool2d(prediction_nchw * target_nchw, 3, stride=1, padding=1)
        - mu_x * mu_y
    )
    c1 = 0.01**2
    c2 = 0.03**2
    score = ((2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    )
    return score.mean()


def photometric(rendered: torch.Tensor, target: torch.Tensor, *, lambda_dssim: float):
    l1 = F.l1_loss(rendered, target)
    ssim_value = ssim(rendered, target)
    dssim = 1.0 - ssim_value

    photometric_loss = (1.0 - lambda_dssim) * l1 + lambda_dssim * dssim
    auxiliary: NamedDict = NamedDict({})
    auxiliary.l1 = l1
    auxiliary.ssim = ssim_value
    auxiliary.dssim = dssim
    return photometric_loss, auxiliary


def depth_distortion(alpha_map_valid: torch.Tensor, distortion_map: torch.Tensor):
    valid_distortion = alpha_map_valid & torch.isfinite(distortion_map)
    distortion_values = torch.where(
        valid_distortion, distortion_map, torch.zeros_like(distortion_map)
    )
    distortion_loss = distortion_values.sum() / valid_distortion.sum().clamp_min(1)

    auxiliary: NamedDict = NamedDict({})
    auxiliary.valid_distortion = valid_distortion
    return distortion_loss, auxiliary


def normal_consistency(
    rendered_normal: torch.Tensor,
    depth_normal: torch.Tensor,
    alpha_valid: torch.Tensor,
):
    rendered_normal_inner = rendered_normal[:, 1:-1, 1:-1, :]

    valid_normal = (
        alpha_valid[:, 1:-1, 1:-1]
        & alpha_valid[:, 1:-1, 2:]
        & alpha_valid[:, 1:-1, :-2]
        & alpha_valid[:, 2:, 1:-1]
        & alpha_valid[:, :-2, 1:-1]
    )
    valid_normal = (
        valid_normal
        & torch.isfinite(depth_normal).all(dim=-1)
        & torch.isfinite(rendered_normal_inner).all(dim=-1)
    )

    normal_dot = (rendered_normal_inner * depth_normal).sum(dim=-1).clamp(-1.0, 1.0)
    normal_error = 1.0 - normal_dot.abs()
    normal_values = torch.where(valid_normal, normal_error, torch.zeros_like(normal_error))
    normal_loss = normal_values.sum() / valid_normal.sum().clamp_min(1)

    auxiliary: NamedDict = NamedDict({})
    auxiliary.valid_normal = valid_normal
    auxiliary.normal_error = normal_error
    return normal_loss, auxiliary


@torch.no_grad()
def psnr(rendered: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = F.mse_loss(rendered.detach(), target).clamp_min(1e-12)
    return -10.0 * torch.log10(mse)
