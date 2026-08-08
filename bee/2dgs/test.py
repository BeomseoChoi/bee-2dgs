from __future__ import annotations

import copy
import json
from dataclasses import is_dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn

from ..utils.types import NamedDict
from .loader import camera_loader, config_loader, dataset_metadata, gaussian_loader
from . import metric
from .rasterizer import rasterization


def _get(value: Any, name: str, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _resolve_checkpoint_path(config: NamedDict) -> Path:
    test_config = _get(config.base, "test", None)
    checkpoint_value = _get(test_config, "checkpoint", "")

    # Backward-compatible fallback: reuse [data_viewer].checkpoint.
    if not checkpoint_value:
        checkpoint_value = _get(config.base.data_viewer, "checkpoint", "")

    if not checkpoint_value:
        raise ValueError(
            "Set [test].checkpoint or [data_viewer].checkpoint in base.toml, "
            "or override the existing checkpoint option from the CLI."
        )

    checkpoint_path = Path(str(checkpoint_value)).expanduser()
    if checkpoint_path.is_absolute():
        candidates = [checkpoint_path]
    else:
        workspace = Path(str(config.base.workspace)).expanduser()
        candidates = [Path.cwd() / checkpoint_path, workspace / checkpoint_path]

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    checked = "\n".join(f"  - {candidate}" for candidate in candidates)
    raise FileNotFoundError(f"Checkpoint was not found. Checked:\n{checked}")


def _load_checkpoint(
    path: Path,
    device: torch.device,
) -> tuple[gaussian_loader.Gaussian2D, dict[str, Any], dict[str, Any]]:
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
    opacity_logits = torch.as_tensor(
        state["opacity_logits"], dtype=torch.float32, device=device
    ).contiguous()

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
    inferred_degree = int(round(n_coefficients**0.5)) - 1
    if (inferred_degree + 1) ** 2 != n_coefficients:
        raise ValueError("Checkpoint SH coefficient count must be a perfect square")

    max_sh_degree = int(checkpoint.get("sh_degree", state.get("sh_degree", inferred_degree)))
    if max_sh_degree != inferred_degree:
        raise ValueError(
            f"Checkpoint sh_degree={max_sh_degree} does not match K={n_coefficients}"
        )
    if not 0 <= max_sh_degree <= 3:
        raise ValueError("The current CUDA rasterizer supports SH degrees 0, 1, 2, and 3")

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
            active_sh_degree = max_sh_degree
    else:
        active_sh_degree = int(stored_active_sh_degree)
    active_sh_degree = max(0, min(active_sh_degree, max_sh_degree))

    gaussians = gaussian_loader.Gaussian2D()
    gaussians._n = n_gaussians
    gaussians._max_sh_degree = max_sh_degree
    gaussians._xyz = nn.Parameter(xyz, requires_grad=False)
    gaussians._quat = nn.Parameter(quat, requires_grad=False)
    gaussians._log_scale = nn.Parameter(log_scale, requires_grad=False)
    gaussians._sh_coeffs = nn.Parameter(sh_coeffs, requires_grad=False)
    gaussians._opacity_logits = nn.Parameter(
        opacity_logits.reshape(n_gaussians, 1), requires_grad=False
    )

    metadata = {
        "checkpoint": str(path),
        "checkpoint_name": path.name,
        "step": step,
        "max_sh_degree": max_sh_degree,
        "active_sh_degree": active_sh_degree,
        "n_gaussians": n_gaussians,
        "dataset": checkpoint.get("dataset"),
        "dataset_metadata": checkpoint.get("dataset_metadata"),
        "dataset_metadata_sha256": checkpoint.get("dataset_metadata_sha256"),
    }
    return gaussians, metadata, checkpoint


def _raster_settings_for_checkpoint(
    config: NamedDict,
    *,
    max_sh_degree: int,
    active_sh_degree: int,
) -> Any:
    raster_settings = config.base.settings.raster

    if is_dataclass(raster_settings):
        return replace(
            raster_settings,
            max_sh_degree=max_sh_degree,
            active_sh_degree=active_sh_degree,
        )

    raster_settings = copy.copy(raster_settings)
    raster_settings.max_sh_degree = max_sh_degree
    raster_settings.active_sh_degree = active_sh_degree
    return raster_settings


def load_test_cameras(
    config: NamedDict,
) -> tuple[list[camera_loader.Camera], dataset_metadata.DatasetSplit]:
    """Load the fixed test split from the pre-generated dataset metadata JSON."""

    dataset_dir = config_loader.get_use_dataset_dir(config)
    cameras = camera_loader.get_cameras_from_colmap(dataset_dir)
    metadata_path = config_loader.get_use_dataset_metadata_file(config)

    split = dataset_metadata.load_dataset_split(
        cameras,
        metadata_path,
        dataset_dir=dataset_dir,
        expected_dataset_path=config_loader.get_use_dataset_dir_name(config),
        expected_dataset_key=str(config.base.dataset.use),
    )
    return list(split.test_cameras), split


def _validate_checkpoint_dataset(
    checkpoint_metadata: dict[str, Any],
    split: dataset_metadata.DatasetSplit,
    config: NamedDict,
) -> None:
    expected_dataset = str(config.base.dataset.use)

    checkpoint_dataset = checkpoint_metadata.get("dataset")
    if checkpoint_dataset is not None and str(checkpoint_dataset) != expected_dataset:
        raise ValueError(
            "Checkpoint dataset mismatch: "
            f"checkpoint={checkpoint_dataset!r}, config={expected_dataset!r}"
        )

    checkpoint_metadata_id = checkpoint_metadata.get("dataset_metadata")
    if checkpoint_metadata_id is not None and checkpoint_metadata_id != split.metadata_id:
        raise ValueError(
            "Checkpoint dataset metadata mismatch: "
            f"checkpoint={checkpoint_metadata_id!r}, current={split.metadata_id!r}"
        )

    checkpoint_metadata_sha256 = checkpoint_metadata.get("dataset_metadata_sha256")
    if (
        checkpoint_metadata_sha256 is not None
        and checkpoint_metadata_sha256 != split.metadata_sha256
    ):
        raise ValueError(
            "Dataset metadata changed after this checkpoint was created. "
            f"checkpoint SHA256={checkpoint_metadata_sha256}, "
            f"current SHA256={split.metadata_sha256}"
        )


def _save_rgb(path: Path, image: torch.Tensor) -> None:
    array = (
        image.detach()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .cpu()
        .numpy()
    )
    Image.fromarray(np.ascontiguousarray(array), mode="RGB").save(path)


def _result_dir(checkpoint_path: Path) -> Path:
    return checkpoint_path.parent / "test" / checkpoint_path.stem


@torch.inference_mode()
def run(config: NamedDict) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Testing requires CUDA because the custom rasterizer is CUDA-only")

    device = torch.device("cuda")
    checkpoint_path = _resolve_checkpoint_path(config)

    test_cameras, split = load_test_cameras(config)
    if not test_cameras:
        raise RuntimeError("The dataset metadata contains no test cameras")

    gaussians, checkpoint_metadata, _ = _load_checkpoint(checkpoint_path, device)
    _validate_checkpoint_dataset(checkpoint_metadata, split, config)

    raster_settings = _raster_settings_for_checkpoint(
        config,
        max_sh_degree=int(checkpoint_metadata["max_sh_degree"]),
        active_sh_degree=int(checkpoint_metadata["active_sh_degree"]),
    )

    width = int(raster_settings.width)
    height = int(raster_settings.height)
    background = torch.as_tensor(
        config.base.train.background,
        dtype=torch.float32,
        device=device,
    ).reshape(3).clamp(0.0, 1.0).contiguous()

    test_config = _get(config.base, "test", None)
    save_images = bool(_get(test_config, "save_images", True))
    compute_lpips = bool(_get(test_config, "compute_lpips", True))

    output_dir = _result_dir(checkpoint_path)
    render_dir = output_dir / "renders"
    target_dir = output_dir / "targets"
    output_dir.mkdir(parents=True, exist_ok=True)
    if save_images:
        render_dir.mkdir(parents=True, exist_ok=True)
        target_dir.mkdir(parents=True, exist_ok=True)

    gaussian_tensor = gaussian_loader.gaussian_tensors(gaussians)
    per_image: list[dict[str, Any]] = []

    print(
        f"Testing {checkpoint_path.name} on split {split.metadata_id!r} "
        f"({len(test_cameras)} views)"
    )

    for index, camera in enumerate(test_cameras):
        camera_tensor = camera_loader.camera_tensors(
            test_cameras,
            [index],
            device,
            width,
            height,
        )
        target = camera_loader.camera_image(
            camera,
            width,
            height,
            device,
            apply_alpha=True,
            background=background,
            return_alpha=False,
        ).unsqueeze(0)

        ndc_xy_dummy = torch.zeros(
            (1, gaussians.n, 2),
            dtype=torch.float32,
            device=device,
        )

        rendered, _, _, _, _, _ = rasterization.rasterize_gaussian2d(
            gaussian_tensor,
            camera_tensor,
            background,
            ndc_xy_dummy,
            raster_settings,
        )
        rendered = rendered.clamp(0.0, 1.0)

        psnr_value = float(metric.psnr(rendered, target).item())
        ssim_value = float(metric.ssim(rendered, target).item())
        lpips_value = (
            float(metric.lpips(rendered, target).item())
            if compute_lpips
            else None
        )

        item = {
            "image_id": int(camera.image_id),
            "image_name": str(camera.image_name),
            "image_path": str(camera.image_path),
            "psnr": psnr_value,
            "ssim": ssim_value,
            "lpips": lpips_value,
        }
        per_image.append(item)

        if save_images:
            file_name = f"{index:04d}_{camera.image_name}.png"
            _save_rgb(render_dir / file_name, rendered[0])
            _save_rgb(target_dir / file_name, target[0])

        lpips_text = f", LPIPS={lpips_value:.6f}" if lpips_value is not None else ""
        print(
            f"[{index + 1:04d}/{len(test_cameras):04d}] {camera.image_name}: "
            f"PSNR={psnr_value:.4f}, SSIM={ssim_value:.6f}{lpips_text}"
        )

    mean_psnr = float(np.mean([item["psnr"] for item in per_image]))
    mean_ssim = float(np.mean([item["ssim"] for item in per_image]))
    lpips_values = [item["lpips"] for item in per_image if item["lpips"] is not None]
    mean_lpips = float(np.mean(lpips_values)) if lpips_values else None

    results = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_name": checkpoint_path.name,
        "step": int(checkpoint_metadata["step"]),
        "n_gaussians": int(checkpoint_metadata["n_gaussians"]),
        "max_sh_degree": int(checkpoint_metadata["max_sh_degree"]),
        "active_sh_degree": int(checkpoint_metadata["active_sh_degree"]),
        "dataset": str(config.base.dataset.use),
        "dataset_metadata": split.metadata_id,
        "dataset_metadata_sha256": split.metadata_sha256,
        "num_test_images": len(per_image),
        "resolution": {
            "width": width,
            "height": height,
        },
        "mean": {
            "psnr": mean_psnr,
            "ssim": mean_ssim,
            "lpips": mean_lpips,
        },
        "images": per_image,
    }

    results_path = output_dir / "results.json"
    results_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    lpips_text = f", LPIPS={mean_lpips:.6f}" if mean_lpips is not None else ""
    print(
        f"Mean: PSNR={mean_psnr:.4f}, SSIM={mean_ssim:.6f}{lpips_text}\n"
        f"Results: {results_path}"
    )
