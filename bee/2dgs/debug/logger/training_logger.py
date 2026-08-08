from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence
from ....utils.types import NamedDict

from ...loader import gaussian_loader

import torch
import torch.nn.functional as F

from .stats import _float, _basic_stats, _stats, _pearson_correlation
from ... import metric

"""
- 데이터정보.

- n gaussians
- gaussian activities
- active/max sh degree
- parameters stats (scale, opacity)
- culled gaussians
- loss, weighted loss
- gradient, weighted gradient
- predicted updates, optimizer states
- psnr 등 품질지표
- 

- 시스템 정보. (iteration interval, memory usage)

"""

"""
total loss, dssim loss, dist loss, normal loss. 하나의 그래프. + weighted loss
가우시안 개수 + 각 densification 개수 + net densification. 하나의 그래프.
현재 sh, maximum sh degree
가우시안 파라미터 histogram (mean, max, min, midean)
가우시안 파라미터 gradient norm (총 파라미터 개수만큼 그래프를 만듦. 이건 distribution임.)
가우시안 파라미터 gradient update (총 파라미터 개수만큼 그래프를 만듦. 이건 distribution임.)
가우시안 파라미터 learning rate
itertaion 시간, maximum gpu memory, used gpu memory.
    system/iteration_ms
    system/gpu_allocated_mb
    system/gpu_reserved_mb
    system/gpu_peak_allocated_mb

alignment?


"""


def quaternion_normals_wxyz(quaternions: torch.Tensor) -> torch.Tensor:
    q = F.normalize(quaternions, dim=-1)
    w, x, y, z = q.unbind(dim=-1)
    return torch.stack(
        (
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            1.0 - 2.0 * (x * x + y * y),
        ),
        dim=-1,
    )

def _optimizer_group_for_parameter(optimizer: torch.optim.Optimizer, parameter: torch.Tensor) -> tuple[dict[str, Any] | None, int | None]:
    for index, group in enumerate(optimizer.param_groups):
        for candidate in group["params"]:
            if candidate is parameter:
                return group, index

    return None, None


def _gradient_summary(
    parameter: torch.Tensor,
    *,
    learning_rate: float | None
) -> tuple[NamedDict[str, Any], torch.Tensor, torch.Tensor]:
    gradient = parameter.grad

    if gradient is None:
        active_rows = torch.zeros(
            parameter.shape[0],
            dtype=torch.bool,
            device=parameter.device,
        )
        row_norm = torch.zeros(
            parameter.shape[0],
            dtype=torch.float32,
            device=parameter.device,
        )
        return NamedDict({"present": False}), active_rows, row_norm

    gradient = gradient.detach().float()
    finite = torch.isfinite(gradient)
    finite_gradient = torch.where(
        finite,
        gradient,
        torch.zeros_like(gradient),
    )
    flat_rows = finite_gradient.reshape(finite_gradient.shape[0], -1)
    row_norm = flat_rows.norm(dim=-1) # 벡터마다 받은 그레디언트 크기
    active_rows = row_norm > 1e-12 # 그레디언트를 받은 벡터
    parameter_norm = parameter.detach().float().norm() # 파라미터의 전체적인 크기.
    gradient_norm = finite_gradient.norm() # 파라미터 받은 전체적인 그레디언트 크기.
    element_count = max(int(gradient.numel()), 1)
    gradient_rms = gradient_norm / math.sqrt(float(element_count)) # 원소(벡터아님)당 평균적으로 받은 그레디언트 크기.
    learning_rate_value = None if learning_rate is None else float(learning_rate)

    result = NamedDict({})
    result.present = True
    result.finite_fraction = _float(finite.float().mean())
    result.zero_element_fraction = _float((finite_gradient.abs() <= 1e-12).float().mean())
    result.active_row_fraction = _float(active_rows.float().mean())
    result.zero_row_fraction = _float((~active_rows).float().mean())
    result.active_row_count = int(active_rows.sum().item())
    result.element_count = int(gradient.numel())
    result.gradient_norm = _float(gradient_norm)
    result.gradient_rms = _float(gradient_rms)
    result.gradient_mean_abs = _float(finite_gradient.abs().mean())
    result.gradient_max_abs = _float(finite_gradient.abs().amax())
    result.parameter_norm = _float(parameter_norm)
    result.gradient_to_parameter_norm = _float(gradient_norm / parameter_norm.clamp_min(1e-20))
    result.learning_rate = learning_rate_value
    result.lr_scaled_gradient_norm = (
            None
            if learning_rate_value is None
            else _float(learning_rate_value * gradient_norm)
        )
    result.lr_scaled_gradient_to_parameter_norm = (
            None
            if learning_rate_value is None
            else _float(learning_rate_value * gradient_norm / parameter_norm.clamp_min(1e-20))
        )

    return result, active_rows, row_norm


def _top_row_energy_fraction(
    row_norm: torch.Tensor,
    fraction: float,
) -> float | None:
    """
    l2 norm은 루트가 씌워져있어서 곧바로 더할 수 없다.
    그래서 제곱으로 루트를 벗기고, 파라미터의 각 row마다 그레디언트를 받은 비율을 구할 수 있다.
    가우시안의 xyz로 예를들면, N개의 xyz를 가진 파라미터가 있을 때, 파라미터에 들어온 전체적인 그레디언트 중, i번째 xyz마다 그레디언트의 비율을 구할 수 있다.
    그래서 어떤 row가 업데이트가 크게 이루어지는지 판단할 수 있다.
    """
    energy = row_norm.square() # energy = squared norm
    total = energy.sum()

    if row_norm.numel() == 0 or float(total.item()) <= 0.0:
        return None

    count = max(
        1,
        int(math.ceil(float(row_norm.numel()) * fraction)),
    )
    top_energy = torch.topk(
        energy,
        k=min(count, int(energy.numel())),
        sorted=False,
    ).values.sum()
    return _float(top_energy / total)

def _predicted_adam_update_summary(
    optimizer: torch.optim.Optimizer,
    parameter: torch.Tensor,
    group: Mapping[str, Any],
) -> dict[str, Any] | None:
    if parameter.grad is None:
        return None

    is_adamw = isinstance(optimizer, torch.optim.AdamW)
    is_adam = isinstance(optimizer, torch.optim.Adam)

    if not is_adam and not is_adamw:
        return None

    gradient = parameter.grad.detach().float()
    parameter_value = parameter.detach().float()
    maximize = bool(group.get("maximize", False))
    beta1, beta2 = group.get("betas", (0.9, 0.999))
    epsilon = float(group.get("eps", 1e-8))
    learning_rate = float(group["lr"])
    weight_decay = float(group.get("weight_decay", 0.0))
    amsgrad = bool(group.get("amsgrad", False))
    state = optimizer.state.get(parameter, {})
    step_value = state.get("step", 0)

    if isinstance(step_value, torch.Tensor):
        step_number = int(step_value.detach().item()) + 1
    else:
        step_number = int(step_value) + 1

    effective_gradient = -gradient if maximize else gradient

    if is_adam and weight_decay != 0.0:
        effective_gradient = (
            effective_gradient +
            weight_decay * parameter_value
        )

    exp_avg = state.get("exp_avg")
    exp_avg_sq = state.get("exp_avg_sq")

    if exp_avg is None:
        exp_avg_value = torch.zeros_like(effective_gradient)
    else:
        exp_avg_value = exp_avg.detach().float()

    if exp_avg_sq is None:
        exp_avg_sq_value = torch.zeros_like(effective_gradient)
    else:
        exp_avg_sq_value = exp_avg_sq.detach().float()

    exp_avg_new = (
        beta1 * exp_avg_value +
        (1.0 - beta1) * effective_gradient
    )
    exp_avg_sq_new = (
        beta2 * exp_avg_sq_value +
        (1.0 - beta2) * effective_gradient.square()
    )

    if amsgrad:
        max_exp_avg_sq = state.get("max_exp_avg_sq")

        if max_exp_avg_sq is None:
            denominator_moment = exp_avg_sq_new
        else:
            denominator_moment = torch.maximum(
                max_exp_avg_sq.detach().float(),
                exp_avg_sq_new,
            )
    else:
        denominator_moment = exp_avg_sq_new

    bias_correction_1 = 1.0 - beta1 ** step_number
    bias_correction_2 = 1.0 - beta2 ** step_number
    denominator = (
        denominator_moment.sqrt() /
        math.sqrt(bias_correction_2) +
        epsilon
    )
    adaptive_delta = (
        -learning_rate /
        bias_correction_1 *
        exp_avg_new /
        denominator
    )

    if is_adamw and weight_decay != 0.0:
        predicted_delta = (
            adaptive_delta -
            learning_rate * weight_decay * parameter_value
        )
    else:
        predicted_delta = adaptive_delta

    update_norm = predicted_delta.norm()
    parameter_norm = parameter_value.norm()
    gradient_norm = gradient.norm()
    cosine_denominator = update_norm * gradient_norm
    update_gradient_cosine = None

    if float(cosine_denominator.item()) > 1e-20:
        update_gradient_cosine = _float(
            (predicted_delta * gradient).sum() /
            cosine_denominator
        )

    return {
        "optimizer": type(optimizer).__name__,
        "step": step_number,
        "predicted_delta_norm": _float(update_norm),
        "predicted_delta_rms": _float(
            update_norm /
            math.sqrt(float(max(predicted_delta.numel(), 1)))
        ),
        "predicted_delta_max_abs": _float(
            predicted_delta.abs().amax()
        ),
        "predicted_delta_to_parameter_norm": _float(
            update_norm /
            parameter_norm.clamp_min(1e-20)
        ),
        "delta_gradient_cosine": update_gradient_cosine,
        "adaptive_denominator": _stats(denominator),
    }


def _deep_gradient_summary(
    name: str,
    parameter: torch.Tensor,
    row_norm: torch.Tensor,
    gaussians: Any,
) -> dict[str, Any] | None:
    gradient = parameter.grad

    if gradient is None:
        return None

    gradient = gradient.detach().float()
    finite_gradient = torch.where(
        torch.isfinite(gradient),
        gradient,
        torch.zeros_like(gradient),
    )
    flat_gradient = finite_gradient.reshape(-1)
    energy = row_norm.square()
    energy_sum = energy.sum()
    effective_row_fraction = None

    if float(energy_sum.item()) > 0.0:
        effective_rows = (
            energy_sum.square() /
            energy.square().sum().clamp_min(1e-20)
        )
        effective_row_fraction = _float(
            effective_rows /
            max(int(row_norm.numel()), 1)
        )

    parameter_value = parameter.detach().float().reshape(-1)
    cosine_denominator = flat_gradient.norm() * parameter_value.norm()
    gradient_parameter_cosine = None

    if float(cosine_denominator.item()) > 1e-20:
        gradient_parameter_cosine = _float(
            (flat_gradient * parameter_value).sum() /
            cosine_denominator
        )

    result: dict[str, Any] = {
        "positive_element_fraction": _float(
            (flat_gradient > 1e-12).float().mean()
        ),
        "negative_element_fraction": _float(
            (flat_gradient < -1e-12).float().mean()
        ),
        "gradient_parameter_cosine": gradient_parameter_cosine,
        "top_0_1_percent_row_energy_fraction": (
            _top_row_energy_fraction(row_norm, 0.001)
        ),
        "top_1_percent_row_energy_fraction": (
            _top_row_energy_fraction(row_norm, 0.01)
        ),
        "top_10_percent_row_energy_fraction": (
            _top_row_energy_fraction(row_norm, 0.10)
        ),
        "effective_row_fraction": effective_row_fraction,
    }

    if name == "xyz" and finite_gradient.ndim == 2:
        normals = quaternion_normals_wxyz(
            gaussians.quat.detach()
        )
        normal_component = (finite_gradient * normals).sum(dim=-1)
        total_energy = finite_gradient.square().sum()
        result["normal_direction_energy_fraction"] = _float(
            normal_component.square().sum() /
            total_energy.clamp_min(1e-20)
        )
        result["normal_component_abs"] = _stats(
            normal_component.abs()
        )
        result["component_norm"] = {
            "x": _float(finite_gradient[:, 0].norm()),
            "y": _float(finite_gradient[:, 1].norm()),
            "z": _float(finite_gradient[:, 2].norm()),
        }

    elif name == "quat" and finite_gradient.ndim == 2:
        quaternion_unit = F.normalize(
            gaussians.quat.detach().float(),
            dim=-1,
        )
        radial_component = (
            finite_gradient * quaternion_unit
        ).sum(dim=-1)
        total_energy = finite_gradient.square().sum()
        result["radial_energy_fraction"] = _float(
            radial_component.square().sum() /
            total_energy.clamp_min(1e-20)
        )
        result["radial_component_abs"] = _stats(
            radial_component.abs()
        )
        result["component_norm"] = {
            "w": _float(finite_gradient[:, 0].norm()),
            "x": _float(finite_gradient[:, 1].norm()),
            "y": _float(finite_gradient[:, 2].norm()),
            "z": _float(finite_gradient[:, 3].norm()),
        }

    elif name == "log_scale" and finite_gradient.ndim == 2:
        axis_0 = finite_gradient[:, 0]
        axis_1 = finite_gradient[:, 1]
        denominator = axis_0.norm() * axis_1.norm()
        result["axis_0_norm"] = _float(axis_0.norm())
        result["axis_1_norm"] = _float(axis_1.norm())
        result["axis_gradient_cosine"] = (
            None
            if float(denominator.item()) <= 1e-20
            else _float((axis_0 * axis_1).sum() / denominator)
        )

    elif name == "sh" and finite_gradient.ndim == 3:
        coefficient_count = int(finite_gradient.shape[1])
        degree_norm: dict[str, Any] = {}
        degree = 0

        while degree * degree < coefficient_count:
            begin = degree * degree
            end = min((degree + 1) * (degree + 1), coefficient_count)
            degree_norm[str(degree)] = _float(
                finite_gradient[:, begin:end, :].norm()
            )
            degree += 1

        result["degree_norm"] = degree_norm
        result["channel_norm"] = {
            "r": _float(finite_gradient[..., 0].norm()),
            "g": _float(finite_gradient[..., 1].norm()),
            "b": _float(finite_gradient[..., 2].norm()),
        }

    elif name == "opacity":
        opacity = torch.sigmoid(
            gaussians.opacity_logits.detach().float().reshape(-1)
        )
        opacity_gradient = finite_gradient.reshape(-1)
        low = opacity < 0.05
        middle = (opacity >= 0.05) & (opacity <= 0.95)
        high = opacity > 0.95

        def bin_mean(mask: torch.Tensor) -> float | None:
            values = opacity_gradient[mask]
            return None if values.numel() == 0 else _float(values.abs().mean())

        result["abs_gradient_mean_by_opacity"] = {
            "below_0_05": bin_mean(low),
            "between_0_05_and_0_95": bin_mean(middle),
            "above_0_95": bin_mean(high),
        }
        result["abs_gradient_opacity_correlation"] = _pearson_correlation(
            opacity_gradient.abs(),
            opacity,
        )

    return result


def _gradient_relationships(
    active_rows: Mapping[str, torch.Tensor],
    row_norms: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    names = list(active_rows.keys())
    result: dict[str, Any] = {
        "active_pair_jaccard": {},
        "row_norm_correlation": {},
    }

    if names:
        active_any = active_rows[names[0]].clone()
        active_all = active_rows[names[0]].clone()

        for name in names[1:]:
            active_any |= active_rows[name]
            active_all &= active_rows[name]

        result["active_any_fraction"] = _float(
            active_any.float().mean()
        )
        result["active_all_fraction"] = _float(
            active_all.float().mean()
        )

    for first_index, first_name in enumerate(names):
        for second_name in names[first_index + 1:]:
            key = f"{first_name}__{second_name}"
            first_active = active_rows[first_name]
            second_active = active_rows[second_name]
            union = first_active | second_active
            intersection = first_active & second_active
            result["active_pair_jaccard"][key] = _float(
                intersection.float().sum() /
                union.float().sum().clamp_min(1.0)
            )
            result["row_norm_correlation"][key] = _pearson_correlation(
                row_norms[first_name],
                row_norms[second_name],
            )

    return result


def _tensor_retained_gradient_summary(
    tensor: torch.Tensor | None,
    *,
    include_distribution: bool,
) -> dict[str, Any] | None:
    if tensor is None:
        return None

    if not tensor.is_leaf and not tensor.retains_grad:
        return {
            "present": False,
            "reason": "retain_grad_not_called",
        }

    gradient = tensor.grad

    if gradient is None:
        return {"present": False, "reason": "gradient_is_none"}

    gradient = gradient.detach().float()
    finite = torch.isfinite(gradient)
    finite_gradient = torch.where(
        finite,
        gradient,
        torch.zeros_like(gradient),
    )
    result: dict[str, Any] = {
        "present": True,
        "finite_fraction": _float(finite.float().mean()),
        "norm": _float(finite_gradient.norm()),
        "rms": _float(
            finite_gradient.norm() /
            math.sqrt(float(max(finite_gradient.numel(), 1)))
        ),
        "mean_abs": _float(finite_gradient.abs().mean()),
        "max_abs": _float(finite_gradient.abs().amax()),
        "zero_fraction": _float(
            (finite_gradient.abs() <= 1e-12).float().mean()
        ),
    }

    if include_distribution:
        result["abs"] = _stats(finite_gradient.abs())

    return result


def _provided_gradient_summary(
    gradient: torch.Tensor | None,
    *,
    include_distribution: bool,
) -> dict[str, Any] | None:
    if gradient is None:
        return None

    gradient = gradient.detach().float()
    finite = torch.isfinite(gradient)
    finite_gradient = torch.where(
        finite,
        gradient,
        torch.zeros_like(gradient),
    )
    result: dict[str, Any] = {
        "finite_fraction": _float(finite.float().mean()),
        "norm": _float(finite_gradient.norm()),
        "rms": _float(
            finite_gradient.norm() /
            math.sqrt(float(max(finite_gradient.numel(), 1)))
        ),
        "mean_abs": _float(finite_gradient.abs().mean()),
        "max_abs": _float(finite_gradient.abs().amax()),
        "zero_fraction": _float(
            (finite_gradient.abs() <= 1e-12).float().mean()
        ),
    }

    if include_distribution:
        result["abs"] = _stats(finite_gradient.abs())

    return result


def _image_summary(
    image: torch.Tensor,
    *,
    include_distribution: bool,
) -> dict[str, Any]:
    image = image.detach().float()
    finite = torch.isfinite(image)
    result: dict[str, Any] = {
        "values": _basic_stats(image),
        "finite_fraction": _float(finite.float().mean()),
        "below_zero_fraction": _float(
            (finite & (image < 0.0)).float().mean()
        ),
        "above_one_fraction": _float(
            (finite & (image > 1.0)).float().mean()
        ),
        "near_zero_fraction": _float(
            (finite & (image.abs() < 1e-6)).float().mean()
        ),
        "near_one_fraction": _float(
            (finite & ((image - 1.0).abs() < 1e-6)).float().mean()
        ),
    }

    if include_distribution:
        result["values"].update(_stats(image))

    if image.ndim >= 1 and image.shape[-1] <= 4:
        dimensions = tuple(range(image.ndim - 1))
        result["channel_mean"] = [
            _float(value)
            for value in image.mean(dim=dimensions)
        ]
        result["channel_std"] = [
            _float(value)
            for value in image.std(
                dim=dimensions,
                unbiased=False,
            )
        ]

    return result


def _masked_summary(
    values: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    include_distribution: bool,
) -> dict[str, Any]:
    values = values.detach().float()
    finite = torch.isfinite(values)

    if mask is None:
        valid = finite
    else:
        valid = finite & mask.detach().bool()

    valid_values = values[valid]
    result: dict[str, Any] = {
        "finite_fraction": _float(finite.float().mean()),
        "valid_fraction": _float(valid.float().mean()),
        "valid_count": int(valid_values.numel()),
        "mean": None,
        "max": None,
    }

    if valid_values.numel() > 0:
        result["mean"] = _float(valid_values.mean())
        result["max"] = _float(valid_values.amax())

    if include_distribution:
        result["valid_values"] = _stats(valid_values)

    return result


def _normal_consistency_summary(
    normal_error: torch.Tensor | None,
    valid_normal: torch.Tensor | None,
    *,
    include_distribution: bool,
) -> dict[str, Any] | None:
    if normal_error is None:
        return None

    error = normal_error.detach().float()
    finite = torch.isfinite(error)
    valid = finite

    if valid_normal is not None:
        valid = valid & valid_normal.detach().bool()

    valid_error = error[valid]
    result: dict[str, Any] = {
        "valid_fraction": _float(valid.float().mean()),
        "valid_count": int(valid_error.numel()),
        "error_mean": None,
        "abs_cosine_mean": None,
    }

    if valid_error.numel() > 0:
        result["error_mean"] = _float(valid_error.mean())
        result["abs_cosine_mean"] = _float(
            (1.0 - valid_error).clamp(-1.0, 1.0).mean()
        )

    if include_distribution:
        result["error"] = _stats(valid_error)
        result["abs_cosine"] = _stats(
            (1.0 - valid_error).clamp(-1.0, 1.0)
        )

    return result


class TrainingLogger:
    """Call log_iteration() after backward and before optimizer.step()."""

    def __init__(
        self,
        path: str | Path,
        *,
        flush_every: int = 1,
        append: bool = False,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open(
            "a" if append else "w",
            encoding="utf-8",
        )
        self.flush_every = max(int(flush_every), 1)
        self.records_since_flush = 0
        self.last_time = time.perf_counter()

    @staticmethod
    def _optimizer(
        optimizer: torch.optim.Optimizer,
    ) -> list[dict[str, Any]]:
        return [
            {
                "index": index,
                "name": str(group.get("name", index)),
                "lr": _float(group["lr"]),
                "weight_decay": _float(
                    group.get("weight_decay", 0.0)
                ),
            }
            for index, group in enumerate(optimizer.param_groups)
        ]

    def log(
        self,
        *,
        iteration: int,
        gaussians: gaussian_loader.Gaussian2D,
        optimizer: torch.optim.Optimizer,

        loss: torch.Tensor | float,
        photometric_loss: torch.Tensor | float | None = None,
        photometric_auxiliary,
        distortion_loss: torch.Tensor | float | None = None,
        distortion_auxiliary: NamedDict,
        distortion_weight: float | torch.Tensor | None = None,
        normal_loss: torch.Tensor | float | None = None,
        normal_auxiliary: NamedDict,
        normal_weight: float | torch.Tensor | None = None,

        target: torch.Tensor | None = None,
        rgb: torch.Tensor | None = None,

        active_sh_degree: int,
        densification_report: NamedDict | None
        ) -> None:

        # time
        call_start = time.perf_counter()
        wall_ms = (call_start - self.last_time) * 1000.0
        self.last_time = call_start

        # loss
        distortion_weight_value = _float(distortion_weight)
        normal_weight_value = _float(normal_weight)
        distortion_loss_value = _float(distortion_loss)
        normal_loss_value = _float(normal_loss)
        weighted_distortion = distortion_weight_value * distortion_loss_value
        weighted_normal = normal_weight_value * normal_loss_value

        loss_record = NamedDict({})
        loss_record.total = _float(loss)
        loss_record.photometric = _float(photometric_loss)
        loss_record.l1 = _float(photometric_auxiliary.l1)
        loss_record.dssim = _float(photometric_auxiliary.dssim)
        loss_record.distortion = distortion_loss_value
        loss_record.weighted_distortion = weighted_distortion
        loss_record.distortion_weight = distortion_weight_value
        loss_record.normal = normal_loss_value
        loss_record.weighted_normal = weighted_normal
        loss_record.normal_weight = normal_weight_value

        metric_record = NamedDict({})
        metric_record.psnr = _float(metric.psnr(rgb, target))
        metric_record.dssim = _float(photometric_auxiliary.dssim)
        metric_record.lpips = _float(metric.lpips(rgb, target))

        record = NamedDict({})
        record.time = time.time()
        record.iteration = iteration
        record.iteration_wall_ms = wall_ms
        record.loss = loss_record
        record.metric = metric_record
        record.optimizer = self._optimizer(optimizer)

        record.n = gaussians.n
        record.active_sh_degree = active_sh_degree

        with torch.no_grad():
            parameter_map = {
                "xyz": gaussians.xyz,
                "quat": gaussians.quat,
                "log_scale": gaussians.log_scale,
                "sh": gaussians.sh_coeffs,
                "opacity": gaussians.opacity_logits,
            }
            gradient_record = NamedDict({})

            for name, parameter in parameter_map.items():
                group, group_index = _optimizer_group_for_parameter(optimizer, parameter)
                learning_rate = None if group is None else float(group["lr"])

                parameter_gradient_record, _, _ = _gradient_summary(parameter, learning_rate=learning_rate)
                parameter_gradient_record.optimizer_group_index = group_index
                parameter_gradient_record.optimizer_group_name = None if group is None else str(group.get("name", group_index))

                gradient_record[name] = parameter_gradient_record
            
            record.gradient = gradient_record
            
            if gaussians.xyz.is_cuda:
                device = gaussians.xyz.device

                cuda_record = NamedDict({})
                cuda_record.allocated_bytes = int(torch.cuda.memory_allocated(device))
                cuda_record.reserved_bytes = int(torch.cuda.memory_reserved(device))
                cuda_record.max_allocated_bytes = int(torch.cuda.max_memory_allocated(device))
                cuda_record.max_reserved_bytes = int(torch.cuda.max_memory_reserved(device))

                record.cuda = cuda_record

        record.diagnostics_wall_ms = (time.perf_counter() - call_start) * 1000.0
        record.densification = (
            densification_report is not None
            and (
                densification_report.cloned
                or densification_report.splitted
                or densification_report.pruned
            )
        )

        record.densification_report = (
            densification_report
            if record.densification
            else None
        )

        self.file.write(
            json.dumps(
                record,
                separators=(",", ":"),
                allow_nan=False,
            ) +
            "\n"
        )
        
        self.records_since_flush += 1

        if self.records_since_flush >= self.flush_every:
            self.file.flush()
            self.records_since_flush = 0

    def close(self) -> None:
        if not self.file.closed:
            self.file.flush()
            self.file.close()

    def __enter__(self) -> "TrainingLogger":
        return self

    def __exit__(
        self,
        exc_type: Any,
        exc_value: Any,
        traceback: Any,
    ) -> None:
        self.close()
