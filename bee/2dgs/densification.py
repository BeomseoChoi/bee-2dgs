from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping
from ..utils.types import NamedDict
from ..utils import transform

import torch
import torch.nn as nn
import torch.nn.functional as F

_GROUP_TO_ATTR = {
    "xyz": "_xyz",
    "quat": "_quat",
    "log_scale": "_log_scale",
    "sh": "_sh_coeffs",
    "opacity": "_opacity_logits",
}

@dataclass
class DensificationState:
    grad_sum: torch.Tensor
    count: torch.Tensor
    max_radii2d: torch.Tensor

    @classmethod
    def create(cls, n_gaussians: int, *, device: torch.device | str) -> "DensificationState":
        return cls(
            grad_sum=torch.zeros(n_gaussians, dtype=torch.float32, device=device),
            count=torch.zeros(n_gaussians, dtype=torch.float32, device=device),
            max_radii2d=torch.zeros(n_gaussians, dtype=torch.float32, device=device),
        )

    @property
    def n(self) -> int:
        return int(self.grad_sum.numel())

    def validate(self, n_gaussians: int) -> None:
        expected = int(n_gaussians)
        assert self.grad_sum.shape == (expected,)
        assert self.count.shape == (expected,)
        assert self.max_radii2d.shape == (expected,)

    @torch.no_grad()
    def accumulate(self, grad_ndc_xy: torch.Tensor, radii: torch.Tensor, *, undo_batch_mean: bool) -> None:
        assert grad_ndc_xy.ndim == 3 and grad_ndc_xy.shape[-1] == 2
        
        batch_size, n_gaussians, _ = grad_ndc_xy.shape
        self.validate(n_gaussians)

        radii_float = radii.detach().to(dtype=torch.float32)
        grad = grad_ndc_xy.detach().to(dtype=torch.float32)

        visible = radii_float > 0
        finite_grad = torch.isfinite(grad).all(dim=-1)
        finite_radius = torch.isfinite(radii_float)
        valid = visible & finite_grad & finite_radius

        grad_norm = torch.linalg.vector_norm(grad, dim=-1)
        if undo_batch_mean:
            grad_norm = grad_norm * float(batch_size)

        self.grad_sum += torch.where(valid, grad_norm, torch.zeros_like(grad_norm)).sum(dim=0)
        self.count += valid.sum(dim=0).to(dtype=torch.float32)

        batch_max_radius = torch.where(
            visible & finite_radius,
            radii_float,
            torch.zeros_like(radii_float),
        ).amax(dim=0)

        self.max_radii2d = torch.maximum(self.max_radii2d, batch_max_radius)

    @torch.no_grad()
    def append_zeros(self, n_new: int) -> None:
        if n_new <= 0:
            return
        
        self.grad_sum = torch.cat([self.grad_sum, torch.zeros(n_new, device=self.grad_sum.device)], dim=0)
        self.count = torch.cat([self.count, torch.zeros(n_new, device=self.count.device)], dim=0)
        self.max_radii2d = torch.cat(
            [self.max_radii2d, torch.zeros(n_new, device=self.max_radii2d.device)],
            dim=0,
        )

    @torch.no_grad()
    def prune_indices(self, keep_indices: torch.Tensor) -> None:
        keep_indices = keep_indices.to(device=self.grad_sum.device, dtype=torch.long)
        assert keep_indices.ndim == 1

        self.grad_sum = torch.index_select(self.grad_sum, 0, keep_indices)
        self.count = torch.index_select(self.count, 0, keep_indices)
        self.max_radii2d = torch.index_select(self.max_radii2d, 0, keep_indices)

    @torch.no_grad()
    def prune(self, keep_mask: torch.Tensor) -> None:
        keep_mask = keep_mask.to(device=self.grad_sum.device, dtype=torch.bool)
        assert keep_mask.shape != (self.n,)
        self.prune_indices(torch.nonzero(keep_mask, as_tuple=False).squeeze(1))

    @torch.no_grad()
    def clear(self) -> None:
        self.grad_sum.zero_()
        self.count.zero_()
        self.max_radii2d.zero_()

    @torch.no_grad()
    def average_gradient(self) -> torch.Tensor:
        average = self.grad_sum / self.count.clamp_min(1.0)
        return torch.where(torch.isfinite(average), average, torch.zeros_like(average))

def _single_parameter(group: dict) -> nn.Parameter:
    params = group["params"]
    assert len(params) == 1
    
    parameter = params[0]
    assert isinstance(parameter, nn.Parameter)

    return parameter

def _new_parameter(data: torch.Tensor) -> nn.Parameter:
    return nn.Parameter(data.detach().contiguous(), requires_grad=True)

def _insert_front(source: torch.Tensor, extension: torch.Tensor) -> torch.Tensor:
    old_n = int(source.shape[0])
    new_n = int(extension.shape[0])
    output = source.new_empty((old_n + new_n, *source.shape[1:]))
    output[:old_n].copy_(source)
    output[old_n:].copy_(extension)
    return output

def _insert_zeros_front(source: torch.Tensor, n_new: int) -> torch.Tensor:
    old_n = int(source.shape[0])
    output = source.new_zeros((old_n + n_new, *source.shape[1:]))
    output[:old_n].copy_(source)
    return output

@torch.no_grad()
def append_tensors_to_adam(optimizer: torch.optim.Adam, extensions: Mapping[str, torch.Tensor]) -> dict[str, nn.Parameter]:
    result: dict[str, nn.Parameter] = {}

    for group in optimizer.param_groups:
        name = group.get("name")
        assert name in extensions

        old_param = _single_parameter(group)
        extension = extensions[name].detach().to(device=old_param.device, dtype=old_param.dtype)
        assert extension.ndim == old_param.ndim and extension.shape[1:] == old_param.shape[1:]

        n_new = int(extension.shape[0])
        new_param = _new_parameter(_insert_front(old_param.detach(), extension))
        old_state = optimizer.state.pop(old_param, None)
        group["params"][0] = new_param

        if old_state is not None:
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if key in old_state:
                    old_state[key] = _insert_zeros_front(old_state[key], n_new)
            optimizer.state[new_param] = old_state

        result[str(name)] = new_param

    return result

@torch.no_grad()
def prune_tensors_from_adam(optimizer: torch.optim.Adam, keep_mask: torch.Tensor) -> dict[str, nn.Parameter]:
    keep_mask = keep_mask.to(dtype=torch.bool)
    keep_indices = torch.nonzero(keep_mask, as_tuple=False).squeeze(1)
    result: dict[str, nn.Parameter] = {}

    for group in optimizer.param_groups:
        name = str(group.get("name"))
        old_param = _single_parameter(group)
        local_indices = keep_indices.to(device=old_param.device)
        assert keep_mask.shape == (old_param.shape[0],)
        
        new_param = _new_parameter(torch.index_select(old_param.detach(), 0, local_indices))
        old_state = optimizer.state.pop(old_param, None)
        group["params"][0] = new_param

        if old_state is not None:
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if key in old_state:
                    state_indices = local_indices.to(device=old_state[key].device)
                    old_state[key] = torch.index_select(old_state[key], 0, state_indices)
            optimizer.state[new_param] = old_state

        result[name] = new_param

    return result

@torch.no_grad()
def replace_tensor_in_adam(
    optimizer: torch.optim.Adam,
    *,
    name: str,
    replacement: torch.Tensor,
    reset_moments: bool,
) -> nn.Parameter:
    for group in optimizer.param_groups:
        if group.get("name") != name:
            continue

        old_param = _single_parameter(group)
        replacement = replacement.detach().to(
            device=old_param.device,
            dtype=old_param.dtype,
        )
        assert replacement.shape == old_param.shape

        new_param = _new_parameter(replacement)
        old_state = optimizer.state.pop(old_param, None)
        group["params"][0] = new_param

        if old_state is not None:
            if reset_moments:
                for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    if key in old_state:
                        old_state[key] = torch.zeros_like(new_param)
            optimizer.state[new_param] = old_state

        return new_param

    raise KeyError(f"No optimizer group named {name}")

@torch.no_grad()
def append_gaussians(
    gaussians,
    optimizer: torch.optim.Adam,
    state: DensificationState,
    *,
    xyz: torch.Tensor,
    quat: torch.Tensor,
    log_scale: torch.Tensor,
    sh_coeffs: torch.Tensor,
    opacity_logits: torch.Tensor,
) -> int:
    n_new = int(xyz.shape[0])
    if n_new == 0:
        return 0

    extensions = {
        "xyz": xyz,
        "quat": quat,
        "log_scale": log_scale,
        "sh": sh_coeffs,
        "opacity": opacity_logits,
    }

    for group in optimizer.param_groups:
        name = str(group.get("name"))
        assert name in extensions and name in _GROUP_TO_ATTR

        old_param = _single_parameter(group)
        extension = extensions[name].detach().to(device=old_param.device, dtype=old_param.dtype)
        assert extension.ndim == old_param.ndim and extension.shape[1:] == old_param.shape[1:]

        new_param = _new_parameter(_insert_front(old_param.detach(), extension))
        old_state = optimizer.state.pop(old_param, None)
        group["params"][0] = new_param

        if old_state is not None:
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if key in old_state:
                    old_state[key] = _insert_zeros_front(old_state[key], n_new)
            optimizer.state[new_param] = old_state

        setattr(gaussians, _GROUP_TO_ATTR[name], new_param)
        del old_param, extension, new_param, old_state

    gaussians._n += n_new
    state.append_zeros(n_new)
    state.validate(gaussians.n)
    return n_new

@torch.no_grad()
def prune_gaussians(
    gaussians,
    optimizer: torch.optim.Adam,
    state: DensificationState,
    prune_mask: torch.Tensor,
) -> int:
    prune_mask = prune_mask.to(device=gaussians.xyz.device, dtype=torch.bool)
    assert prune_mask.shape == (gaussians.n,)

    n_pruned = int(prune_mask.sum().item())
    if n_pruned == 0:
        return 0

    if n_pruned >= gaussians.n:
        keep_index = torch.argmax(gaussians.opacity_logits.squeeze(-1))
        prune_mask[keep_index] = False
        n_pruned -= 1

    keep_indices = torch.nonzero(~prune_mask, as_tuple=False).squeeze(1)
    n_keep = int(keep_indices.numel())

    for group in optimizer.param_groups:
        name = str(group.get("name"))
        assert name in _GROUP_TO_ATTR

        old_param = _single_parameter(group)
        local_indices = keep_indices.to(device=old_param.device)
        assert old_param.shape[0] == gaussians.n
        
        new_param = _new_parameter(torch.index_select(old_param.detach(), 0, local_indices))
        old_state = optimizer.state.pop(old_param, None)
        group["params"][0] = new_param

        if old_state is not None:
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if key in old_state:
                    state_indices = local_indices.to(device=old_state[key].device)
                    old_state[key] = torch.index_select(old_state[key], 0, state_indices)
            optimizer.state[new_param] = old_state

        setattr(gaussians, _GROUP_TO_ATTR[name], new_param)
        del old_param, local_indices, new_param, old_state

    gaussians._n = n_keep
    state.prune_indices(keep_indices)
    state.validate(gaussians.n)
    return n_pruned

@torch.no_grad()
def _limit_selection(
    mask: torch.Tensor,
    scores: torch.Tensor,
    *,
    fraction: float,
    max_count: int | None,
) -> torch.Tensor:
    indices = torch.nonzero(mask, as_tuple=False).squeeze(1)
    if indices.numel() == 0:
        return torch.zeros_like(mask)

    limit = int(indices.numel())
    if 0.0 < fraction < 1.0:
        limit = min(limit, max(1, int(math.ceil(float(scores.numel()) * fraction))))
    if max_count is not None and max_count >= 0:
        limit = min(limit, int(max_count))

    if limit >= int(indices.numel()):
        return mask
    if limit <= 0:
        return torch.zeros_like(mask)

    top_local = torch.topk(scores[indices], k=limit, largest=True).indices
    selected_indices = indices[top_local]
    selected = torch.zeros_like(mask)
    selected[selected_indices] = True
    return selected


@torch.no_grad()
def decay_opacity(
    gaussians,
    optimizer: torch.optim.Adam,
    reset_ratio: float,
) -> None:
    if not 0.0 < reset_ratio < 1.0:
        raise ValueError("reset_value must be in (0, 1)")

    opacity = torch.min(gaussians.opacity, torch.ones_like(gaussians.opacity) * reset_ratio)

    logits = torch.logit(opacity.clamp(1e-6, 1.0 - 1e-6))
    new_parameter = replace_tensor_in_adam(
        optimizer,
        name="opacity",
        replacement=logits,
        reset_moments=True,
    )
    gaussians._opacity_logits = new_parameter

def should_reset_opacity(iteration, cfg):
    opacity_reset_interval=int(cfg.opacity_reset_interval)
    return opacity_reset_interval > 0 and iteration % opacity_reset_interval == 0

@torch.no_grad()
def reset_opacity(
    *,
    iteration: int,
    gaussians,
    optimizer: torch.optim.Adam,
    report: NamedDict,
    densify_config: NamedDict) -> None:

    opacity_decay_ratio=float(densify_config.opacity_decay_ratio)
    assert 0.0 < opacity_decay_ratio < 1.0

    report.opacity_reset = False
    report.last_opacity_reset = 0

    if should_reset_opacity(iteration, densify_config):
        decay_opacity(gaussians, optimizer, opacity_decay_ratio)

        report.opacity_reset = True
        report.last_opacity_reset = iteration

def should_densify(iteration: int, cfg):
    densify_from_iter=int(cfg.densify_from_iter)
    densify_until_iter=int(cfg.densify_until_iter)
    densification_interval=int(cfg.densification_interval)

    should_densify = (
        densification_interval > 0
        and densify_from_iter <= iteration <= densify_until_iter
        and iteration % densification_interval == 0
        and not should_reset_opacity(iteration, cfg)
    )
    return should_densify

@torch.no_grad()
def densify(
    *,
    iteration: int,
    gaussians,
    optimizer: torch.optim.Adam,
    state: DensificationState,
    report: NamedDict,
    scene_extent: float,
    densify_config: NamedDict) -> None:

    percent_dense=float(densify_config.percent_dense)
    densify_fraction=float(densify_config.densify_fraction)
    split_children=int(densify_config.split_children)
    split_scale_divisor=float(densify_config.split_scale_divisor)

    ndc_grad_threshold=float(densify_config.ndc_grad_threshold)

    max_new_gaussians_per_event=int(densify_config.max_new_gaussians_per_event)
    max_gaussians=int(densify_config.max_gaussians)

    report.gaussians_before = gaussians.n
    report.gaussians_after = gaussians.n
    report.n_cloned = 0
    report.cloned = False
    report.n_split_parents = 0
    report.n_split_children = 0
    report.splitted = False

    if should_densify(iteration, densify_config):
        original_n = gaussians.n
        append_budget: int | None = None
        if max_new_gaussians_per_event > 0:
            append_budget = int(max_new_gaussians_per_event)

        if max_gaussians > 0:
            remaining = max(int(max_gaussians) - original_n, 0)
            append_budget = remaining if append_budget is None else min(append_budget, remaining)

        if append_budget is None:
            return
        
        average_grad = state.average_gradient()
        original_max_scale = gaussians.scale.max(dim=1).values
        threshold_scale = float(percent_dense) * float(scene_extent)

        if bool(densify_config.do_clone):
            clone_candidates = (average_grad >= float(ndc_grad_threshold)) & (original_max_scale <= threshold_scale)
            
            clone_limit = append_budget
            clone_mask = _limit_selection(
                clone_candidates,
                average_grad,
                fraction=float(densify_fraction),
                max_count=clone_limit,
            )
            n_cloned = int(clone_mask.sum().item())

            if n_cloned > 0:
                clone_indices = torch.nonzero(clone_mask, as_tuple=False).squeeze(1)
                append_gaussians(
                    gaussians,
                    optimizer,
                    state,
                    xyz=torch.index_select(gaussians.xyz[:original_n], 0, clone_indices),
                    quat=torch.index_select(gaussians.quat[:original_n], 0, clone_indices),
                    log_scale=torch.index_select(gaussians.log_scale[:original_n], 0, clone_indices),
                    sh_coeffs=torch.index_select(gaussians.sh_coeffs[:original_n], 0, clone_indices),
                    opacity_logits=torch.index_select(gaussians.opacity_logits[:original_n], 0, clone_indices)
                )
                del clone_indices

                append_budget = append_budget - n_cloned
                assert append_budget >= 0

                report.n_cloned = n_cloned
                report.cloned = n_cloned > 0

            del clone_mask
            del clone_candidates

        if append_budget == 0:
            return

        if bool(densify_config.do_split):
            assert split_children >= 2
            assert split_scale_divisor > 0.0
            
            split_candidates = (average_grad >= float(ndc_grad_threshold)) & (original_max_scale > threshold_scale)
            
            split_parent_limit = append_budget // int(split_children)
            split_mask = _limit_selection(
                split_candidates,
                average_grad,
                fraction=float(densify_fraction),
                max_count=split_parent_limit
            )
            n_split_parents = int(split_mask.sum().item())
            n_split_children = n_split_parents * int(split_children)

            if n_split_parents > 0:
                split_indices = torch.nonzero(split_mask, as_tuple=False).squeeze(1)
                parent_xyz = torch.index_select(gaussians.xyz[:original_n], 0, split_indices)
                parent_quat = torch.index_select(gaussians.quat[:original_n], 0, split_indices)
                parent_scale = torch.index_select(gaussians.scale[:original_n], 0, split_indices)
                parent_sh = torch.index_select(gaussians.sh_coeffs[:original_n], 0, split_indices)
                parent_opacity = torch.index_select(gaussians.opacity_logits[:original_n], 0, split_indices)

                xyz_repeated = parent_xyz.repeat_interleave(split_children, dim=0)
                quat_repeated = parent_quat.repeat_interleave(split_children, dim=0)
                scale_repeated = parent_scale.repeat_interleave(split_children, dim=0)
                sh_repeated = parent_sh.repeat_interleave(split_children, dim=0)
                opacity_repeated = parent_opacity.repeat_interleave(split_children, dim=0)

                std_3d = torch.cat([scale_repeated, torch.zeros_like(scale_repeated[:, :1])], dim=-1)
                local_samples = torch.normal(mean=torch.zeros_like(std_3d), std=std_3d)

                # tangent space
                rotations = transform.quaternion_to_matrix_torch(quat_repeated)
                offsets = torch.bmm(rotations, local_samples.unsqueeze(-1)).squeeze(-1)

                child_xyz = xyz_repeated + offsets
                child_log_scale = torch.log((scale_repeated / float(split_scale_divisor)).clamp_min(1e-8))

                append_gaussians(
                    gaussians,
                    optimizer,
                    state,
                    xyz=child_xyz,
                    quat=quat_repeated,
                    log_scale=child_log_scale,
                    sh_coeffs=sh_repeated,
                    opacity_logits=opacity_repeated
                )

                parent_prune_mask = torch.zeros(
                    gaussians.n,
                    dtype=torch.bool,
                    device=gaussians.xyz.device
                )
                parent_prune_mask[:original_n] = split_mask
                prune_gaussians(gaussians, optimizer, state, parent_prune_mask)

                del (
                    split_indices,
                    parent_xyz,
                    parent_quat,
                    parent_scale,
                    parent_sh,
                    parent_opacity,
                    xyz_repeated,
                    quat_repeated,
                    scale_repeated,
                    sh_repeated,
                    opacity_repeated,
                    std_3d,
                    local_samples,
                    rotations,
                    offsets,
                    child_xyz,
                    child_log_scale,
                    parent_prune_mask
                )

                report.n_split_parents = n_split_parents
                report.n_split_children = n_split_children
                report.splitted = n_split_parents > 0

            del split_mask
            del split_candidates

        del average_grad, original_max_scale

        report.gaussians_after = gaussians.n

def should_pruning(iteration: int, densify_config: NamedDict) -> bool:
    prune_by_screen_size_from_iter=int(densify_config.prune_by_screen_size_from_iter)
    prune_by_screen_size_interval=int(densify_config.prune_by_screen_size_interval)
    should_pruning = (
        iteration >= prune_by_screen_size_from_iter and
        iteration % prune_by_screen_size_interval == 0 and
        not should_reset_opacity(iteration, densify_config)
    )

    return should_pruning

@torch.no_grad()
def pruning(
    *,
    iteration: int,
    gaussians,
    optimizer: torch.optim.Adam,
    state: DensificationState,
    report: NamedDict,
    scene_extent: float,
    densify_config: NamedDict) -> None:

    report.n_pruned = 0
    report.pruned = False
    report.n_prune_candidates_opacity = 0
    report.n_prune_candidates_world_scale = 0
    report.n_prune_candidates_screen_size = 0

    if should_pruning(iteration, densify_config):
        opacity_cull=float(densify_config.opacity_cull)
        # Prune using the statistics accumulated before this event. New children
        # have zero max_radii2d and therefore are not screen-size-pruned immediately.
        max_screen_size=(float(densify_config.max_screen_size) if densify_config.max_screen_size > 0 else None)
        max_world_scale_fraction=float(densify_config.max_world_scale_fraction)

        prune_mask_opacity_cull = gaussians.opacity.squeeze(-1) < opacity_cull

        prune_mask = prune_mask_opacity_cull
    
        if max_screen_size is not None and max_screen_size > 0:
            prune_mask_screen_size = state.max_radii2d > float(max_screen_size)
            prune_mask |= prune_mask_screen_size

            report.n_prune_candidates_screen_size = int(prune_mask_screen_size.sum().item())
            del prune_mask_screen_size

        if max_world_scale_fraction > 0.0:
            prune_mask_world_scale_fraction =  gaussians.scale.max(dim=1).values > float(max_world_scale_fraction) * float(scene_extent)
            
            prune_mask |= prune_mask_world_scale_fraction

            report.n_prune_candidates_world_scale = int(prune_mask_world_scale_fraction.sum().item())
            del prune_mask_world_scale_fraction

        n_pruned = prune_gaussians(gaussians, optimizer, state, prune_mask)

        report.n_pruned = n_pruned
        report.pruned = n_pruned > 0
        report.n_prune_candidates_opacity = int(prune_mask_opacity_cull.sum().item())
        del prune_mask, prune_mask_opacity_cull