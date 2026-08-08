from __future__ import annotations

import math
from typing import Any
from ....utils.types import NamedDict

import torch

def _float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        value = value.detach().item()
    value = float(value)
    return value if math.isfinite(value) else None

def _stats(values: torch.Tensor, max_quantile_samples: int = 131072) -> NamedDict[str, Any]:
    values = values.detach().float().reshape(-1)
    values = values[torch.isfinite(values)]
    n_values = int(values.numel())

    if n_values == 0:
        return NamedDict({
            "min": None,
            "q01": None,
            "q10": None,
            "median": None,
            "q90": None,
            "q99": None,
            "max": None,
            "mean": None,
            "std": None,
            "finite_count": 0,
            "quantile_sample_count": 0,
            "quantile_method": "sample"
        })

    minimum = values.amin()
    maximum = values.amax()
    mean = values.mean()
    std = values.std(unbiased=False)
    sample_count = min(n_values, max(int(max_quantile_samples), 1))

    if sample_count < n_values:
        generator = torch.Generator(device=values.device)
        generator.manual_seed(12345 + n_values)
        indices = torch.randint(
            0,
            n_values,
            (sample_count,),
            device=values.device,
            generator=generator
        )
        quantile_values = values.index_select(0, indices)
    else:
        quantile_values = values

    quantile_values = quantile_values.cpu()
    quantiles = torch.quantile(
        quantile_values,
        torch.tensor([0.01, 0.10, 0.50, 0.90, 0.99], dtype=torch.float32)
    )
    return NamedDict({
        "min": _float(minimum),
        "q01": _float(quantiles[0]),
        "q10": _float(quantiles[1]),
        "median": _float(quantiles[2]),
        "q90": _float(quantiles[3]),
        "q99": _float(quantiles[4]),
        "max": _float(maximum),
        "mean": _float(mean),
        "std": _float(std),
        "finite_count": n_values,
        "quantile_sample_count": sample_count,
        "quantile_method": "sample"
    })

def _basic_stats(values: torch.Tensor) -> NamedDict[str, Any]:
    values = values.detach().float().reshape(-1)
    finite = torch.isfinite(values)
    finite_values = values[finite]

    if finite_values.numel() == 0:
        return NamedDict({
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
            "finite_fraction": 0.0,
            "finite_count": 0
        })

    return NamedDict({
        "min": _float(finite_values.amin()),
        "max": _float(finite_values.amax()),
        "mean": _float(finite_values.mean()),
        "std": _float(finite_values.std(unbiased=False)),
        "finite_fraction": _float(finite.float().mean()),
        "finite_count": int(finite_values.numel())
    })

def _pearson_correlation(first: torch.Tensor, second: torch.Tensor) -> float | None:
    first = first.detach().float().reshape(-1)
    second = second.detach().float().reshape(-1)
    valid = torch.isfinite(first) & torch.isfinite(second)
    first = first[valid]
    second = second[valid]

    if first.numel() < 2:
        return None

    first = first - first.mean()
    second = second - second.mean()
    denominator = first.norm() * second.norm()

    if float(denominator.item()) <= 1e-20:
        return None

    return _float((first * second).sum() / denominator)

