import torch
from ..loader import gaussian_loader

def assert_gaussian_state(gaussians: gaussian_loader.Gaussian2D) -> None:
    n = gaussians.xyz.shape[0]

    assert gaussians.n == n, f"gaussians.n={gaussians.n}, xyz.shape[0]={n}"
    assert gaussians.quat.shape[0] == n
    assert gaussians.log_scale.shape[0] == n
    assert gaussians.sh_coeffs.shape[0] == n
    assert gaussians.opacity_logits.shape[0] == n

def assert_optimizer_state(gaussians: gaussian_loader.Gaussian2D, optimizer: torch.optim.Adam) -> None:
    n = gaussians.xyz.shape[0]

    group_by_name = {
        group["name"]: group for group in optimizer.param_groups
    }

    expected_parameters = {
        "xyz": gaussians.xyz,
        "quat": gaussians.quat,
        "log_scale": gaussians.log_scale,
        "sh": gaussians.sh_coeffs,
        "opacity": gaussians.opacity_logits,
    }

    assert set(group_by_name) == set(expected_parameters), (
        f"optimizer groups={set(group_by_name)}, "
        f"expected={set(expected_parameters)}"
    )

    for name, expected_parameter in expected_parameters.items():
        group = group_by_name[name]

        assert len(group["params"]) == 1, (
            f"{name!r} group has {len(group['params'])} parameters"
        )

        optimizer_parameter = group["params"][0]

        assert optimizer_parameter is expected_parameter, (
            f"Optimizer group {name!r} points to a stale Parameter"
        )

        assert optimizer_parameter.shape[0] == n

        state = optimizer.state.get(optimizer_parameter)

        if state is not None:
            state_names: list[str] = [ "exp_avg", "exp_avg_sq", "max_exp_avg_sq" ]

            for state_name in state_names:
                if state_name in state:
                    assert state[state_name].shape == optimizer_parameter.shape, (
                        f"{name}.{state_name}: "
                        f"{tuple(state[state_name].shape)} != "
                        f"{tuple(optimizer_parameter.shape)}"
                    )

def assert_densification_state(n: int, densification_state) -> None:
    densification_state.validate(n)
