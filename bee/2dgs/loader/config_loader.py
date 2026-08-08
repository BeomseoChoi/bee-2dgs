from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import tomllib

from ...utils.types import NamedDict


def get_now() -> str:
    return datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")


def _read_config(config_dir: Path) -> dict:
    base_file = config_dir / "base.toml"
    if not base_file.is_file():
        raise FileNotFoundError(f"Config file was not found: {base_file}")
    with base_file.open("rb") as f:
        return {"base": tomllib.load(f)}


def _flatten_dict(data: dict, prefix: str = "") -> dict:
    result = {}
    for key, value in data.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            result.update(_flatten_dict(value, path))
        else:
            result[path] = value
    return result


def _set_nested(data: dict, path: str, value) -> None:
    keys = path.split(".")
    current = data
    for key in keys[:-1]:
        current = current.setdefault(key, {})
    current[keys[-1]] = value


def _add_argument_from_value(parser: argparse.ArgumentParser, key: str, value) -> None:
    option = f"--{key}"
    dest = key.replace(".", "_").replace("-", "_")
    kwargs = {"dest": dest, "default": argparse.SUPPRESS}

    if isinstance(value, bool):
        parser.add_argument(option, action=argparse.BooleanOptionalAction, **kwargs)
    elif isinstance(value, int):
        parser.add_argument(option, type=int, **kwargs)
    elif isinstance(value, float):
        parser.add_argument(option, type=float, **kwargs)
    else:
        parser.add_argument(option, type=str, **kwargs)


# config helpers

def get_workspace_dir(config: NamedDict) -> Path:
    return Path(str(config.base.workspace)).expanduser()


def get_dataset_dir(config: NamedDict) -> Path:
    return get_workspace_dir(config) / str(config.base.dataset.dir_name)


def get_use_dataset_dir_name(config: NamedDict) -> str:
    use_dataset = str(config.base.dataset.use)
    return str(config.base.dataset[use_dataset].dir_name)


def get_use_dataset_dir(config: NamedDict) -> Path:
    return get_dataset_dir(config) / get_use_dataset_dir_name(config)


def get_use_dataset_metadata_file(config: NamedDict) -> Path:
    use_dataset = str(config.base.dataset.use)
    metadata_file = str(config.base.dataset[use_dataset].metadata)
    config_dir = Path(str(config.cached.config_dir))
    return config_dir.parent / "dataset_metadata" / metadata_file


def get_use_densification_config(config: NamedDict) -> NamedDict:
    use_densification = str(config.base.densification.use)
    return config.base.densification[use_densification]


def get_output_dir(config: NamedDict) -> Path:
    output_dir = getattr(config.base.run, "output_dir", None)
    if not output_dir:
        raise RuntimeError("Training output directory has not been initialized")
    return Path(str(output_dir))


def do_show(config: NamedDict) -> bool:
    return bool(config.base.data_viewer.show)


def get_ip(config: NamedDict) -> str:
    ip = str(config.base.data_viewer.ip)
    import ipaddress

    try:
        ipaddress.ip_address(ip)
    except ValueError as error:
        raise ValueError(f"Invalid ip: {ip}") from error
    return ip


def get_port(config: NamedDict) -> int:
    port = int(config.base.data_viewer.port)
    if port <= 0:
        raise ValueError(f"Invalid port: {port}")
    return port


def parse(config_dir: Path, parents: list, *, mode: str) -> NamedDict:
    if not isinstance(parents, list):
        raise TypeError("parents must be a list")

    config_dir = config_dir.expanduser().resolve()
    config = _read_config(config_dir)

    parser = argparse.ArgumentParser(parents=parents)
    flat_config = _flatten_dict(config)
    for key, value in flat_config.items():
        _add_argument_from_value(parser, key, value)

    args = parser.parse_args()
    cli_values = vars(args)
    for key in flat_config:
        dest = key.replace(".", "_").replace("-", "_")
        if dest in cli_values:
            _set_nested(config, key, cli_values[dest])

    config = NamedDict.from_dict(config)
    cached = NamedDict({})
    cached.config_dir = str(config_dir)
    config.cached = cached

    if mode == "train":
        run_datetime = get_now()
        output_dir = (
            Path(str(config.base.output)).expanduser()
            / str(config.base.run.name)
            / run_datetime
        )
        output_dir.mkdir(parents=True, exist_ok=False)
        config.base.run.datetime = run_datetime
        config.base.run.output_dir = str(output_dir)
        cached.datetime = run_datetime

        (output_dir / "resolved_config.json").write_text(
            json.dumps(config["base"], indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    return config
