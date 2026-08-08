from __future__ import annotations

import argparse
import json
import random
import tomllib
from pathlib import Path
from typing import Any, Sequence

from .loader import camera_loader


METADATA_VERSION = 2


def _resolve_config_file(value: Path | None) -> Path:
    if value is None:
        return Path(__file__).resolve().parent / "config" / "base.toml"
    value = value.expanduser().resolve()
    if value.is_dir():
        value = value / "base.toml"
    if not value.is_file():
        raise FileNotFoundError(f"Config file was not found: {value}")
    return value


def _load_base(config_file: Path) -> dict[str, Any]:
    with config_file.open("rb") as f:
        base = tomllib.load(f)
    if not isinstance(base.get("dataset"), dict):
        raise TypeError("base.toml must contain a [dataset] table")
    return base


def _dataset_settings(base: dict[str, Any], dataset_key: str) -> dict[str, Any]:
    dataset = base["dataset"]
    settings = dataset.get(dataset_key)
    if not isinstance(settings, dict):
        available = sorted(
            key
            for key, value in dataset.items()
            if isinstance(value, dict) and key != "split"
        )
        raise ValueError(
            f"Unknown dataset {dataset_key!r}. Available datasets: {', '.join(available)}"
        )
    return settings


def _ordered_cameras(
    cameras: Sequence[camera_loader.Camera],
    ordering: str,
) -> list[camera_loader.Camera]:
    if ordering == "image_name":
        return sorted(
            cameras,
            key=lambda camera: (camera.image_name, camera.image_id, camera.image_path),
        )
    if ordering == "image_id":
        return sorted(
            cameras,
            key=lambda camera: (camera.image_id, camera.image_name, camera.image_path),
        )
    raise ValueError(f"Unsupported ordering: {ordering!r}")


def _split_indices(
    count: int,
    *,
    strategy: str,
    hold: int,
    remainder: int,
    train_ratio: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    if count < 2:
        raise ValueError("A train/test split requires at least two images")

    if strategy == "llffhold":
        if hold <= 1:
            raise ValueError("--hold must be greater than 1")
        if not 0 <= remainder < hold:
            raise ValueError("--remainder must satisfy 0 <= remainder < hold")
        test = [index for index in range(count) if index % hold == remainder]
        train = [index for index in range(count) if index % hold != remainder]

    elif strategy == "random":
        if not 0.0 < train_ratio < 1.0:
            raise ValueError("--train-ratio must satisfy 0 < train_ratio < 1")
        indices = list(range(count))
        random.Random(seed).shuffle(indices)
        train_count = int(count * train_ratio)
        train_count = min(max(train_count, 1), count - 1)
        train_set = set(indices[:train_count])
        train = [index for index in range(count) if index in train_set]
        test = [index for index in range(count) if index not in train_set]

    else:
        raise ValueError(f"Unsupported split strategy: {strategy!r}")

    if not train or not test:
        raise ValueError(
            f"Split strategy {strategy!r} produced train={len(train)}, test={len(test)}. "
            "Change the split parameters."
        )
    return train, test


def _entry(camera: camera_loader.Camera, dataset_dir: Path) -> dict[str, Any]:
    image_path = Path(camera.image_path).resolve()
    dataset_dir = dataset_dir.resolve()
    try:
        relative_path = image_path.relative_to(dataset_dir).as_posix()
    except ValueError as error:
        raise ValueError(
            f"Camera image is outside the selected dataset directory: {image_path}"
        ) from error

    return {
        "image_name": camera.image_name,
        "image_id": int(camera.image_id),
        "relative_path": relative_path,
    }


def _metadata_output_path(
    config_file: Path,
    dataset_settings: dict[str, Any],
    output: Path | None,
) -> Path:
    if output is not None:
        return output.expanduser().resolve()

    metadata_name = dataset_settings.get("metadata")
    if not isinstance(metadata_name, str) or not metadata_name.strip():
        raise ValueError("Selected dataset config must define metadata = \"...json\"")
    return (config_file.parent.parent / "dataset_metadata" / metadata_name).resolve()


def _write_json_atomic(path: Path, data: dict[str, Any], *, force: bool) -> None:
    if path.exists() and not force:
        raise FileExistsError(
            f"Dataset metadata already exists: {path}\n"
            "Refusing to overwrite the fixed split. Use --force to regenerate it."
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    temp_path.write_text(text, encoding="utf-8")
    temp_path.replace(path)


def build_metadata(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    config_file = _resolve_config_file(args.config)
    base = _load_base(config_file)
    dataset_table = base["dataset"]

    dataset_key = args.dataset or dataset_table.get("use")
    if not isinstance(dataset_key, str) or not dataset_key.strip():
        raise ValueError("Dataset key is required. Use --dataset or set [dataset].use in base.toml")
    settings = _dataset_settings(base, dataset_key)

    split_defaults = dataset_table.get("split", {})
    if not isinstance(split_defaults, dict):
        split_defaults = {}

    strategy = args.strategy or str(split_defaults.get("strategy", "llffhold"))
    ordering = args.ordering or str(split_defaults.get("ordering", "image_name"))
    hold = args.hold if args.hold is not None else int(split_defaults.get("hold", 8))
    remainder = (
        args.remainder
        if args.remainder is not None
        else int(split_defaults.get("remainder", 0))
    )
    train_ratio = (
        args.train_ratio
        if args.train_ratio is not None
        else float(split_defaults.get("train_ratio", 0.8))
    )
    seed = (
        args.seed
        if args.seed is not None
        else int(split_defaults.get("seed", base.get("run", {}).get("seed", 123)))
    )

    relative_scene_path = settings.get("dir_name")
    if not isinstance(relative_scene_path, str) or not relative_scene_path.strip():
        raise ValueError(f"[dataset.{dataset_key}].dir_name must be a non-empty string")

    if args.dataset_dir is not None:
        dataset_dir = args.dataset_dir.expanduser().resolve()
    else:
        workspace = (
            args.workspace.expanduser().resolve()
            if args.workspace is not None
            else Path(str(base.get("workspace", "."))).expanduser().resolve()
        )
        dataset_root_name = dataset_table.get("dir_name", "dataset")
        if not isinstance(dataset_root_name, str):
            raise TypeError("[dataset].dir_name must be a string")
        dataset_dir = (workspace / dataset_root_name / relative_scene_path).resolve()

    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory was not found: {dataset_dir}")

    output_path = _metadata_output_path(config_file, settings, args.output)
    if output_path.exists() and not args.force:
        raise FileExistsError(
            f"Dataset metadata already exists: {output_path}\n"
            "Refusing to overwrite the fixed split. Use --force to regenerate it."
        )

    cameras = camera_loader.get_cameras_from_colmap(dataset_dir)
    try:
        ordered = _ordered_cameras(cameras, ordering)
        train_indices, test_indices = _split_indices(
            len(ordered),
            strategy=strategy,
            hold=hold,
            remainder=remainder,
            train_ratio=train_ratio,
            seed=seed,
        )

        metadata_id = output_path.stem

        generation: dict[str, Any] = {
            "strategy": strategy,
            "ordering": ordering,
        }
        if strategy == "llffhold":
            generation.update({"hold": hold, "remainder": remainder})
        elif strategy == "random":
            generation.update({"train_ratio": train_ratio, "seed": seed})

        metadata = {
            "version": METADATA_VERSION,
            "id": metadata_id,
            "dataset": {
                "key": dataset_key,
                "format": "colmap",
                "relative_path": Path(relative_scene_path).as_posix(),
            },
            "generation": generation,
            "counts": {
                "total": len(ordered),
                "train": len(train_indices),
                "test": len(test_indices),
            },
            "split": {
                "train": [_entry(ordered[index], dataset_dir) for index in train_indices],
                "test": [_entry(ordered[index], dataset_dir) for index in test_indices],
            },
        }

        _write_json_atomic(output_path, metadata, force=args.force)
        return output_path, metadata
    finally:
        # PIL images are opened by the shared camera loader. Close them after manifest creation.
        for camera in cameras:
            try:
                camera.image.close()
            except Exception:
                pass


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create a fixed dataset train/test metadata JSON once. "
            "Training and testing will only consume this explicit split."
        )
    )
    parser.add_argument("--dataset", default=None, help="Dataset key from base.toml (e.g. scan24)")
    parser.add_argument("--config", type=Path, default=None, help="base.toml file or config directory")
    parser.add_argument("--workspace", type=Path, default=None, help="Override base.toml workspace")
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Override the selected scene directory")
    parser.add_argument("--output", type=Path, default=None, help="Override metadata JSON output path")
    parser.add_argument("--strategy", choices=("llffhold", "random"), default=None)
    parser.add_argument("--ordering", choices=("image_name", "image_id"), default=None)
    parser.add_argument("--hold", type=int, default=None, help="llffhold interval (default: 8)")
    parser.add_argument("--remainder", type=int, default=None, help="llffhold test remainder (default: 0)")
    parser.add_argument("--train-ratio", type=float, default=None, help="random split train ratio")
    parser.add_argument("--seed", type=int, default=None, help="random split seed")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing fixed metadata file")
    return parser


def main() -> None:
    args = make_parser().parse_args()
    try:
        output_path, metadata = build_metadata(args)
    except (FileNotFoundError, FileExistsError, TypeError, ValueError) as error:
        raise SystemExit(f"error: {error}") from error

    counts = metadata["counts"]
    print(f"Dataset metadata written: {output_path}")
    print(
        f"dataset={metadata['dataset']['key']} total={counts['total']} "
        f"train={counts['train']} test={counts['test']}"
    )
    print("This split is now fixed. Train/test runs will not regenerate it.")


if __name__ == "__main__":
    main()
