from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .camera_loader import Camera


METADATA_VERSION = 2


@dataclass(frozen=True)
class DatasetSplit:
    metadata_id: str
    metadata_path: Path
    metadata_sha256: str
    ordered_cameras: tuple[Camera, ...]
    train_cameras: tuple[Camera, ...]
    test_cameras: tuple[Camera, ...]
    train_indices: tuple[int, ...]
    test_indices: tuple[int, ...]


def _read_json(path: Path, *, dataset_key: str | None = None) -> tuple[dict[str, Any], str]:
    if not path.is_file():
        hint = ""
        if dataset_key:
            hint = (
                "\nCreate it once with:\n"
                f"  python -m bee.2dgs.prepare_dataset --dataset {dataset_key}"
            )
        raise FileNotFoundError(f"Dataset metadata was not found: {path}{hint}")

    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Dataset metadata must contain a JSON object: {path}")

    return data, hashlib.sha256(raw).hexdigest()


def _require_string(data: dict[str, Any], key: str, *, where: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}.{key} must be a non-empty string")
    return value


def _ordered_cameras(cameras: Sequence[Camera], ordering: str) -> list[Camera]:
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
    raise ValueError(f"Unsupported dataset split ordering: {ordering!r}")


def _camera_relative_path(camera: Camera, dataset_dir: Path) -> str:
    image_path = Path(camera.image_path).resolve()
    dataset_dir = dataset_dir.resolve()
    try:
        return image_path.relative_to(dataset_dir).as_posix()
    except ValueError as error:
        raise ValueError(
            f"Camera image is outside the selected dataset directory: {image_path}"
        ) from error


def _parse_entries(
    entries: Any,
    *,
    split_name: str,
) -> list[dict[str, Any]]:
    if not isinstance(entries, list):
        raise TypeError(f"split.{split_name} must be a JSON array")

    parsed: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for index, entry in enumerate(entries):
        where = f"split.{split_name}[{index}]"
        if not isinstance(entry, dict):
            raise TypeError(f"{where} must be a JSON object")

        relative_path = _require_string(entry, "relative_path", where=where)
        relative_path = Path(relative_path).as_posix()
        if Path(relative_path).is_absolute() or relative_path.startswith("../"):
            raise ValueError(f"{where}.relative_path must stay inside the dataset directory")
        if relative_path in seen_paths:
            raise ValueError(f"Duplicate image in split.{split_name}: {relative_path}")
        seen_paths.add(relative_path)

        image_name = _require_string(entry, "image_name", where=where)
        image_id = entry.get("image_id")
        if not isinstance(image_id, int):
            raise TypeError(f"{where}.image_id must be an integer")

        parsed.append(
            {
                "relative_path": relative_path,
                "image_name": image_name,
                "image_id": image_id,
            }
        )

    return parsed


def load_dataset_split(
    cameras: Sequence[Camera],
    metadata_path: Path,
    *,
    dataset_dir: Path,
    expected_dataset_path: str | None = None,
    expected_dataset_key: str | None = None,
) -> DatasetSplit:
    """Load a pre-generated, explicit train/test split.

    This function never creates, randomizes, or modifies a split. All split generation
    happens in ``python -m bee.2dgs.prepare_dataset``. Training and testing only consume
    the concrete image lists stored in the metadata JSON.
    """

    data, metadata_sha256 = _read_json(metadata_path, dataset_key=expected_dataset_key)

    version = data.get("version")
    if version != METADATA_VERSION:
        raise ValueError(
            f"Unsupported dataset metadata version {version!r} in {metadata_path}. "
            f"Expected version {METADATA_VERSION}; regenerate it with prepare_dataset."
        )

    metadata_id = _require_string(data, "id", where="metadata")
    dataset = data.get("dataset")
    if not isinstance(dataset, dict):
        raise TypeError("metadata.dataset must be a JSON object")

    dataset_key = _require_string(dataset, "key", where="dataset")
    relative_path = _require_string(dataset, "relative_path", where="dataset")

    if expected_dataset_key is not None and dataset_key != expected_dataset_key:
        raise ValueError(
            f"Dataset metadata key mismatch: metadata={dataset_key!r}, "
            f"config={expected_dataset_key!r}"
        )

    if expected_dataset_path is not None:
        expected = Path(expected_dataset_path).as_posix().rstrip("/")
        actual = Path(relative_path).as_posix().rstrip("/")
        if actual != expected:
            raise ValueError(
                f"Dataset metadata path mismatch: metadata={actual!r}, config={expected!r}"
            )

    generation = data.get("generation")
    if not isinstance(generation, dict):
        raise TypeError("metadata.generation must be a JSON object")
    ordering = generation.get("ordering", "image_name")
    if not isinstance(ordering, str):
        raise TypeError("generation.ordering must be a string")

    split = data.get("split")
    if not isinstance(split, dict):
        raise TypeError("metadata.split must be a JSON object")

    train_entries = _parse_entries(split.get("train"), split_name="train")
    test_entries = _parse_entries(split.get("test"), split_name="test")
    if not train_entries:
        raise ValueError("Dataset metadata contains an empty training split")
    if not test_entries:
        raise ValueError("Dataset metadata contains an empty test split")

    train_paths = {entry["relative_path"] for entry in train_entries}
    test_paths = {entry["relative_path"] for entry in test_entries}
    overlap = train_paths & test_paths
    if overlap:
        raise ValueError(
            "Train/test split overlap: " + ", ".join(sorted(overlap)[:10])
        )

    ordered = _ordered_cameras(cameras, ordering)
    path_to_index: dict[str, int] = {}
    for index, camera in enumerate(ordered):
        relative_image_path = _camera_relative_path(camera, dataset_dir)
        if relative_image_path in path_to_index:
            raise ValueError(f"Duplicate camera image path: {relative_image_path}")
        path_to_index[relative_image_path] = index

    def resolve(entries: list[dict[str, Any]], split_name: str) -> list[int]:
        indices: list[int] = []
        for entry in entries:
            relative_image_path = entry["relative_path"]
            if relative_image_path not in path_to_index:
                raise ValueError(
                    f"Dataset metadata references an image missing from the dataset: "
                    f"{relative_image_path}"
                )

            camera = ordered[path_to_index[relative_image_path]]
            if camera.image_name != entry["image_name"]:
                raise ValueError(
                    f"{split_name} metadata image_name mismatch for {relative_image_path}: "
                    f"metadata={entry['image_name']!r}, dataset={camera.image_name!r}"
                )
            if camera.image_id != entry["image_id"]:
                raise ValueError(
                    f"{split_name} metadata image_id mismatch for {relative_image_path}: "
                    f"metadata={entry['image_id']!r}, dataset={camera.image_id!r}"
                )
            indices.append(path_to_index[relative_image_path])
        return indices

    train_indices = resolve(train_entries, "train")
    test_indices = resolve(test_entries, "test")

    assigned = set(train_indices) | set(test_indices)
    expected = set(range(len(ordered)))
    if assigned != expected:
        unassigned = [
            _camera_relative_path(ordered[index], dataset_dir)
            for index in sorted(expected - assigned)
        ]
        raise ValueError(
            "Dataset metadata must assign every camera to train or test. "
            f"Unassigned: {', '.join(unassigned[:10])}"
        )

    counts = data.get("counts")
    if isinstance(counts, dict):
        expected_total = counts.get("total")
        expected_train = counts.get("train")
        expected_test = counts.get("test")
        actual_counts = (len(ordered), len(train_indices), len(test_indices))
        stored_counts = (expected_total, expected_train, expected_test)
        if stored_counts != actual_counts:
            raise ValueError(
                "Dataset metadata count mismatch: "
                f"metadata(total/train/test)={stored_counts}, dataset={actual_counts}"
            )

    return DatasetSplit(
        metadata_id=metadata_id,
        metadata_path=metadata_path.resolve(),
        metadata_sha256=metadata_sha256,
        ordered_cameras=tuple(ordered),
        train_cameras=tuple(ordered[index] for index in train_indices),
        test_cameras=tuple(ordered[index] for index in test_indices),
        train_indices=tuple(train_indices),
        test_indices=tuple(test_indices),
    )
