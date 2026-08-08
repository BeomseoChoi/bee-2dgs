#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <checkpoint.pt> [config overrides...]" >&2
  exit 2
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CHECKPOINT="$1"
shift

DATASET="$(python - "$CHECKPOINT" <<'PY'
from pathlib import Path
import sys
import torch

path = Path(sys.argv[1]).expanduser()
if not path.is_file():
    raise SystemExit(f"Checkpoint not found: {path}")
try:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
except TypeError:
    checkpoint = torch.load(path, map_location="cpu")
value = checkpoint.get("dataset", "") if isinstance(checkpoint, dict) else ""
print(value)
PY
)"

ARGS=(--mode view --base.data_viewer.checkpoint "$CHECKPOINT")
if [[ -n "$DATASET" ]]; then
  ARGS+=(--base.dataset.use "$DATASET")
fi
exec python -m bee.2dgs.run "${ARGS[@]}" "$@"
