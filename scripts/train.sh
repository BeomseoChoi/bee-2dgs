#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <dataset-key> [config overrides...]" >&2
  exit 2
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

DATASET="$1"
shift
exec python -m bee.2dgs.run \
  --mode train \
  --base.dataset.use "$DATASET" \
  "$@"
