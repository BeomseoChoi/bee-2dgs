#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

python - <<'PY'
import shutil
import torch
print(f"PyTorch: {torch.__version__}")
print(f"PyTorch CUDA: {torch.version.cuda}")
if torch.version.cuda is None:
    raise SystemExit("A CUDA-enabled PyTorch build is required")
if shutil.which("nvcc") is None:
    raise SystemExit("nvcc was not found; install the CUDA toolkit or use the Docker environment")
PY

pushd bee/2dgs/rasterizer >/dev/null
python python/setup.py build_ext --inplace
popd >/dev/null

python - <<'PY'
import importlib
import torch

module = importlib.import_module(
    "bee.2dgs.rasterizer.bee_rasterizer_cuda"
)

print(f"Rasterizer import OK: {module.__name__}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.version.cuda}")
PY
