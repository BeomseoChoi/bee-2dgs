#!/usr/bin/env bash
set -euo pipefail

mkdir -p "${HOME}" "${XDG_CACHE_HOME}" "${PIP_CACHE_DIR}" "${TORCH_EXTENSIONS_DIR}"

python - <<'PY'
import os
import sys
expected = os.environ.get("VIRTUAL_ENV", "")
if not expected or not sys.executable.startswith(expected):
    raise SystemExit(
        f"virtual environment is not active: python={sys.executable}, VIRTUAL_ENV={expected}"
    )
print(f"Python: {sys.executable}")
PY

exec tail -f /dev/null
