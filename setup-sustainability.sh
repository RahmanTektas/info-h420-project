#!/usr/bin/env bash
# Keep Python itself in the project: a venv cannot outlive its base interpreter.
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

if command -v uv >/dev/null 2>&1; then
    UV_BIN="$(command -v uv)"
elif [[ -x "$PROJECT_ROOT/.venv/bin/uv" ]]; then
    UV_BIN="$PROJECT_ROOT/.venv/bin/uv"
else
    printf '%s\n' 'uv is required. Install it with: python3 -m pip install uv' >&2
    exit 1
fi

SUSTAINABILITY_RUNTIME="$PROJECT_ROOT/.python-sustainability"
export UV_PYTHON_INSTALL_DIR="$SUSTAINABILITY_RUNTIME/python"
export UV_CACHE_DIR="$SUSTAINABILITY_RUNTIME/cache"
export PIP_CACHE_DIR="$SUSTAINABILITY_RUNTIME/cache/pip"

"$UV_BIN" python install 3.12.16 --no-bin

SUSTAINABILITY_ENV="$PROJECT_ROOT/.venv-sustainability"
SUSTAINABILITY_PYTHON="$SUSTAINABILITY_ENV/bin/python"

if [[ -e "$SUSTAINABILITY_ENV" || -L "$SUSTAINABILITY_ENV" ]]; then
    if ! "$SUSTAINABILITY_PYTHON" -I -c '
import sys
from pathlib import Path
assert sys.version_info[:2] == (3, 12)
assert Path(sys.base_prefix).resolve().is_relative_to(Path(sys.argv[1]).resolve())
import encodings, ssl, pip
' "$UV_PYTHON_INSTALL_DIR" >/dev/null 2>&1; then
        BACKUP_DIR="$SUSTAINABILITY_RUNTIME/backups/venv-$(date +%Y%m%d-%H%M%S)-$$"
        mkdir -p "$(dirname -- "$BACKUP_DIR")"
        mv "$SUSTAINABILITY_ENV" "$BACKUP_DIR"
        printf 'Saved the previous environment to %s\n' "$BACKUP_DIR"
    fi
fi

if [[ ! -x "$SUSTAINABILITY_PYTHON" ]]; then
    "$UV_BIN" venv --seed --managed-python --python 3.12.16 "$SUSTAINABILITY_ENV"
fi

"$SUSTAINABILITY_PYTHON" -I -m pip install --disable-pip-version-check -r requirements-sustainability.txt
"$SUSTAINABILITY_PYTHON" -I -m pip check
"$SUSTAINABILITY_PYTHON" -I -c '
import encodings, ssl, pip, sys
from pathlib import Path
import numpy, scipy, pandas, sklearn, codecarbon, psutil, matplotlib, yaml, nbformat, nbclient, ipykernel
assert Path(sys.base_prefix).resolve().is_relative_to(Path(sys.argv[1]).resolve())
print("Sustainability environment ready:", sys.executable)
print("Base Python:", sys.base_prefix)
' "$UV_PYTHON_INSTALL_DIR"

printf '%s\n' 'Activate it with: source .venv-sustainability/bin/activate'
printf '%s\n' 'In your notebook editor, select .venv-sustainability/bin/python as the kernel.'
