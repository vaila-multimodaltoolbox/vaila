#!/bin/bash

# Get the directory where this script resides (vaila/bin)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Project root is one level up (vaila/bin -> vaila/)
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Navigate to project root
cd "$PROJECT_ROOT" || exit 1

# Run the venv Python directly (no `uv run`): the environment is never re-synced,
# so CUDA torch is never swapped for the CPU wheels.
PYTHON="$PROJECT_ROOT/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
    echo "error: $PROJECT_ROOT/.venv not found; run bash bin/setup_pyproject.sh first." >&2
    exit 1
fi
export UV_NO_SYNC=1  # modules that start `uv run` children must not sync either
exec "$PYTHON" "$PROJECT_ROOT/vaila.py" "$@"
