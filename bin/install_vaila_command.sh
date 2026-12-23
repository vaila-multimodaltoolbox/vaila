#!/usr/bin/env bash
# install_vaila_command.sh - create the `vaila` command in ~/.local/bin
#
# Update Date: 23 December 2026
# Version: 0.4.19
#
# The command runs the Python of this checkout's .venv directly (no `uv`), so it
# never re-syncs the environment and never swaps CUDA torch for the CPU wheels.
# Same launcher (marker "# vaila-path-shim") as the one written by the installers.
# A different program already called `vaila` there is left untouched.
#
# Usage: bash bin/install_vaila_command.sh
set -euo pipefail

VAILA_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="$HOME/.local/bin"
SHIM="$BIN_DIR/vaila"
MARKER="# vaila-path-shim"

if [ ! -x "$VAILA_HOME/.venv/bin/python" ]; then
    echo "error: $VAILA_HOME/.venv not found; run bash bin/setup_pyproject.sh first." >&2
    exit 1
fi
mkdir -p "$BIN_DIR"
if [ -e "$SHIM" ] && ! grep -q "$MARKER" "$SHIM" 2>/dev/null; then
    echo "Note: $SHIM exists and is not the vaila launcher; leaving it untouched."
    exit 0
fi
cat > "$SHIM" <<SHIM_EOF
#!/usr/bin/env bash
$MARKER
# Launcher written by vaila: runs the venv Python of $VAILA_HOME.
export UV_NO_SYNC=1
exec "$VAILA_HOME/.venv/bin/python" "$VAILA_HOME/vaila.py" "\$@"
SHIM_EOF
chmod +x "$SHIM"
echo "Created command: $SHIM  (run: vaila)"
case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *) echo "Add $BIN_DIR to your PATH to use 'vaila' from any folder." ;;
esac
