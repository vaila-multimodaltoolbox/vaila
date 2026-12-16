#!/bin/bash

#########################################################################################
#                                                                                       #
# Script: install_vaila_mac.sh                                                          #
# Description: Installs the vaila - Multimodal Toolbox on macOS using uv (Astral).      #
#              Official install method: uv (Astral).                                      #
#                                                                                       #
# Usage:                                                                                #
#   1. Download/clone the repository.                                                   #
#   2. Make the script executable:                                                      #
#      chmod +x install_vaila_mac.sh                                                    #
#   3. Run the script from the root directory of the repository:                        #
#      ./install_vaila_mac.sh                                                           #
#                                                                                       #
# Notes:                                                                                #
#   - Requires Homebrew (https://brew.sh/) for system dependencies (auto-installed).    #
#   - uv will be automatically installed if not present.                                #
#   - Always runs `uv self update` before pinning/installing Python.                    #
#   - Python 3.12.16 will be installed via `uv python install`.                         #
#   - Portable/git installs keep the committed uv.lock (so git pull keeps working).     #
#   - Profile copies (~/vaila) may regenerate uv.lock; no git tree there.               #
#                                                                                       #
# Author: Prof. Dr. Paulo R. P. Santiago                                                #
# Creation: 20 November 2025                                                            #
# Update: 15 December 2026                                                              #
# Version: 0.4.19                                                                       #
# OS: macOS 14+ on Apple Silicon (M1 to M6); Intel Macs are not supported               #
#########################################################################################

set -e  # Exit on error

echo "============================================================"
echo "vaila - Multimodal Toolbox Installation/Update (uv)"
echo "============================================================"
echo ""
echo "This script will install or update vaila (default: current directory, portable)."
echo "If vaila is already installed, it will be updated with the latest code."
echo ""

# Define paths
USER_HOME="$HOME"

# ============================================================================
# APP BUNDLE (function) — defined early so it can be exercised in isolation
# by loops/dmg-installer-macos-path-loop.md via VAILA_TEST_APP_BUNDLE_ONLY=1,
# without running uv sync / Python install / SAM/FIFA prompts first.
# Called for real near the end of the normal install flow (see "create_app_bundle"
# call site after dependency setup).
# ============================================================================

create_app_bundle() {
    APP_NAME="vaila"
    APP_DIR="$USER_HOME/Applications/$APP_NAME.app"
    mkdir -p "$USER_HOME/Applications"

    echo "Creating macOS Application Bundle at $APP_DIR..."

    mkdir -p "$APP_DIR/Contents/MacOS"
    mkdir -p "$APP_DIR/Contents/Resources"

    cat <<EOF > "$APP_DIR/Contents/Info.plist"
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key>
    <string>vaila</string>
    <key>CFBundleIconFile</key>
    <string>vaila.icns</string>
    <key>CFBundleIconName</key>
    <string>vaila</string>
    <key>CFBundleIdentifier</key>
    <string>com.vaila.toolbox</string>
    <key>CFBundleName</key>
    <string>vaila</string>
    <key>CFBundleDisplayName</key>
    <string>vaila</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>0.4.19</string>
    <key>CFBundleVersion</key>
    <string>0.4.19</string>
    <key>LSMinimumSystemVersion</key>
    <string>10.13</string>
    <key>LSApplicationCategoryType</key>
    <string>public.app-category.utilities</string>
    <key>Terminal</key>
    <true/>
</dict>
</plist>
EOF

    if [ -z "$RUN_SCRIPT" ]; then
        RUN_SCRIPT="$VAILA_HOME/run_vaila.sh"
    fi

    cat <<EOF > "$APP_DIR/Contents/MacOS/vaila"
#!/bin/bash
# Open Terminal by bundle ID (works in any system language: English, Portuguese, etc.)
open -b com.apple.Terminal "$RUN_SCRIPT"
EOF

    chmod +x "$APP_DIR/Contents/MacOS/vaila"

    # Handle icon
    ICON_CREATED=false
    ICON_SRC=""

    for icon_path in "$PROJECT_DIR/docs/images/vaila.icns" "$VAILA_HOME/docs/images/vaila.icns" "$PROJECT_DIR/vaila/images/vaila.icns" "$VAILA_HOME/vaila/images/vaila.icns"; do
        if [ -f "$icon_path" ]; then
            ICON_SRC="$icon_path"
            echo "Found icon at: $ICON_SRC"
            break
        fi
    done

    if [ -z "$ICON_SRC" ]; then
        ICONSET_DIR=""
        for iconset_path in "$VAILA_HOME/docs/images/vaila.iconset" "$PROJECT_DIR/docs/images/vaila.iconset" "$VAILA_HOME/vaila/images/vaila.iconset" "$PROJECT_DIR/vaila/images/vaila.iconset"; do
            if [ -d "$iconset_path" ]; then
                ICONSET_DIR="$iconset_path"
                break
            fi
        done

        if [ -n "$ICONSET_DIR" ]; then
            echo "Found iconset directory at $ICONSET_DIR"
            echo "Converting iconset to .icns format using iconutil..."

            TEMP_ICNS="/tmp/vaila.icns"
            if command -v iconutil &> /dev/null; then
                if iconutil -c icns "$ICONSET_DIR" -o "$TEMP_ICNS" 2>/dev/null; then
                    ICON_SRC="$TEMP_ICNS"
                    ICON_CREATED=true
                    echo "Icon converted successfully from iconset using iconutil."
                fi
            fi
        fi
    fi

    if [ -z "$ICON_SRC" ]; then
        PNG_SRC=""
        for png_path in "$VAILA_HOME/docs/images/vaila_logo.png" "$PROJECT_DIR/docs/images/vaila_logo.png" \
                     "$VAILA_HOME/docs/images/vaila_ico.png" "$PROJECT_DIR/docs/images/vaila_ico.png" \
                     "$VAILA_HOME/vaila/images/vaila_logo.png" "$PROJECT_DIR/vaila/images/vaila_logo.png" \
                     "$VAILA_HOME/vaila/images/vaila_ico_mac.png" "$PROJECT_DIR/vaila/images/vaila_ico_mac.png"; do
            if [ -f "$png_path" ]; then
                PNG_SRC="$png_path"
                break
            fi
        done

        if [ -n "$PNG_SRC" ]; then
            echo "Found PNG image at $PNG_SRC"
            echo "Creating .icns from PNG using Pillow..."

            TEMP_ICNS="/tmp/vaila.icns"

            cat > /tmp/create_icns.py << 'PYTHON_SCRIPT'
import sys
from PIL import Image

def create_icns_from_png(png_path, icns_path):
    try:
        img = Image.open(png_path)
        if img.mode in ('RGBA', 'LA', 'P'):
            rgb_img = Image.new('RGB', img.size, (255, 255, 255))
            if img.mode == 'P':
                img = img.convert('RGBA')
            rgb_img.paste(img, mask=img.split()[3] if img.mode == 'RGBA' else None)
            img = rgb_img
        img.save(icns_path, format='ICNS')
        return True
    except Exception as e:
        print(f"Error creating ICNS: {e}", file=sys.stderr)
        return False

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(1)
    png_path = sys.argv[1]
    icns_path = sys.argv[2]
    success = create_icns_from_png(png_path, icns_path)
    sys.exit(0 if success else 1)
PYTHON_SCRIPT

            # Use venv Python directly (avoids uv run resolution issues on macOS)
            if [ -f ".venv/bin/python" ]; then
                if .venv/bin/python /tmp/create_icns.py "$PNG_SRC" "$TEMP_ICNS" 2>/dev/null; then
                    if [ -f "$TEMP_ICNS" ]; then
                        ICON_SRC="$TEMP_ICNS"
                        ICON_CREATED=true
                        echo "Icon created successfully from PNG using Pillow."
                    fi
                fi
            elif uv run python /tmp/create_icns.py "$PNG_SRC" "$TEMP_ICNS" 2>/dev/null; then
                if [ -f "$TEMP_ICNS" ]; then
                    ICON_SRC="$TEMP_ICNS"
                    ICON_CREATED=true
                    echo "Icon created successfully from PNG using Pillow."
                fi
            fi

            rm -f /tmp/create_icns.py
        fi
    fi

    if [ -n "$ICON_SRC" ]; then
        echo "Copying icon to application bundle..."
        cp "$ICON_SRC" "$APP_DIR/Contents/Resources/vaila.icns"
        echo "Icon copied successfully."

        if [ "$ICON_CREATED" = true ] && [ "$ICON_SRC" = "/tmp/vaila.icns" ]; then
            rm -f "$TEMP_ICNS"
        fi

        touch "$APP_DIR"
        /System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$APP_DIR" 2>/dev/null || true
        command -v mdimport &> /dev/null && mdimport "$APP_DIR" 2>/dev/null || true
        if [[ "${VAILA_TEST_APP_BUNDLE_ONLY:-0}" != "1" ]]; then
            killall Finder 2>/dev/null || true
        fi
    else
        echo "Warning: Icon file (vaila.icns or vaila.iconset) not found. Application will use default icon."
    fi

    echo "Application Bundle created at $APP_DIR."

    # Apply icon using Python script (AppKit). Needs a real venv/uv — skipped
    # under the loop's sandboxed check (VAILA_HOME there has no venv, and this
    # step doesn't affect the path/registration assertions being checked).
    if [ -f "$APP_DIR/Contents/Resources/vaila.icns" ] && [[ "${VAILA_TEST_APP_BUNDLE_ONLY:-0}" != "1" ]]; then
        echo ""
        echo "Setting application icon..."
        cd "$VAILA_HOME"
        if [ -f "$PROJECT_DIR/set_mac_icon.py" ]; then
            if [ -f ".venv/bin/python" ]; then
                if .venv/bin/python "$PROJECT_DIR/set_mac_icon.py" "$APP_DIR" "$APP_DIR/Contents/Resources/vaila.icns" 2>&1 | grep -v -i "tensorrt" || true; then
                    echo "Icon applied successfully to App Bundle."
                fi
                if .venv/bin/python "$PROJECT_DIR/set_mac_icon.py" "$VAILA_HOME" "$APP_DIR/Contents/Resources/vaila.icns" 2>&1 | grep -v -i "tensorrt" || true; then
                    echo "Icon applied successfully to installation directory."
                fi
            else
                if uv run python "$PROJECT_DIR/set_mac_icon.py" "$APP_DIR" "$APP_DIR/Contents/Resources/vaila.icns" 2>&1 | grep -v -i "tensorrt" || true; then
                    echo "Icon applied successfully to App Bundle."
                fi
                if uv run python "$PROJECT_DIR/set_mac_icon.py" "$VAILA_HOME" "$APP_DIR/Contents/Resources/vaila.icns" 2>&1 | grep -v -i "tensorrt" || true; then
                    echo "Icon applied successfully to installation directory."
                fi
            fi
        fi

        touch "$APP_DIR"
        touch "$VAILA_HOME"
    fi

    # ------------------------------------------------------------------
    # App shortcut path choice: local-only (~/Applications, default, no
    # admin password) or also system-wide (/Applications, requires sudo).
    # VAILA_INSTALL_PATH_CHOICE=local|applications skips the prompt (used by
    # --non-interactive and by the loop's sandboxed check). SYSTEM_APPLICATIONS_DIR
    # is overridable via VAILA_TEST_APPLICATIONS_DIR so the check never touches
    # the real /Applications or invokes real sudo.
    # ------------------------------------------------------------------
    SYSTEM_APPLICATIONS_DIR="${VAILA_TEST_APPLICATIONS_DIR:-/Applications}"
    SYSTEM_APP_LINK="$SYSTEM_APPLICATIONS_DIR/vaila.app"

    INSTALL_PATH_CHOICE="${VAILA_INSTALL_PATH_CHOICE:-}"
    if [ -z "$INSTALL_PATH_CHOICE" ]; then
        if [ -t 0 ]; then
            echo ""
            echo "---------------------------------------------"
            echo "App Shortcut Location"
            echo "  [1] Local only (~/Applications) - Recommended, no admin password"
            echo "  [2] System-wide (/Applications) - all users, requires admin password (sudo)"
            echo "---------------------------------------------"
            printf "App shortcut location [1-2] (default: 1): "
            read -r APP_PATH_OPTION
            APP_PATH_OPTION=${APP_PATH_OPTION:-1}
            if [[ "$APP_PATH_OPTION" == "2" ]]; then
                INSTALL_PATH_CHOICE="applications"
            else
                INSTALL_PATH_CHOICE="local"
            fi
        else
            INSTALL_PATH_CHOICE="local"
        fi
    fi

    if [[ "$INSTALL_PATH_CHOICE" == "applications" ]]; then
        echo ""
        echo "Creating symbolic link in $SYSTEM_APPLICATIONS_DIR..."
        # Skip sudo when the target has been redirected away from the real
        # /Applications (loop sandbox owns that temp dir already).
        if [[ -n "${VAILA_TEST_APPLICATIONS_DIR:-}" ]]; then
            SUDO_CMD=""
        else
            SUDO_CMD="sudo"
        fi
        mkdir -p "$SYSTEM_APPLICATIONS_DIR" 2>/dev/null || true

        if [ -e "$SYSTEM_APP_LINK" ]; then
            echo "Removing existing symlink in $SYSTEM_APPLICATIONS_DIR..."
            $SUDO_CMD rm -rf "$SYSTEM_APP_LINK"
        fi

        echo "Creating symlink from $SYSTEM_APP_LINK to $APP_DIR..."
        $SUDO_CMD ln -s "$APP_DIR" "$SYSTEM_APP_LINK"

        if [ -L "$SYSTEM_APP_LINK" ]; then
            if [[ -n "$SUDO_CMD" ]]; then
                $SUDO_CMD chown -h "${USER}:admin" "$SYSTEM_APP_LINK"
            fi
            echo "Symlink created successfully in $SYSTEM_APPLICATIONS_DIR."

            /System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$SYSTEM_APP_LINK" 2>/dev/null || true
            command -v mdimport &> /dev/null && mdimport "$SYSTEM_APP_LINK" 2>/dev/null || true
            touch "$SYSTEM_APP_LINK" 2>/dev/null || true
        else
            echo "Warning: Failed to create symlink in $SYSTEM_APPLICATIONS_DIR."
        fi
    else
        echo ""
        echo "Local-only install: skipping $SYSTEM_APPLICATIONS_DIR symlink (no admin password needed)."
        echo "vaila.app is available at $APP_DIR (Launchpad, Spotlight)."
    fi

    # Rebuild Launch Services database and refresh Finder/Dock icon cache.
    # Skipped under the loop's sandboxed check — these affect the real,
    # system-wide LaunchServices domains regardless of APP_DIR being sandboxed.
    if [[ "${VAILA_TEST_APP_BUNDLE_ONLY:-0}" != "1" ]]; then
        echo ""
        echo "Rebuilding Launch Services cache..."
        /System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -kill -r -domain local -domain system -domain user 2>/dev/null || true

        echo "Restarting Finder and Dock..."
        killall Finder 2>/dev/null || true
        killall Dock 2>/dev/null || true

        echo ""
        echo "Icon cache refreshed. The vaila logo should appear correctly now."
    fi
}

# Loop-only test harness hook: run create_app_bundle in isolation (no uv
# sync / Python install / SAM/FIFA prompts). Requires VAILA_HOME, PROJECT_DIR
# pre-set via env; RUN_SCRIPT defaults to $VAILA_HOME/run_vaila.sh.
if [[ "${VAILA_TEST_APP_BUNDLE_ONLY:-0}" == "1" ]]; then
    echo "[test-harness] VAILA_TEST_APP_BUNDLE_ONLY=1 — running create_app_bundle only."
    : "${VAILA_HOME:?VAILA_HOME must be set for VAILA_TEST_APP_BUNDLE_ONLY}"
    : "${PROJECT_DIR:?PROJECT_DIR must be set for VAILA_TEST_APP_BUNDLE_ONLY}"
    : "${RUN_SCRIPT:=$VAILA_HOME/run_vaila.sh}"
    create_app_bundle
    exit 0
fi

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Bootstrap: clone repo if pyproject.toml is missing locally. Runs before the
# install-location prompt so the question is asked once, by the child.
if [ ! -f "$PROJECT_DIR/pyproject.toml" ]; then
    echo "Bootstrap Mode: vaila source not found locally."
    echo "Cloning vaila repository from GitHub..."

    if ! command -v git &> /dev/null; then
        echo "Error: git is not installed. Please install git first."
        exit 1
    fi

    TEMP_DIR=$(mktemp -d)
    echo "Downloading to temporary directory: $TEMP_DIR"
    git clone --depth 1 https://github.com/vaila-multimodaltoolbox/vaila.git "$TEMP_DIR/vaila"

    echo "Running installer from downloaded source..."
    chmod +x "$TEMP_DIR/vaila/install_vaila_mac.sh"
    # The child runs from the temp clone while the user's working directory is
    # still the one they launched from, so a "portable" install there has no
    # source files. VAILA_BOOTSTRAP_SRC tells the child to copy the clone into
    # ./vaila instead of assuming the current directory already is the repo.
    export VAILA_BOOTSTRAP_SRC="$TEMP_DIR/vaila"
    "$TEMP_DIR/vaila/install_vaila_mac.sh" "$@"
    EXIT_CODE=$?

    echo "Cleaning up temporary files..."
    rm -rf "$TEMP_DIR"
    exit $EXIT_CODE
fi

# ============================================================================
# INSTALL LOCATION
# ============================================================================

# One-line (bootstrap) install: the source lives in a temp clone, so the
# portable target is a fresh ./vaila subdirectory of the launch directory --
# never the launch directory itself, which holds the user's own files.
PORTABLE_TARGET="$(pwd)"
if [[ -n "${VAILA_BOOTSTRAP_SRC:-}" ]]; then
    PORTABLE_TARGET="$(pwd)/vaila"
fi

echo "---------------------------------------------"
echo "Install Location Selection"
echo "  [1] Current Directory ($PORTABLE_TARGET) - Local/Portable - Recommended"
echo "  [2] User Profile (~/vaila)"
echo "---------------------------------------------"
printf "Install location [1-2] (default: 1): "
read -r INSTALL_LOC_OPTION
INSTALL_LOC_OPTION=${INSTALL_LOC_OPTION:-1}

if [[ "$INSTALL_LOC_OPTION" == "2" ]]; then
    VAILA_HOME="$USER_HOME/vaila"
    echo "Installing in user profile: $VAILA_HOME"
else
    VAILA_HOME="$PORTABLE_TARGET"
    echo "Installing in current directory (portable): $VAILA_HOME"
fi

# ============================================================================
# UV INSTALLATION
# ============================================================================

echo ""
echo "============================================================"
echo "Installing vaila using uv"
echo "============================================================"
echo ""

# Check for Homebrew
if ! command -v brew &> /dev/null; then
    echo "Homebrew not found. It is required for system dependencies."
    echo "Attempting to install Homebrew automatically..."

    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

    # Configure Homebrew in current environment
    echo "Configuring Homebrew environment..."
    if [[ "$(uname -m)" == "arm64" ]]; then
        if [ -f "/opt/homebrew/bin/brew" ]; then
            eval "$(/opt/homebrew/bin/brew shellenv)"
        fi
    else
        if [ -f "/usr/local/bin/brew" ]; then
            eval "$(/usr/local/bin/brew shellenv)"
        fi
    fi

    if ! command -v brew &> /dev/null; then
        echo "Error: Homebrew installation failed or 'brew' is not in PATH."
        echo "Please install Homebrew manually: https://brew.sh/"
        exit 1
    fi
    echo "Homebrew installed successfully."
fi

# Check for missing system dependencies
echo "Verifying system dependencies..."
MISSING_DEPS=()
for pkg in git curl wget ffmpeg pkg-config cairo; do
    if ! brew list --formula | grep -q "^$pkg\$"; then
        MISSING_DEPS+=("$pkg")
    fi
done

if [ ${#MISSING_DEPS[@]} -gt 0 ]; then
    echo "Installing missing system dependencies: ${MISSING_DEPS[*]}"
    brew install "${MISSING_DEPS[@]}"
fi

# Install python-tk for Python 3.12 (required by Tkinter)
echo ""
echo "Checking for python-tk@3.12 (required for tkinter/GUI)..."
if ! brew list --formula | grep -q "^python-tk@3.12\$"; then
    echo "Installing python-tk@3.12..."
    brew install python-tk@3.12
else
    echo "python-tk@3.12 is already installed."
fi

# Install uv if not present
echo ""
echo "Checking for uv installation..."
if ! command -v uv &> /dev/null; then
    echo "uv is not installed. Installing uv..."
    echo "Using official installer: curl -LsSf https://astral.sh/uv/install.sh | sh"
    curl -LsSf https://astral.sh/uv/install.sh | sh

    if [ -d "$HOME/.local/bin" ]; then
        export PATH="$HOME/.local/bin:$PATH"
    fi
    if [ -d "$HOME/.cargo/bin" ]; then
        export PATH="$HOME/.cargo/bin:$PATH"
    fi

    if [ -f "$HOME/.zshrc" ]; then
        source "$HOME/.zshrc" 2>/dev/null || true
    elif [ -f "$HOME/.bash_profile" ]; then
        source "$HOME/.bash_profile" 2>/dev/null || true
    fi

    if ! command -v uv &> /dev/null; then
        echo "Error: uv installation failed. Please install manually:"
        echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
        exit 1
    fi
    echo "uv installed successfully!"
else
    echo "uv is already installed."
fi

# Always upgrade uv before Python pin/install so newest CPython builds are available.
echo "Updating uv (uv self update)..."
uv self update || echo "Warning: Failed to update uv. Continuing with current version."

UV_VERSION=$(uv --version 2>/dev/null || echo "unknown")
echo "uv version: $UV_VERSION"

# Configure shell autocompletion
echo "Configuring shell autocompletion for uv..."
SHELL_NAME=$(basename "$SHELL")
if [ "$SHELL_NAME" = "zsh" ] || [ -f "$HOME/.zshrc" ]; then
    if ! grep -q "uv generate-shell-completion zsh" "$HOME/.zshrc" 2>/dev/null; then
        echo 'eval "$(uv generate-shell-completion zsh)"' >> "$HOME/.zshrc"
        echo "Added uv autocompletion to ~/.zshrc"
    fi
fi
if [ "$SHELL_NAME" = "bash" ] || [ -f "$HOME/.bash_profile" ]; then
    TARGET_FILE="$HOME/.bash_profile"
    [ -f "$HOME/.bashrc" ] && TARGET_FILE="$HOME/.bashrc"

    if ! grep -q "uv generate-shell-completion bash" "$TARGET_FILE" 2>/dev/null; then
        echo 'eval "$(uv generate-shell-completion bash)"' >> "$TARGET_FILE"
        echo "Added uv autocompletion to $TARGET_FILE"
    fi
fi
echo ""

# Install Python 3.12.16 via uv if needed
echo "Checking Python version..."
if ! uv python list --only-installed | grep -q "3.12.16"; then
    echo "Python 3.12.16 not found. Installing via uv..."
    uv python install 3.12.16
else
    echo "Python 3.12.16 found."
fi

echo "Preparing destination directory..."

if [[ "$INSTALL_LOC_OPTION" != "2" ]] && [[ -n "${VAILA_BOOTSTRAP_SRC:-}" ]]; then
    # Bootstrap portable install: the source is the temp clone, which is deleted
    # as soon as this script returns, so it must be copied into VAILA_HOME now.
    # .git is copied too, so the install stays a git tree (committed uv.lock is
    # kept and `git pull` works). Nothing is deleted from the target directory.
    echo "Bootstrap install: copying vaila source into $VAILA_HOME..."
    mkdir -p "$VAILA_HOME"
    rsync -a --exclude='.venv' --exclude='__pycache__' --exclude='*.pyc' "$PROJECT_DIR/" "$VAILA_HOME/"
elif [[ "$INSTALL_LOC_OPTION" != "2" ]]; then
    echo "Local/portable install selected. Skipping rsync file copy."
    echo "Using current directory as VAILA_HOME."
else
    echo ""
    # AI-Track checkpoints live inside vaila/models/ai_tracker/ (repo-relative,
    # gitignored). The wipe below is a top-level `-maxdepth 1` sweep that can't
    # exclude a nested path by name, so save/restore it around the wipe+copy —
    # same intent as the .venv exclusion, one level deeper.
    AI_TRACKER_BACKUP=""
    if [ -d "$VAILA_HOME/vaila/models/ai_tracker" ]; then
        AI_TRACKER_BACKUP="$(mktemp -d)/ai_tracker"
        mv "$VAILA_HOME/vaila/models/ai_tracker" "$AI_TRACKER_BACKUP"
    fi

    if [ -d "$VAILA_HOME" ]; then
        echo "Updating existing vaila installation in $VAILA_HOME..."
        echo "Removing old files (keeping .venv to be recreated)..."
        find "$VAILA_HOME" -mindepth 1 -maxdepth 1 ! -name '.venv' -exec rm -rf {} +
    else
        echo "Installing vaila to $VAILA_HOME..."
        mkdir -p "$VAILA_HOME"
    fi

    echo "Copying files..."
    rsync -av --exclude='.venv' --exclude='__pycache__' --exclude='*.pyc' --exclude='.git' --exclude='uv.lock' --exclude='.python-version' "$PROJECT_DIR/" "$VAILA_HOME/"

    if [ -n "$AI_TRACKER_BACKUP" ] && [ -d "$AI_TRACKER_BACKUP" ]; then
        echo "Restoring AI-Track checkpoints (vaila/models/ai_tracker)..."
        mkdir -p "$VAILA_HOME/vaila/models"
        rm -rf "$VAILA_HOME/vaila/models/ai_tracker"
        mv "$AI_TRACKER_BACKUP" "$VAILA_HOME/vaila/models/ai_tracker"
        rmdir "$(dirname "$AI_TRACKER_BACKUP")" 2>/dev/null || true
    fi
fi

# Portable install into a git clone: keep committed uv.lock so `git pull` works.
IS_GIT_TREE=false
if [ -d "$VAILA_HOME/.git" ]; then
    IS_GIT_TREE=true
fi

if [[ "$IS_GIT_TREE" == true ]]; then
    echo "Git working tree detected at $VAILA_HOME — keeping committed uv.lock."
else
    if [ -f "$VAILA_HOME/uv.lock" ]; then
        echo "Removing uv.lock in profile install (no git tree)..."
        rm -f "$VAILA_HOME/uv.lock"
    fi
fi

cd "$VAILA_HOME"

# Select appropriate pyproject.toml template based on architecture and user choice
echo ""
echo "Selecting pyproject.toml configuration..."

ARCH=$(uname -m)
USE_METAL=false

# Support floor: the PyTorch 2.13 and mediapipe 1.x wheels in uv.lock are built for Apple
# Silicon (arm64) on macOS 14 or newer. Stop early with a clear message instead of a failed sync.
MACOS_VERSION=$(sw_vers -productVersion 2>/dev/null || echo "unknown")
MACOS_MAJOR=${MACOS_VERSION%%.*}
if [[ "$ARCH" != "arm64" ]]; then
    echo ""
    echo "Intel Mac (x86_64) is not supported by this vailá release."
    echo "The PyTorch 2.13 and mediapipe 1.x wheels are published for Apple Silicon only."
    echo "Use an Apple Silicon Mac (M1 or newer) on macOS 14 or newer, or run the CPU-only"
    echo "tools from a Linux/Windows machine."
    exit 1
fi
if [[ "$MACOS_MAJOR" =~ ^[0-9]+$ ]] && (( MACOS_MAJOR < 14 )); then
    echo ""
    echo "macOS $MACOS_VERSION detected. vailá needs macOS 14 (Sonoma) or newer for the PyTorch wheel."
    echo "Update macOS (System Settings > General > Software Update), then run this installer again."
    exit 1
fi

# Chip and unified memory, shown once so the user can check what the installer sees.
MAC_CHIP=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "Apple silicon")
MAC_MEM_GIB=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 ))
echo "Detected: $MAC_CHIP, ${MAC_MEM_GIB} GiB unified memory, macOS $MACOS_VERSION."

if [[ "$ARCH" == "arm64" ]]; then
    echo "Apple Silicon detected. Use Metal/MPS acceleration? [Y/n]"
    read -r metal_choice
    if [[ "$metal_choice" != "n" && "$metal_choice" != "N" ]]; then
        USE_METAL=true
    fi
else
    echo "Intel Mac detected. Using CPU-only configuration."
fi

USE_SAM_EXTRA=false
echo ""
echo "Install optional SAM 3 (Meta) segmentation stack (extra 'sam')?"
echo "Note: on macOS this is install-only. SAM 3 inference requires NVIDIA CUDA at runtime."
echo "[y/N]"
read -r sam_choice
if [[ "$sam_choice" == "y" || "$sam_choice" == "Y" ]]; then
    USE_SAM_EXTRA=true
fi

USE_FIFA_EXTRA=false
echo ""
echo "Install optional FIFA Skeletal Tracking Light / SAM 3D Body stack (extra 'fifa')?"
echo "Note: on macOS this is install-only. SAM 3D Body inference requires NVIDIA CUDA at runtime."
echo "[y/N]"
read -r fifa_choice
if [[ "$fifa_choice" == "y" || "$fifa_choice" == "Y" ]]; then
    USE_FIFA_EXTRA=true
fi

# PyTorch backend. A single portable pyproject.toml serves every machine and OS;
# the backend is a uv dependency group, never a file swap. On macOS the default
# `cpu` group resolves to the PyPI wheel, which IS the Metal/MPS build.
if [[ "$USE_METAL" == true ]]; then
    echo "Using the macOS PyTorch wheel (Metal/MPS) from the default uv group."
else
    echo "Using the macOS PyTorch wheel (CPU only)."
fi

# Initialize uv project
echo ""
echo "Initializing uv project..."
if [ ! -f ".python-version" ]; then
    uv python pin 3.12.16
fi

# Create virtual environment
echo ""
echo "Creating/updating virtual environment (.venv)..."
if [ ! -d ".venv" ]; then
    echo "Creating new virtual environment..."
    uv venv --python 3.12.16
else
    echo "Virtual environment already exists. uv sync will update it as needed."
fi

# Lock + sync (same policy as install_vaila_linux.sh)
echo ""
LOCK_WAS_REGENERATED=false
if [[ "$IS_GIT_TREE" == true ]]; then
    echo "Using committed uv.lock (portable: macOS, CPU and CUDA resolutions in one lock)."
else
    echo "Generating lock file (uv.lock)..."
    uv lock --upgrade
    LOCK_WAS_REGENERATED=true
fi

# Sync dependencies
echo ""
echo "Installing vaila dependencies with uv..."
echo "This may take a few minutes on first run..."

UV_SYNC_CMD=(uv sync)
if [[ "$IS_GIT_TREE" == true && "$LOCK_WAS_REGENERATED" != true ]]; then
    UV_SYNC_CMD+=(--frozen)
fi
if [[ "$USE_SAM_EXTRA" == true ]]; then
    UV_SYNC_CMD+=(--extra sam)
fi
if [[ "$USE_FIFA_EXTRA" == true ]]; then
    UV_SYNC_CMD+=(--extra fifa)
fi
if ! "${UV_SYNC_CMD[@]}"; then
    if [[ "$IS_GIT_TREE" == true && "$LOCK_WAS_REGENERATED" != true ]]; then
        echo "Frozen sync failed — retrying without --frozen (may update uv.lock)..."
        UV_SYNC_CMD=(uv sync)
        if [[ "$USE_SAM_EXTRA" == true ]]; then
            UV_SYNC_CMD+=(--extra sam)
        fi
        if [[ "$USE_FIFA_EXTRA" == true ]]; then
            UV_SYNC_CMD+=(--extra fifa)
        fi
        if "${UV_SYNC_CMD[@]}"; then
            LOCK_WAS_REGENERATED=true
        else
            echo "Error: uv sync failed."
            if [[ "$USE_SAM_EXTRA" == true || "$USE_FIFA_EXTRA" == true ]]; then
                echo "Retrying without optional extras (sam/fifa)..."
                if uv sync; then
                    echo "Base install succeeded (without --extra sam/fifa)."
                    echo "You can retry later on a CUDA host with: uv sync --extra sam --extra fifa"
                else
                    echo "Installation failed. Please check the error messages above."
                    exit 1
                fi
            else
                echo "Installation failed. Please check the error messages above."
                exit 1
            fi
        fi
    else
        echo "Error: uv sync failed."
        if [[ "$USE_SAM_EXTRA" == true || "$USE_FIFA_EXTRA" == true ]]; then
            echo "Retrying without optional extras (sam/fifa)..."
            if uv sync; then
                echo "Base install succeeded (without --extra sam/fifa)."
                echo "You can retry later on a CUDA host with: uv sync --extra sam --extra fifa"
            else
                echo "Installation failed. Please check the error messages above."
                exit 1
            fi
        else
            echo "Installation failed. Please check the error messages above."
            exit 1
        fi
    fi
fi
echo "Dependencies installed successfully."

# From here on, every `uv run` in this installer (and in the setup scripts it
# calls) must NOT re-sync the environment: a bare `uv run` would re-resolve
# with the default groups (dev + cpu) and silently replace the CUDA wheels
# just installed with the CPU ones. UV_NO_SYNC makes `uv run` use the venv
# as-is; explicit `uv sync` calls below are unaffected.
export UV_NO_SYNC=1
# Persist UV_NO_SYNC=1 in the user's shell RC so future terminal sessions are
# also protected (only for GPU installs — cpu is the default group anyway).
if [[ "${USE_GPU:-false}" == true ]]; then
    _persist_rc=""
    case "${SHELL:-}" in
        */zsh)  _persist_rc="$HOME/.zshrc"  ;;
        */bash) _persist_rc="$HOME/.bashrc" ;;
    esac
    if [[ -z "$_persist_rc" ]]; then
        [[ -f "$HOME/.zshrc"  ]] && _persist_rc="$HOME/.zshrc" || \
        [[ -f "$HOME/.bashrc" ]] && _persist_rc="$HOME/.bashrc"
    fi
    if [[ -n "$_persist_rc" ]] && ! grep -q 'export UV_NO_SYNC=1' "$_persist_rc" 2>/dev/null; then
        printf '\n# vailá / uv: prevent bare `uv run` from re-syncing (would replace CUDA wheels with CPU)\nexport UV_NO_SYNC=1\n' >> "$_persist_rc"
        echo "Added 'export UV_NO_SYNC=1' to $_persist_rc (protects future sessions)."
    fi
fi
echo ""
echo "PyTorch, torchvision, ultralytics, and boxmot are installed via uv sync from pyproject.toml."

# Detect this machine's hardware (RAM, GPU/MPS) and save its profile (~/.vaila/gpu_profile.json).
# Read-only; runs no model and never fails the install. Skip with VAILA_SKIP_GPU_PROFILE=1.
if [[ "${VAILA_SKIP_GPU_PROFILE:-0}" != "1" ]]; then
    echo ""
    echo "Detecting hardware and saving the machine profile (~/.vaila/gpu_profile.json)..."
    echo "(macOS has no CUDA GPU; CPU/MPS defaults will be used.)"
    (cd "$VAILA_HOME" && UV_NO_SYNC=1 uv run --no-sync python -m vaila.gpu_profile detect --write) \
        || echo "GPU profile skipped; vailá will detect your hardware on first run"
fi

if [[ "$USE_SAM_EXTRA" == true ]]; then
    echo ""
    echo "------------------------------------------------------------"
    echo "SAM 3: accept https://huggingface.co/facebook/sam3 then run:"
    echo "  cd \"$VAILA_HOME\" && uv run hf auth login"
    echo "------------------------------------------------------------"
    read -r -p "Run 'uv run hf auth login' now? [y/N] " hf_login_now
    if [[ "$hf_login_now" == "y" || "$hf_login_now" == "Y" ]]; then
        (cd "$VAILA_HOME" && uv run hf auth login) || {
            echo "Warning: hf auth login failed or was cancelled."
        }
    fi
fi

if [[ "$USE_FIFA_EXTRA" == true ]]; then
    echo ""
    echo "------------------------------------------------------------"
    echo "FIFA Skeletal Tracking Light / SAM 3D Body (optional): clone + weights via bin/setup_fifa_sam3d.sh"
    echo "  - Clones facebookresearch/sam-3d-body into sam_3d_body/ (NOT pip-installable; runtime deps only)"
    echo "  - Downloads gated facebook/sam-3d-body-dinov3 weights into vaila/models/sam-3d-dinov3/"
    echo "  - GUI: Frame B -> YOLO + FB -> SAM3+DINOv3 3D (markerless 3D mesh + metric joints)"
    echo "  - Note: cloning/weights work here; actual inference needs a CUDA host (see above)"
    echo "  - License: SAM 3D Body keeps its Meta license (not AGPL) — see vaila/help/sam3dinov3.md"
    echo "------------------------------------------------------------"
    read -r -p "Run 'bash bin/setup_fifa_sam3d.sh' now from $VAILA_HOME? [y/N] " fifa_setup_now
    if [[ "$fifa_setup_now" == "y" || "$fifa_setup_now" == "Y" ]]; then
        if [[ -x "$VAILA_HOME/bin/setup_fifa_sam3d.sh" ]]; then
            (cd "$VAILA_HOME" && bash bin/setup_fifa_sam3d.sh) || {
                echo "Warning: setup_fifa_sam3d.sh failed or was cancelled. You can run it later:"
                echo "  cd \"$VAILA_HOME\" && bash bin/setup_fifa_sam3d.sh"
            }
        else
            echo "Warning: bin/setup_fifa_sam3d.sh not found. Run manually after updating the repo."
        fi
    fi
fi

if [[ "$ARCH" == "arm64" ]]; then
    echo "Apple Silicon: YOLO uses MPS (Metal) when available; MediaPipe runs on the CPU."
    echo "SAM 3, Sapiens2 and SAM 3D Body need NVIDIA CUDA and are not available on this Mac."
    echo "See vaila/help/gpu_guide.md (GPU support matrix)."
fi

# Install pycairo
echo ""
echo "Installing pycairo..."
if ! uv pip install pycairo; then
    echo "Warning: pycairo installation failed. Trying with force-reinstall..."
    uv pip install --force-reinstall --no-cache-dir pycairo || {
        echo "Warning: pycairo installation failed. This may cause issues with the application."
    }
fi

# Verify tkinter availability
echo ""
echo "Verifying tkinter availability..."
if uv run python -c "import tkinter" 2>/dev/null; then
    echo "tkinter is available."
else
    echo ""
    echo "Warning: tkinter is not available in the Python environment."
    echo "This is required for the GUI."
    echo ""
    echo "Note: On macOS, tkinter requires python-tk from Homebrew."
    echo "If tkinter is still not available after installation, you may need to:"
    echo "  1. Ensure python-tk is installed: brew install python-tk@3.12"
    echo "  2. Or use the system Python instead of uv's Python"
fi

# Use generic run_vaila.sh from bin/
RUN_SCRIPT="$VAILA_HOME/bin/run_vaila.sh"
echo ""
echo "Setting up run script..."
if [ -f "$RUN_SCRIPT" ]; then
    chmod +x "$RUN_SCRIPT"
    echo "Using existing run script: $RUN_SCRIPT"
else
    echo "Warning: $RUN_SCRIPT not found. Creating a fallback..."
    RUN_SCRIPT="$VAILA_HOME/run_vaila.sh"
    cat <<EOF > "$RUN_SCRIPT"
#!/bin/bash
cd "$VAILA_HOME" || exit 1
uv run --no-sync vaila.py
EOF
    chmod +x "$RUN_SCRIPT"
fi

# Create a convenient 'vaila' command in venv bin directory
if [ -d "$VAILA_HOME/.venv/bin" ]; then
    cat << 'VAILA_WRAPPER' > "$VAILA_HOME/.venv/bin/vaila"
#!/bin/bash
# Wrapper script to run vaila.py using venv Python directly
# This avoids uv run resolving project dependencies (including gpu extra on macOS)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$SCRIPT_DIR" || exit 1
exec "$(dirname "${BASH_SOURCE[0]}")/python" vaila.py "$@"
VAILA_WRAPPER
    chmod +x "$VAILA_HOME/.venv/bin/vaila"

    cat << 'UV_RUN_WRAPPER' > "$VAILA_HOME/.venv/bin/uv-run-vaila"
#!/bin/bash
# Wrapper for uv run that excludes gpu extra on macOS
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$SCRIPT_DIR" || exit 1
if command -v uv &> /dev/null; then
    uv run --no-sync python vaila.py "$@"
else
    echo "Error: uv not found in PATH"
    exit 1
fi
UV_RUN_WRAPPER
    chmod +x "$VAILA_HOME/.venv/bin/uv-run-vaila"

    echo "Created convenient commands:"
    echo "  - .venv/bin/vaila (recommended - uses venv Python directly)"
    echo "  - .venv/bin/uv-run-vaila (wrapper for 'uv run' that excludes gpu extra)"
fi

# ============================================================================
# 'vaila' COMMAND IN PATH (vaila update, vaila --cli, ...)
# ============================================================================
# A small launcher in ~/.local/bin so `vaila update` works from any folder, like
# `claude update`. It is only (re)written when it is absent or already ours; a
# different program called `vaila` is left alone.
install_vaila_path_shim() {
    local bin_dir="$HOME/.local/bin"
    local shim="$bin_dir/vaila"
    local marker="# vaila-path-shim"
    mkdir -p "$bin_dir" || return 0
    if [ -e "$shim" ] && ! grep -q "$marker" "$shim" 2>/dev/null; then
        echo "Note: $shim exists and is not the vaila launcher; leaving it untouched."
        return 0
    fi
    cat > "$shim" <<SHIM
#!/usr/bin/env bash
$marker
# Launcher written by the vaila installer: runs the venv Python of $VAILA_HOME.
export UV_NO_SYNC=1
exec "$VAILA_HOME/.venv/bin/python" "$VAILA_HOME/vaila.py" "\$@"
SHIM
    chmod +x "$shim"
    echo "Created command: $shim  (try: vaila update --check)"
    case ":$PATH:" in
        *":$bin_dir:"*) ;;
        *) echo "Add $bin_dir to your PATH to use 'vaila' from any folder." ;;
    esac
}
install_vaila_path_shim || true

# ============================================================================
# APP BUNDLE
# (function definition lives near the top of this file — see
#  "APP BUNDLE (function)" section right after INSTALL LOCATION — so the
#  loop check in loops/dmg-installer-macos-path-loop.md can call it in
#  isolation via VAILA_TEST_APP_BUNDLE_ONLY=1, without uv sync / Python
#  install / SAM/FIFA prompts running first.)
# ============================================================================

create_app_bundle

# Ensure correct ownership and permissions
echo "Ensuring correct ownership and permissions..."
chown -R "$USER" "$VAILA_HOME"
chmod -R u+rwX "$VAILA_HOME"

echo ""
echo "============================================================"
echo "vaila installation completed successfully!"
echo "============================================================"
echo ""
if [[ "$IS_GIT_TREE" == true ]]; then
    if [[ "$LOCK_WAS_REGENERATED" == true ]] || ! git -C "$VAILA_HOME" diff --quiet -- uv.lock pyproject.toml 2>/dev/null; then
        echo "NOTE (git pull): local pyproject.toml / uv.lock differ from the repo."
        echo "Both files are portable (macOS, CPU and CUDA share one lock), so you can"
        echo "drop the local changes before pulling:"
        echo "  git -C \"$VAILA_HOME\" restore uv.lock pyproject.toml"
        echo "  git -C \"$VAILA_HOME\" pull"
        echo ""
    else
        echo "Git tree kept clean for uv.lock — you can 'git pull' normally."
        echo ""
    fi
fi
echo "Ways to run vaila:"
echo "1. Recommended: $RUN_SCRIPT"
echo "2. Or: cd \"$VAILA_HOME\" && .venv/bin/python vaila.py"
echo "3. Or: cd \"$VAILA_HOME\" && uv run --no-sync vaila.py"
if [[ "${INSTALL_PATH_CHOICE:-local}" == "applications" ]]; then
    echo "4. App bundle: Launchpad, Spotlight, /Applications/vaila.app, or ~/Applications/vaila.app"
else
    echo "4. App bundle: Launchpad, Spotlight, or ~/Applications/vaila.app (local-only; re-run and choose"
    echo "   option [2] at the App shortcut location prompt to also add /Applications/vaila.app)"
fi
echo ""

# ----------------------------------------------------------------------------
# Environment report: what works (CUDA / Metal / CPU, FFmpeg encoders, imports),
# what is missing and the command to fix it. Never fails the install.
# ----------------------------------------------------------------------------
if [[ -x "$VAILA_HOME/.venv/bin/python" && -f "$VAILA_HOME/bin/install_report.py" ]]; then
    "$VAILA_HOME/.venv/bin/python" "$VAILA_HOME/bin/install_report.py" || true
fi
