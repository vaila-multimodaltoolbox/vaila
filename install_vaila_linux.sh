#!/bin/bash

#########################################################################################
#                                                                                       #
# Script: install_vaila_linux.sh                                                        #
# Description: Installs the vaila - Multimodal Toolbox on Linux using uv (Astral).      #
#              Official install method: uv (Astral).                                      #
#                                                                                       #
# Usage:                                                                                #
#   1. Download/clone the repository.                                                   #
#   2. Make the script executable:                                                      #
#      chmod +x install_vaila_linux.sh                                                  #
#   3. Run the script from the root directory of the repository:                        #
#      ./install_vaila_linux.sh                                                         #
#                                                                                       #
# Notes:                                                                                #
#   - uv will be automatically installed if not present.                                #
#   - Always runs `uv self update` before pinning/installing Python.                    #
#   - Python 3.12.16 will be installed via `uv python install`.                         #
#   - Portable/git installs keep the committed uv.lock (so git pull keeps working).     #
#   - Profile copies (~/vaila) may regenerate uv.lock; no git tree there.               #
#                                                                                       #
# Author: Prof. Dr. Paulo R. P. Santiago                                                #
# Creation: September 17, 2024                                                          #
# Updated: 14 December 2026
# Version: 0.4.19
# OS: Ubuntu, Kubuntu, Linux Mint, Pop_OS!, Zorin OS, etc. (Debian-based)               #
#########################################################################################

set -e  # Exit on error

# Parse CLI arguments
CLI_PROFILE=""
CLI_YES=false
CLI_RIFE=false
CLI_RIFE_HOME=""
for arg in "$@"; do
    case "$arg" in
        --rife)                            CLI_RIFE=true ;;
        --rife-home=*)                     CLI_RIFE=true; CLI_RIFE_HOME="${arg#*=}" ;;
        --no-rife)                         CLI_RIFE=false ;;
        --full|--cuda-full|--profile=full) CLI_PROFILE="full" ;;
        --standard|--profile=standard)     CLI_PROFILE="standard" ;;
        --custom|--profile=custom)         CLI_PROFILE="custom" ;;
        -y|--yes)                          CLI_YES=true ;;
        -h|--help)
            echo "Usage: ./install_vaila_linux.sh [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --full, --profile=full     Full Multimodal AI Workstation (CUDA + SAM 3 + Sapiens2 + SAM 3D Body + HF)"
            echo "  --standard                 Standard Biomechanics (Core + YOLO + IMU + MoCap + Force Plates)"
            echo "  --custom                   Custom / Interactive Component Selection"
            echo "  --rife                     Also install RIFE 4.25 (CUDA only; optional, ~50 MB, not default)"
            echo "  --rife-home=DIR            Install RIFE into DIR (any disk) instead of the vailá folder; implies --rife"
            echo "  -y, --yes                  Accept recommended defaults without prompting"
            echo "  -h, --help                 Show this help and exit"
            exit 0
            ;;
    esac
done

echo "============================================================"
echo "vaila - Multimodal Toolbox Installation/Update (uv)"
echo "============================================================"
echo ""
echo "This script will install or update vaila (default: current directory, portable)."
echo "If vaila is already installed, it will be updated with the latest code."
echo ""

# Define paths
USER_HOME="$HOME"
VAILA_HOME="$(pwd)"
DESKTOP_ENTRY_PATH="$HOME/.local/share/applications/vaila.desktop"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Bootstrap: clone repo if pyproject.toml is missing locally
if [ ! -f "$PROJECT_DIR/pyproject.toml" ]; then
    echo "Bootstrap Mode: vaila source not found locally."
    echo "Cloning vaila repository from GitHub..."

    if ! command -v git &> /dev/null; then
        echo "Error: git is not installed. Please install git first."
        echo "sudo apt install git"
        exit 1
    fi

    TEMP_DIR=$(mktemp -d)
    echo "Downloading to temporary directory: $TEMP_DIR"
    git clone --depth 1 https://github.com/vaila-multimodaltoolbox/vaila.git "$TEMP_DIR/vaila"

    echo "Running installer from downloaded source..."
    chmod +x "$TEMP_DIR/vaila/install_vaila_linux.sh"
    # The child runs from the temp clone while the user's working directory is
    # still the one they launched from, so a "portable" install there has no
    # source files. VAILA_BOOTSTRAP_SRC tells the child to copy the clone into
    # ./vaila instead of assuming the current directory already is the repo.
    export VAILA_BOOTSTRAP_SRC="$TEMP_DIR/vaila"
    "$TEMP_DIR/vaila/install_vaila_linux.sh" "$@"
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

echo ""
echo "---------------------------------------------"
echo "Install Location Selection"
echo "  [1] Current Directory ($PORTABLE_TARGET) - Local/Portable - Recommended"
echo "  [2] User Profile (~/vaila)"
echo "---------------------------------------------"
if [[ "$CLI_YES" == true ]]; then
    INSTALL_LOC_OPTION=1
else
    printf "Choose an option [1-2] (default: 1): "
    read INSTALL_LOC_OPTION
    INSTALL_LOC_OPTION=${INSTALL_LOC_OPTION:-1}
fi

if [[ "$INSTALL_LOC_OPTION" == "2" ]]; then
    VAILA_HOME="$USER_HOME/vaila"
    echo "Installing in user profile: $VAILA_HOME"
else
    VAILA_HOME="$PORTABLE_TARGET"
    echo "Installing in current directory (portable): $VAILA_HOME"
fi

DESKTOP_ENTRY_PATH="$HOME/.local/share/applications/vaila.desktop"

# ============================================================================
# DESKTOP ENTRY (called after RUN_SCRIPT is set)
# ============================================================================

create_desktop_entry() {
    echo "Creating a desktop entry for vaila..."

    # Find the best available icon
    ICON_SOURCE=""

    ICONSET_DIRS=(
        "$PROJECT_DIR/docs/images/vaila.iconset"
        "$VAILA_HOME/docs/images/vaila.iconset"
        "$PROJECT_DIR/vaila/images/vaila.iconset"
        "$VAILA_HOME/vaila/images/vaila.iconset"
    )

    ICONSET_DIR=""
    for iconset_dir in "${ICONSET_DIRS[@]}"; do
        if [ -d "$iconset_dir" ]; then
            ICONSET_DIR="$iconset_dir"
            echo "Found iconset directory at: $ICONSET_DIR"
            break
        fi
    done

    if [ -n "$ICONSET_DIR" ]; then
        if [ -f "$ICONSET_DIR/icon_256x256.png" ]; then
            ICON_SOURCE="$ICONSET_DIR/icon_256x256.png"
        elif [ -f "$ICONSET_DIR/icon_512x512.png" ]; then
            ICON_SOURCE="$ICONSET_DIR/icon_512x512.png"
        elif [ -f "$ICONSET_DIR/icon_128x128.png" ]; then
            ICON_SOURCE="$ICONSET_DIR/icon_128x128.png"
        fi
        [ -n "$ICON_SOURCE" ] && echo "Using icon from iconset: $ICON_SOURCE"
    fi

    if [ -z "$ICON_SOURCE" ]; then
        POSSIBLE_ICON_PATHS=(
            "$VAILA_HOME/vaila/images/vaila_ico.png"
            "$VAILA_HOME/vaila/images/vaila_ico_trans.ico"
            "$VAILA_HOME/vaila/images/vaila_logo.png"
            "$VAILA_HOME/docs/images/vaila_ico.png"
            "$VAILA_HOME/docs/images/vaila_logo.png"
            "$PROJECT_DIR/vaila/images/vaila_ico.png"
            "$PROJECT_DIR/docs/images/vaila_ico.png"
        )

        for icon_path in "${POSSIBLE_ICON_PATHS[@]}"; do
            if [ -f "$icon_path" ]; then
                ICON_SOURCE="$icon_path"
                echo "Found icon at: $ICON_SOURCE"
                break
            fi
        done
    fi

    if [ -z "$ICON_SOURCE" ]; then
        ICON_SOURCE="$VAILA_HOME/vaila/images/vaila_ico.png"
        echo "Warning: Icon not found. Using default path: $ICON_SOURCE"
    fi

    ICONS_DIR="$HOME/.local/share/icons"
    PIXMAPS_DIR="$HOME/.local/share/pixmaps"
    mkdir -p "$ICONS_DIR"
    mkdir -p "$PIXMAPS_DIR"

    ICON_NAME="vaila"
    ICON_DEST="$ICONS_DIR/${ICON_NAME}.png"
    ICON_DEST_PIX="$PIXMAPS_DIR/${ICON_NAME}.png"

    if [ -f "$ICON_SOURCE" ]; then
        if [[ "$ICON_SOURCE" == *.png ]]; then
            cp "$ICON_SOURCE" "$ICON_DEST" 2>/dev/null || true
            cp "$ICON_SOURCE" "$ICON_DEST_PIX" 2>/dev/null || true
            echo "Icon copied to: $ICON_DEST and $ICON_DEST_PIX"
        elif [[ "$ICON_SOURCE" == *.ico ]]; then
            if command -v convert &> /dev/null; then
                convert "$ICON_SOURCE" "$ICON_DEST" 2>/dev/null && cp "$ICON_DEST" "$ICON_DEST_PIX" || cp "$ICON_SOURCE" "$ICON_DEST" 2>/dev/null || true
            else
                cp "$ICON_SOURCE" "$ICON_DEST" 2>/dev/null || true
                cp "$ICON_SOURCE" "$ICON_DEST_PIX" 2>/dev/null || true
            fi
        else
            cp "$ICON_SOURCE" "$ICON_DEST" 2>/dev/null || true
            cp "$ICON_SOURCE" "$ICON_DEST_PIX" 2>/dev/null || true
        fi
    fi

    cat <<EOF > "$DESKTOP_ENTRY_PATH"
[Desktop Entry]
Version=1.0
Type=Application
Name=vaila
GenericName=Multimodal Toolbox
Comment=Multimodal Toolbox for Biomechanics and Motion Analysis
Exec=$RUN_SCRIPT
Icon=$ICON_DEST
Terminal=true
Categories=Science;Education;Utility;
Keywords=biomechanics;motion;analysis;multimodal;
StartupNotify=true
StartupWMClass=Vaila
MimeType=
EOF

    echo "Updating desktop database..."
    if command -v update-desktop-database &> /dev/null; then
        update-desktop-database "$HOME/.local/share/applications" 2>/dev/null || true
    fi

    if command -v gtk-update-icon-cache &> /dev/null; then
        echo "Updating icon cache..."
        gtk-update-icon-cache -f -t "$ICONS_DIR" 2>/dev/null || true
    fi

    chmod +x "$DESKTOP_ENTRY_PATH" 2>/dev/null || true

    # System-wide entry for KDE Plasma
    if [ -d "/usr/share/applications" ]; then
        echo "Creating system-wide desktop entry for KDE compatibility..."
        sudo tee "/usr/share/applications/vaila.desktop" > /dev/null <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=vaila
GenericName=Multimodal Toolbox
Comment=Multimodal Toolbox for Biomechanics and Motion Analysis
Exec=$RUN_SCRIPT
Icon=$ICON_DEST
Terminal=true
Categories=Science;Education;Utility;
Keywords=biomechanics;motion;analysis;multimodal;
StartupNotify=true
StartupWMClass=Vaila
MimeType=
EOF
        sudo update-desktop-database 2>/dev/null || true
    fi

    if command -v xfce4-appfinder &> /dev/null; then
        echo "XFCE detected. Refreshing panel..."
        xfce4-panel --restart 2>/dev/null || true
    fi

    if command -v kbuildsycoca5 &> /dev/null; then
        kbuildsycoca5 --noincremental 2>/dev/null || true
    elif command -v kbuildsycoca6 &> /dev/null; then
        kbuildsycoca6 --noincremental 2>/dev/null || true
    fi

    if command -v gtk-update-icon-cache &> /dev/null; then
        gtk-update-icon-cache -f -t "$HOME/.local/share/icons" 2>/dev/null || true
    fi

    if command -v gnome-shell &> /dev/null; then
        dbus-send --type=method_call --dest=org.gnome.Shell /org/gnome/Shell org.gnome.Shell.Eval string:'global.reexec_self()' 2>/dev/null || true
    fi

    echo ""
    echo "Desktop entry created successfully!"
    echo "Location: $DESKTOP_ENTRY_PATH"
    echo "Icon location: $ICON_DEST"
    echo ""
    echo "Note: You may need to log out and log back in, or restart your desktop"
    echo "      environment for the icon to appear in the dock/launcher."
}

setup_ssh() {
    echo ""
    echo "Installing and configuring OpenSSH Server..."
    sudo apt install -y openssh-server || true

    echo "Ensuring SSH service is enabled and running..."
    sudo systemctl enable ssh 2>/dev/null || true
    sudo systemctl start ssh 2>/dev/null || true

    echo "Configuring SSH security settings..."
    sudo sed -i 's/#PermitRootLogin prohibit-password/PermitRootLogin no/' /etc/ssh/sshd_config 2>/dev/null || true
    sudo sed -i 's/#PasswordAuthentication yes/PasswordAuthentication yes/' /etc/ssh/sshd_config 2>/dev/null || true
    sudo systemctl restart ssh 2>/dev/null || true

    echo "Configuring firewall for SSH..."
    if command -v ufw &> /dev/null; then
        sudo ufw allow ssh 2>/dev/null || true
        sudo ufw status 2>/dev/null || true
    fi
}

# ============================================================================
# UV INSTALLATION
# ============================================================================

echo ""
echo "============================================================"
echo "Installing vaila using uv"
echo "============================================================"
echo ""

# Check for missing system dependencies
echo "Verifying system dependencies..."
MISSING_DEPS=()
for pkg in python3 git curl wget ffmpeg rsync pkg-config libcairo2-dev python3-dev build-essential zenity; do
    if ! dpkg -l | grep -q "^ii  $pkg "; then
        MISSING_DEPS+=("$pkg")
    fi
done

if [ ${#MISSING_DEPS[@]} -gt 0 ]; then
    echo "Installing missing system dependencies: ${MISSING_DEPS[*]}"
    sudo apt update
    sudo apt install -y "${MISSING_DEPS[@]}"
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

    if [ -d "$HOME/.local/bin" ] && ! grep -q 'export PATH="$HOME/.local/bin:$PATH"' ~/.bashrc 2>/dev/null; then
        echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
    fi
    if [ -d "$HOME/.cargo/bin" ] && ! grep -q 'export PATH="$HOME/.cargo/bin:$PATH"' ~/.bashrc 2>/dev/null; then
        echo 'export PATH="$HOME/.cargo/bin:$PATH"' >> ~/.bashrc
    fi

    source ~/.bashrc 2>/dev/null || true

    if ! command -v uv &> /dev/null; then
        echo "Error: uv installation failed. Please install manually:"
        echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
        echo "  Or visit: https://docs.astral.sh/uv/getting-started/installation/"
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
# Profile copy (~/vaila, no .git): regenerating the lock is fine.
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

# Select appropriate installation profile and pyproject.toml template
echo ""
echo "============================================================"
echo "Installation Profile & Hardware Configuration"
echo "============================================================"

HAS_NVIDIA_GPU=false
if command -v nvidia-smi &> /dev/null && nvidia-smi &> /dev/null; then
    HAS_NVIDIA_GPU=true
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "NVIDIA GPU")
    echo "Hardware: $GPU_NAME detected."
else
    echo "Hardware: No NVIDIA GPU detected (CPU mode)."
fi

USE_GPU=false
USE_SAM_EXTRA=false
USE_SAPIENS_EXTRA=false
USE_FIFA_EXTRA=false
AUTOMATED_AI_BOOTSTRAP=false

PROFILE_CHOICE=""
if [[ -n "$CLI_PROFILE" ]]; then
    PROFILE_CHOICE="$CLI_PROFILE"
elif [[ "$CLI_YES" == true ]]; then
    PROFILE_CHOICE="full"
else
    echo ""
    echo "Select Installation Profile:"
    if [[ "$HAS_NVIDIA_GPU" == true ]]; then
        echo "  [1] Full Multimodal AI Workstation (CUDA 13.0 + SAM 3 + Sapiens2 + SAM 3D Body + HuggingFace) [RECOMMENDED]"
        echo "  [2] Standard Biomechanics & Motion Analysis (CUDA GPU + YOLO + IMU + MoCap + Force Plates)"
        echo "  [3] Custom / Interactive Component Selection"
        printf "Choose an option [1-3] (default: 1): "
        read -r prof_input
        prof_input=${prof_input:-1}
        case "$prof_input" in
            1) PROFILE_CHOICE="full" ;;
            2) PROFILE_CHOICE="standard" ;;
            3) PROFILE_CHOICE="custom" ;;
            *) PROFILE_CHOICE="full" ;;
        esac
    else
        echo "  [1] Standard Biomechanics & Motion Analysis (CPU - YOLO + IMU + MoCap + Force Plates) [RECOMMENDED]"
        echo "  [2] Full CPU Multimodal Stack (Installs SAM 3 & FIFA extras for cluster/remote prep)"
        echo "  [3] Custom / Interactive Component Selection"
        printf "Choose an option [1-3] (default: 1): "
        read -r prof_input
        prof_input=${prof_input:-1}
        case "$prof_input" in
            1) PROFILE_CHOICE="standard" ;;
            2) PROFILE_CHOICE="full" ;;
            3) PROFILE_CHOICE="custom" ;;
            *) PROFILE_CHOICE="standard" ;;
        esac
    fi
fi

case "$PROFILE_CHOICE" in
    full)
        echo ">> Profile: Full Multimodal AI Workstation"
        if [[ "$HAS_NVIDIA_GPU" == true ]]; then
            USE_GPU=true
            USE_SAM_EXTRA=true
            USE_SAPIENS_EXTRA=true
            USE_FIFA_EXTRA=true
            AUTOMATED_AI_BOOTSTRAP=true
        else
            USE_GPU=false
            USE_SAM_EXTRA=true
            USE_FIFA_EXTRA=true
            USE_SAPIENS_EXTRA=false
            AUTOMATED_AI_BOOTSTRAP=true
        fi
        ;;
    standard)
        echo ">> Profile: Standard Biomechanics & Motion Analysis"
        if [[ "$HAS_NVIDIA_GPU" == true ]]; then
            USE_GPU=true
        else
            USE_GPU=false
        fi
        USE_SAM_EXTRA=false
        USE_SAPIENS_EXTRA=false
        USE_FIFA_EXTRA=false
        AUTOMATED_AI_BOOTSTRAP=false
        ;;
    custom)
        echo ">> Profile: Custom Component Selection"
        if [[ "$HAS_NVIDIA_GPU" == true ]]; then
            echo "NVIDIA GPU detected. Install with GPU support (CUDA 13.0, NVIDIA driver 580 or newer)? [Y/n]"
            read -r gpu_choice
            if [[ "$gpu_choice" != "n" && "$gpu_choice" != "N" ]]; then
                USE_GPU=true
            fi
        fi
        echo "Install optional SAM 3 segmentation stack (extra 'sam', CUDA)? [y/N]"
        read -r sam_choice
        [[ "$sam_choice" =~ ^[Yy]$ ]] && USE_SAM_EXTRA=true
        if [[ "$USE_GPU" == true ]]; then
            echo "Install optional Sapiens2 Pose stack (extra 'sapiens', CUDA)? [y/N]"
            read -r sapiens_choice
            [[ "$sapiens_choice" =~ ^[Yy]$ ]] && USE_SAPIENS_EXTRA=true
            echo "Install optional SAM 3D Body (DINOv3) stack (extra 'fifa', CUDA)? [y/N]"
            read -r fifa_choice
            [[ "$fifa_choice" =~ ^[Yy]$ ]] && USE_FIFA_EXTRA=true
        fi
        AUTOMATED_AI_BOOTSTRAP=false
        ;;
esac

# Choose the PyTorch backend. There is a single portable pyproject.toml for
# every machine and OS: the backend is a uv dependency group ("cpu" by default,
# "cuda" for NVIDIA), so no file is ever swapped and the git tree stays clean.
GROUP_ARGS=()
if [[ "$USE_GPU" == true ]]; then
    GROUP_ARGS=(--no-group cpu --group cuda)
    echo "Using CUDA 13.0 wheels (uv group: cuda)."
else
    echo "Using CPU-only wheels (uv group: cpu)."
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

# Lock + sync:
# - Git clone (portable): use the committed uv.lock via `uv sync --frozen`. The
#   lock already carries the CPU *and* the CUDA resolution, so a GPU machine
#   never has to relock and `git pull` stays clean.
# - Profile copy (no .git): `uv lock --upgrade` then sync (legacy behaviour).
echo ""
LOCK_WAS_REGENERATED=false
if [[ "$IS_GIT_TREE" == true ]]; then
    echo "Using committed uv.lock (portable: CPU and CUDA resolutions in one lock)."
else
    echo "Generating lock file (uv.lock)..."
    uv lock --upgrade
    LOCK_WAS_REGENERATED=true
fi

# Install Cairo dependencies BEFORE uv sync (needed for pycairo compilation)
echo ""
echo "Installing Cairo system dependencies (required for pycairo)..."
sudo apt update
sudo apt install -y libcairo2-dev pkg-config python3-dev build-essential || {
    echo "Warning: Failed to install Cairo dependencies. pycairo may fail to build."
}

# Sync dependencies
echo ""
echo "Installing vaila dependencies with uv..."
echo "This may take a few minutes on first run..."

UV_SYNC_CMD=(uv sync "${GROUP_ARGS[@]}")
if [[ "$IS_GIT_TREE" == true && "$LOCK_WAS_REGENERATED" != true ]]; then
    UV_SYNC_CMD+=(--frozen)
fi
if [[ "$USE_SAM_EXTRA" == true ]]; then
    UV_SYNC_CMD+=(--extra sam)
fi
if [[ "$USE_SAPIENS_EXTRA" == true ]]; then
    UV_SYNC_CMD+=(--extra sapiens)
fi
if [[ "$USE_FIFA_EXTRA" == true ]]; then
    UV_SYNC_CMD+=(--extra fifa)
fi
if ! "${UV_SYNC_CMD[@]}"; then
    if [[ "$IS_GIT_TREE" == true && "$LOCK_WAS_REGENERATED" != true ]]; then
        echo "Frozen sync failed — retrying without --frozen (may update uv.lock)..."
        UV_SYNC_CMD=(uv sync "${GROUP_ARGS[@]}")
        if [[ "$USE_SAM_EXTRA" == true ]]; then
            UV_SYNC_CMD+=(--extra sam)
        fi
        if [[ "$USE_SAPIENS_EXTRA" == true ]]; then
            UV_SYNC_CMD+=(--extra sapiens)
        fi
        if [[ "$USE_FIFA_EXTRA" == true ]]; then
            UV_SYNC_CMD+=(--extra fifa)
        fi
        if "${UV_SYNC_CMD[@]}"; then
            LOCK_WAS_REGENERATED=true
        else
            echo "Error: uv sync failed."
            echo "Retry with CPU-only wheels:  uv sync   (from $VAILA_HOME)"
            echo "Installation failed. Please check the error messages above."
            exit 1
        fi
    else
        echo "Error: uv sync failed."
        echo "Retry with CPU-only wheels:  uv sync   (from $VAILA_HOME)"
        echo "Installation failed. Please check the error messages above."
        exit 1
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
if [[ "$USE_GPU" == true ]]; then
    _persist_rc=""
    case "${SHELL:-}" in
        */zsh)  _persist_rc="$HOME/.zshrc"  ;;
        */bash) _persist_rc="$HOME/.bashrc" ;;
    esac
    if [[ -z "$_persist_rc" ]]; then
        [[ -f "$HOME/.bashrc" ]] && _persist_rc="$HOME/.bashrc" || \
        [[ -f "$HOME/.zshrc"  ]] && _persist_rc="$HOME/.zshrc"
    fi
    if [[ -n "$_persist_rc" ]] && ! grep -q 'export UV_NO_SYNC=1' "$_persist_rc" 2>/dev/null; then
        printf '\n# vailá / uv: prevent bare `uv run` from re-syncing (would replace CUDA wheels with CPU)\nexport UV_NO_SYNC=1\n' >> "$_persist_rc"
        echo "Added 'export UV_NO_SYNC=1' to $_persist_rc (protects future sessions)."
    fi
fi
echo ""
echo "PyTorch, torchvision, ultralytics, and boxmot are installed via uv sync from pyproject.toml."

# Verify + repair CUDA wheel integrity (GPU template only).
# Real bug hit in production: uv sync can report "nothing to do" for an
# nvidia-*-cu12 package whose dist-info is present but whose actual .so
# payload is missing on disk (broken hardlink / interrupted extraction /
# disk full) -- `import torch` then fails with e.g.
# "ImportError: libcusparseLt.so.0: cannot open shared object file",
# invisible to uv's own "already satisfied" bookkeeping.
if [[ "$USE_GPU" == true ]]; then
    echo ""
    echo "Verifying NVIDIA/PyTorch CUDA wheel integrity..."
    BROKEN="$(uv run python bin/verify_cuda_libs.py --quiet 2>/dev/null || true)"
    if [[ -n "$BROKEN" ]]; then
        echo "Warning: corrupted CUDA wheels detected (metadata present, files missing): $(echo "$BROKEN" | tr '\n' ' ')"
        echo "Reinstalling only the broken packages..."
        REPAIR_CMD=(uv sync "${GROUP_ARGS[@]}")
        for pkg in $BROKEN; do REPAIR_CMD+=(--reinstall-package "$pkg"); done
        if [[ "$USE_SAM_EXTRA" == true ]]; then REPAIR_CMD+=(--extra sam); fi
        if [[ "$USE_SAPIENS_EXTRA" == true ]]; then REPAIR_CMD+=(--extra sapiens); fi
        if [[ "$USE_FIFA_EXTRA" == true ]]; then REPAIR_CMD+=(--extra fifa); fi
        "${REPAIR_CMD[@]}"
        STILL_BROKEN="$(uv run python bin/verify_cuda_libs.py --quiet 2>/dev/null || true)"
        if [[ -n "$STILL_BROKEN" ]]; then
            echo "Warning: still broken after reinstall: $(echo "$STILL_BROKEN" | tr '\n' ' ')"
            echo "Check disk space (df -h) and, if the uv cache and .venv are on different"
            echo "filesystems, try: export UV_LINK_MODE=copy   then re-run this installer."
        else
            echo "CUDA wheel integrity repaired."
        fi
    else
        echo "CUDA wheel integrity verified."
    fi
    uv run python -c "import torch; print('torch', torch.__version__, '- CUDA available:', torch.cuda.is_available())" \
        || echo "Warning: torch import still failing after CUDA wheel repair -- see errors above."
fi

# Detect this machine's GPU/VRAM/RAM and save its profile (~/.vaila/gpu_profile.json).
# Read-only detection (nvidia-smi); runs no model and never fails the install.
# Skip with VAILA_SKIP_GPU_PROFILE=1. Never a bare `uv run`: UV_NO_SYNC keeps the CUDA wheels.
if [[ "${VAILA_SKIP_GPU_PROFILE:-0}" != "1" ]]; then
    echo ""
    echo "Detecting GPU and saving the machine profile (~/.vaila/gpu_profile.json)..."
    (cd "$VAILA_HOME" && UV_NO_SYNC=1 uv run --no-sync python -m vaila.gpu_profile detect --write) \
        || echo "GPU profile skipped; vailá will detect your GPU on first run"
fi

# Verify + repair the Sapiens2 editable install.
# Real bug hit in production: `uv sync` (even with --extra sapiens) does not
# know about the local editable checkout at .local/third_party/sapiens2 --
# a plain sync can silently drop it. Re-register it if the checkout exists
# on disk but the package no longer imports (cheap, no network).
if [[ "$USE_SAPIENS_EXTRA" == true ]]; then
    if ! uv run python -c "import sapiens" >/dev/null 2>&1; then
        if [[ -d "$VAILA_HOME/.local/third_party/sapiens2" ]]; then
            echo "Warning: sapiens checkout exists but is not importable -- re-registering editable install..."
            uv pip install -e "$VAILA_HOME/.local/third_party/sapiens2" \
                && echo "sapiens editable install repaired." \
                || echo "Warning: failed to repair sapiens editable install; run: bash bin/setup_sapiens2.sh"
        fi
    fi
fi

# ============================================================================
# AI FOUNDATION MODELS SETUP & VERIFICATION
# ============================================================================

# RIFE (event video interpolation) is optional: it is installed only on request, and its folder
# is yours to choose (--rife-home=DIR), so nothing is placed on a disk you did not pick.
# It is public, needs no HF token, and uses the existing CUDA environment.
if [[ "$USE_GPU" == true && "$CLI_RIFE" == true ]]; then
    echo "Setting up RIFE 4.25 for event video interpolation..."
    RIFE_ARGS=()
    [[ -n "$CLI_RIFE_HOME" ]] && RIFE_ARGS=(--home "$CLI_RIFE_HOME")
    (cd "$VAILA_HOME" && uv run --no-sync python bin/setup_rife.py "${RIFE_ARGS[@]}") || {
        echo "Warning: RIFE setup incomplete. Retry: bash bin/setup_rife.sh [--home DIR] (see Syncvid Help)."
    }
elif [[ "$USE_GPU" == true ]]; then
    echo "RIFE (event equalizer) not installed. To add it on any disk: bash bin/setup_rife.sh --home DIR"
fi

# 1. Hugging Face Authentication
if [[ "$USE_SAM_EXTRA" == true || "$USE_FIFA_EXTRA" == true || "$USE_SAPIENS_EXTRA" == true ]]; then
    echo ""
    echo "============================================================"
    echo "Hugging Face Authentication Check"
    echo "============================================================"
    if uv run python -c "import huggingface_hub; assert huggingface_hub.get_token() is not None" &>/dev/null; then
        echo "✓ Active Hugging Face authentication detected."
    else
        echo "Notice: SAM 3 (facebook/sam3) and SAM 3D Body (facebook/sam-3d-body-dinov3) are gated models."
        echo "To download their weights, please ensure:"
        echo "  1) You have accepted the licenses on Hugging Face:"
        echo "     - https://huggingface.co/facebook/sam3"
        echo "     - https://huggingface.co/facebook/sam-3d-body-dinov3"
        echo "  2) You have created a Read token: https://huggingface.co/settings/tokens"
        echo ""
        if [[ "$AUTOMATED_AI_BOOTSTRAP" == true || "$CLI_YES" != true ]]; then
            read -r -p "Log in to Hugging Face now with 'uv run hf auth login'? [Y/n] " do_hf_login
            if [[ "$do_hf_login" != "n" && "$do_hf_login" != "N" ]]; then
                (cd "$VAILA_HOME" && uv run hf auth login) || {
                    echo "Warning: Hugging Face login not completed. You can run it later via: uv run hf auth login"
                }
            fi
        fi
    fi
fi

# 2. SAM 3 (optional pre-download)
if [[ "$USE_SAM_EXTRA" == true ]]; then
    echo ""
    echo "------------------------------------------------------------"
    echo "SAM 3 Video Segmentation setup"
    echo "------------------------------------------------------------"
    if [[ "$AUTOMATED_AI_BOOTSTRAP" == true ]]; then
        (cd "$VAILA_HOME" && uv run vaila/vaila_sam.py --download-weights) || {
            echo "Note: SAM 3 weights download will be completed on first use or after accepting HF license."
        }
    else
        read -r -p "Pre-download SAM 3 weights now? [y/N] " sam_dl_choice
        if [[ "$sam_dl_choice" =~ ^[Yy]$ ]]; then
            (cd "$VAILA_HOME" && uv run vaila/vaila_sam.py --download-weights) || true
        fi
    fi
fi

# 3. Sapiens2 Pose setup (clone repo + download weights)
if [[ "$USE_SAPIENS_EXTRA" == true ]]; then
    echo ""
    echo "------------------------------------------------------------"
    echo "Sapiens2 Pose setup (Meta 308-keypoint model)"
    echo "------------------------------------------------------------"
    DO_SAPIENS_SETUP=false
    if [[ "$AUTOMATED_AI_BOOTSTRAP" == true ]]; then
        DO_SAPIENS_SETUP=true
    else
        read -r -p "Run 'bash bin/setup_sapiens2.sh' now from $VAILA_HOME? [y/N] " s_choice
        [[ "$s_choice" =~ ^[Yy]$ ]] && DO_SAPIENS_SETUP=true
    fi
    if [[ "$DO_SAPIENS_SETUP" == true ]]; then
        if [[ -x "$VAILA_HOME/bin/setup_sapiens2.sh" ]]; then
            (cd "$VAILA_HOME" && bash bin/setup_sapiens2.sh) || {
                echo "Warning: setup_sapiens2.sh failed or was cancelled. Run manually: bash bin/setup_sapiens2.sh"
            }
        else
            echo "Warning: bin/setup_sapiens2.sh not found."
        fi
    fi
fi

# 4. SAM 3D Body / FIFA setup (clone repo + runtime deps + weights)
if [[ "$USE_FIFA_EXTRA" == true ]]; then
    echo ""
    echo "------------------------------------------------------------"
    echo "SAM 3D Body (DINOv3) setup (markerless 3D mesh & joints)"
    echo "------------------------------------------------------------"
    DO_FIFA_SETUP=false
    if [[ "$AUTOMATED_AI_BOOTSTRAP" == true ]]; then
        DO_FIFA_SETUP=true
    else
        read -r -p "Run 'bash bin/setup_fifa_sam3d.sh' now from $VAILA_HOME? [y/N] " f_choice
        [[ "$f_choice" =~ ^[Yy]$ ]] && DO_FIFA_SETUP=true
    fi
    if [[ "$DO_FIFA_SETUP" == true ]]; then
        if [[ -x "$VAILA_HOME/bin/setup_fifa_sam3d.sh" ]]; then
            (cd "$VAILA_HOME" && bash bin/setup_fifa_sam3d.sh) || {
                echo "Warning: setup_fifa_sam3d.sh failed or was cancelled. Run manually: bash bin/setup_fifa_sam3d.sh"
            }
        else
            echo "Warning: bin/setup_fifa_sam3d.sh not found."
        fi
    fi
fi

# Ensure all editable packages and dependencies remain registered
if [[ -d "$VAILA_HOME/.local/third_party/sapiens2" ]]; then
    uv pip install -e "$VAILA_HOME/.local/third_party/sapiens2" 2>/dev/null || true
fi
if [[ -d "$VAILA_HOME/sam_3d_body" ]]; then
    uv pip install --no-deps \
        mhr yacs omegaconf "antlr4-python3-runtime==4.9.3" roma trimesh braceexpand \
        pytorch-lightning torchmetrics lightning-utilities termcolor 2>/dev/null || true
fi

# Verify pycairo installation
echo ""
echo "Verifying pycairo installation..."
if ! uv pip show pycairo &>/dev/null; then
    echo "pycairo not found. Attempting to install..."
    uv pip install pycairo || {
        echo "Warning: pycairo installation failed. Trying with force-reinstall..."
        uv pip install --force-reinstall --no-cache-dir pycairo || {
            echo "Warning: pycairo installation failed. This may cause issues with the application."
        }
    }
else
    echo "pycairo is already installed."
fi

# Verify environment is properly set up by checking for PIL (Pillow)
echo ""
echo "Verifying environment setup..."
if ! uv run python -c "import PIL; print('PIL OK')" 2>&1 | grep -q "PIL OK"; then
    echo "Warning: Environment verification failed. PIL module not found. Running uv sync again..."
    if ! "${UV_SYNC_CMD[@]}"; then
        echo "Error: Failed to sync dependencies during verification."
        exit 1
    fi
else
    echo "Environment verification successful."
fi

# ============================================================================
# AI & MULTIMODAL VERIFICATION SUMMARY
# ============================================================================
if [[ "$USE_GPU_EXTRA" == true || "$USE_SAM_EXTRA" == true || "$USE_SAPIENS_EXTRA" == true || "$USE_FIFA_EXTRA" == true ]]; then
    echo ""
    echo "=================================================================="
    echo "AI & Multimodal Engines Verification"
    echo "Verificação dos Motores de IA e Multimodal"
    echo "=================================================================="
    uv run python -c "
def status_icon(ok):
    return '[ OK ]' if ok else '[FAIL]'

print('------------------------------------------------------------')
try:
    import torch
    cuda_ok = torch.cuda.is_available()
    dev_name = torch.cuda.get_device_name(0) if cuda_ok else 'CPU only'
    print(f\"{status_icon(cuda_ok)} PyTorch {torch.__version__} (CUDA: {cuda_ok} - {dev_name})\")
except Exception as e:
    print(f\"[FAIL] PyTorch: {e}\")

try:
    import sam3
    print(f\"{status_icon(True)} SAM 3 Video Segmentation\")
except Exception as e:
    print(f\"[SKIP/FAIL] SAM 3: {e}\")

try:
    import sapiens
    print(f\"{status_icon(True)} Sapiens2 Pose (Meta 308-keypoint)\")
except Exception as e:
    print(f\"[SKIP/FAIL] Sapiens2 Pose: {e}\")

try:
    from vaila.sam3dinov3 import ensure_sam3d_ready
    ckpt, _ = ensure_sam3d_ready()
    print(f\"{status_icon(True)} SAM 3D Body / DINOv3 (Model: {ckpt.name})\")
except Exception as e:
    print(f\"[SKIP/FAIL] SAM 3D Body (DINOv3): {e}\")
print('------------------------------------------------------------')
" 2>/dev/null || true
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
cd "$VAILA_HOME"
uv run --no-sync "$VAILA_HOME/vaila.py"
# Keep terminal open after execution
echo
echo "Program finished. Press Enter to close this window..."
read
EOF
    chmod +x "$RUN_SCRIPT"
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
# MAIN EXECUTION
# ============================================================================

setup_ssh
create_desktop_entry

# Ensure correct ownership and permissions
echo "Ensuring correct ownership and permissions for the application..."
chown -R "$USER:$USER" "$VAILA_HOME"
chmod -R u+rwX "$VAILA_HOME"
chmod +x "$RUN_SCRIPT"

# Verify and install x-terminal-emulator if necessary
if ! command -v x-terminal-emulator &> /dev/null; then
    echo "Installing terminal utility..."
    sudo apt install -y x-terminal-emulator || true
fi

echo "=================================================================="
echo "vaila installation completed successfully!"
echo "Instalação do vaila concluída com sucesso!"
echo "=================================================================="
echo ""
if [[ "$IS_GIT_TREE" == true ]]; then
    if [[ "$LOCK_WAS_REGENERATED" == true ]] || ! git -C "$VAILA_HOME" diff --quiet -- uv.lock pyproject.toml 2>/dev/null; then
        echo "NOTE (git pull): local pyproject.toml / uv.lock differ from the repo."
        echo "Both files are portable (CPU and CUDA share one lock), so you can drop"
        echo "the local changes before pulling:"
        echo "  git -C \"$VAILA_HOME\" restore uv.lock pyproject.toml"
        echo "  git -C \"$VAILA_HOME\" pull"
        echo ""
    else
        echo "Git tree kept clean for uv.lock — you can 'git pull' normally."
        echo ""
    fi
fi
echo "If the application doesn't appear in your application menu, try:"
echo "Se o aplicativo não aparecer no menu de aplicações, tente:"
echo "1. Log out and log back in"
echo "   1. Fazer logout e login novamente"
echo "2. Restart your desktop environment"
echo "   2. Reiniciar seu ambiente de desktop"
echo "3. Run the installation script again"
echo "   3. Executar o script de instalação novamente"
echo ""

# ----------------------------------------------------------------------------
# Environment report: what works (CUDA / Metal / CPU, FFmpeg encoders, imports),
# what is missing and the command to fix it. Never fails the install.
# ----------------------------------------------------------------------------
if [[ -x "$VAILA_HOME/.venv/bin/python" && -f "$VAILA_HOME/bin/install_report.py" ]]; then
    "$VAILA_HOME/.venv/bin/python" "$VAILA_HOME/bin/install_report.py" || true
fi
