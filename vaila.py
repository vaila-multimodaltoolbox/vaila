"""
===============================================================================
vaila.py
===============================================================================
Author: Paulo Roberto Pereira Santiago
Email: paulosantiago@usp.br
GitHub: https://github.com/vaila-multimodaltoolbox/vaila
Creation Date: 07 October 2024
Update Date: 23 December 2026
Version: 0.4.19

Example of usage:
vaila                      # venv Python, never re-syncs (keeps CUDA torch)
bash bin/run_vaila.sh      # same, from the checkout


Description:
------------
vailá (Versatile Anarcho Integrated Liberation Ánalysis) is an open-source,
Python-based multimodal toolbox designed to streamline biomechanical data
analysis. It integrates multiple types of biomechanical data (e.g., IMU, motion
capture, markerless tracking, force plates, GNSS/GPS, EMG and more. Use your imagination!) into a unified,
flexible platform for advanced human movement analysis. The software was
developed with a modular architecture to ensure easy expansion, transparency,
and community-driven contributions.

vailá offers batch processing of large datasets, multimodal data analysis,
and cross-platform compatibility (Linux, macOS, Windows). It is developed to
handle complex biomechanical workflows, including kinematic and kinetic data
processing, visualization, and data conversion, as discussed in the associated
paper. The system fosters a collaborative, transparent environment for research,
allowing users to customize and expand the toolbox with new functionalities.

Usage:
------
- Run this script to launch the main graphical user interface (GUI) built with
  Tkinter.
- The GUI offers:
  - **File Management (Frame A)**: Tools for renaming, importing, exporting, and
    manipulating large sets of files.
  - **Multimodal Analysis (Frame B)**: Tools for analyzing biomechanical data
    (e.g., MoCap, IMU, and markerless tracking).
  - **Available Tools (Frame C)**: Data conversion, video/image processing,
    DLT-based 2D/3D reconstructions, and visualization tools.
  - **Open Field Test Analysis (Frame D)**: Tools for analyzing open field test
    data, providing insights into animal behavior and movement patterns.

License:
--------
This program is licensed under the GNU Affero General Public License v3.0.
For more details, visit: https://www.gnu.org/licenses/agpl-3.0.html
Visit the project repository: https://github.com/vaila-multimodaltoolbox
===============================================================================
"""

# Standard library imports
import argparse
import contextlib
import importlib.util
import os
import platform
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile

# Third-party imports
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import (
    Button,
    Label,
    Radiobutton,
    Toplevel,
    messagebox,
    ttk,
)

from PIL import Image, ImageTk
from rich import print


def _sam3_install_instructions() -> str:
    """SAM 3 setup text shared by terminal output and GUI error dialogs."""
    return (
        "SAM 3 is not installed.\n\n"
        "Install the optional stack, then restart vailá:\n"
        "  uv sync --extra sam\n\n"
        "NVIDIA CUDA workstation:\n"
        "  bash bin/setup_pyproject.sh --target=cuda --extras=sam --yes\n"
        "  uv sync --no-group cpu --group cuda --extra sam\n\n"
        "Windows NVIDIA CUDA workstation:\n"
        "  pwsh bin/setup_pyproject.ps1 -Target cuda -Extras sam -Yes\n\n"
        "After install, accept the gated Hugging Face model and authenticate:\n"
        "  uv run --no-sync hf auth login\n"
        "  uv run --no-sync vaila/vaila_sam.py --download-weights\n\n"
        "CLI help / examples:\n"
        "  uv run --no-sync vaila/vaila_sam.py --open-help\n"
        "  uv run --no-sync vaila/vaila_sam.py --print-examples\n\n"
        "Runtime note: SAM 3 video requires NVIDIA CUDA. CPU, macOS Metal/MPS, AMD and "
        "Intel GPUs are not supported for this integration.\n"
        "VRAM: RTX 4090 (24 GiB) measured; RTX 3090 and RTX 5090 supported, not yet "
        "measured; 8 GiB laptops run in small chunks (to be validated). RTX 50xx needs "
        "driver 580+ and the `cuda` group (CUDA 13.0).\n"
        "See vaila/help/gpu_guide.md (GPU support matrix).\n"
        "See also: AGENTS.md - Hybrid CPU vs NVIDIA workstation."
    )


def _print_sam3_install_instructions() -> None:
    print("\n" + "=" * 72, file=sys.stderr)
    print(_sam3_install_instructions(), file=sys.stderr)
    print("=" * 72 + "\n", file=sys.stderr)


def _sapiens_install_instructions() -> str:
    """Sapiens2 setup text shared by terminal output and GUI error dialogs."""
    return (
        "Sapiens2 Pose is not installed.\n\n"
        "Install the optional stack, then run the bootstrap:\n"
        "  uv sync --extra sapiens\n"
        "  bash bin/setup_sapiens2.sh\n\n"
        "NVIDIA CUDA workstation (recommended):\n"
        "  bash bin/setup_pyproject.sh --target=cuda --extras=sam,sapiens --yes\n"
        "  bash bin/setup_sapiens2.sh\n\n"
        "Weights download (inside bootstrap):\n"
        "  pose: facebook/sapiens2-pose-1b\n"
        "  detector: facebook/detr-resnet-101-dc5\n\n"
        "CLI help / quick test:\n"
        "  uv run --no-sync vaila/vaila_sapiens.py --open-help\n"
        "  uv run --no-sync vaila/vaila_sapiens.py -i tests/markerless_2d_analysis/ -o /tmp/out --dry-run\n\n"
        "Runtime note: Sapiens2 Pose requires NVIDIA CUDA. Default model is 1B (measured on "
        "RTX 4090 24 GiB; RTX 3090 and RTX 5090 expected to fit; not measured on 8 GiB, use "
        "--model 0.4b or 0.8b there). See vaila/help/gpu_guide.md.\n"
        "License: Sapiens2 uses Meta's Sapiens2 License (not AGPL). See vaila/help/vaila_sapiens.md."
    )


def _print_sapiens_install_instructions() -> None:
    print("\n" + "=" * 72, file=sys.stderr)
    print(_sapiens_install_instructions(), file=sys.stderr)
    print("=" * 72 + "\n", file=sys.stderr)


def _vaila_project_root() -> Path:
    """Directory containing pyproject.toml (repo root or install tree)."""
    script_dir = Path(__file__).resolve().parent
    if script_dir.name == "vaila" and (script_dir.parent / "pyproject.toml").exists():
        return script_dir.parent
    cwd = Path.cwd()
    if (cwd / "pyproject.toml").exists():
        return cwd
    if (script_dir / "pyproject.toml").exists():
        return script_dir
    return cwd


def _write_vaila_shell_launcher(project_root: Path) -> Path:
    """Write a small script that cd's to the project and activates .venv."""
    if platform.system() == "Windows":
        activate = project_root / ".venv" / "Scripts" / "Activate.ps1"
        root_ps = str(project_root).replace("'", "''")
        lines = [f"Set-Location -LiteralPath '{root_ps}'"]
        if activate.is_file():
            activate_ps = str(activate).replace("'", "''")
            lines.append(f"& '{activate_ps}'")
            lines.append(
                "Write-Host '==================================================' -ForegroundColor Green"
            )
            lines.append(
                "Write-Host 'vailá virtual environment active (.venv)' -ForegroundColor Green"
            )
            lines.append(
                "Write-Host 'To start interactive calculations, run: ipython' -ForegroundColor Cyan"
            )
            lines.append(
                "Write-Host '==================================================' -ForegroundColor Green"
            )
        else:
            lines.append("Write-Host 'No .venv found. Run: uv sync'")
        fd, path = tempfile.mkstemp(suffix=".ps1", text=True)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("\r\n".join(lines) + "\r\n")
        return Path(path)

    activate = project_root / ".venv" / "bin" / "activate"
    root_q = shlex.quote(str(project_root))
    lines = [
        "#!/usr/bin/env bash",
        f"cd {root_q} || exit 1",
    ]
    if activate.is_file():
        lines.append("source .venv/bin/activate")
        lines.append("echo '=================================================='")
        lines.append("echo 'vailá virtual environment active (.venv)'")
        lines.append("echo 'To start interactive calculations, run: ipython'")
        lines.append("echo '=================================================='")
    else:
        lines.append('echo "No .venv found. Run: uv sync"')
    lines.append('exec "${SHELL:-bash}"')
    fd, path = tempfile.mkstemp(suffix=".sh", text=True)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    os.chmod(path, 0o755)
    return Path(path)


def _launch_system_terminal(script_path: Path) -> bool:
    """Open the OS default terminal running ``script_path`` (.sh or .ps1)."""
    if platform.system() == "Windows":
        for shell, args in (
            ("pwsh", ["-NoExit", "-File", str(script_path)]),
            ("powershell", ["-NoExit", "-File", str(script_path)]),
        ):
            if shutil.which(shell):
                try:
                    subprocess.Popen([shell, *args])
                    return True
                except OSError:
                    continue
        return False

    if platform.system() == "Darwin":
        try:
            subprocess.Popen(["open", "-a", "Terminal", str(script_path)])
            return True
        except OSError:
            return False

    script = str(script_path)
    terminals = [
        ("gnome-terminal", ["--", "bash", script]),
        ("konsole", ["-e", "bash", script]),
        ("xfce4-terminal", ["-e", f"bash {shlex.quote(script)}"]),
        ("x-terminal-emulator", ["-e", f"bash {shlex.quote(script)}"]),
        ("xterm", ["-hold", "-e", "bash", script]),
    ]
    for name, args in terminals:
        if shutil.which(name):
            try:
                subprocess.Popen([name, *args], start_new_session=True)
                return True
            except OSError:
                continue
    return False


# Add the vaila directory to Python path to ensure modules can be found
# This is especially important when vaila is installed and not run from the source directory
vaila_dir = os.path.dirname(os.path.abspath(__file__))
if vaila_dir not in sys.path:
    sys.path.insert(0, vaila_dir)


def run_vaila_module(module_name, script_path=None, *, extra_py_flags=()):
    """
    Helper function to run vaila modules with proper path configuration.

    Args:
        module_name (str): The module name to run (e.g., "vaila.markerless_2d_analysis")
        script_path (str, optional): Alternative script path if module import fails
        extra_py_flags: Extra flags after ``sys.executable`` (e.g. ``("-u",)`` for unbuffered SAM subprocess logs)
    """

    def _activate_pid_macos(pid):
        if platform.system() == "Darwin" and pid:
            try:
                cmd = f"sleep 0.5 && osascript -e 'tell application \"System Events\" to set frontmost of the first process whose unix id is {pid} to true'"
                subprocess.Popen(
                    cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
            except Exception:
                pass

    # If script_path is provided, try to run it directly first (avoids __init__.py import issues)
    if script_path:
        try:
            full_script_path = os.path.join(vaila_dir, "vaila", script_path)
            if not os.path.exists(full_script_path):
                # Try without vaila prefix
                full_script_path = os.path.join(vaila_dir, script_path)
            if os.path.exists(full_script_path):
                print(f"Running script directly: {full_script_path}")
                proc = subprocess.Popen(
                    [sys.executable, *extra_py_flags, full_script_path],
                    cwd=vaila_dir,
                    env={**os.environ, "PYTHONPATH": vaila_dir},
                )
                _activate_pid_macos(proc.pid)
                return
            else:
                print(f"Warning: Script path not found: {full_script_path}")
        except Exception as e:
            print(f"Error running script directly: {e}")
            # Fall through to try module import
    try:
        # Try to run the module directly (will import __init__.py)
        print(f"Running module: {module_name}")
        proc = subprocess.Popen(
            [sys.executable, *extra_py_flags, "-m", module_name],
            cwd=vaila_dir,
            env={**os.environ, "PYTHONPATH": vaila_dir},
        )
        _activate_pid_macos(proc.pid)
    except Exception as e:
        print(f"Error launching {module_name}: {e}")
        if script_path:
            # Fallback: try to run the script file directly
            try:
                full_script_path = os.path.join(vaila_dir, "vaila", script_path)
                if not os.path.exists(full_script_path):
                    full_script_path = os.path.join(vaila_dir, script_path)
                proc = subprocess.Popen(
                    [sys.executable, *extra_py_flags, full_script_path],
                    cwd=vaila_dir,
                    env={**os.environ, "PYTHONPATH": vaila_dir},
                )
                _activate_pid_macos(proc.pid)
            except Exception as e2:
                print(f"Fallback also failed: {e2}")
                import traceback

                traceback.print_exc()
                messagebox.showerror("Error", f"Could not launch {module_name}:\n{e}\n\n{e2}")
        else:
            import traceback

            traceback.print_exc()
            messagebox.showerror("Error", f"Could not launch {module_name}: {e}")


def _print_chooser_launch(
    chooser: str, tool: str, launch_cli: str, *, note: str | None = None
) -> None:
    """Print launcher CLI mirror when a chooser-dialog button is pressed.

    Shared by the Markerless 2D and Markerless 3D choosers (each a "joker"
    that absorbs several sub-tools), so ``chooser`` names the parent button.
    """
    print("\n" + "=" * 60)
    print(f"{chooser} → {tool}")
    print(">> Equivalent launch CLI (copy/paste):")
    print(f">>   {launch_cli}")
    if note:
        print(f">>   {note}")
    print(">> Full run command prints in the tool terminal after you click Run.")
    print("=" * 60 + "\n")


# Conditionally import platform-specific functionality
# Define a global variable to track if AppKit is available
# This is used to set the application name in the dock for macOS
APPKIT_AVAILABLE = False
if platform.system() == "Darwin":  # macOS
    try:
        import AppKit  # macOS only ignore this line in other OS  # type: ignore

        APPKIT_AVAILABLE = True
    except ImportError:
        # Silently continue if AppKit is not available
        print("AppKit not available. Application name in dock might not be set correctly.")
        pass

text = r"""
    vailá - 23.Dec.2026 v0.4.19 (Python 3.12.16)
                                             o
                                _,  o |\  _,/
                          |  |_/ |  | |/ / |
                           \/  \/|_/|/|_/\/|_/
##########################################################################
Mocap fullbody_c3d           Markerless_3D      Markerless_2D_MP and YOLO
                  \                |                /
                   v               v               v
   CUBE2D  --> +---------------------------------------+ <-- Vector Coding
   IMU_csv --> |                                       | <-- Cluster_csv
Open Field --> |       vailá - multimodal toolbox      | <-- Force Plate
 StartBlock -->|                                       | <-- GRF Analysis
 etc, etc. --> +---------------------------------------+ <-- etc, etc, etc.
                                 |
                                 V
        +---------------------------------------------------+
        | Processed Data, Figures and Reports etc, etc, etc.|
        +---------------------------------------------------+

============================ File Manager (Frame A) ========================
A_r1_c1 - Rename          A_r1_c2 - Import           A_r1_c3 - Export
A_r1_c4 - Copy            A_r1_c5 - Move             A_r1_c6 - Remove
A_r1_c7 - Tree            A_r1_c8 - Find             A_r1_c9 - Transfer

========================== Multimodal Analysis (Frame B) ===================
B1_r1_c1 - IMU                    B1_r1_c2 - Motion Capture Cluster
B1_r1_c3 - Motion Capture Full Body
B1_r1_c4 - Markerless 2D (joker: MediaPipe (CPU/GPU), Advanced, YOLOv26, Yolo+Markerless_MP,
            YOLOv26 Tracker/Pose/Seg/Train, SAM 3, Sapiens2, SAM3+Sapiens2 [+Visualize ID],
            Markerless Hands, MP Angles, Face Mesh, Crop Face, Markerless Live)
B1_r1_c5 - Markerless 3D (joker: SAM3+DINOv3 3D [+Visualize ID], SAM4Dcap Twin -> OpenSim, YOLO26 Depth 3D)

B2_r2_c1 - Vector Coding  B2_r2_c2 - EMG             B2_r2_c3 - Force Plate
B2_r2_c4 - GNSS/GPS       B2_r2_c5 - MEG/EEG

B3_r3_c1 - HR/ECG         B3_r3_c2 - vailá
B3_r3_c3 - Vertical Jump
B3_r3_c4 - Cube2D         B3_r3_c5 - Animal Open Field

B4_r4_c1 - vailá          B4_r4_c2 - ML Walkway      B4_r4_c3 - vailá
B4_r4_c4 - vailá          B4_r4_c5 - vailá

B5_r5_c1 - Ultrasound     B5_r5_c2 - Brainstorm      B5_r5_c3 - vailá
B5_r5_c4 - Start Block    B5_r5_c5 - vailá

B5_r6_c1 - Sprint         B5_r6_c2 - vailá           B5_r6_c3 - tugturn
B5_r6_c4 - Soccer Tools (joker: Field KPs AI, Soccer-Field Calib,
            FIFA cams→DLT, FIFA Dataset Builder, VEK ElasticKick,
            FIFA: merge manual labels, Scout, Pynalty, FreeKiki)
B5_r6_c5 - Deadlift

B6_r7_c1 - vailá          B6_r7_c2 - vailá           B6_r7_c3 - Treadmill LC
B6_r7_c4 - Anthropometry  B6_r7_c5 - vailá

============================== Tools Available (Frame C) ===================
-> C_A: Data Files
C_A_r1_c1 - Edit CSV/C3D  C_A_r1_c2 - C3D <--> CSV   C_A_r1_c3 - Smooth & Filter
C_A_r2_c1 - DLT/REC 2D-3D (joker: Make DLT2D/DLT3D, Rec2D/Rec3D 1DLT + MultiDLT)
C_A_r2_c2 - C3D Metadata  C_A_r2_c3 - Sync Multi-Rate
C_A_r3_c1 - Chessboard Calib (multi-camera chessboard -> .dlt3d)
C_A_r3_c2 - vailá         C_A_r3_c3 - vailá
C_A_r4_c1 - ReID Marker   C_A_r4_c2 - Sapiens2_3D  C_A_r4_c3 - vailá
C_A_r5_c1 - vailá         C_A_r5_c2 - vailá          C_A_r5_c3 - vailá

-> C_B: Video and Image
C_B_r1_c1 - Video<-->PNG  C_B_r1_c2 - Planar Geo     C_B_r1_c3 - Draw Box
C_B_r2_c1 - Compress Video C_B_r2_c2 - Video Stabilizer C_B_r2_c3 - Make Sync file
C_B_r3_c1 - GetPixelCoord C_B_r3_c2 - Metadata info  C_B_r3_c3 - Merge|Split Video
C_B_r4_c1 - Distort Video/data C_B_r4_c2 - Cut Video  C_B_r4_c3 - Resize Video
C_B_r5_c1 - YT Downloader C_B_r5_c2 - Insert Audio   C_B_r5_c3 - rm Dup PNG

-> C_C: Visualization
C_C_r1_c1 - Show C3D      C_C_r1_c2 - Show CSV 3D    C_C_r2_c1 - Plot 2D
C_C_r2_c2 - Plot 3D       C_C_r3_c1 - Draw Sports    C_C_r3_c2 - Stroboscopic
C_C_r4_c1 - Animation Blender                        C_C_r4_c2 - vailá
C_C_r5_c1 - vailá         C_C_r5_c2 - vailá          C_C_r5_c3 - vailá

Type 'h' for help or 'exit' to quit.

Use the button 'imagination!' to open a terminal with the vailá virtual environment active.
"""

print(text)


def open_folder_cross_platform(path):
    if platform.system() == "Windows":
        os.startfile(path)  # type: ignore
    elif platform.system() == "Darwin":
        subprocess.Popen(["open", path])
    else:  # Linux
        # Try different file managers for Linux
        try:
            subprocess.Popen(["dolphin", path])  # KDE file manager first
        except FileNotFoundError:
            try:
                subprocess.Popen(["nautilus", path])  # GNOME file manager
            except FileNotFoundError:
                try:
                    subprocess.Popen(["thunar", path])  # XFCE file manager
                except FileNotFoundError:
                    try:
                        subprocess.Popen(["xdg-open", path])  # fallback to xdg-open
                    except FileNotFoundError:
                        print(f"Could not open folder: {path}")


class Vaila(tk.Tk):
    def __init__(self, *, gui: bool = True):
        """
        Initializes the Vaila application.

        - Sets the window title, geometry, button dimensions, and font size based on the operating system.
        - Configures the window icon based on the operating system.
        - For macOS, sets the application name in the dock if AppKit is available.
        - Creates the widgets for the application when ``gui`` is True.

        """
        super().__init__(className="vaila")
        self.title("vailá - 23.Dec.2026 v0.4.19 (Python 3.12.16)")
        self._main_canvas: tk.Canvas | None = None
        self._scrollable_frame: tk.Frame | None = None
        self._canvas_window_id: int | None = None

        # wm class is set via className above, which results in class "Vaila"
        # This is needed for proper icon association in Linux docks/taskbars

        # Adjust dimensions and layout based on the operating system
        self.set_dimensions_based_on_os()

        self.resizable(True, True)

        # Configure the window icon based on the operating system
        icon_path_ico = os.path.join(os.path.dirname(__file__), "vaila", "images", "vaila.ico")
        icon_path_png = os.path.join(
            os.path.dirname(__file__), "vaila", "images", "vaila_ico_mac.png"
        )

        if platform.system() == "Windows":
            self.iconbitmap(icon_path_ico)  # Set .ico file for Windows
        else:
            # Set .png icon for macOS and Linux
            try:
                icon = tk.PhotoImage(file=icon_path_png)
                self.iconphoto(True, icon)
            except Exception as e:
                print(f"Could not set icon: {e}")

        # For macOS, set the application name in the dock if AppKit is available
        if platform.system() == "Darwin" and APPKIT_AVAILABLE:  # macOS with AppKit
            try:
                AppKit.NSBundle.mainBundle().infoDictionary()["CFBundleName"] = "vailá"
            except Exception as e:
                print(f"Could not set application name: {e}")

        if gui:
            self.create_widgets()
            # Non-blocking: checks GitHub main in a background thread on EVERY start
            # (force=True, no 20 h wait: like the Claude Code CLI), never raises, and
            # prints one status line in the terminal. Lets users know a newer version is
            # up before they hit a bug already fixed on main.
            self.after(2000, lambda: self._start_update_check(force=True, manual=False))
        else:
            self.withdraw()

    def set_dimensions_based_on_os(self):
        """
        Adjusts the window dimensions, button width, and font size based on the operating system.
        """
        if platform.system() == "Darwin":  # macOS
            self.geometry("1280x800")  # Adjusted window for macOS laptop screens
            self.button_width = 10  # Wider buttons for better layout
            self.font_size = 11  # Standard font size
        elif platform.system() == "Windows":  # Windows
            self.geometry("1024x920")  # Compact horizontal size for Windows
            self.button_width = 13  # Narrower buttons for reduced width
            self.font_size = 11  # Standard font size
        elif platform.system() == "Linux":  # Linux
            self.geometry("1300x920")  # Similar to macOS dimensions for Linux
            self.button_width = 15  # Wider buttons
            self.font_size = 11  # Standard font size
        else:  # Default for other systems
            self.geometry("1024x920")  # Default dimensions
            self.button_width = 15  # Default button width
            self.font_size = 11  # Default font size

    def _setup_canvas_scrolling(self, canvas: tk.Canvas, scrollable_frame: tk.Frame) -> None:
        """Mouse wheel, touchpad, and middle-button drag scrolling on the main canvas."""
        self._main_canvas = canvas
        self._scrollable_frame = scrollable_frame

        def _canvas_pointer_xy(event: tk.Event) -> tuple[int, int]:
            return (
                int(event.x_root - canvas.winfo_rootx()),
                int(event.y_root - canvas.winfo_rooty()),
            )

        def _scroll_units(direction: int) -> None:
            canvas.yview_scroll(direction, "units")

        def _on_mousewheel(event: tk.Event) -> str | None:
            if platform.system() == "Darwin":
                delta = -1 if event.delta > 0 else 1
            else:
                delta = int(-1 * (event.delta / 120)) if event.delta else 0
                if delta == 0:
                    delta = -1 if event.delta > 0 else 1
            _scroll_units(delta)
            return "break"

        def _on_linux_wheel_up(_event: tk.Event) -> str | None:
            _scroll_units(-1)
            return "break"

        def _on_linux_wheel_down(_event: tk.Event) -> str | None:
            _scroll_units(1)
            return "break"

        def _on_middle_press(event: tk.Event) -> str | None:
            cx, cy = _canvas_pointer_xy(event)
            canvas.scan_mark(cx, cy)
            return "break"

        def _on_middle_drag(event: tk.Event) -> str | None:
            cx, cy = _canvas_pointer_xy(event)
            canvas.scan_dragto(cx, cy, gain=1)
            return "break"

        def _bind_scroll_recursive(widget: tk.Misc) -> None:
            widget.bind("<MouseWheel>", _on_mousewheel, add="+")
            widget.bind("<Button-4>", _on_linux_wheel_up, add="+")
            widget.bind("<Button-5>", _on_linux_wheel_down, add="+")
            widget.bind("<ButtonPress-2>", _on_middle_press, add="+")
            widget.bind("<B2-Motion>", _on_middle_drag, add="+")
            for child in widget.winfo_children():
                _bind_scroll_recursive(child)

        _bind_scroll_recursive(canvas)

        def _sync_canvas_width(event: tk.Event) -> None:
            if self._canvas_window_id is not None:
                canvas.itemconfigure(self._canvas_window_id, width=event.width)

        canvas.bind("<Configure>", _sync_canvas_width, add="+")

    def _scroll_widget_into_view(self, widget: tk.Widget) -> None:
        canvas = self._main_canvas
        frame = self._scrollable_frame
        if canvas is None or frame is None:
            return
        widget.update_idletasks()
        widget_y = widget.winfo_rooty() - frame.winfo_rooty()
        widget_h = widget.winfo_height()
        total_h = max(frame.winfo_height(), 1)
        top_frac = widget_y / total_h
        bottom_frac = (widget_y + widget_h) / total_h
        first, last = canvas.yview()
        visible = last - first
        if top_frac < first:
            canvas.yview_moveto(max(0.0, top_frac))
        elif bottom_frac > last:
            canvas.yview_moveto(max(0.0, bottom_frac - visible))

    def _setup_focusable_buttons(self, root_widget: tk.Misc) -> None:
        """Tab order + auto-scroll when a button receives keyboard focus."""

        def _walk(widget: tk.Misc) -> None:
            for child in widget.winfo_children():
                if isinstance(child, tk.Button):
                    child.configure(takefocus=1)
                    child.bind(
                        "<FocusIn>",
                        lambda e, w=child: self._on_action_button_focus(w),
                        add="+",
                    )
                _walk(child)

        _walk(root_widget)

    def _on_action_button_focus(self, widget: tk.Widget) -> None:
        self._scroll_widget_into_view(widget)

    def create_widgets(self):
        """
        Creates the widgets of the application.
        """
        button_width = self.button_width  # Use the adjusted button width
        font = ("default", self.font_size)  # Use the length-adjusted font

        # Header with program name and description
        header_frame = tk.Frame(self)
        header_frame.pack(pady=10)

        # Load and place the image
        image_path_preto = os.path.join(
            os.path.dirname(__file__), "vaila", "images", "vaila_logo.png"
        )
        preto_image = Image.open(image_path_preto)

        # Resize the image in the most compatible way
        preto_image = preto_image.resize((87, 87))  # Use default filter

        # Create and keep a reference to the PhotoImage
        preto_photo = ImageTk.PhotoImage(preto_image)

        # Create the label with the image
        preto_label = tk.Label(header_frame, image=preto_photo)
        self._preto_photo = preto_photo  # Store as instance attribute to prevent garbage collection
        preto_label.pack(side="left", padx=10)

        # Label clickable 'vailá'
        vaila_click = tk.Label(
            header_frame,
            text="vailá",
            font=("default", self.font_size, "italic"),
            fg="blue",
            cursor="hand2",
        )
        vaila_click.pack(side="left")
        # When clicked, open the execution directory
        vaila_click.bind(
            "<Button-1>",
            lambda e: open_folder_cross_platform(os.getcwd()),
        )

        # Static label restante
        toolbox_label = tk.Label(
            header_frame,
            text=" - Multimodal Toolbox",
            font=font,
            anchor="center",
        )
        toolbox_label.pack(side="left")

        # Subheader with hyperlink for "vailá"
        subheader_frame = tk.Frame(self)
        subheader_frame.pack(pady=5)

        subheader_label1 = tk.Label(
            subheader_frame,
            text="Versatile Anarcho Integrated Liberation Ánalysis in Multimodal Toolbox",
            font=font,  # Correct font adjustment
            anchor="center",
        )
        subheader_label1.pack()

        subheader_label2_frame = tk.Frame(subheader_frame)
        subheader_label2_frame.pack()

        vaila_link = tk.Label(
            subheader_label2_frame,
            text="vailá",
            font=("default", self.font_size, "italic"),
            fg="blue",
            cursor="hand2",
        )
        vaila_link.pack(side="left")
        vaila_link.bind("<Button-1>", lambda e: self.open_link())

        # Keep the button imagination in mind
        unleash_label1 = tk.Label(
            subheader_label2_frame,
            text=" and unleash your ",
            font=font,
            anchor="center",
        )
        unleash_label1.pack(side="left")

        unleash_button = tk.Button(
            subheader_label2_frame,
            text="imagination!",
            font=font,
            command=self.open_terminal_shell,
        )
        unleash_button.pack(side="left")

        # Create a canvas to add scrollbar
        canvas = tk.Canvas(self)

        # Create scrollbars
        v_scrollbar = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        h_scrollbar = ttk.Scrollbar(self, orient="horizontal", command=canvas.xview)

        # Pack scrollbars and canvas
        # Pack horizontal scrollbar at the bottom first
        h_scrollbar.pack(side=tk.BOTTOM, fill="x")
        # Pack vertical scrollbar at the right
        v_scrollbar.pack(side=tk.RIGHT, fill="y")
        # Pack canvas to fill the rest
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Configure canvas
        canvas.configure(yscrollcommand=v_scrollbar.set, xscrollcommand=h_scrollbar.set)

        # Create a frame inside the canvas to hold all content
        scrollable_frame = tk.Frame(canvas)
        scrollable_frame.bind(
            "<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        # Add the scrollable frame to the canvas
        self._canvas_window_id = canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")

        """
            A - File Manager Avaliable:
            - Rename
            - Import
            - Export
            - Copy
            - Move
            - Remove
            - Tree
            - Find
            - Transfer
        """
        # A - File Manager Block FRAME
        file_manager_frame = tk.LabelFrame(
            scrollable_frame,
            text="File Manager",
            padx=5,
            pady=5,
            font=("default", 17),
            labelanchor="n",
        )

        file_manager_frame.pack(pady=10, fill="x")
        file_manager_btn_frame = tk.Frame(file_manager_frame)
        file_manager_btn_frame.pack(pady=5)

        ## VVVVVVVVVV File Manager Buttons VVVVVVVVV
        # A_r1_c1 - File Manager Button: Rename
        rename_btn = tk.Button(
            file_manager_btn_frame,
            text="Rename",
            command=self.rename_files,
            width=button_width,
        )

        # A_r1_c2 - File Manager Button: Import
        import_btn = tk.Button(
            file_manager_btn_frame,
            text="Import",
            command=self.import_file,
            width=button_width,
        )

        # A_r1_c3 - File Manager Button: Export
        export_btn = tk.Button(
            file_manager_btn_frame,
            text="Export",
            command=self.export_file,
            width=button_width,
        )

        # A_r1_c4 - File Manager Button: Copy
        copy_btn = tk.Button(
            file_manager_btn_frame,
            text="Copy",
            command=self.copy_file,
            width=button_width,
        )

        # A_r1_c5 - File Manager Button: Move
        move_btn = tk.Button(
            file_manager_btn_frame,
            text="Move",
            command=self.move_file,
            width=button_width,
        )

        # A_r1_c6 - File Manager Button: Remove
        remove_btn = tk.Button(
            file_manager_btn_frame,
            text="Remove",
            command=self.remove_file,
            width=button_width,
        )

        # A_r1_c7 - File Manager Button: Tree
        tree_btn = tk.Button(
            file_manager_btn_frame,
            text="Tree",
            command=self.tree_file,
            width=button_width,
        )

        # A_r1_c8 - File Manager Button: Find
        find_btn = tk.Button(
            file_manager_btn_frame,
            text="Find",
            command=self.find_file,
            width=button_width,
        )

        # A_r1_c9 - File Manager Button: Transfer
        transfer_btn = tk.Button(
            file_manager_btn_frame,
            text="Transfer",
            command=self.transfer_file,
            width=button_width,
        )
        ## VVVVVVVVVV FILE MANAGER BUTTON VVVVVVVVV
        rename_btn.pack(side="left", padx=2, pady=2)
        import_btn.pack(side="left", padx=2, pady=2)
        export_btn.pack(side="left", padx=2, pady=2)
        copy_btn.pack(side="left", padx=2, pady=2)
        move_btn.pack(side="left", padx=2, pady=2)
        remove_btn.pack(side="left", padx=2, pady=2)
        tree_btn.pack(side="left", padx=2, pady=2)
        find_btn.pack(side="left", padx=2, pady=2)
        transfer_btn.pack(side="left", padx=2, pady=2)

        """
            B - Multimodal Analysis Available:
            B1:
            - IMU
            - Motion Capture Cluster
            - Motion Capture Full Body
            - Markerless 2D
            - Markerless 3D
            B2:
            - Vector Coding
            - EMG
            - Force Plate
            - GNSS/GPS
            - MEG/EEG
            B3:
            - HR/ECG
            - Markerless_MP_Yolo
            - vailá_and_jump
            - Cube2D
            - Animal Open Field
            B4:
            - Tracker
            - ML Walkway
            - Markerless Hands
            - MP Angles
            - Markerless Live
            B5:
            - Ultrasound
            - Brainstorm
            - vailá (placeholder)
            - Start Block
            - vailá (placeholder)
            B6:
            - Sprint
            - vailá (placeholder)
            - tugturn
            - Soccer Tools (coringa: Field KPs AI, Soccer-Field Calib,
              FIFA cams→DLT, FIFA Dataset Builder, VEK ElasticKick,
              FIFA: merge manual labels, Scout, Pynalty, FreeKiki)
            - Deadlift
            B6_r7:
            - Treadmill LC (col 3)
            - Anthropometry (col 4: 3-4 photos -> measurements + body composition)
            - vailá (×3 placeholders)
        """
        # B - Multimodal Analysis FRAME
        analysis_frame = tk.LabelFrame(
            scrollable_frame,
            text="Multimodal Analysis",
            padx=5,
            pady=5,
            font=("default", 17),
            labelanchor="n",
        )
        analysis_frame.pack(pady=10, fill="x")

        # Define row4_frame before using it
        row4_frame = tk.Frame(analysis_frame)
        row4_frame.pack(fill="x")

        # Create row5_frame
        row5_frame = tk.Frame(analysis_frame)
        row5_frame.pack(fill="x")

        # VVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVV
        ## Insert the buttons for each Multimodal Toolbox Analysis
        # Buttons for each Multimodal Toolbox Analysis
        # B - Multimodal Analysis Buttons
        # B1_r1_c1 - IMU
        row1_frame = tk.Frame(analysis_frame)
        row1_frame.pack(fill="x")
        imu_analysis_btn = tk.Button(
            row1_frame, text="IMU", width=button_width, command=self.imu_analysis
        )

        # B1_r1_c2 - Motion Capture Cluster
        cluster_analysis_btn = tk.Button(
            row1_frame,
            text="Motion Capture Cluster",
            width=button_width,
            command=self.cluster_analysis,
        )

        # B1_r1_c3 - Motion Capture Full Body
        mocap_analysis_btn = tk.Button(
            row1_frame,
            text="Motion Capture Full Body",
            width=button_width,
            command=self.mocap_analysis,
        )

        # B1_r1_c4 - Markerless 2D
        markerless_2d_analysis_btn = tk.Button(
            row1_frame,
            text="Markerless 2D",
            width=button_width,
            command=self.markerless_2d_analysis,
        )

        # B1_r1_c5 - Markerless 3D
        markerless_3d_analysis_btn = tk.Button(
            row1_frame,
            text="Markerless 3D",
            width=button_width,
            command=self.markerless_3d_analysis,
        )

        # Pack the buttons
        imu_analysis_btn.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        cluster_analysis_btn.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        mocap_analysis_btn.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        markerless_2d_analysis_btn.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        markerless_3d_analysis_btn.pack(side="left", expand=True, fill="x", padx=2, pady=2)

        # B2 - Multimodal Toolbox: Second row of buttons (EMG, Force Plate, GNSS/GPS, MEG/EEG)
        row2_frame = tk.Frame(analysis_frame)
        row2_frame.pack(fill="x")
        # B2_r2_c1 - Vector Coding
        vector_coding_btn = tk.Button(
            row2_frame,
            text="Vector Coding",
            width=button_width,
            command=self.vector_coding,
        )

        # B2_r2_c2 - EMG
        emg_analysis_btn = tk.Button(
            row2_frame,
            text="EMG",
            width=button_width,
            command=self.emg_analysis,
        )

        # B2_r2_c3 - Force Plate
        forceplate_btn = tk.Button(
            row2_frame,
            text="Force Plate",
            width=button_width,
            command=self.force_analysis,
        )

        # B2_r2_c4 - GNSS/GPS
        gnss_btn = tk.Button(
            row2_frame,
            text="GNSS/GPS",
            width=button_width,
            command=self.gnss_analysis,
        )

        # B2_r2_c5 - MEG/EEG
        vaila_btn3 = tk.Button(
            row2_frame,
            text="MEG/EEG",
            width=button_width,
            # Provisory button redirecting to https://mne.tools/dev/auto_tutorials/intro/10_overview.html
            command=lambda: webbrowser.open(
                "https://mne.tools/dev/auto_tutorials/intro/10_overview.html"
            ),
            # command=self.meg_eeg_analysis,
        )

        # Pack the buttons
        vector_coding_btn.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        emg_analysis_btn.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        forceplate_btn.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        gnss_btn.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        vaila_btn3.pack(side="left", expand=True, fill="x", padx=2, pady=2)

        # 3 - Multimodal Toolbox Analysis: Third row of buttons (HR/ECG, vailá, vailá_and_jump, vailá)
        # B3_r3_c1 - HR/ECG
        row3_frame = tk.Frame(analysis_frame)
        row3_frame.pack(fill="x")
        ecg_btn = tk.Button(
            row3_frame,
            text="HR/ECG",
            width=button_width,
            # Provisory button redirecting to https://github.com/paulvangentcom/heartrate_analysis_python
            command=lambda: webbrowser.open(
                "https://github.com/paulvangentcom/heartrate_analysis_python"
            ),
            # command=self.heart_rate_analysis,
        )

        # B3_r3_c2 - vailá (placeholder; Yolo + Markerless_MP moved into Markerless 2D)
        vaila_b3_r3_c2 = tk.Button(
            row3_frame,
            text="vailá",
            width=button_width,
            command=self.show_vaila_message,
        )

        # B3_r3_c3 - vaila_and_jump
        vailajump_btn = tk.Button(
            row3_frame,
            text="Vertical Jump",
            width=button_width,
            command=self.vailajump,
        )

        # B3_r3_c4 - Cube2D
        cube2d_btn = tk.Button(
            row3_frame,
            text="Cube2D",
            width=button_width,
            command=self.cube2d_kinematics,
        )

        # B3_r3_c5 - Animal Open Field
        vaila_animalof = tk.Button(
            row3_frame,
            text="Animal Open Field",
            width=button_width,
            command=self.animal_open_field,
        )

        # Pack row3 buttons
        ecg_btn.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        vaila_b3_r3_c2.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        vailajump_btn.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        cube2d_btn.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        vaila_animalof.pack(side="left", expand=True, fill="x", padx=2, pady=2)

        # Create row4_frame
        row4_frame = tk.Frame(analysis_frame)
        row4_frame.pack(fill="x")

        # B4_r4_c1 - vailá (placeholder; YOLO + FB moved into Markerless 2D / Markerless 3D)
        vaila_b4_r4_c1 = tk.Button(
            row4_frame,
            text="vailá",
            width=button_width,
            command=self.show_vaila_message,
        )

        # B4_r4_c2 - ML Walkway
        mlwalkway_btn = tk.Button(
            row4_frame,
            text="ML Walkway",
            width=button_width,
            command=self.ml_walkway,
        )

        # B4_r4_c3 - vailá (placeholder; Markerless Hands moved into Markerless 2D)
        vaila_b4_r4_c3 = tk.Button(
            row4_frame,
            text="vailá",
            width=button_width,
            command=self.show_vaila_message,
        )

        # B4_r4_c4 - vailá (placeholder; MP Angles moved into Markerless 2D)
        vaila_b4_r4_c4 = tk.Button(
            row4_frame,
            text="vailá",
            width=button_width,
            command=self.show_vaila_message,
        )

        # B4_r4_c5 - vailá (placeholder; Markerless Live moved into Markerless 2D)
        vaila_b4_r4_c5 = tk.Button(
            row4_frame,
            text="vailá",
            width=button_width,
            command=self.show_vaila_message,
        )

        # Pack row4 buttons
        vaila_b4_r4_c1.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        mlwalkway_btn.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        vaila_b4_r4_c3.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        vaila_b4_r4_c4.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        vaila_b4_r4_c5.pack(side="left", expand=True, fill="x", padx=2, pady=2)

        # B5 - Fifth row of buttons (Ultrasound, vailá, vailá, vailá, vailá)
        row5_frame = tk.Frame(analysis_frame)
        row5_frame.pack(fill="x")

        # B5_r5_c1 - Ultrasound
        ultrasound_btn = tk.Button(
            row5_frame,
            text="Ultrasound",
            width=button_width,
            command=self.ultrasound,
        )

        # B5_r5_c2 - Brainstorm
        brainstorm_btn = tk.Button(
            row5_frame,
            text="Brainstorm",
            width=button_width,
            command=self.brainstorm,
        )

        # B5_r5_c3 - vailá (placeholder; Scout moved into Soccer Tools)
        vaila_b5_r5_c3 = tk.Button(
            row5_frame,
            text="vailá",
            width=button_width,
            command=self.show_vaila_message,
        )

        # B5_r5_c4 - Start Block
        startblock_btn = tk.Button(
            row5_frame,
            text="Start Block",
            width=button_width,
            command=self.startblock,
        )

        # B5_r5_c5 - vailá (placeholder; Pynalty moved into Soccer Tools)
        vaila_b5_r5_c5 = tk.Button(
            row5_frame,
            text="vailá",
            width=button_width,
            command=self.show_vaila_message,
        )

        # Pack row5 buttons
        ultrasound_btn.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        brainstorm_btn.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        vaila_b5_r5_c3.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        startblock_btn.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        vaila_b5_r5_c5.pack(side="left", expand=True, fill="x", padx=2, pady=2)

        # B6 - Sixth row of buttons (Sprint, vailá, vailá, vailá, vailá)
        row6_frame = tk.Frame(analysis_frame)
        row6_frame.pack(fill="x")

        # B5_r6_c1 - Sprint
        sprint_btn = tk.Button(
            row6_frame,
            text="Sprint",
            width=button_width,
            command=self.sprint,
        )

        # B5_r6_c2 - vailá (placeholder; Face Mesh moved into Markerless 2D)
        vaila_b5_r6_c2 = tk.Button(
            row6_frame,
            text="vailá",
            width=button_width,
            command=self.show_vaila_message,
        )

        # B5_r6_c3 - tugturn
        tugturn_btn = tk.Button(
            row6_frame,
            text="tugturn",
            command=self.tugturn,
            width=button_width,
        )

        # B5_r6_c4 - vailá placeholder
        soccer_tools_btn = tk.Button(
            row6_frame,
            text="Soccer Tools",
            command=self.soccer_tools,
            width=button_width,
        )

        # B5_r6_c5 - Deadlift
        deadlift_btn = tk.Button(
            row6_frame,
            text="Deadlift",
            command=self.deadlift_analysis,
            width=button_width,
        )

        # Pack row6 buttons
        sprint_btn.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        vaila_b5_r6_c2.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        tugturn_btn.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        soccer_tools_btn.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        deadlift_btn.pack(side="left", expand=True, fill="x", padx=2, pady=2)

        # B6_r7 — seventh row: generic vailá placeholders (B6_r7_c1 .. B6_r7_c5)
        row7_frame = tk.Frame(analysis_frame)
        row7_frame.pack(fill="x")
        vaila_b6_r7_c1 = tk.Button(
            row7_frame,
            text="vailá",
            width=button_width,
            command=self.show_vaila_message,
        )
        vaila_b6_r7_c2 = tk.Button(
            row7_frame,
            text="vailá",
            width=button_width,
            command=self.show_vaila_message,
        )
        vaila_b6_r7_c3 = tk.Button(
            row7_frame,
            text="Treadmill LC",
            width=button_width,
            command=self.treadmill_lc,
        )
        vaila_b6_r7_c4 = tk.Button(
            row7_frame,
            text="Anthropometry",
            width=button_width,
            command=self.anthropometry_photos,
        )
        vaila_b6_r7_c5 = tk.Button(
            row7_frame,
            text="vailá",
            width=button_width,
            command=self.show_vaila_message,
        )
        vaila_b6_r7_c1.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        vaila_b6_r7_c2.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        vaila_b6_r7_c3.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        vaila_b6_r7_c4.pack(side="left", expand=True, fill="x", padx=2, pady=2)
        vaila_b6_r7_c5.pack(side="left", expand=True, fill="x", padx=2, pady=2)

        ## VVVVVVVVVVVVVVV TOOLS BUTTONS VVVVVVVVVVVVVVVV
        # Tools Frame
        # Create a frame for the tools
        """
            C - Tools Available:
            C_A: Data Files
            C_B: Video and Image
            C_C: Visualization
        """
        # Create a frame for the tools
        tools_frame = tk.LabelFrame(
            scrollable_frame,
            text="Available Tools",
            padx=5,
            pady=5,
            font=("default", 17),
            labelanchor="n",
        )
        tools_frame.pack(pady=10, fill="x")

        tools_col1 = tk.LabelFrame(
            tools_frame, text="Data Files", padx=5, pady=5, font=("default", 14)
        )
        tools_col2 = tk.LabelFrame(
            tools_frame, text="Video and Image", padx=5, pady=5, font=("default", 14)
        )
        tools_col3 = tk.LabelFrame(
            tools_frame, text="Visualization", padx=5, pady=5, font=("default", 14)
        )

        ## VVVVVVVVVVVVVVV DATA BUTTONS VVVVVVVVVVVVVVVV
        # C_A - Data Files sub-columns
        # C_A_r1_c1 - Data Files: Edit CSV/C3D
        reorder_csv_btn = tk.Button(
            tools_col1,
            text="Edit CSV/C3D",
            command=self.reorder_csv_data,
            width=button_width,
        )

        # C_A_r1_c2 - Data Files: C3D <--> CSV
        convert_btn = tk.Button(
            tools_col1,
            text="C3D <--> CSV",
            command=self.convert_c3d_csv,
            width=button_width,
        )

        # C_A_r1_c3 - Data Files: GapFill - interpolation and split data csv
        gapfill_btn = tk.Button(
            tools_col1,
            text="Smooth & Filter",
            command=self.gapfill_split,  # Assuming this correctly calls the method in the Vaila class
            width=button_width,
        )

        # C_A_r2_c1 - Data Files: DLT/REC toolkit (coringa for the former 6
        # Make/Rec DLT2D/DLT3D + 1DLT/MultiDLT buttons; saves grid space)
        dlt_rec_toolkit_btn = tk.Button(
            tools_col1,
            text="DLT/REC 2D-3D",
            command=self.dlt_rec_toolkit,
            width=button_width,
        )

        # C_A_r2_c2 - Data Files: C3D Metadata (inspect, edit, create)
        vaila_c_a_r2_c2 = tk.Button(
            tools_col1,
            text="C3D Metadata",
            command=self.edit_c3d_metadata,
            width=button_width,
        )

        # C_A_r2_c3 - Data Files: Sync Multi-Rate (two C3D files, different rates)
        vaila_c_a_r2_c3 = tk.Button(
            tools_col1,
            text="Sync Multi-Rate",
            command=self.sync_multirate,
            width=button_width,
        )

        # C_A_r3_c1 - Data Files: Chessboard Calib (multi-camera chessboard -> .dlt3d + intrinsics)
        vaila_c_a_r3_c1 = tk.Button(
            tools_col1,
            text="Chessboard Calib",
            command=self.chessboard_calib,
            width=button_width,
        )

        # C_A_r3_c2 - Data Files: vailá (placeholder; Rec3D 1DLT moved into DLT/REC 2D-3D)
        vaila_c_a_r3_c2 = tk.Button(
            tools_col1,
            text="vailá",
            command=self.show_vaila_message,
            width=button_width,
        )

        # C_A_r3_c3 - Data Files: vailá (placeholder; Rec3D MultiDLT moved into DLT/REC 2D-3D)
        vaila_c_a_r3_c3 = tk.Button(
            tools_col1,
            text="vailá",
            command=self.show_vaila_message,
            width=button_width,
        )

        # Available blank (vailá) buttons for future tools
        # C_A_r4_c1 - Data Files: vailá
        reid_marker_btn = tk.Button(
            tools_col1,
            text="ReID Marker",
            command=self.reid_marker,
            width=button_width,
        )

        # C_A_r4_c2 - Data Files: Sapiens2_3D (joint kinematics from REC3D C3D)
        sapiens3d_kinematics_btn = tk.Button(
            tools_col1,
            text="Sapiens2_3D",
            command=self.run_sapiens3d_kinematics,
            width=button_width,
        )

        # C_A_r4_c3 - Data Files: vailá
        vaila_btn11 = tk.Button(
            tools_col1,
            text="vailá",
            command=self.show_vaila_message,
            width=button_width,
        )

        # C_A_r5_c1 - Data Files: vailá
        vaila_btn12 = tk.Button(
            tools_col1,
            text="vailá",
            command=self.show_vaila_message,
            width=button_width,
        )

        # C_A_r5_c2 - Data Files: vailá
        vaila_btn13 = tk.Button(
            tools_col1,
            text="vailá",
            command=self.show_vaila_message,
            width=button_width,
        )

        # C_A_r5_c3 - Data Files: vailá
        vaila_btn14 = tk.Button(
            tools_col1,
            text="vailá",
            command=self.show_vaila_message,
            width=button_width,
        )

        # Packing Data Files buttons
        reorder_csv_btn.grid(row=0, column=0, padx=2, pady=2)
        convert_btn.grid(row=0, column=1, padx=2, pady=2)
        gapfill_btn.grid(row=0, column=2, padx=2, pady=2)
        dlt_rec_toolkit_btn.grid(row=1, column=0, padx=2, pady=2)
        vaila_c_a_r2_c2.grid(row=1, column=1, padx=2, pady=2)
        vaila_c_a_r2_c3.grid(row=1, column=2, padx=2, pady=2)
        vaila_c_a_r3_c1.grid(row=2, column=0, padx=2, pady=2)
        vaila_c_a_r3_c2.grid(row=2, column=1, padx=2, pady=2)
        vaila_c_a_r3_c3.grid(row=2, column=2, padx=2, pady=2)
        reid_marker_btn.grid(row=3, column=0, padx=2, pady=2)
        sapiens3d_kinematics_btn.grid(row=3, column=1, padx=2, pady=2)
        vaila_btn11.grid(row=3, column=2, padx=2, pady=2)
        vaila_btn12.grid(row=4, column=0, padx=2, pady=2)
        vaila_btn13.grid(row=4, column=1, padx=2, pady=2)
        vaila_btn14.grid(row=4, column=2, padx=2, pady=2)
        tools_col1.pack(side="left", fill="both", expand=True, padx=5, pady=5)

        ## VVVVVVVVVVVVVVV VIDEO BUTTONS VVVVVVVVVVVVVVVV
        # Video sub-columns
        # C_B_r1_c1 - Video: Video <--> PNG
        extract_png_btn = tk.Button(
            tools_col2,
            text="Video <--> PNG",
            command=self.extract_png_from_videos,
            width=button_width,
        )

        # C_B_r1_c2 - Video: Planar Geo (also available via getpixelvideo Geo Homog)
        planar_geo_btn = tk.Button(
            tools_col2,
            text="Planar Geo",
            command=self.planar_geometry_tracker,
            width=button_width,
        )

        # C_B_r1_c3 - Video: Draw Box
        draw_box_btn = tk.Button(
            tools_col2, text="Draw Box", command=self.draw_box, width=button_width
        )

        # C_B_r2_c1 - Video: Compress H264, H265, H266
        compress_videos_gui_btn = tk.Button(
            tools_col2,
            text="Compress Video",
            command=self.compress_videos_gui,
            width=button_width,
        )

        # C_B_r2_c2 - Video: fixed-scene stabilization
        vaila_btn_compress = tk.Button(
            tools_col2,
            text="Video Stabilizer",
            command=self.video_stabilizer,
            width=button_width,
        )

        # C_B_r2_c3 - Video: Make Sync Videos
        make_sync_file_btn = tk.Button(
            tools_col2,
            text="Make Sync file",
            command=self.sync_videos,  # Creates the synchronization file
            width=button_width,
        )

        # C_B_r3_c1 - Video: Get Pixel Coords
        getpixelvideo_btn = tk.Button(
            tools_col2,
            text="Get Pixel Coord",
            command=self.getpixelvideo,
            width=button_width,
        )

        # C_B_r3_c2 - Video: Metadata info
        count_frames_btn = tk.Button(
            tools_col2,
            text="Metadata info",
            command=self.count_frames_in_videos,
            width=button_width,
        )
        # C_B_r3_c3 - Video: Merge Videos
        video_processing_btn = tk.Button(
            tools_col2,
            text="Merge|Split Video",
            command=self.process_videos_gui,
            width=button_width,
        )

        # C_B_r4_c1 - Video: Distort Video/data
        vaila_distortvideo_btn = tk.Button(
            tools_col2,
            text="Distort Video/data",
            command=self.run_distortvideo,
            width=button_width,
        )

        # C_B_r4_c2 - Video: Cut Video
        cut_video_btn = tk.Button(
            tools_col2,
            text="Cut Video",
            command=self.cut_video,
            width=button_width,
        )

        # C_B_r4_c3 - Video: Resize Video
        resize_video_btn = tk.Button(
            tools_col2,
            text="Resize Video",
            command=self.resize_video,
            width=button_width,
        )

        # C_B_r5_c1 - Video: YT Downloader
        ytdownloader_btn = tk.Button(
            tools_col2,
            text="YT Downloader",
            command=self.ytdownloader,
            width=button_width,
        )

        # C_B_r5_c2 - Video: Insert Audio
        iaudiovid_btn = tk.Button(
            tools_col2,
            text="Insert Audio",
            command=self.run_iaudiovid,
            width=button_width,
        )

        # C_B_r5_c3 - Video: Remove Duplicate Frames
        remove_duplicate_frames_btn = tk.Button(
            tools_col2,
            text="rm Dup PNG",
            command=self.remove_duplicate_frames,
            width=button_width,
        )

        # Packing Video buttons
        extract_png_btn.grid(row=0, column=0, padx=2, pady=2)
        planar_geo_btn.grid(row=0, column=1, padx=2, pady=2)
        draw_box_btn.grid(row=0, column=2, padx=2, pady=2)
        compress_videos_gui_btn.grid(row=1, column=0, padx=2, pady=2)
        vaila_btn_compress.grid(row=1, column=1, padx=2, pady=2)
        make_sync_file_btn.grid(row=1, column=2, padx=2, pady=2)  # Second button
        getpixelvideo_btn.grid(row=2, column=0, padx=2, pady=2)
        count_frames_btn.grid(row=2, column=1, padx=2, pady=2)
        video_processing_btn.grid(row=2, column=2, padx=2, pady=2)
        vaila_distortvideo_btn.grid(row=3, column=0, padx=2, pady=2)
        cut_video_btn.grid(row=3, column=1, padx=2, pady=2)
        resize_video_btn.grid(row=3, column=2, padx=2, pady=2)
        ytdownloader_btn.grid(row=4, column=0, padx=2, pady=2)
        iaudiovid_btn.grid(row=4, column=1, padx=2, pady=2)
        remove_duplicate_frames_btn.grid(row=4, column=2, padx=2, pady=2)
        tools_col2.pack(side="left", fill="both", expand=True, padx=5, pady=5)

        ## VVVVVVVVVVVVVVV VISUALIZATION BUTTONS VVVVVVVVVVVVVVVV
        # Visualization sub-columns
        # C_C_r1_c1 - Visualization: Show C3D
        show_c3d_btn = tk.Button(
            tools_col3, text="Show C3D", command=self.show_c3d_data, width=button_width
        )

        # C_C_r1_c2 - Visualization: Show CSV
        show_csv_btn = tk.Button(
            tools_col3,
            text="Show CSV 3D",
            command=self.show_csv_file,
            width=button_width,
        )

        # C_C_r2_c1 - Visualization: Plot 2D
        plot_2d_btn = tk.Button(
            tools_col3, text="Plot 2D", command=self.plot_2d_data, width=button_width
        )

        # C_C_r2_c2 - Visualization: Plot 3D
        plot_3d_btn = tk.Button(
            tools_col3,
            text="Plot 3D",
            command=self.plot_3d_data,
            width=button_width,
        )

        # C_C_r3_c1 - Visualization: Draw Sports (soccer, tennis, other CSV models)
        draw_sports_fields_btn = tk.Button(
            tools_col3,
            text="Draw Sports",
            command=self.draw_sports_fields_courts,
            width=button_width,
        )

        # C_C_r3_c2 - Visualization: Stroboscopic
        stroboscopic_btn = tk.Button(
            tools_col3,
            text="Stroboscopic",
            command=self.run_stroboscopic,
            width=button_width,
        )

        # C_C_r4_c1 - Visualization: Animation Blender
        animation_blender_btn = tk.Button(
            tools_col3,
            text="Animation Blender",
            command=self.animation_blender,
            width=button_width,
        )

        # C_C_r4_c2 - Visualization: vailá
        vaila_btn20 = tk.Button(
            tools_col3,
            text="vailá",
            command=self.show_vaila_message,
            width=button_width,
        )

        # C_C_r5_c1 - Visualization: vailá
        vaila_btn21 = tk.Button(
            tools_col3,
            text="vailá",
            command=self.show_vaila_message,
            width=button_width,
        )

        # C_C_r5_c2 - Visualization: vailá
        vaila_btn22 = tk.Button(
            tools_col3,
            text="vailá",
            command=self.show_vaila_message,
            width=button_width,
        )

        # Packing Visualization buttons
        show_c3d_btn.grid(row=0, column=0, padx=2, pady=2)
        show_csv_btn.grid(row=0, column=1, padx=2, pady=2)
        plot_2d_btn.grid(row=1, column=0, padx=2, pady=2)
        plot_3d_btn.grid(row=1, column=1, padx=2, pady=2)
        draw_sports_fields_btn.grid(row=2, column=0, padx=2, pady=2)
        stroboscopic_btn.grid(row=2, column=1, padx=2, pady=2)
        animation_blender_btn.grid(row=3, column=0, padx=2, pady=2)
        vaila_btn20.grid(row=3, column=1, padx=2, pady=2)
        vaila_btn21.grid(row=4, column=0, padx=2, pady=2)
        vaila_btn22.grid(row=4, column=1, padx=2, pady=2)
        tools_col3.pack(side="left", fill="both", expand=True, padx=5, pady=5)
        # Help and Exit Buttons Frame
        bottom_frame = tk.Frame(scrollable_frame)
        bottom_frame.pack(pady=10)

        help_btn = tk.Button(bottom_frame, text="Help", command=self.display_help)
        gpu_test_btn = tk.Button(
            bottom_frame,
            text="GPU Test",
            command=self.run_gpu_test,
        )
        update_btn = tk.Button(
            bottom_frame,
            text="Check for Updates",
            command=lambda: self._start_update_check(force=True, manual=True),
        )
        exit_btn = tk.Button(bottom_frame, text="Exit", command=self.quit_app)

        help_btn.pack(side="left", padx=5)
        gpu_test_btn.pack(side="left", padx=5)
        update_btn.pack(side="left", padx=5)
        exit_btn.pack(side="left", padx=5)

        # Create a frame for the license label
        license_frame = tk.Frame(scrollable_frame)
        license_frame.pack(pady=5)

        # Label for the license text
        license_text = tk.Label(
            license_frame,
            text="© 2026 ",
            font=("default", 11),
            anchor="center",
        )
        license_text.pack(side="left")

        # Label clicável 'vailá'
        vaila_click = tk.Label(
            license_frame,
            text="vailá",
            font=("default", 11, "italic"),  # Set font to italic
            fg="blue",
            cursor="hand2",
        )
        vaila_click.pack(side="left")

        # Ao clicar, abre o link especificado
        vaila_click.bind(
            "<Button-1>",
            lambda e: webbrowser.open("https://doi.org/10.48550/arXiv.2410.07238"),  # Open the link
        )

        # Static label for the rest of the license text
        license_static = tk.Label(
            license_frame,
            text=" - Multimodal Toolbox. Licensed under the GNU Affero General Public License v3.0.",
            font=("default", 11),
            anchor="center",
        )
        license_static.pack(side="left")

        self._setup_canvas_scrolling(canvas, scrollable_frame)
        self._setup_focusable_buttons(scrollable_frame)

    # Class definition
    def show_vaila_message(self):
        """Runs the Vaila message module.

        This function runs the Vaila message module, which can be used to
        display a message about the Vaila application.

        """
        from vaila.vaila_manifest import show_vaila_message

        show_vaila_message()

    # A First FRAME Block
    # A_r1_c1
    def rename_files(self):
        """Normalize file and folder names in a directory.

        This function will normalize all file and folder names by:
        - Converting to lowercase
        - Removing accents
        - Replacing spaces and hyphens with underscores
        - Removing special characters

        """
        from vaila.filemanager import normalize_names

        normalize_names()

    # A_r1_c2
    def import_file(self):
        """Import a file from a directory to the current working directory.

        This function will prompt the user to select a source directory and file to
        import. The selected file will be copied to the current working directory.

        """
        from vaila.filemanager import import_file

        import_file()

    # A_r1_c3
    def export_file(self):
        """Export a file from the current working directory to a destination directory.

        This function will prompt the user to select a source file in the current working
        directory and a destination directory. The selected file will be copied from the
        current working directory to the destination directory.

        """
        from vaila.filemanager import export_file

        export_file()

    # A_r1_c4
    def copy_file(self):
        """Copy files from a source directory to a destination directory.

        This function will prompt the user to select a source directory and a destination
        directory. The selected files will be copied from the source directory to the
        destination directory.

        """
        from vaila.filemanager import copy_file

        copy_file()

    # A_r1_c5
    def move_file(self):
        """Move files from a source directory to a destination directory.

        This function will prompt the user to select a source directory and a destination
        directory. The selected files will be moved from the source directory to the
        destination directory.

        """
        from vaila.filemanager import move_file

        move_file()

    # A_r1_c6
    def remove_file(self):
        """Remove files from a directory.

        This function will prompt the user to select a directory and files to remove.
        The selected files will be removed from the directory.

        """
        from vaila.filemanager import remove_file

        remove_file()

    # A_r1_c7
    def tree_file(self):
        """Generate a tree structure of files in a directory.

        This function will prompt the user to select a directory and will generate a
        tree structure of the files in the directory.

        """
        from vaila.filemanager import tree_file

        tree_file()

    # A_r1_c8
    def find_file(self):
        """Find files in a directory.

        This function will prompt the user to select a directory and will find files
        in the directory.

        """
        from vaila.filemanager import find_file

        find_file()

    # A_r1_c9
    def transfer_file(self):
        """Collect SSH parameters and track the shared interactive transfer."""
        from vaila.filemanager import transfer_file

        transfer_file()

    # B Second FRAME Block
    # B_r1_c1
    def imu_analysis(self):
        """Analyze IMU data.

        This function will analyze IMU data from a file.

        """
        from vaila import imu_analysis

        imu_analysis.analyze_imu_data()

    # B_r1_c2
    def cluster_analysis(self):
        """Analyze cluster data.

        This function will analyze cluster data from a file.

        """
        from vaila import cluster_analysis

        cluster_analysis.analyze_cluster_data()

    # B_r1_c3
    def mocap_analysis(self):
        """Analyze motion capture data.

        This function will analyze motion capture data from a file.

        """
        from vaila import mocap_analysis

        mocap_analysis.analyze_mocap_fullbody_data()

    def _build_grid_chooser_dialog(
        self, title: str, *, width: int = 640, height: int = 560, columns: int = 3
    ):
        """Build a Toplevel with a scrollable N-column button grid.

        Used by the Markerless 2D / Markerless 3D "coringa" choosers so a long
        list of sub-tools stays usable on small-resolution monitors: buttons
        wrap into `columns` columns instead of one long vertical list, and
        both a vertical and a horizontal scrollbar (plus mouse-wheel support)
        are always available regardless of window size.

        Returns ``(dialog, place_button, place_section)``:
        - ``place_button(text, command, width=24)`` adds a button, auto-
          advancing across the grid (fills row 0 left-to-right, then row 1, ...).
        - ``place_section(text)`` adds a full-width section header and starts
          a new row for the buttons that follow.
        The dialog already has a Cancel button and Escape binding.
        """
        dialog = Toplevel(self)
        dialog.title(title)
        dialog.geometry(f"{width}x{height}")
        dialog.transient(self)
        try:
            dialog.grab_set()
        except tk.TclError:
            with contextlib.suppress(Exception):
                self.grab_release()
            with contextlib.suppress(Exception):
                dialog.grab_set()

        footer = tk.Frame(dialog)
        footer.pack(side="bottom", fill="x")
        Button(footer, text="Cancel", command=dialog.destroy, width=12).pack(pady=8)

        body = tk.Frame(dialog)
        canvas = tk.Canvas(body, highlightthickness=0)
        vbar = ttk.Scrollbar(body, orient="vertical", command=canvas.yview)
        hbar = ttk.Scrollbar(dialog, orient="horizontal", command=canvas.xview)
        canvas.configure(yscrollcommand=vbar.set, xscrollcommand=hbar.set)

        hbar.pack(side="bottom", fill="x")
        body.pack(side="top", fill="both", expand=True)
        canvas.grid(row=0, column=0, sticky="nsew")
        vbar.grid(row=0, column=1, sticky="ns")
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=1)

        grid = tk.Frame(canvas, padx=12, pady=8)
        grid_window = canvas.create_window((0, 0), window=grid, anchor="nw")
        for col in range(columns):
            grid.grid_columnconfigure(col, weight=1, uniform="chooser")

        def _sync_scrollregion(_event=None):
            canvas.configure(scrollregion=canvas.bbox("all"))

        def _fit_grid_width(event):
            # Stretch the button grid to the visible width (centred columns);
            # never below its natural width so the horizontal scrollbar still works.
            canvas.itemconfigure(grid_window, width=max(event.width, grid.winfo_reqwidth()))

        grid.bind("<Configure>", _sync_scrollregion)
        canvas.bind("<Configure>", _fit_grid_width)

        def _wheel_y(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        def _wheel_y_up(_event):
            canvas.yview_scroll(-3, "units")

        def _wheel_y_down(_event):
            canvas.yview_scroll(3, "units")

        def _wheel_x(event):
            canvas.xview_scroll(int(-1 * (event.delta / 120)), "units")

        canvas.bind_all("<MouseWheel>", _wheel_y)
        canvas.bind_all("<Shift-MouseWheel>", _wheel_x)
        canvas.bind_all("<Button-4>", _wheel_y_up)
        canvas.bind_all("<Button-5>", _wheel_y_down)

        def _unbind_wheel(_event=None):
            with contextlib.suppress(Exception):
                canvas.unbind_all("<MouseWheel>")
                canvas.unbind_all("<Shift-MouseWheel>")
                canvas.unbind_all("<Button-4>")
                canvas.unbind_all("<Button-5>")

        dialog.bind("<Destroy>", _unbind_wheel)

        state = {"row": 0, "col": 0}

        def place_section(text: str) -> None:
            if state["col"] != 0:
                state["col"] = 0
                state["row"] += 1
            Label(grid, text=text, font=("Arial", 9, "bold"), fg="gray20").grid(
                row=state["row"], column=0, columnspan=columns, sticky="w", padx=6, pady=(12, 2)
            )
            state["row"] += 1

        def place_button(text: str, command, *, width: int = 24) -> None:
            Button(grid, text=text, command=command, width=width).grid(
                row=state["row"], column=state["col"], padx=4, pady=4, sticky="ew"
            )
            state["col"] += 1
            if state["col"] >= columns:
                state["col"] = 0
                state["row"] += 1

        dialog.bind("<Escape>", lambda e: dialog.destroy())
        dialog.focus_set()
        return dialog, place_button, place_section

    # B_r1_c4
    def markerless_2d_analysis(self):
        """Chooser for every 2D markerless pipeline.

        A "coringa" (wildcard) button: absorbs the former Yolo + Markerless_MP
        button and the 2D-only tools from the former YOLO + FB chooser
        (YOLOv26 track/pose/seg/train, SAM 3 video, Sapiens2 Pose,
        SAM3+Sapiens2, SAM3+Sapiens2 Visualize ID). 3D-native tools
        (SAM3+DINOv3) live under Markerless 3D instead.
        """
        dialog, place_button, place_section = self._build_grid_chooser_dialog(
            "Markerless 2D — Select Tool", width=680, height=640
        )

        # Ensure Ultralytics never downloads into repo root.
        try:
            from vaila.yolov26track import VAILA_MODELS_DIR, _configure_ultralytics_dirs

            _configure_ultralytics_dirs(VAILA_MODELS_DIR)
        except Exception:
            pass

        def use_standard():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 2D",
                "MediaPipe (CPU/GPU)",
                "uv run --no-sync vaila/markerless_2d_analysis.py",
            )
            try:
                run_vaila_module("vaila.markerless_2d_analysis")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to launch markerless analysis: {e}")

        def use_advanced():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 2D",
                "Advanced (YOLO + MediaPipe)",
                "uv run --no-sync vaila/markerless2d_analysis_v2.py",
            )
            try:
                run_vaila_module(
                    "vaila.markerless2d_analysis_v2", script_path="markerless2d_analysis_v2.py"
                )
            except Exception as e:
                messagebox.showerror("Error", f"Failed to launch markerless analysis: {e}")

        def use_yolo_pose_only():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 2D",
                "YOLOv26 Pose Only",
                "uv run --no-sync vaila/markerless2d_yolo26.py",
            )
            try:
                run_vaila_module("vaila.markerless2d_yolo26", script_path="markerless2d_yolo26.py")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to launch markerless analysis: {e}")

        def use_mpyolo():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 2D",
                "Yolo + Markerless_MP",
                "uv run --no-sync vaila/markerless2d_mpyolo.py",
            )
            self.markerless2d_mpyolo()

        def use_yolov26_tracker():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 2D", "Tracker (v26)", "uv run --no-sync python -u -m vaila.yolov26track"
            )
            try:
                run_vaila_module("vaila.yolov26track", extra_py_flags=("-u",))
            except Exception as e:
                messagebox.showerror("Error Running YOLOv26", f"Error: {str(e)}")

        def use_yolov26_pose_video():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 2D",
                "Pose (video)",
                "uv run --no-sync python -u -m vaila.yolov26track",
                note="Launched in-process from main vailá; pose params print after Run.",
            )
            try:
                from vaila import yolov26track

                yolov26track.run_yolov26pose_video(parent=self)
            except Exception as e:
                messagebox.showerror("Error Running YOLOv26 Pose", f"Error: {str(e)}")

        def use_yolov26_pose_tracking():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 2D",
                "Pose (tracking)",
                "uv run --no-sync python -u -m vaila.yolov26track",
                note="Step 1: track CLI; step 2: pose-from-tracking GUI (see terminal hints).",
            )
            try:
                from vaila import yolov26track

                yolov26track.select_id_and_run_pose()
            except Exception as e:
                messagebox.showerror(
                    "Error Running YOLOv26 Pose (from tracking)", f"Error: {str(e)}"
                )

        def use_yolov26_seg():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 2D",
                "Seg (v26)",
                "uv run --no-sync python -u -m vaila.yolov26track",
                note="In the tracker GUI choose a -seg.pt model and track+seg run mode.",
            )
            messagebox.showinfo(
                "YOLO Segmentation",
                "In the next window, please select a segmentation model (e.g., yolo26n-seg.pt)",
            )
            try:
                run_vaila_module("vaila.yolov26track", extra_py_flags=("-u",))
            except Exception as e:
                messagebox.showerror("Error Running YOLOv26 Segmentation", f"Error: {str(e)}")

        def use_train_yolov26():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 2D", "Train YOLOv26", "uv run --no-sync python -u -m vaila.yolotrain"
            )
            try:
                run_vaila_module("vaila.yolotrain", extra_py_flags=("-u",))
            except Exception as e:
                messagebox.showerror("Error in YOLO Training", f"Error: {str(e)}")

        def use_train_ai_tracker():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 2D",
                "Train AI Tracker",
                "uv run --no-sync python -u -m vaila.ai_tracker_train",
            )
            try:
                run_vaila_module("vaila.ai_tracker_train", extra_py_flags=("-u",))
            except Exception as e:
                messagebox.showerror("Error in AI Tracker Training", f"Error: {str(e)}")

        def use_sam():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 2D", "SAM 3 video", "uv run --no-sync python -u vaila/vaila_sam.py"
            )
            self.sam_video()

        def use_sapiens2():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 2D",
                "Sapiens2 Pose",
                "uv run --no-sync python -u vaila/vaila_sapiens.py",
            )
            self.sapiens_video()

        def use_sam3sapiens2():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 2D", "SAM3+Sapiens2", "uv run --no-sync python -u vaila/sam3sapiens2.py"
            )
            self.sam3sapiens2_video()

        def use_sam3sapiens2_visualize():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 2D",
                "SAM3+Sapiens2 Visualize ID",
                "uv run --no-sync python -u vaila/sam3sapiens2_visualize.py",
            )
            self.sam3sapiens2_visualize_video()

        def use_markerless_hands():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 2D", "Markerless Hands", "uv run --no-sync vaila/mphands.py"
            )
            self.markerless_hands()

        def use_mp_angles():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 2D", "MP Angles", "uv run --no-sync vaila/mpangles.py"
            )
            self.mp_angles_calculation()

        def use_face_mesh():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 2D", "Face Mesh", "uv run --no-sync vaila/mp_facemesh.py"
            )
            self.face_mesh_analysis()

        def use_crop_face():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 2D", "Crop Face", "uv run --no-sync python vaila/crop_faces_atletas.py"
            )
            self.crop_faces_atletas()

        def use_markerless_live():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 2D", "Markerless Live", "uv run --no-sync vaila/markerless_live.py"
            )
            self.markerless_live()

        place_section("Native pipelines")
        place_button("MediaPipe (CPU/GPU)", use_standard)
        place_button("Advanced (YOLO + MediaPipe)", use_advanced)
        place_button("YOLOv26 Pose Only", use_yolo_pose_only)
        place_button("Yolo + Markerless_MP", use_mpyolo)

        place_section("YOLOv26 tools")
        place_button("Tracker (v26)", use_yolov26_tracker)
        place_button("Pose (video)", use_yolov26_pose_video)
        place_button("Pose (tracking)", use_yolov26_pose_tracking)
        place_button("Seg (v26)", use_yolov26_seg)
        place_button("Train YOLOv26", use_train_yolov26)
        place_button("Train AI Tracker", use_train_ai_tracker)

        place_section("SAM3 / Sapiens2 (2D)")
        place_button("SAM 3 video", use_sam)
        place_button("Sapiens2 Pose", use_sapiens2)
        place_button("SAM3+Sapiens2", use_sam3sapiens2)
        place_button("SAM3+Sapiens2 Visualize ID", use_sam3sapiens2_visualize)

        place_section("Other 2D tools")
        place_button("Markerless Hands", use_markerless_hands)
        place_button("MP Angles", use_mp_angles)
        place_button("Face Mesh", use_face_mesh)
        place_button("Crop Face", use_crop_face)
        place_button("Markerless Live", use_markerless_live)

    # B_r1_c5
    def markerless_3d_analysis(self):
        """Chooser for 3D markerless pipeline.

        Presents the modern 3D-native tools: SAM3+DINOv3 3D and its
        Visualize ID rerenderer, the Sapiens2-guided variant, the calibrated
        world-frame aligners and the SAM4Dcap OpenSim twin.
        """
        dialog, place_button, place_section = self._build_grid_chooser_dialog(
            "Markerless 3D — Select Tool", width=640, height=560
        )

        def use_sam3dinov3():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 3D",
                "SAM3+DINOv3 3D",
                "uv run --no-sync python -u vaila/sam3dinov3.py",
                note="SAM 3 boxes/masks -> SAM 3D Body (DINOv3) MHR mesh",
            )
            self.sam3dinov3_video()

        def use_sam3dinov3_visualize():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 3D",
                "SAM3+DINOv3 Visualize ID",
                "uv run --no-sync python -u vaila/sam3dinov3_visualize.py",
            )
            self.sam3dinov3_visualize_video()

        def use_sapiens2_3d():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 3D",
                "Sapiens2 3D Pose",
                "uv run --no-sync python -u vaila/sapiens2_3d.py",
                note="Sapiens2 308-kp guided bbox tightening -> SAM 3D Body (DINOv3) mesh",
            )
            self.sapiens2_3d_video()

        def use_monocular_dlt_align():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 3D",
                "Monocular -> DLT world",
                "uv run --no-sync python -m vaila.monocular_dlt_align",
                note="place a 1-camera monocular reconstruction in the calibrated lab frame",
            )
            self.monocular_dlt_align()

        def use_monocular_planar_align():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 3D",
                "Monocular -> Planar world",
                "uv run --no-sync python -m vaila.monocular_planar_align",
                note="place monocular 3D on a metric floor via Planar Geo homographies.npz or a floor .dlt2d + .ref2d",
            )
            self.monocular_planar_align()

        def use_rec3d_mesh_pipeline():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 3D",
                "Multi-Camera Mesh Pipeline",
                "uv run --no-sync python -u vaila/rec3d_mesh_pipeline.py",
                note="repeat Sapiens2 3D -> Visualize ID -> DLT3D merge on other files (N cameras)",
            )
            self.rec3d_mesh_pipeline_video()

        def use_sam4dcap_twin():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 3D",
                "SAM4Dcap Twin -> OpenSim",
                "uv run --no-sync python -u vaila/sam4dcap_twin.py",
                note="existing SAM3D/mono-DLT run -> OpenSim .trc, scaled .osim, IK .mot",
            )
            self.sam4dcap_twin()

        def use_yolo_depth3d():
            dialog.destroy()
            _print_chooser_launch(
                "Markerless 3D",
                "YOLO26 Depth 3D",
                "uv run --no-sync python -m vaila.yolo_depth3d",
                note="2D keypoints + YOLO26 metric depth map -> 3D (lab frame with a .dlt3d)",
            )
            self.yolo_depth3d()

        place_section("SAM3+DINOv3 (3D)")
        place_button("SAM3+DINOv3 3D", use_sam3dinov3, width=26)
        place_button("SAM3+DINOv3 Visualize ID", use_sam3dinov3_visualize, width=26)
        place_section("Sapiens2-guided (3D)")
        place_button("Sapiens2 3D Pose", use_sapiens2_3d, width=26)
        place_section("Calibrated world frame")
        place_button("Monocular -> DLT world", use_monocular_dlt_align, width=26)
        place_button("Monocular -> Planar world", use_monocular_planar_align, width=26)
        place_section("Biomechanical twin (OpenSim)")
        place_button("SAM4Dcap Twin -> OpenSim", use_sam4dcap_twin, width=26)
        place_section("YOLO26 depth (monocular)")
        place_button("YOLO26 Depth 3D", use_yolo_depth3d, width=26)
        place_section("Multi-camera pipeline (repeat on other files)")
        place_button("Multi-Camera Mesh Pipeline", use_rec3d_mesh_pipeline, width=26)

    # B_r2_c1
    def vector_coding(self):
        """Runs the Vector Coding module.

        This function runs the Vector Coding module, which can be used to calculate
        the coupling angle between two joints from a C3D file containing 3D marker
        positions.

        The user will be prompted to select the file, the axis, and the names of the
        two joints. The module will then calculate the coupling angle between the two
        joints and save the result in a CSV file.
        """
        # Import directly from the run_vector_coding.py file
        from vaila.run_vector_coding import run_vector_coding

        run_vector_coding()

    # B_r2_c2
    def emg_analysis(self):
        """Analyze EMG data.

        This function will analyze EMG data from a file.

        """
        from vaila import emg_labiocom

        emg_labiocom.run_emg_gui()

    # B_r2_c3
    def force_analysis(self):
        """Analyze force plate data.

        This function will analyze force plate data from a file.

        """
        from vaila import forceplate_analysis

        forceplate_analysis.run_force_analysis()

    # B6_r7_c3
    def treadmill_lc(self):
        """Run load-cell treadmill GRF processing with step-based TOML workflow."""
        run_vaila_module("vaila.treadmill_lc", "vaila/treadmill_lc.py")

    # B6_r7_c4
    def anthropometry_photos(self):
        """Anthropometry + body composition from frontal/lateral/posterior photos."""
        print("\n" + "=" * 60)
        print("Launching: vaila.anthropometry_photos")
        print(">> Equivalent launch CLI: uv run --no-sync vaila/anthropometry_photos.py")
        print("Features: 3-4 photos (frontal, lateral L/R, posterior) + height/mass/age/sex ->")
        print("          girths, breadths, depths, lengths (YOLO26 seg/pose/depth + optional")
        print("          SAM 3D Body mesh) and body fat % / fat mass / fat-free mass with CI.")
        print("Runtime: GPU recommended; YOLO26 weights download on first use.")
        print("=" * 60 + "\n")
        run_vaila_module(
            "vaila.anthropometry_photos",
            "vaila/anthropometry_photos.py",
            extra_py_flags=("-u",),
        )

    # B_r2_c4
    def gnss_analysis(self):
        """Runs the GNSS Analysis module.

        This function runs the GNSS Analysis module...
        """
        from vaila.gnss_analysis import run_gnss_analysis_gui

        run_gnss_analysis_gui()

    # B_r2_c5
    def eeg_analysis(self):
        """Runs the EEG Analysis module.

        This function runs the EEG Analysis module, which can be used to analyze EEG
        data from CSV files. It processes the EEG data to extract relevant metrics
        such as power spectral density, coherence, and phase-locking values. The
        module will then generate CSV files with the processed results and plots of
        the EEG signals.

        The user will be prompted to select the directory containing the EEG CSV
        files and input the sampling rate and start and end indices for analysis.

        """
        from vaila.vaila_manifest import show_vaila_message

        show_vaila_message()
        # eeg_analysis.run_eeg_analysis()

    # B_r3_c1
    def hr_analysis(self):
        """Runs the Heart Rate Analysis module.

        This function runs the Heart Rate Analysis module, which can be used to analyze
        heart rate data from CSV files. It processes the heart rate data to extract relevant
        metrics such as average heart rate, heart rate variability, and peak heart rate.
        The module will then generate CSV files with the processed results and plots of
        the heart rate signals.

        The user will be prompted to select the directory containing the heart rate CSV
        files and input the sampling rate and start and end indices for analysis.

        """
        from vaila.vaila_manifest import show_vaila_message

        show_vaila_message()
        # from vaila import hr_analysis
        # hr_analysis.run_hr_analysis()

    # B_r3_c2
    def cube2d_kinematics(self):
        """Run the 2D Cube Kinematics module.

        This function runs the 2D Cube Kinematics module, which can be used to analyze
        2D kinematics of a cube. The analysis will process the data and generate
        graphs and CSV files with the processed results.

        """
        from vaila import cube2d_kinematics

        cube2d_kinematics.run_cube2d_kinematics()

    # B_r3_c3
    def vailajump(self):
        """Runs the VailaJump module.

        This function runs the VailaJump module, which can be used to analyze VailaJump
        data from CSV files. It processes the VailaJump data to extract relevant
        metrics such as acceleration, speed, and distance. The module will then
        generate CSV files with the processed results and plots of the VailaJump
        signals.

        The user will be prompted to select the directory containing the VailaJump CSV
        files and input the sampling rate and start and end indices for analysis.

        """
        from vaila.vaila_and_jump import vaila_and_jump

        vaila_and_jump()

    # B_r3_c4
    def markerless2d_mpyolo(self):
        """Runs the markerless2d_mpyolo analysis."""
        from vaila import markerless2d_mpyolo

        markerless2d_mpyolo.run_markerless2d_mpyolo(root=self)

    # B_r6_c5
    def deadlift_analysis(self):
        """Run the Deadlift/RDL analysis, letting the user pick the data source.

        Two pipelines are offered:

        * **Kinematics (MediaPipe)** -> :mod:`vaila.vaila_deadlift`
          (pose-landmark CSV: angles, COM, bar path, variant classification).
        * **IMU (Madgwick/Mahony AHRS)** -> :mod:`vaila.vaila_deadlift_imu`
          (barbell accelerometer + gyroscope CSV: orientation-stabilised
          velocity / power / work).
        """
        dialog = Toplevel(self)
        dialog.title("Deadlift Analysis - Select Data Source")
        dialog.transient(self)
        dialog.grab_set()

        main_frame = tk.Frame(dialog, padx=20, pady=20)
        main_frame.pack(fill="both", expand=True)

        Label(
            main_frame,
            text="Select the Deadlift / RDL data source",
            font=("Arial", 12, "bold"),
        ).pack(pady=(0, 15))

        choice_var = tk.StringVar(value="kinematics")

        kin_frame = tk.Frame(main_frame, relief="raised", borderwidth=2, padx=10, pady=10)
        kin_frame.pack(fill="x", pady=5)
        tk.Radiobutton(
            kin_frame,
            text="Kinematics (MediaPipe pose CSV)",
            variable=choice_var,
            value="kinematics",
            font=("Arial", 10),
        ).pack(anchor="w")
        Label(
            kin_frame,
            text="Joint angles, whole-body COM, bar path, variant classification, form checks",
            font=("Arial", 9),
            fg="gray",
        ).pack(anchor="w", padx=(25, 0))

        imu_frame = tk.Frame(main_frame, relief="raised", borderwidth=2, padx=10, pady=10)
        imu_frame.pack(fill="x", pady=5)
        tk.Radiobutton(
            imu_frame,
            text="IMU (barbell accelerometer + gyroscope CSV)",
            variable=choice_var,
            value="imu",
            font=("Arial", 10),
        ).pack(anchor="w")
        Label(
            imu_frame,
            text="Madgwick/Mahony AHRS fusion: orientation-stabilised velocity, power, work",
            font=("Arial", 9),
            fg="gray",
        ).pack(anchor="w", padx=(25, 0))

        def _run():
            selection = choice_var.get()
            dialog.destroy()
            if selection == "imu":
                from vaila import vaila_deadlift_imu

                vaila_deadlift_imu.main_gui()
            else:
                from vaila import vaila_deadlift

                vaila_deadlift.main_gui()

        btn_frame = tk.Frame(main_frame)
        btn_frame.pack(pady=(15, 0))
        Button(btn_frame, text="Run", width=12, command=_run).pack(side="left", padx=5)
        Button(btn_frame, text="Cancel", width=12, command=dialog.destroy).pack(side="left", padx=5)

        dialog.update_idletasks()
        x = (dialog.winfo_screenwidth() // 2) - (dialog.winfo_width() // 2)
        y = (dialog.winfo_screenheight() // 2) - (dialog.winfo_height() // 2)
        dialog.geometry(f"+{x}+{y}")

    # B_r3_c5
    def animal_open_field(self):
        """Run the Animal Open Field Analysis module.

        This function runs the Animal Open Field Analysis module, which can be used to analyze
        animal movement data in an open field test. The analysis will process the data and generate
        graphs and CSV files with the processed results.

        """
        from vaila import animal_open_field

        animal_open_field.run_animal_open_field()

    # B_r4_c2 - ML Walkway
    def ml_walkway(self):
        """Invokes the vaila_mlwalkway module."""
        from vaila import vaila_mlwalkway

        vaila_mlwalkway.run_vaila_mlwalkway_gui()

    # B_r4_c3 - Markerless Hands
    def markerless_hands(self):
        """Invokes the vaila_mphands module."""
        from vaila import mphands

        mphands.run_mphands()

    # B_r4_c4 - MP Angles
    def mp_angles_calculation(self):
        """Runs the MP Angles module."""
        from vaila import mpangles

        mpangles.run_mp_angles()

    # B_r4_c5 - Markerless Live
    def markerless_live(self):
        """Runs the Markerless Live module."""
        from vaila import markerless_live

        markerless_live.run_markerless_live()

    # B_r5_c1 - Ultrasound
    def ultrasound(self):
        """Runs the Ultrasound module."""
        from vaila import usound_biomec1

        usound_biomec1.run_usound()

    # B_r5_c2 - Brainstorm
    def brainstorm(self):
        """Runs the Brainstorm module."""
        from vaila import brainstorm

        brainstorm.run_brainstorm()

    # Soccer Tools -> Scout
    def scout(self):
        """Runs the Scout module in a separate process to avoid Tk conflicts."""
        run_vaila_module("vaila.scout_vaila", "vaila/scout_vaila.py")

    # B_r5_c4 - Start Block
    def startblock(self):
        """Runs the Start Block (Ground Reaction Force) analysis module."""
        from vaila import startblock

        startblock.run_startblock_gui()

    # C_A_r1_c1
    def reorder_csv_data(self):
        """Runs the Edit CSV/C3D module.

        Lets the user pick a directory containing `.csv` and/or `.c3d` files
        and edits them with the same column-reorder tools (`rearrange_data.
        ColumnReorderGUI`). `.c3d` files are round-tripped through CSV and
        converted back to `.c3d`; source files are never overwritten. Prints
        the equivalent CLI command for the run.

        Launched in a subprocess because ``ColumnReorderGUI`` subclasses
        ``tk.Tk`` and must not share the main *vailá* root.
        """
        run_vaila_module("vaila.edit_csv_c3d", "vaila/edit_csv_c3d.py")

    # C_A_r4_c2
    def run_sapiens3d_kinematics(self):
        """Runs the Sapiens2 3D Kinematics module.

        Lets the user pick a Sapiens2 REC3D `.c3d` file and computes pelvis/
        thigh/shank/foot local coordinate systems plus relative Hip/Knee/
        Ankle joint rotation matrices, quaternions, and Euler/Cardan angles
        (raw and neutral-zeroed), writing CSV/JSON outputs and QC plots to a
        timestamped `processed_sapiens3d_kinematics_*` directory next to the
        input file. See `vaila/sapiens3d_kinematics.py` module docstring for
        the keypoint-mapping resolution order and the functional/surrogate
        scientific-limitation disclosure (this is not Plug-in Gait).

        Launched in a subprocess so its own Tkinter dialog never shares the
        main *vailá* root.
        """
        run_vaila_module("vaila.sapiens3d_kinematics", "vaila/sapiens3d_kinematics.py")

    # C_A_r1_c2
    def convert_c3d_csv(self):
        # Create a new window for the action choice
        """Runs the Convert C3D/CSV module.

        This function runs the Convert C3D/CSV module, which can be used to convert
        C3D files to CSV format and vice versa. It allows the user to select the
        directory containing the C3D files and choose whether to convert them to
        CSV or vice versa.

        The user will be prompted to select the directory containing the C3D files.

        """
        print("C_A_r1_c2 - def convert_c3d_csv on code line number 1589")
        from vaila.readc3d_export import convert_c3d_to_csv
        from vaila.readcsv_export import convert_csv_to_c3d

        window = Toplevel()
        window.title("Choose Action")
        # Message to the user
        label = Label(window, text="Which conversion would you like to perform?")
        label.pack(pady=10)

        # Button for C3D -> CSV
        button_c3d_to_csv = Button(
            window,
            text="C3D -> CSV",
            command=lambda: [convert_c3d_to_csv(), window.destroy()],
        )
        button_c3d_to_csv.pack(side="left", padx=20, pady=20)

        # Button for CSV -> C3D
        button_csv_to_c3d = Button(
            window,
            text="CSV -> C3D",
            command=lambda: [convert_csv_to_c3d(), window.destroy()],
        )
        button_csv_to_c3d.pack(side="right", padx=20, pady=20)

        # Button for C3D Metadata Editor & Creator
        def launch_c3d_metadata():
            window.destroy()
            from vaila.c3d_metadata import run_c3d_metadata_gui

            run_c3d_metadata_gui()

        button_metadata = Button(
            window,
            text="C3D Metadata (Edit/Create)",
            command=launch_c3d_metadata,
            bg="#e8f5e9",
        )
        button_metadata.pack(side="bottom", fill="x", padx=20, pady=(0, 10))

        # Button for Inspect C3D
        def launch_inspect():
            window.destroy()
            from vaila.readc3d_export import inspect_c3d_gui

            inspect_c3d_gui(self)

        button_inspect = Button(window, text="Inspect C3D", command=launch_inspect, bg="#e1f5fe")
        button_inspect.pack(side="bottom", padx=20, pady=(10, 5))

    def edit_c3d_metadata(self):
        """Runs the C3D Metadata Editor & Creator module."""
        from vaila.c3d_metadata import run_c3d_metadata_gui

        run_c3d_metadata_gui()

    # C_A_r1_c3
    def gapfill_split(self):
        """Runs the Linear Interpolation or Split Data module.

        This function runs the Linear Interpolation or Split Data module, which can be used to fill
        missing data in CSV files using linear interpolation or to split CSV files into two parts.

        The user will be prompted to select the directory containing the CSV files and choose
        whether to perform linear interpolation or splitting.

        """
        try:
            # Import and run with current window as parent
            from vaila.interp_smooth_split import run_fill_split_dialog

            run_fill_split_dialog(parent=self)
        except Exception:
            # Fallback: try subprocess if direct import fails
            try:
                import os
                import subprocess
                import sys

                script_path = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    "vaila",
                    "interp_smooth_split.py",
                )
                subprocess.Popen([sys.executable, script_path])
            except Exception as e2:
                messagebox.showerror("Error", f"Failed to launch interpolation module: {e2}")

    # C_A_r2_c1 - DLT/REC toolkit (coringa: Make/Rec DLT2D + DLT3D, 1DLT and MultiDLT)
    def dlt_rec_toolkit(self):
        """Chooser merging the six DLT calibration / REC reconstruction buttons.

        Make DLT2D, Rec2D 1DLT, Rec2D MultiDLT, Make DLT3D, Rec3D 1DLT, and
        Rec3D MultiDLT each keep their own unchanged handler and CLI script;
        this dialog only saves grid space in the main GUI.
        """
        dialog = Toplevel(self)
        dialog.title("DLT / REC Toolkit — 2D and 3D")
        dialog.geometry("340x480")
        dialog.transient(self)
        try:
            dialog.grab_set()
        except tk.TclError:
            with contextlib.suppress(Exception):
                self.grab_release()
            with contextlib.suppress(Exception):
                dialog.grab_set()

        Label(dialog, text="Select DLT / REC Tool", font=("Arial", 12, "bold")).pack(pady=10)

        def section(text: str) -> None:
            Label(dialog, text=text, font=("Arial", 9, "bold"), fg="gray20").pack(pady=(12, 2))

        def use_dlt2d():
            dialog.destroy()
            self.dlt2d()

        def use_rec2d_one():
            dialog.destroy()
            self.rec2d_one_dlt2d()

        def use_rec2d_multi():
            dialog.destroy()
            self.rec2d()

        def use_dlt3d():
            dialog.destroy()
            self.run_dlt3d()

        def use_rec3d_one():
            dialog.destroy()
            self.rec3d_one_dlt3d()

        def use_rec3d_multi():
            dialog.destroy()
            self.rec3d()

        section("2D calibration / reconstruction")
        Button(dialog, text="Make DLT2D", command=use_dlt2d, width=22).pack(pady=3)
        Button(dialog, text="Rec2D 1DLT", command=use_rec2d_one, width=22).pack(pady=3)
        Button(dialog, text="Rec2D MultiDLT", command=use_rec2d_multi, width=22).pack(pady=3)

        section("3D calibration / reconstruction")
        Button(dialog, text="Make DLT3D", command=use_dlt3d, width=22).pack(pady=3)
        Button(dialog, text="Rec3D 1DLT", command=use_rec3d_one, width=22).pack(pady=3)
        Button(dialog, text="Rec3D MultiDLT", command=use_rec3d_multi, width=22).pack(pady=3)

        Button(dialog, text="Cancel", command=dialog.destroy, width=12).pack(pady=10)
        dialog.bind("<Escape>", lambda e: dialog.destroy())
        dialog.focus_set()

    # (kept for the DLT/REC toolkit chooser and headless CLI addressing)
    def dlt2d(self):
        """Runs the DLT2D module.

        This function runs the DLT2D module, which can be used to perform 2D direct linear
        transformation (DLT) calibration of a camera. The module will then generate a
        calibration file that can be used for 2D reconstruction.

        The user will be prompted to select the directory containing the CSV files and
        input the sample rate and start and end indices for analysis.

        """
        from vaila import dlt2d

        dlt2d.run_dlt2d()

    # (sub-tool of dlt_rec_toolkit)
    def rec2d_one_dlt2d(self):
        """Runs the Reconstruction 2D module with one DLT2D.

        This function runs the Reconstruction 2D module with one DLT2D, which can be used to
        perform 2D reconstruction of 2D coordinates using a single DLT parameters file.

        The user will be prompted to select the directory containing the CSV files and
        input the sample rate and start and end indices for analysis.

        """
        from vaila import rec2d_one_dlt2d

        rec2d_one_dlt2d.run_rec2d_one_dlt2d()

    # (sub-tool of dlt_rec_toolkit)
    def rec2d(self):
        """Runs the Reconstruction 2D module.

        This function runs the Reconstruction 2D module, which can be used to perform 2D
        reconstruction of 2D coordinates using a set of DLT parameters files.

        The user will be prompted to select the directory containing the CSV files and
        input the sample rate and start and end indices for analysis.

        """
        from vaila import rec2d

        rec2d.run_rec2d()

    # (sub-tool of dlt_rec_toolkit)
    def run_dlt3d(self):
        """Run DLT module in multiplatform."""
        try:
            from vaila import dlt3d

            dlt3d.main()
        except Exception as e:
            messagebox.showerror("Error", f"Error running dlt3d.py: {e}")

    # (sub-tool of dlt_rec_toolkit)
    def rec3d_one_dlt3d(self):
        """Runs the Reconstruction 3D module with one DLT3D.

        This function runs the Reconstruction 3D module with one DLT3D, which can be used to
        perform 3D reconstruction of 3D coordinates using a single DLT parameters file.

        The user will be prompted to select the directory containing the CSV files and
        input the sample rate and start and end indices for analysis.

        """
        from vaila import rec3d_one_dlt3d

        rec3d_one_dlt3d.run_rec3d_one_dlt3d()

    # (sub-tool of dlt_rec_toolkit)
    def rec3d(self):
        """Runs the Reconstruction 3D module.

        This function runs the Reconstruction 3D module with multiple DLT3D, which can be used to
        perform 3D reconstruction of 3D coordinates using multiple DLT parameters files.

        The user will be prompted to select the directory containing the CSV files and
        input the sample rate and start and end indices for analysis.

        """
        from vaila import rec3d

        rec3d.run_rec3d()

    # C_A_r2_c3 - Sync Multi-Rate
    def sync_multirate(self):
        """Synchronize two C3D files captured at different rates (vaila/sync_multirate.py).

        Offset from event pairs (offset + linear drift with 2+ pairs) or cross-correlation
        of one marker/axis per file, trim, common-rate resampling (cubic/linear), and
        export of .c3d/.csv, sync_report.csv and sync_plot.png.
        """
        print("Launching: vaila.sync_multirate")
        run_vaila_module("vaila.sync_multirate", "vaila/sync_multirate.py")

    # C_A_r3_c1 - Chessboard Calib
    def chessboard_calib(self):
        """Multi-camera chessboard calibration (vaila/chessboard_calib.py).

        Calibrates intrinsics, frame offsets and extrinsics from one chessboard video per
        camera and exports ``.dlt3d`` files for Rec3D plus intrinsics TOML files for Distort
        CSV. Runs in its own process (Tk dialog, then the terminal shows progress).
        """
        print("Launching: vaila.chessboard_calib")
        run_vaila_module("vaila.chessboard_calib", "vaila/chessboard_calib.py")

    # C_A_r4_c1 - ReID Marker
    def reid_marker(self):
        """Runs the ReID Marker module."""
        from vaila import reid_markers

        reid_markers.create_gui_menu()

    # C_A_r4_c2
    # def vaila(self):

    # C_A_r4_c3
    # def vaila(self):

    # C_B_r1_c1
    def extract_png_from_videos(self):
        """Open the Video ↔ PNG tool (extract / create / select frames)."""
        from vaila.extractpng import run_extractpng_gui

        run_extractpng_gui(parent=self)

    def crop_faces_atletas(self):
        """Runs the athlete face crop module (Markerless 2D → Crop Face)."""
        from vaila import crop_faces_atletas

        crop_faces_atletas.run_crop_faces_atletas_gui(parent=self)

    # C_B_r1_c2
    def planar_geometry_tracker(self):
        """Open planar-geometry tracker (Video and Image → Planar Geo).

        Also available inside getpixelvideo as the **Geo Homog** toolbar button.
        """
        from vaila.planar_geometry_tracker import run_planar_geometry_tracker_gui

        run_planar_geometry_tracker_gui(parent=self)

    # C_B_r1_c3
    def draw_box(self):
        """Runs the video box drawing module.

        This function runs the video box drawing module, which can be used to
        draw a box around a region of interest in video files. The module will
        prompt the user to select the directory containing the video files and
        input the coordinates for the box.

        """
        from vaila import drawboxe

        drawboxe.run_drawboxe()

    # C_B_r2_c1
    def compress_videos_gui(self):
        """Runs the video compression module with format selection dialog.

        This function opens a dialog to choose between H.264, H.265, and H.266 compression formats,
        then launches the appropriate compression module.

        """
        # Create dialog window for compression format selection
        dialog = tk.Toplevel(self)
        dialog.title("Select Video Compression Format")
        dialog.geometry("400x600")
        dialog.transient(self)  # Make dialog modal
        dialog.lift()
        dialog.attributes("-topmost", True)
        dialog.update_idletasks()
        dialog.attributes("-topmost", False)
        dialog.focus_force()
        dialog.grab_set()

        # Main frame with padding
        main_frame = tk.Frame(dialog, padx=20, pady=20)
        main_frame.pack(fill="both", expand=True)

        # Title
        tk.Label(
            main_frame,
            text="Select Video Compression Format",
            font=("Arial", 14, "bold"),
        ).pack(pady=(0, 20))

        # Description
        tk.Label(
            main_frame,
            text="Choose the compression format for your videos:",
            font=("Arial", 10),
        ).pack(pady=(0, 20))

        # Button frame
        button_frame = tk.Frame(main_frame)
        button_frame.pack(pady=10)

        def run_h264():
            dialog.destroy()
            try:
                from vaila import compress_videos_h264

                compress_videos_h264.compress_videos_h264_gui()
            except Exception as e:
                messagebox.showerror("Error", f"Failed to launch H.264 compression: {e}")

        def run_h265():
            dialog.destroy()
            try:
                from vaila import compress_videos_h265

                compress_videos_h265.compress_videos_h265_gui()
            except Exception as e:
                messagebox.showerror("Error", f"Failed to launch H.265 compression: {e}")

        def run_h266():
            dialog.destroy()
            try:
                from vaila import compress_videos_h266

                compress_videos_h266.compress_videos_h266_gui()
            except Exception as e:
                messagebox.showerror("Error", f"Failed to launch H.266 compression: {e}")

        # H.264 button
        h264_btn = tk.Button(
            button_frame,
            text="H.264 (AVC)\nFast encoding, larger files",
            command=run_h264,
            width=25,
            height=3,
            font=("Arial", 10),
        )
        h264_btn.pack(pady=5)

        # H.265 button
        h265_btn = tk.Button(
            button_frame,
            text="H.265 (HEVC)\nSlower encoding, smaller files",
            command=run_h265,
            width=25,
            height=3,
            font=("Arial", 10),
        )
        h265_btn.pack(pady=5)

        # H.266 button
        h266_btn = tk.Button(
            button_frame,
            text="H.266 (VVC)\nVery slow encoding, smallest files",
            command=run_h266,
            width=25,
            height=3,
            font=("Arial", 10),
        )
        h266_btn.pack(pady=5)

        # Cancel button
        cancel_btn = tk.Button(
            button_frame, text="Cancel", command=dialog.destroy, width=15, height=2
        )
        cancel_btn.pack(pady=10)

        # Center the dialog on screen
        dialog.update_idletasks()
        width = dialog.winfo_width()
        height = dialog.winfo_height()
        x = (dialog.winfo_screenwidth() // 2) - (width // 2)
        y = (dialog.winfo_screenheight() // 2) - (height // 2)
        dialog.geometry(f"{width}x{height}+{x}+{y}")

        # Wait for the dialog to be closed
        self.wait_window(dialog)

    # C_B_r2_c2
    def vaila_gui(self):
        """Placeholder for future implementation."""
        self.show_vaila_message()

    # C_B_r2_c3
    def sync_videos(self):
        """Open the fast Pygame multi-camera synchronization player.

        Launched out-of-process like getpixelvideo/cutvideo. Running syncvid
        in-process with ``parent=self`` left Tk file dialogs under the SDL
        window (pointer grab, mouse frozen, keyboard still worked).
        """
        run_vaila_module("vaila.syncvid", "vaila/syncvid.py")

    # C_B_r3_c1
    def getpixelvideo(self):
        """Runs the video pixel marking module.

        This function runs the video pixel marking module, which can be used to
        mark specific pixels in a video file. The module will prompt the user to
        select the directory containing the video files and input the coordinates
        and sample rate for analysis.

        """
        run_vaila_module("vaila.getpixelvideo", "vaila/getpixelvideo.py")

    # C_B_r3_c2
    def count_frames_in_videos(self):
        """Metadata info chooser: extract metadata or adjust real FPS."""
        dialog, place_button, _place_section = self._build_grid_chooser_dialog(
            "Metadata info",
            width=420,
            height=220,
            columns=1,
        )

        def _extract():
            dialog.destroy()
            _print_chooser_launch(
                "Metadata info",
                "Extract metadata",
                "uv run vaila/numberframes.py --dir /path/to/videos --cli",
            )
            from vaila import numberframes

            numberframes.count_frames_in_videos()

        def _adjust_fps():
            dialog.destroy()
            _print_chooser_launch(
                "Metadata info",
                "Adjust real FPS",
                "uv run vaila/numberframes.py --set-fps 29.97 --dir /path/to/videos --cli",
                note="Use the capture/real FPS (float or num/den). Remux keeps all frames.",
            )
            from vaila import numberframes

            numberframes.adjust_videos_fps()

        place_button("Extract metadata", _extract, width=28)
        place_button("Adjust real FPS", _adjust_fps, width=28)
        dialog.bind("<Escape>", lambda _e: dialog.destroy())

    # C_B_r3_c3
    def process_videos_gui(self):
        """Runs the video processing module.

        This function runs the video processing module, which can be used to
        process video files. The module will prompt the user to select the
        directory containing the video files and input the processing parameters.

        """
        from vaila import videoprocessor

        videoprocessor.process_videos_gui()

    # C_B_r4_c1
    def run_distortvideo(self):
        """Runs the Lens Distortion Correction Module.

        This method provides options to correct lens distortion in either videos or CSV/DAT coordinate files,
        or via an interactive GUI. All use the same camera calibration parameters.
        """
        print("C_B_r4_c1 - def run_distortvideo on code line number 1846")
        # bring in everything we need
        from tkinter import Button, Label, Toplevel

        from vaila import (
            vaila_datdistort,
            vaila_distortvideo_gui,
            vaila_lensdistortvideo,
        )

        # Create dialog window
        dialog = Toplevel(self)
        dialog.title("Choose Distortion Correction Type")
        dialog.geometry("300x300")  # enlarged for the third option

        # Descriptive label
        Label(dialog, text="Select the type of distortion correction:", pady=10).pack()

        # Video Correction
        Button(
            dialog,
            text="Video Correction",
            command=lambda: (
                vaila_lensdistortvideo.run_distortvideo(),
                dialog.destroy(),
            ),
        ).pack(pady=5)

        # Interactive GUI Correction
        Button(
            dialog,
            text="Interactive Distortion Correction",
            command=lambda: (
                vaila_distortvideo_gui.run_distortvideo_gui(),
                dialog.destroy(),
            ),
        ).pack(pady=5)

        # CSV/DAT Coordinates Correction
        Button(
            dialog,
            text="CSV/DAT Coordinates Correction",
            command=lambda: (
                vaila_datdistort.run_datdistort(),
                dialog.destroy(),
            ),
        ).pack(pady=5)

        # Cancel button
        Button(dialog, text="Cancel", command=dialog.destroy).pack(pady=10)

        # Make dialog modal
        dialog.transient(self)
        dialog.grab_set()
        self.wait_window(dialog)

    # C_B_r4_c2
    def cut_video(self):
        """Runs the video cutting module.

        This function runs the video cutting module, which can be used to
        cut a video file. The module will prompt the user to select the video
        file and input the start and end times for cutting.

        """
        # Run in a separate process: cutvideo creates its own Tk root and a
        # blocking pygame event loop. Running it in-process shares the Tcl/Tk
        # interpreter with the main vailá GUI and freezes it on exit
        # (same dispatch pattern as getpixelvideo).
        run_vaila_module("vaila.cutvideo", "vaila/cutvideo.py")

    def video_stabilizer(self):
        """Open one persistent child window for fixed-scene stabilization."""
        from vaila.video_stabilizer import run_video_stabilizer_gui

        app = getattr(self, "_video_stabilizer_app", None)
        if app is not None and app.root.winfo_exists():
            app.root.lift()
            app.root.focus_set()
        else:
            self._video_stabilizer_app = run_video_stabilizer_gui(parent=self)

    def resize_video(self):
        """Runs the video resizing module.

        This function runs the video resizing module, which can be used to
        resize video files. The module will prompt the user to select the
        directory containing the video files and input the sample rate and start
        and end indices for analysis.
        """
        from vaila import resize_video

        resize_video.run_resize_video(parent=self)

    # C_B_r5_c1
    def ytdownloader(self):
        """Runs the YouTube downloader module.

        This function runs the YouTube downloader module, which can be used to
        download videos (MP4) or audio (MP3) from YouTube with per-video quality
        selection.
        """
        print(">> vaila/vaila_ytdown: launcher CLI")
        try:
            from vaila.cli_highlight import print_gui_cli_mirror
        except ImportError:
            from cli_highlight import print_gui_cli_mirror  # ty: ignore[unresolved-import]

        print_gui_cli_mirror(
            "vaila/vaila_ytdown",
            ["uv", "run", "--no-sync", "vaila/vaila_ytdown.py"],
            note="Launcher CLI (opens GUI; use --no-gui with -u URL or -f FILE for CLI):",
        )
        from vaila import vaila_ytdown

        vaila_ytdown.run_ytdown()

    # C_B_r5_c2
    def run_iaudiovid(self):
        """Runs the Insert Audio module.

        This function runs the Insert Audio module, which can be used to
        insert audio into video files. The module will prompt the user to select
        the directory containing the video files and input the sample rate and start
        and end indices for analysis.
        """
        from vaila import vaila_iaudiovid

        vaila_iaudiovid.run_iaudiovid()

    # C_B_r5_c3
    def remove_duplicate_frames(self):
        """Runs the Remove Duplicate Frames module.

        This function runs the Remove Duplicate Frames module, which can be used to
        remove duplicate frames from video files.
        """
        from vaila import remove_frames2sync

        remove_frames2sync.run_remove_frames2sync()

    # C_C_r1_c1
    def show_c3d_data(self):
        """Runs a C3D file viewer. Offers a choice between Open3D and PyVista viewers.

        Opens a dialog to select which viewer to use; both will prompt the user
        to select the C3D file to view.
        """
        dialog = Toplevel(self)
        dialog.title("Choose C3D viewer")
        dialog.geometry("340x180")

        tk.Label(dialog, text="Select which viewer to use:", pady=10).pack()

        def open_open3d():
            dialog.destroy()
            from vaila.viewc3d import run_viewc3d

            print(">> vaila/viewc3d: launcher CLI")
            try:
                from vaila.cli_highlight import print_gui_cli_mirror
            except ImportError:
                from cli_highlight import (  # ty: ignore[unresolved-import]
                    print_gui_cli_mirror,
                )
            print_gui_cli_mirror(
                "vaila/viewc3d",
                ["uv", "run", "vaila/viewc3d.py"],
                note="Equivalent CLI (file dialog if no path):",
            )
            run_viewc3d()

        def open_pyvista():
            dialog.destroy()
            from vaila.viewc3d_pyvista import MokkaLikeViewer, build_viewc3d_pyvista_cli

            print(">> vaila/viewc3d_pyvista: launcher CLI")
            try:
                from vaila.cli_highlight import print_gui_cli_mirror
            except ImportError:
                from cli_highlight import (  # ty: ignore[unresolved-import]
                    print_gui_cli_mirror,
                )
            print_gui_cli_mirror(
                "vaila/viewc3d_pyvista",
                build_viewc3d_pyvista_cli(),
                note="Equivalent CLI (multi-select dialog; use -i a.c3d b.c3d for files):",
            )
            MokkaLikeViewer()

        def open_showc3d():
            dialog.destroy()
            from vaila.showc3d import show_c3d

            print(">> vaila/showc3d: launcher CLI")
            try:
                from vaila.cli_highlight import print_gui_cli_mirror

                print_gui_cli_mirror(
                    "vaila/showc3d",
                    ["uv", "run", "vaila/showc3d.py"],
                    note="Equivalent CLI (Matplotlib C3D viewer):",
                )
            except ImportError:
                pass
            show_c3d()

        tk.Button(dialog, text="Open3D viewer", command=open_open3d, width=24).pack(pady=3)
        tk.Button(dialog, text="PyVista viewer", command=open_pyvista, width=24).pack(pady=3)
        tk.Button(dialog, text="Matplotlib viewer (showc3d)", command=open_showc3d, width=24).pack(
            pady=3
        )

    # C_C_r1_c2
    def show_csv_file(self):
        """Runs the CSV file viewer module.

        This function runs the CSV file viewer module, which can be used to
        view CSV files. The module will prompt the user to select the CSV file
        to view.

        """
        from vaila.readcsv import show_csv

        show_csv()

    # C_C_r4_c1
    def animation_blender(self):
        """Opens a rec3d reconstruction in Blender, fully set up.

        Launches Blender on the run's ``*_blender_skeleton_viz.py`` companion
        script (regenerating it when missing), so the BVH, mesh sequence,
        skeleton bones, scene rate and frame range are all in place on
        startup — the steps Blender's own importers skip.
        """
        from vaila import blender_viz

        blender_viz.run_blender_viz()

    # C_C_r1_c3
    def plot_2d_data(self):
        """Runs the plot_2d_data module.

        This function runs the plot_2d_data module, which can be used to
        visualize data from CSV files using Matplotlib, with column selection
        interface and line animation.

        """
        from vaila import vailaplot2d

        vailaplot2d.run_plot_2d()

    # C_C_r2_c2
    def plot_3d_data(self):
        """Runs the 3D data plotting module.

        This function runs the 3D data plotting module, which can be used to
        plot 3D data from CSV files. The module will prompt the user to select
        the CSV file and input the plotting parameters.

        """
        from vaila import vailaplot3d

        vailaplot3d.run_plot_3d()

    # C_C_r3_c1
    def draw_sports_fields_courts(self) -> None:
        """Pick soccer, tennis, or another court model; Help opens HTML in the browser."""
        help_html = os.path.join(vaila_dir, "vaila", "help", "sports_fields_courts.html")
        dlg = tk.Toplevel(self)
        dlg.title("Draw Sports")
        dlg.geometry("480x360")
        dlg.transient(self)
        dlg.grab_set()

        choice = tk.StringVar(value="soccer")

        tk.Label(
            dlg,
            text="Select playing surface:",
            font=("Arial", 10, "bold"),
        ).pack(anchor=tk.W, padx=14, pady=(14, 4))

        options = [
            ("soccer", "Soccer field (vailá ref, point_number do modelo)"),
            (
                "fifa_dataset",
                "Soccer field (dataset ref, canonical keypoints 0..31 para labeling)",
            ),
            (
                "kiki",
                "Soccer Field Kiki 49 KP (32 pitch lines + 17 3D features)",
            ),
            ("tennis", "Tennis court (ITF 23.77 × 10.97 m)"),
            ("basketball", "Basketball (FIBA 28 × 15 m)"),
            ("volleyball", "Volleyball (FIVB 18 × 9 m)"),
            ("futsal", "Futsal (FIFA 40 × 20 m)"),
            ("handball", "Handball (IHF 40 × 20 m)"),
        ]
        for val, caption in options:
            Radiobutton(dlg, text=caption, variable=choice, value=val).pack(
                anchor=tk.W, padx=28, pady=2
            )

        btn_row = tk.Frame(dlg)
        btn_row.pack(pady=18)

        def on_help() -> None:
            hp = Path(help_html)
            if hp.is_file():
                webbrowser.open_new_tab(hp.as_uri())
            else:
                messagebox.showwarning("Help", f"Help file not found:\n{help_html}")

        def on_ok() -> None:
            sel = choice.get()
            dlg.destroy()
            from vaila import drawsportsfields

            try:
                drawsportsfields.run_drawsportsfields(sel)
            except Exception as exc:
                messagebox.showerror("Draw Sports", str(exc))

        def on_cancel() -> None:
            dlg.destroy()

        tk.Button(btn_row, text="Help", width=10, command=on_help).pack(side=tk.LEFT, padx=6)
        tk.Button(btn_row, text="OK", width=10, command=on_ok).pack(side=tk.LEFT, padx=6)
        tk.Button(btn_row, text="Cancel", width=10, command=on_cancel).pack(side=tk.LEFT, padx=6)

    # C_C_r3_c2
    def run_stroboscopic(self):
        """Runs the Stroboscopic Image Generator module."""
        run_vaila_module("vaila.vaila_stroboscopic", "vaila/vaila_stroboscopic.py")

    # C_C_r3_c2
    # def vaila(self):

    # C_C_r3_c3
    # def vaila(self):

    # C_C_r4_c1
    # def vaila(self):

    # C_C_r4_c2
    # def vaila(self):

    # C_C_r4_c3
    # def vaila(self):

    # Help, Exit and About
    def display_help(self):
        """Open the main HTML help index in the default web browser."""
        help_file_path = Path(__file__).parent / "vaila" / "help" / "index.html"
        if help_file_path.exists():
            webbrowser.open_new_tab(help_file_path.resolve().as_uri())
        else:
            messagebox.showerror("Error", f"Help file not found:\n{help_file_path}")

    def run_gpu_test(self):
        """Run GPU, PyTorch, CUDA, and AI model diagnostics (terminal report + GUI dialog)."""
        print("\n" + "=" * 60)
        print("Launching: GPU & AI Stack Diagnostics (vaila.gputest)")
        print(">> Equivalent launch CLI: uv run --no-sync python vaila/gputest.py")
        print(
            "Validating: PyTorch, CUDA, sam3dinov3.py, sam3sapiens2.py, "
            "markerless2d_yolo26.py, yolov26track.py"
        )
        print("=" * 60 + "\n")
        try:
            from vaila.gputest import show_gpu_diagnostics_dialog
        except ImportError:
            from gputest import show_gpu_diagnostics_dialog  # ty: ignore[unresolved-import]

        show_gpu_diagnostics_dialog(parent=self)

    def open_link(self, event=None):
        import webbrowser

        webbrowser.open("https://github.com/vaila-multimodaltoolbox/vaila")

    # -- Update check (git fetch origin/main, or pyproject fallback) ---------
    def _start_update_check(self, force: bool = False, manual: bool = False):
        """Kick off a background update check and start polling for its result."""
        import queue

        from vaila.update_checker import check_for_updates_async

        result_queue: queue.Queue = queue.Queue()
        check_for_updates_async(result_queue.put, force=force)
        self._poll_update_check(result_queue, manual=manual)

    def _poll_update_check(self, result_queue, manual: bool):
        """Tkinter is not thread-safe: hop the worker-thread result back onto
        the GUI thread by polling the queue with `after` instead of touching
        widgets from the background thread."""
        import queue

        try:
            result = result_queue.get_nowait()
        except queue.Empty:
            self.after(300, lambda: self._poll_update_check(result_queue, manual=manual))
            return
        self._handle_update_check_result(result, manual=manual)

    def _handle_update_check_result(self, result, manual: bool):
        if not manual:  # the check at startup: say whether this vailá is current
            try:
                from vaila.update_checker import startup_status_line

                print(startup_status_line(result))
            except Exception:  # a status line is a convenience, never fatal
                pass
        if result.update_available:
            self._show_update_available_dialog(result)
        elif manual:
            if result.checked:
                if result.is_git_repo:
                    commit_line = result.local_commit or "?"
                    behind_line = (
                        f"{result.commits_behind} commit(s) behind origin/main."
                        if result.commits_behind
                        else "In sync with origin/main."
                    )
                    messagebox.showinfo(
                        "vailá - Check for Updates",
                        "You're up to date.\n\n"
                        f"Package: v{result.local_version}\n"
                        f"Commit: {commit_line}\n"
                        f"{behind_line}",
                    )
                else:
                    messagebox.showinfo(
                        "vailá - Check for Updates",
                        "You're up to date.\n\n"
                        f"Installed: v{result.local_version}\n"
                        f"Latest on GitHub (main): v{result.remote_version}",
                    )
            else:
                from vaila.update_checker import describe_update_error

                ssh_detected = getattr(result, "ssh_origin_detected", False)
                detail = describe_update_error(result.error, ssh_detected)
                if result.is_git_repo:
                    if ssh_detected:
                        fix_now = messagebox.askyesno(
                            "vailá - Check for Updates",
                            f"{detail}\n\nSwitch 'origin' to HTTPS now and retry?",
                        )
                        if fix_now:
                            from vaila.update_checker import fix_ssh_remote

                            changed, fix_message = fix_ssh_remote()
                            messagebox.showinfo("vailá - Fix Remote", fix_message)
                            if changed:
                                self._start_update_check(force=True, manual=manual)
                            return
                    else:
                        messagebox.showwarning(
                            "vailá - Check for Updates",
                            f"Could not check git for updates.\n\n{detail}\n\n"
                            "Ensure git is installed and origin/main is configured.",
                        )
                else:
                    messagebox.showwarning(
                        "vailá - Check for Updates",
                        "Could not reach GitHub to check for updates.\n"
                        "Check your internet connection and try again.",
                    )

    def _show_update_available_dialog(self, result):
        from vaila.update_checker import (
            fix_ssh_remote,
            get_git_pull_command,
            get_install_command,
            git_pull_async,
            skip_version,
        )

        is_git = result.is_git_repo
        ssh_detected = getattr(result, "ssh_origin_detected", False)
        command = get_git_pull_command() if is_git else get_install_command()

        dlg = tk.Toplevel(self)
        dlg.title("vailá - Update Available")
        dlg.geometry("680x340" if (is_git and ssh_detected) else "680x300" if is_git else "640x260")
        dlg.transient(self)

        if is_git:
            summary = (
                f"New commit(s) on origin/main are not in your local clone.\n\n"
                f"Package: v{result.local_version}\n"
                f"Local: {result.local_commit}    →    origin/main: {result.remote_commit}\n"
                f"Behind by: {result.commits_behind} commit(s)\n\n"
                "Update now with git pull, or copy the command below:"
            )
            if ssh_detected:
                summary += (
                    "\n\nNote: your 'origin' remote uses SSH (git@github.com:...), which "
                    "needs a GitHub SSH key most machines don't have. 'Update Now' "
                    "switches it to HTTPS first."
                )
        else:
            summary = (
                f"A new version of vailá is available on GitHub (main branch).\n\n"
                f"Installed: v{result.local_version}    →    Latest: v{result.remote_version}\n\n"
                "Run this command in your terminal to update:"
            )

        tk.Label(dlg, text=summary, justify="left", anchor="w").pack(
            fill="x", padx=12, pady=(12, 6)
        )

        cmd_text = tk.Text(dlg, height=3, wrap="word")
        cmd_text.insert("1.0", command)
        cmd_text.config(state="disabled")
        cmd_text.pack(fill="x", padx=12, pady=6)

        status_var = tk.StringVar(value="")
        status_label = tk.Label(dlg, textvariable=status_var, fg="blue", anchor="w", justify="left")
        status_label.pack(fill="x", padx=12)

        btn_row = tk.Frame(dlg)
        btn_row.pack(pady=10)

        def do_copy():
            self.clipboard_clear()
            self.clipboard_append(command)

        def do_open_github():
            import webbrowser

            webbrowser.open("https://github.com/vaila-multimodaltoolbox/vaila")

        def do_skip():
            target = result.remote_commit if is_git else result.remote_version
            if target:
                skip_version(target)
            dlg.destroy()

        def on_pull_done(pull_result):
            if pull_result.success:
                status_var.set("Update complete. Restart vailá to use the new files.")
                messagebox.showinfo(
                    "vailá - Update Complete",
                    f"{pull_result.message}\n\nRestart vailá to load the update.",
                )
            else:
                status_var.set("git pull failed — see message.")
                messagebox.showerror("vailá - Update Failed", pull_result.message)

        def do_pull():
            if not is_git:
                return
            if ssh_detected:
                status_var.set("Switching origin to HTTPS…")
                dlg.update_idletasks()
                changed, fix_message = fix_ssh_remote()
                if not changed:
                    status_var.set(fix_message)
                    messagebox.showerror("vailá - Fix Remote Failed", fix_message)
                    return
            status_var.set("Running git pull…")
            import queue

            pull_queue: queue.Queue = queue.Queue()
            git_pull_async(pull_queue.put)

            def poll_pull():
                try:
                    pull_result = pull_queue.get_nowait()
                except queue.Empty:
                    dlg.after(300, poll_pull)
                    return
                on_pull_done(pull_result)

            poll_pull()

        tk.Button(btn_row, text="Copy Command", command=do_copy, width=14).pack(side="left", padx=4)
        if is_git:
            tk.Button(btn_row, text="Update Now", command=do_pull, width=14).pack(
                side="left", padx=4
            )
        tk.Button(btn_row, text="Open GitHub", command=do_open_github, width=14).pack(
            side="left", padx=4
        )
        skip_label = "Skip This Commit" if is_git else "Skip This Version"
        tk.Button(btn_row, text=skip_label, command=do_skip, width=16).pack(side="left", padx=4)
        tk.Button(btn_row, text="Remind Me Later", command=dlg.destroy, width=14).pack(
            side="left", padx=4
        )

    def open_terminal_shell(self):
        """Open the vailá imagination & environment inspector dialog, terminal, and ipython guide."""
        from vaila.vaila_env import run_vaila_env_gui

        run_vaila_env_gui(self)

    def quit_app(self):
        """Quits the Multimodal Toolbox application.

        This method is called when the user clicks the "Exit" menu option.
        It first calls the `destroy` method on the root window to close the
        application window, and then kills the process using the `os.kill`
        method to ensure that any spawned processes are also terminated.

        """
        self.destroy()
        os.kill(os.getpid(), signal.SIGTERM)

    def plot_2d(self):
        """Runs the 2D plotting module.

        This function runs the 2D plotting module, which can be used to
        create 2D plots from data files.

        """
        from vaila.vailaplot2d import run_plot_2d

        run_plot_2d()

    def plot_3d(self):
        """Runs the 3D plotting module.

        This function runs the 3D plotting module, which can be used to
        create 3D plots from data files.

        """
        from vaila.vailaplot3d import run_plot_3d

        run_plot_3d()

    # Soccer Tools -> Pynalty
    def pynalty(self):
        """Runs the Pynalty analysis tool."""
        run_vaila_module("vaila.pynalty", "vaila/pynalty.py")

    # B5_r6_c1 - Sprint
    def sprint(self):
        """Runs the Sprint analysis tool."""
        run_vaila_module("vaila.vailasprint", "vaila/vailasprint.py")

    # B5_r6_c2 - Face Mesh
    def face_mesh_analysis(self):
        """Runs the Face Mesh analysis tool."""
        print("\n" + "=" * 60)
        print("Launching: vaila.mp_facemesh")
        print("Features: MediaPipe FaceMesh with GPU/CPU selection")
        print("=" * 60 + "\n")
        run_vaila_module("vaila.mp_facemesh", "vaila/mp_facemesh.py")

    # B5_r6_c3 - tugturn
    def tugturn(self):
        """Runs the tugturn analysis tool."""
        print("\n" + "=" * 60)
        print("Launching: vaila.tugturn")
        print("Features: tugturn 3D Analysis")
        print("=" * 60 + "\n")
        run_vaila_module("vaila.tugturn", "vaila/tugturn.py")

    # B5_r6_c4 - SAM 3 video segmentation
    def sam_video(self):
        """Runs SAM 3 text-prompt video segmentation (optional extra: sam)."""
        if importlib.util.find_spec("sam3") is None:
            _print_sam3_install_instructions()
            messagebox.showerror(
                "SAM 3 not installed",
                _sam3_install_instructions(),
                parent=self,
            )
            return

        pre = messagebox.askyesnocancel(
            "SAM 3 — requirements",
            "SAM 3 video needs:\n"
            "• NVIDIA GPU + CUDA on this machine\n"
            "• VRAM: 24-32 GiB recommended; 8 GiB works in small chunks (see vaila/help/gpu_guide.md)\n"
            "• Hugging Face: accept the license for facebook/sam3, then in a terminal:\n"
            "    uv run --no-sync hf auth login\n"
            "  (same account that has access; use --force if the wrong user is cached)\n"
            "• Or download weights: uv run --no-sync vaila/vaila_sam.py --download-weights\n"
            "  into vaila/models/sam3/sam3.pt\n\n"
            "Quick test (terminal):\n"
            "  uv run --no-sync vaila/vaila_sam.py -i tests/SAM/test1000.mp4 -o tests/SAM/ -t person\n\n"
            "Yes = open the Hugging Face model page in your browser\n"
            "No = continue to the SAM window\n"
            "Cancel = stop",
            parent=self,
        )
        if pre is None:
            return
        if pre:
            webbrowser.open("https://huggingface.co/facebook/sam3")

        print("\n" + "=" * 60)
        print("Launching: vaila.vaila_sam")
        print(">> Equivalent launch CLI: uv run --no-sync python -u vaila/vaila_sam.py")
        print("Features: SAM 3 video masks (CUDA + Hugging Face auth)")
        print(
            "A separate SAM window opens; if you do not see it, check the task bar / other workspace."
        )
        print("=" * 60 + "\n")
        run_vaila_module("vaila.vaila_sam", "vaila/vaila_sam.py", extra_py_flags=("-u",))

    def sapiens_video(self):
        """Runs Meta Sapiens2 308-keypoint pose estimation on video (optional extra: sapiens)."""
        if importlib.util.find_spec("sapiens") is None:
            _print_sapiens_install_instructions()
            messagebox.showerror(
                "Sapiens2 not installed",
                _sapiens_install_instructions(),
                parent=self,
            )
            return

        pre = messagebox.askyesnocancel(
            "Sapiens2 Pose — requirements",
            "Sapiens2 Pose needs:\n"
            "• NVIDIA GPU + CUDA on this machine\n"
            "• VRAM: 24-32 GiB recommended; 8 GiB works in small chunks (see vaila/help/gpu_guide.md)\n"
            "• Bootstrap: bash bin/setup_sapiens2.sh\n"
            "  (clones .local/third_party/sapiens2/ + downloads pose + DETR weights)\n"
            "• Optional: uv sync --extra sapiens\n\n"
            "Quick test (terminal):\n"
            "  uv run --no-sync vaila/vaila_sapiens.py \\\n"
            "    -i tests/markerless_2d_analysis/ -o /tmp/sapiens_out --model 1b\n\n"
            "Yes = open the Hugging Face model collection in your browser\n"
            "No = continue to the Sapiens2 window\n"
            "Cancel = stop",
            parent=self,
        )
        if pre is None:
            return
        if pre:
            webbrowser.open("https://huggingface.co/facebook/sapiens2")

        print("\n" + "=" * 60)
        print("Launching: vaila.vaila_sapiens")
        print(">> Equivalent launch CLI: uv run --no-sync python -u vaila/vaila_sapiens.py")
        print("Features: Sapiens2 308-keypoint pose (CUDA + HF weights)")
        print(
            "A separate Sapiens2 window opens; if you do not see it, check the task bar / other workspace."
        )
        print("=" * 60 + "\n")
        run_vaila_module("vaila.vaila_sapiens", "vaila/vaila_sapiens.py", extra_py_flags=("-u",))

    def sam3sapiens2_video(self):
        """Run Sapiens2 pose guided by SAM3 bbox, contours, and persistent IDs."""
        missing: list[str] = []
        if importlib.util.find_spec("sam3") is None:
            missing.append("SAM3: uv sync --extra sam")
        if importlib.util.find_spec("sapiens") is None:
            missing.append(
                "Sapiens2: uv sync --extra sapiens && bash bin/setup_sapiens2.sh (or uv pip install -e .local/third_party/sapiens2)"
            )
        if missing:
            cli_hint = (
                ">> Required CLI install commands:\n"
                "   bash bin/setup_pyproject.sh --target=cuda --extras=sam,sapiens --yes\n"
                "   bash bin/setup_sapiens2.sh\n"
                "   uv pip install -e .local/third_party/sapiens2\n"
            )
            print("\n" + "=" * 72, file=sys.stderr)
            print("[ERROR] SAM3+Sapiens2 — Missing dependencies:", file=sys.stderr)
            for m in missing:
                print(f"  • {m}", file=sys.stderr)
            print("\n" + cli_hint, file=sys.stderr)
            print("=" * 72 + "\n", file=sys.stderr)
            messagebox.showerror(
                "SAM3+Sapiens2 — dependencies",
                "Install CUDA pipelines before running:\n\n"
                + "\n".join(missing)
                + "\n\n"
                + cli_hint,
                parent=self,
            )
            return

        print("\n" + "=" * 60)
        print("Launching: vaila.sam3sapiens2")
        print(">> Equivalent launch CLI: uv run --no-sync python -u vaila/sam3sapiens2.py")
        print("Features: SAM3 bbox/contour/ID -> DETR-free Sapiens2 308-keypoint pose")
        print("SAM3 remains the identity authority; Sapiens2 does not reassign IDs.")
        print("=" * 60 + "\n")
        run_vaila_module(
            "vaila.sam3sapiens2",
            "vaila/sam3sapiens2.py",
            extra_py_flags=("-u",),
        )

    def sam3dinov3_video(self):
        """Markerless 3D: SAM3 boxes/masks drive SAM 3D Body (DINOv3) mesh recovery."""
        missing: list[str] = []
        if importlib.util.find_spec("sam3") is None:
            missing.append("SAM3: uv sync --extra sam")
        if importlib.util.find_spec("sam_3d_body") is None:
            missing.append("SAM 3D Body: bash bin/setup_fifa_sam3d.sh")

        weights_dir = Path(__file__).parent / "vaila" / "models" / "sam-3d-dinov3"
        if not (weights_dir / "model.ckpt").is_file():
            missing.append(
                "Weights: accept https://huggingface.co/facebook/sam-3d-body-dinov3, "
                "then uv run --no-sync hf download facebook/sam-3d-body-dinov3 "
                f"--local-dir {weights_dir}"
            )
        if missing:
            cli_hint = ">> Required CLI install commands:\n   bash bin/setup_fifa_sam3d.sh\n"
            print("\n" + "=" * 72, file=sys.stderr)
            print("[ERROR] SAM3+DINOv3 3D — Missing dependencies:", file=sys.stderr)
            for m in missing:
                print(f"  • {m}", file=sys.stderr)
            print("\n" + cli_hint, file=sys.stderr)
            print("=" * 72 + "\n", file=sys.stderr)
            messagebox.showerror(
                "SAM3+DINOv3 3D — dependencies",
                "Install the CUDA pipeline before running:\n\n"
                + "\n\n".join(missing)
                + "\n\n"
                + cli_hint,
                parent=self,
            )
            return

        print("\n" + "=" * 60)
        print("Launching: vaila.sam3dinov3")
        print(">> Equivalent launch CLI: uv run --no-sync python -u vaila/sam3dinov3.py")
        print("Features: SAM3 bbox/contour/ID -> SAM 3D Body (DINOv3) markerless 3D")
        print("Outputs: MHR70 3D keypoints (m), 2D reprojection (px), camera, optional mesh")
        print("SAM3 remains the identity authority; SAM 3D Body does not reassign IDs.")
        print("=" * 60 + "\n")
        run_vaila_module(
            "vaila.sam3dinov3",
            "vaila/sam3dinov3.py",
            extra_py_flags=("-u",),
        )

    def sapiens2_3d_video(self):
        """Markerless 3D: Sapiens2 308-kp guided bbox tightening -> SAM 3D Body (DINOv3) mesh.

        Complements sam3dinov3_video(): same 3D lifter (SAM 3D Body), same
        SAM3 identity authority, but the person bbox fed to it is tightened
        using Sapiens2 keypoints (from an existing sam3sapiens2.py run) when
        enough of them are confident and agree with the SAM3 bbox. See
        vaila/sapiens2_3d.py's module docstring for why this is scoped to
        bbox tightening rather than a second, independent 3D lifter.
        """
        missing: list[str] = []
        if importlib.util.find_spec("sam3") is None:
            missing.append("SAM3: uv sync --extra sam")
        if importlib.util.find_spec("sapiens") is None:
            missing.append(
                "Sapiens2: uv sync --extra sapiens && bash bin/setup_sapiens2.sh (or uv pip install -e .local/third_party/sapiens2)"
            )
        if importlib.util.find_spec("sam_3d_body") is None:
            missing.append("SAM 3D Body: bash bin/setup_fifa_sam3d.sh")

        weights_dir = Path(__file__).parent / "vaila" / "models" / "sam-3d-dinov3"
        if not (weights_dir / "model.ckpt").is_file():
            missing.append(
                "Weights: accept https://huggingface.co/facebook/sam-3d-body-dinov3, "
                "then uv run --no-sync hf download facebook/sam-3d-body-dinov3 "
                f"--local-dir {weights_dir}"
            )
        if missing:
            cli_hint = (
                ">> Required CLI install commands:\n"
                "   bash bin/setup_pyproject.sh --target=cuda --extras=sam,sapiens --yes\n"
                "   bash bin/setup_sapiens2.sh\n"
                "   bash bin/setup_fifa_sam3d.sh\n"
                "   uv pip install -e .local/third_party/sapiens2\n"
            )
            print("\n" + "=" * 72, file=sys.stderr)
            print("[ERROR] Sapiens2 3D Pose — Missing dependencies:", file=sys.stderr)
            for m in missing:
                print(f"  • {m}", file=sys.stderr)
            print("\n" + cli_hint, file=sys.stderr)
            print("=" * 72 + "\n", file=sys.stderr)
            messagebox.showerror(
                "Sapiens2 3D Pose — dependencies",
                "Install both CUDA pipelines before running:\n\n"
                + "\n\n".join(missing)
                + "\n\n"
                + cli_hint,
                parent=self,
            )
            return

        print("\n" + "=" * 60)
        print("Launching: vaila.sapiens2_3d")
        print(">> Equivalent launch CLI: uv run --no-sync python -u vaila/sapiens2_3d.py")
        print("Features: Sapiens2 308-kp guided bbox tightening -> SAM 3D Body (DINOv3) mesh")
        print("Needs an existing sam3sapiens2.py run (or a raw SAM3 run to build one from).")
        print("SAM3 remains the identity authority; Sapiens2 only tightens the person bbox.")
        print("=" * 60 + "\n")
        run_vaila_module(
            "vaila.sapiens2_3d",
            "vaila/sapiens2_3d.py",
            extra_py_flags=("-u",),
        )

    def sam3sapiens2_visualize_video(self):
        """Rerender one existing SAM3+Sapiens2 identity without model inference."""
        print("\n" + "=" * 60)
        print("Launching: vaila.sam3sapiens2_visualize")
        print(
            ">> Equivalent launch CLI: uv run --no-sync python -u vaila/sam3sapiens2_visualize.py"
        )
        print("Features: select one SAM ID; draw contour, bbox, ID, and Sapiens2 pose")
        print("Runtime: CPU/OpenCV rerender; SAM3/Sapiens2 weights are not loaded.")
        print("=" * 60 + "\n")
        run_vaila_module(
            "vaila.sam3sapiens2_visualize",
            "vaila/sam3sapiens2_visualize.py",
            extra_py_flags=("-u",),
        )

    def sam3dinov3_visualize_video(self):
        """Rerender one existing SAM3+DINOv3 3D identity without model inference."""
        print("\n" + "=" * 60)
        print("Launching: vaila.sam3dinov3_visualize")
        print(">> Equivalent launch CLI: uv run --no-sync python -u vaila/sam3dinov3_visualize.py")
        print("Features: select one person ID; draw SAM contour, bbox, ID, and MHR skeleton;")
        print(
            "          + calibrated lab/floor frame (DLT3D or planar) when a calib/ folder is found"
        )
        print("Runtime: CPU/OpenCV rerender; SAM3/SAM 3D Body weights are not loaded.")
        print("=" * 60 + "\n")
        run_vaila_module(
            "vaila.sam3dinov3_visualize",
            "vaila/sam3dinov3_visualize.py",
            extra_py_flags=("-u",),
        )

    def monocular_dlt_align(self):
        """Place a single-camera monocular 3D run into the DLT-calibrated lab frame."""
        print("\n" + "=" * 60)
        print("Launching: vaila.monocular_dlt_align")
        print(">> Equivalent launch CLI: uv run --no-sync python -m vaila.monocular_dlt_align")
        print("Features: camera-frame -> lab-frame change of basis from a .dlt3d,")
        print("          placement solved by reprojection through the real camera,")
        print("          writes CSV/.3d/C3D/BVH + a Blender companion script.")
        print("Runtime: CPU only; no model weights are loaded.")
        print("=" * 60 + "\n")
        run_vaila_module(
            "vaila.monocular_dlt_align",
            "vaila/monocular_dlt_align.py",
            extra_py_flags=("-u",),
        )

    def yolo_depth3d(self):
        """Markerless 3D: 2D keypoints + the YOLO26 metric depth map -> 3D from one camera."""
        print("\n" + "=" * 60)
        print("Launching: vaila.yolo_depth3d")
        print(">> Equivalent launch CLI: uv run --no-sync python -m vaila.yolo_depth3d")
        print("Features: YOLO26-pose (or a pixel CSV) + YOLO26 depth -> 3D per keypoint,")
        print("          lab frame with a .dlt3d, depth scale from the floor or control points,")
        print("          writes CSV/C3D + quality numbers (yolodepth3d_summary.json).")
        print("Runtime: GPU recommended; the depth weights download on first use.")
        print("=" * 60 + "\n")
        run_vaila_module(
            "vaila.yolo_depth3d",
            "vaila/yolo_depth3d.py",
            extra_py_flags=("-u",),
        )

    def monocular_planar_align(self):
        """Place a single-camera monocular 3D run onto a Planar Geo floor frame."""
        print("\n" + "=" * 60)
        print("Launching: vaila.monocular_planar_align")
        print(">> Equivalent launch CLI: uv run --no-sync python -m vaila.monocular_planar_align")
        print("Features: camera-frame -> tatame/floor frame via homographies.npz OR a")
        print("          floor .dlt2d/.ref2d (camera tilt from H, stance-foot anchoring),")
        print("          writes CSV/.3d/C3D/BVH + optional aligned mesh.")
        print("Runtime: CPU only; needs Planar Geo H or floor DLT2D (no .dlt3d required).")
        print("=" * 60 + "\n")
        run_vaila_module(
            "vaila.monocular_planar_align",
            "vaila/monocular_planar_align.py",
            extra_py_flags=("-u",),
        )

    def sam4dcap_twin(self):
        """OpenSim digital twin (.trc / scaled .osim / IK .mot) from an existing 3D run."""
        print("\n" + "=" * 60)
        print("Launching: vaila.sam4dcap_twin")
        print(">> Equivalent launch CLI: uv run --no-sync python -u vaila/sam4dcap_twin.py")
        print("Features: reads a sam3dinov3 --save-mesh run or a monocular DLT/planar")
        print("          alignment; OpenCap 43 / AddBiomechanics 105 / MHR70 markers,")
        print("          OpenSim Scale + IK with the LaiUhlrich2022 model.")
        print("Runtime: CPU only, no video inference; setup: bash bin/setup_sam4dcap.sh")
        print("=" * 60 + "\n")
        run_vaila_module(
            "vaila.sam4dcap_twin",
            "vaila/sam4dcap_twin.py",
            extra_py_flags=("-u",),
        )

    def rec3d_mesh_pipeline_video(self):
        """Repeat the proven Sapiens2 -> Visualize ID -> DLT3D mesh chain on other files."""
        print("\n" + "=" * 60)
        print("Launching: vaila.rec3d_mesh_pipeline")
        print(">> Equivalent launch CLI: uv run --no-sync python -u vaila/rec3d_mesh_pipeline.py")
        print("Features: N-camera TOML manifest chains sapiens2_3d.py -> sam3dinov3_visualize.py")
        print("          -> rec3d_one_dlt3d.py --mesh-source-dir into one Blender-ready mesh.")
        print("Runtime: GPU per camera (Sapiens2 stage); NVRTC env fix applied automatically.")
        print("=" * 60 + "\n")
        run_vaila_module(
            "vaila.rec3d_mesh_pipeline",
            "vaila/rec3d_mesh_pipeline.py",
            extra_py_flags=("-u",),
        )

    def soccer_tools(self) -> None:
        """Open a small launcher for soccer-related tools (AI + calibration + FIFA utilities)."""
        win = tk.Toplevel(self)
        win.title("Soccer Tools")
        win.resizable(False, False)

        frm = tk.Frame(win, padx=12, pady=12)
        frm.pack(fill="both", expand=True)

        tk.Label(
            frm,
            text="Soccer Tools",
            font=("default", max(self.font_size + 2, 12), "bold"),
        ).pack(anchor="w")
        tk.Label(
            frm,
            text="Field keypoints (YOLO pose), calibration (DLT2D), VEK, scouting e utilitários FIFA.",
            font=("default", self.font_size),
        ).pack(anchor="w", pady=(4, 10))

        btn_frame = tk.Frame(frm)
        btn_frame.pack(fill="x")

        tk.Button(
            btn_frame,
            text="Field KPs (AI)",
            command=lambda: (win.destroy(), self.soccerfield_keypoints_ai()),
            width=22,
        ).grid(row=0, column=0, padx=4, pady=4, sticky="we")
        tk.Button(
            btn_frame,
            text="Soccer-Field Calib",
            command=lambda: (win.destroy(), self.soccerfield_calib()),
            width=22,
        ).grid(row=0, column=1, padx=4, pady=4, sticky="we")
        tk.Button(
            btn_frame,
            text="FIFA cams→DLT",
            command=lambda: (win.destroy(), self.fifa_cams_to_dlt_per_frame()),
            width=22,
        ).grid(row=1, column=0, padx=4, pady=4, sticky="we")
        tk.Button(
            btn_frame,
            text="FIFA Dataset Builder",
            command=lambda: (win.destroy(), self.fifa_dataset_builder()),
            width=22,
        ).grid(row=1, column=1, padx=4, pady=4, sticky="we")
        tk.Button(
            btn_frame,
            text="VEK ElasticKick",
            command=lambda: (win.destroy(), self.vek()),
            width=22,
        ).grid(row=2, column=0, padx=4, pady=4, sticky="we", columnspan=2)
        tk.Button(
            btn_frame,
            text="FIFA: merge manual labels",
            command=lambda: (win.destroy(), self.fifa_manual_merge()),
            width=22,
        ).grid(row=3, column=0, padx=4, pady=4, sticky="we", columnspan=2)
        tk.Button(
            btn_frame,
            text="Scout",
            command=lambda: (win.destroy(), self.scout()),
            width=22,
        ).grid(row=4, column=0, padx=4, pady=4, sticky="we")
        tk.Button(
            btn_frame,
            text="Pynalty",
            command=lambda: (win.destroy(), self.pynalty()),
            width=22,
        ).grid(row=4, column=1, padx=4, pady=4, sticky="we")
        tk.Button(
            btn_frame,
            text="FreeKiki (49 field KPs)",
            command=lambda: (win.destroy(), self.freekiki()),
            width=22,
        ).grid(row=5, column=0, padx=4, pady=4, sticky="we", columnspan=2)

        for col in (0, 1):
            btn_frame.grid_columnconfigure(col, weight=1)

        footer = tk.Frame(frm, pady=6)
        footer.pack(fill="x")
        tk.Button(footer, text="Help (FIFA workflow)", command=self._open_fifa_workflow).pack(
            side="left"
        )
        tk.Button(footer, text="Close", command=win.destroy).pack(side="right")

        win.transient(self)
        win.grab_set()
        win.update_idletasks()
        w = win.winfo_width()
        h = win.winfo_height()
        x = (win.winfo_screenwidth() - w) // 2
        y = (win.winfo_screenheight() - h) // 3
        win.geometry(f"+{x}+{y}")

    def vek(self):
        """Launch vaila-ElasticKick (VEK) resisted soccer/futsal kick analysis."""
        print("Launching: vaila.vek")
        print("Features: elastic-band resisted kick biomechanics, ball velocity and reports")
        print("Help:     vaila/help/vek.html")
        run_vaila_module("vaila.vek", "vaila/vek.py")

    def freekiki(self):
        """FreeKiki: train/retrain and detect the 49 kiki soccer-field keypoints.

        Portable workspace (dataset, runs, model registry, active model); see
        ``vaila/help/freekiki.html``.
        """
        print("\n" + "=" * 60)
        print("Launching: vaila.freekiki")
        print("Features: YOLO-pose train/retrain + detection of 49 soccer-field keypoints")
        print("Help:     vaila/help/freekiki.html")
        print("=" * 60 + "\n")
        run_vaila_module("vaila.freekiki", "vaila/freekiki.py", extra_py_flags=("-u",))

    def _open_fifa_workflow(self) -> None:
        webbrowser.open("file://" + str(Path(__file__).parent / "docs" / "fifa_workflow.md"))

    # B5_r6_c5 - Soccer-Field Calibration (DLT2D)
    def soccerfield_calib(self):
        """Launches DLT2D calibration of a broadcast soccer-field plane.

        Wraps :mod:`vaila.soccerfield_calib` (uses ``getpixelvideo`` + ``dlt2d`` +
        ``rec2d`` with ``models/soccerfield_ref3d.csv``). The dialog has its
        own **Help** button — see ``vaila/help/soccerfield_calib.html`` for
        the full reference and ``docs/fifa_workflow.md`` for the unified
        end-to-end recipe.
        """
        print("\n" + "=" * 60)
        print("Launching: vaila.soccerfield_calib")
        print("Features: Soccer-field DLT2D homography from FIFA 29-keypoint reference")
        print("Help:     vaila/help/soccerfield_calib.html")
        print("=" * 60 + "\n")
        run_vaila_module(
            "vaila.soccerfield_calib",
            "vaila/soccerfield_calib.py",
            extra_py_flags=("-u",),
        )

    def soccerfield_keypoints_ai(self):
        """Detect 32 soccer-field keypoints with YOLO-pose (Field KPs (AI)).

        Outputs a wide CSV that ``getpixelvideo`` and
        ``soccerfield_calib`` can consume. Uses the bundled
        ``vaila/models/runs/pose_fifa/pitch32_recipeA_400ep/weights/best.pt``
        (Pose mAP50 ≈ 0.945) by default. The dialog has its own **Help**
        button — see ``vaila/help/soccerfield_keypoints_ai.html`` and
        ``docs/fifa_workflow.md``.
        """
        print("\n" + "=" * 60)
        print("Launching: vaila.soccerfield_keypoints_ai")
        print("Features: AI keypoints → pixel CSV template for getpixelvideo / soccerfield_calib")
        print("Help:     vaila/help/soccerfield_keypoints_ai.html")
        print("=" * 60 + "\n")
        run_vaila_module(
            "vaila.soccerfield_keypoints_ai",
            "vaila/soccerfield_keypoints_ai.py",
            extra_py_flags=("-u",),
        )

    def fifa_cams_to_dlt_per_frame(self):
        """FIFA ``cameras/*.npz`` -> per-frame ``.dlt2d`` / ``.dlt3d`` for rec2d/rec3d.

        See ``vaila/help/vaila_sam.html`` (section *Full broadcast
        pipeline*) and ``docs/fifa_workflow.md`` for the end-to-end
        recipe.
        """
        try:
            from vaila.fifa_to_dlt import run_gui_flow
        except ImportError:
            from fifa_to_dlt import run_gui_flow  # type: ignore

        print("\n" + "=" * 60)
        print("FIFA cameras -> DLT (per frame): Tk dialogs")
        print("Help: vaila/help/vaila_sam.html (Full broadcast pipeline)")
        print("=" * 60 + "\n")
        run_gui_flow()

    def fifa_dataset_builder(self):
        """Aggregate open-source 32-pt soccer-pitch keypoint datasets.

        Downloads HF / GitHub / (optionally) Roboflow + Kaggle datasets,
        normalises every annotation to the canonical 32-keypoint YOLO Pose
        schema used by ``vaila.soccerfield_keypoints_ai`` and writes a
        unified dataset (``unified/data.yaml`` + ``manifest.csv``) ready
        for ``yolo pose train``.
        """
        print("\n" + "=" * 60)
        print("Launching: vaila.fifa_dataset_builder (Tk dialog)")
        print(
            "Output: <selected dir>/dataset_vaila_fifa/  (unified/ + data.yaml — usually outside git)"
        )
        print("Docs:    docs/fifa_workflow.md §4.5 (external tree, QA export, dedupe, yolo train)")
        print("=" * 60 + "\n")
        run_vaila_module("vaila.fifa_dataset_builder", "vaila/fifa_dataset_builder.py")

    def fifa_manual_merge(self):
        """Merge manually-labeled YOLO Pose data into ``<dst>/unified/``.

        Reads ``<src>/<annotator>/<sequence>/(fifa_dataset_template|pose_dataset_*)/
        {images,labels}/{train,val,test}/`` produced by vailá ``getpixelvideo``
        FIFA template + human review, validates the 32-kp YOLO Pose label width
        (1 + 4 + 32*3 = 101 fields) and merges the valid pairs into
        ``<dst>/unified/`` using the same staging+symlink+manifest convention
        used by :mod:`vaila.fifa_dataset_builder`. Idempotent.
        """
        print("\n" + "=" * 60)
        print("Launching: vaila.fifa_manual_merge (Tk dialog)")
        print("Features: validate 32-kp YOLO labels, stage, symlink into unified/, append manifest")
        print("=" * 60 + "\n")
        run_vaila_module(
            "vaila.fifa_manual_merge",
            "vaila/fifa_manual_merge.py",
            extra_py_flags=("-u",),
        )


def _nvidia_driver_major() -> int | None:
    """Return NVIDIA driver major version, or None if unavailable."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        nv = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if nv.returncode != 0 or not nv.stdout.strip():
            return None
        major_s = nv.stdout.strip().splitlines()[0].strip().split(".", 1)[0]
        return int(major_s) if major_s.isdigit() else None
    except Exception:
        return None


def _preferred_cuda_group() -> str:
    """Pick uv CUDA group: ``cuda`` (cu130) or legacy ``cuda129``.

    Override with ``VAILA_CUDA_GROUP=cuda|cuda129``. Default: driver >= 580 →
    ``cuda`` (cu130, Blackwell sm_120); older drivers → ``cuda129``.
    """
    override = os.environ.get("VAILA_CUDA_GROUP", "").strip().lower()
    if override in ("cuda", "cuda129"):
        return override
    major = _nvidia_driver_major()
    if major is not None and major < 580:
        return "cuda129"
    return "cuda"


def _ensure_cuda_torch() -> None:
    """Detect NVIDIA GPU with CPU-only PyTorch and auto-fix.

    A bare ``uv run`` re-syncs the default groups (dev + cpu) and silently
    replaces CUDA wheels with CPU ones.  This guard detects the mismatch at
    startup and re-runs ``uv sync --no-group cpu --group cuda`` (or
    ``cuda129`` on drivers < 580 / ``VAILA_CUDA_GROUP``) to restore the
    correct wheels, then re-execs ``vaila.py`` so the user never has to
    run the full reinstall manually.

    Already-working CUDA builds (``+cu129`` or ``+cu130``) are left alone —
    upgrading cu129 → cu130 is opt-in via ``bin/setup_pyproject.sh`` or an
    explicit ``uv sync --no-group cpu --group cuda``.
    """
    # Allow user opt-out if they explicitly want CPU execution on a GPU machine
    if os.environ.get("VAILA_FORCE_CPU", "").lower() in ("1", "true", "yes"):
        return

    # Quick exit: no GPU driver → nothing to protect (CPU laptops, macOS, etc.)
    if shutil.which("nvidia-smi") is None:
        return

    try:
        nv = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if nv.returncode != 0 or "GPU" not in nv.stdout:
            return  # driver present but no GPU enumerated
    except Exception:
        return

    # Check the installed torch build tag
    try:
        import torch  # noqa: E402 — intentionally lazy
    except ImportError:
        return  # torch not installed at all; nothing to guard

    version = getattr(torch, "__version__", "")
    if "+cpu" not in version:
        # Already a CUDA build (e.g. 2.13.0+cu129 / +cu130) → all good.
        # Also set UV_NO_SYNC to prevent future downgrades in this process tree.
        os.environ.setdefault("UV_NO_SYNC", "1")
        return

    # ---- Mismatch detected: NVIDIA GPU present but CPU-only torch ----
    cuda_group = _preferred_cuda_group()
    print(
        "\n[bold yellow]⚠  CUDA wheel mismatch detected[/bold yellow]\n"
        f"   torch {version} is a CPU-only build, but NVIDIA GPU is present.\n"
        "   This usually happens when a bare [cyan]uv run[/cyan] re-synced the\n"
        "   default groups and silently replaced the CUDA wheels.\n"
    )
    print(
        f"[bold cyan]>> Auto-fixing: restoring CUDA wheels "
        f"(group {cuda_group})...[/bold cyan]\n"
    )

    # Determine which extras are currently installed so we don't lose them
    extras_flags: list[str] = []
    _extra_probes = {
        "sam": "sam3",
        "sapiens": "sapiens",
        "fifa": "pytorch_lightning",
        "upscaler": "diffusers",
        "dev": "pytest",
    }
    for extra_name, probe_mod in _extra_probes.items():
        try:
            if importlib.util.find_spec(probe_mod) is not None:
                extras_flags.extend(["--extra", extra_name])
        except Exception:
            pass

    uv_exe = shutil.which("uv") or "uv"
    sync_cmd = [
        uv_exe,
        "sync",
        "--no-group",
        "cpu",
        "--group",
        cuda_group,
        *extras_flags,
    ]
    print(f">> Running: {' '.join(sync_cmd)}\n")

    project_root = Path(__file__).resolve().parent
    result = subprocess.run(sync_cmd, cwd=project_root)
    if result.returncode != 0:
        print(f"\n[bold red]✗ Auto-fix failed.[/bold red]  Run manually:\n  {' '.join(sync_cmd)}\n")
        sys.exit(1)

    # Persist UV_NO_SYNC so this process tree won't re-sync again
    os.environ["UV_NO_SYNC"] = "1"

    # Re-register sapiens editable install if checkout exists (uv sync drops it)
    sapiens_dir = project_root / ".local" / "third_party" / "sapiens2"
    if sapiens_dir.is_dir():
        subprocess.run(
            [uv_exe, "pip", "install", "-e", str(sapiens_dir)],
            cwd=project_root,
            check=False,
        )

    # Re-exec vaila.py so the fresh CUDA torch is loaded
    print("\n[bold green]✓ CUDA wheels restored.[/bold green]  Re-launching vailá...\n")
    if sys.platform == "win32":
        code = subprocess.call([sys.executable, *sys.argv])
        sys.exit(code)
    else:
        os.execv(
            sys.executable,
            [sys.executable, *sys.argv],
        )


def main(argv: list[str] | None = None) -> int:
    """Entry point for `uv run vaila.py` and the packaged console scripts."""
    args = sys.argv[1:] if argv is None else argv

    # `vaila update [--check] [--yes]` runs before the CUDA guard (which may re-exec) and
    # before argparse (whose positional `action` would swallow the word "update").
    if args and args[0] == "update":
        try:
            from vaila.update_checker import main_update
        except ImportError:
            from update_checker import main_update  # ty: ignore[unresolved-import]

        return main_update(args[1:])

    _ensure_cuda_torch()

    parser = argparse.ArgumentParser(
        description="vailá — multimodal biomechanical analysis toolbox",
        epilog="Update: 'vaila update' (or 'vaila update --check' to only look).",
    )
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Terminal menu (same buttons as the GUI)",
    )
    parser.add_argument(
        "--env-info",
        "--env",
        action="store_true",
        help="Print system and environment info, package versions, and .venv activation instructions",
    )
    parser.add_argument(
        "--metadata",
        "--c3d-metadata",
        action="store_true",
        help="Inspect or edit C3D metadata via CLI or GUI (forwards remaining arguments)",
    )
    parser.add_argument(
        "action",
        nargs="?",
        help="Optional action code for one-shot CLI launch (e.g. A_r1_c1, B1_r1_c4)",
    )
    if "--env-info" in args or "--env" in args:
        try:
            from vaila.vaila_env import format_env_summary
        except ImportError:
            from vaila_env import format_env_summary  # ty: ignore[unresolved-import]

        print(format_env_summary())
        return 0

    if "--metadata" in args or "--c3d-metadata" in args:
        try:
            from vaila.c3d_metadata import main as c3d_meta_main
        except ImportError:
            from c3d_metadata import main as c3d_meta_main  # ty: ignore[unresolved-import]

        sub_args = [a for a in args if a not in ("--metadata", "--c3d-metadata")]
        return c3d_meta_main(sub_args)

    cli_args = parser.parse_args(args)

    if cli_args.cli or cli_args.action:
        try:
            from vaila.vaila_cli_menu import run_cli_menu
        except ImportError:
            from vaila_cli_menu import run_cli_menu  # ty: ignore[unresolved-import]

        cli_app = Vaila(gui=False)
        run_cli_menu(cli_app, initial_code=cli_args.action)
    else:
        app = Vaila()
        app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
