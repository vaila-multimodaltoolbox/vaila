"""
===============================================================================
vaila_and_jump.py
===============================================================================
Author: Prof. Paulo R. P. Santiago
Email: paulosantiago@usp.br
GitHub: https://github.com/vaila-multimodaltoolbox/vaila
Creation Date: 24 Oct 2024
Update Date: 01 December 2026
Version: 0.4.19
Python Version: 3.12.14

Description:
------------
This script processes jump data from multiple .csv files in a specified directory,
performing biomechanical calculations based on either the time of flight or the
jump height. The results are saved in a new output directory with a timestamp
for each processed file.

For MediaPipe data, the script automatically inverts y-coordinates (1.0 - y) to
transform from screen coordinates (where y increases downward) to biomechanical
coordinates (where y increases upward). This allows proper visualization and
analysis of the jumping motion.

Features:
---------
- Supports two calculation modes:
  - Based on time of flight (calculates jump height)
  - Based on measured jump height (uses the height directly)
  - Processes MediaPipe (in vailá) pose estimation data:
    - Automatically inverts y-coordinates for proper biomechanical analysis
    - Converts normalized coordinates to meters using shank length as reference
      (``scale_method = "shank"``, default), OR with a vertical reference
      (``scale_method = "vertical_reference"``): a calibration video of a pole of known
      length gives metres per pixel; coordinates may be normalized or pixels and the
      shank length becomes optional. The gravity check during flight validates the scale.
    - Uses a precomputed CoM (columns ``cg_x``/``cg_y``, e.g. from a 3D body model) when
      present, otherwise the 2D Winter (2009) segment model (``com_model`` in the results)
    - Foot take-off/landing: the robust 2 cm crossing is refined to
      baseline + max(5 mm, 3*1.4826*MAD) (``foot_event_refine``, default true) so flight
      time and the take-off referenced CoM rise are not under-estimated by ~2 cm; the raw
      crossings stay in the ``*_thr2cm`` result keys. External foot events (e.g. from a
      silhouette detector) can override the keypoint ones (``foot_events``).
    - Calculates center of gravity (CG) position for accurate jump height
- Calculates various metrics for each jump:
  - Force
  - Liftoff Force (Thrust)
  - Velocity (takeoff)
  - Potential Energy
  - Kinetic Energy
  - Average Power (if contact time is provided)
  - Relative Power (W/kg)
  - Jump Performance Index (JPI)
  - Total time (if time of flight and contact time are available)
- Processes all .csv files in the selected directory.
- Saves the results in a new output directory named "vaila_verticaljump_<timestamp>".
- Generates visualizations and HTML reports for data analysis.

Dependencies:
-------------
- Python 3.x
- pandas
- numpy
- matplotlib
- tkinter
- math
- datetime

Usage:
------
- GUI: Run with no arguments or --gui; select directory and data type (1=Time of Flight,
  2=Jump Height, 3=MediaPipe, 4=Team Batch, 5=Video + vertical reference).
- CLI: Use -i (input), -o (output dir), -d (data type). For mode 3 (MediaPipe), also pass -c (config TOML).
- Python: ``process_mediapipe_data(csv, out_dir, context={"mass_kg", "fps"}, scale=<vertical
  reference dict or object with to_scale_dict()>, coords="normalized" | "pixel" | "metric",
  foot_events={"takeoff_frame", "landing_frame", "source"})``.

Config (``[jump_context]``): ``mass_kg``, ``fps``, ``shank_length_m`` and optionally
``scale_method = "shank" | "vertical_reference"`` (``calibration_toml`` defaults to
``vaila_cmj_calibration.toml`` next to the data), ``image_width_px``/``image_height_px``.
``[jump_phase]`` gains ``foot_event_refine = true``.
``coords="metric"`` (metres, y up, e.g. the monocular depth network of ``cmj_ai.py``) skips every
scaling; ``scale={"source": "monocular_depth", ...}`` only records where the metres come from.

Mode 5 (Video + vertical reference): lazily runs ``vaila/cmj_video.py`` (calibration video
with a pole + AI pose on the jump videos); CLI ``-d 5 -i <video dir> [-o out] [-c calib.toml]``.

Team Batch (mode 4):
  Point -i at a MAIN directory whose subfolders are athlete/collection folders.
  Each folder must contain its own ``vaila_and_jump_config.toml`` (with [jump_context])
  plus one or more MediaPipe CSVs. The tool walks every folder, runs the MediaPipe
  analysis using that folder's TOML, and writes a consolidated TEAM report
  (team_jump_results_*.csv, team_jump_summary_*.csv, team_jump_report_*.html) at the
  root of the timestamped output directory ``vaila_team_jump_<timestamp>/``.

Arguments:
  -i, --input    Input: CSV file (mode 3), directory of CSVs (modes 1 and 2), or
                 main directory of athlete folders (mode 4).
  -c, --config   Path to vaila_and_jump_config.toml (required for mode 3).
  -o, --output   Output directory (optional; default: next to input, timestamped).
  -d, --data-type  1=Time of Flight, 2=Jump Height, 3=MediaPipe, 4=Team Batch,
                 5=Video + vertical reference (-i video directory, optional -c
                 calibration TOML; default: 3 when -i and -c given).
  --batch        Shortcut for -d 4 (team batch over subfolders of -i).
  --gui          Force GUI mode.

Examples:
---------
GUI mode:
  $ python vaila_and_jump.py
  $ python vaila_and_jump.py --gui

CLI mode 3 (MediaPipe; -d 3 can be omitted when -i and -c are both given):
  $ python vaila_and_jump.py -i <path_to.csv> -c <path_to_config.toml> -o <output_dir> -d 3

CLI mode 1 (Time of Flight, batch over directory):
  $ python vaila_and_jump.py -i <path_to_directory_with_csvs> -o <output_dir> -d 1

CLI mode 2 (Jump Height, batch over directory):
  $ python vaila_and_jump.py -i <path_to_directory_with_csvs> -o <output_dir> -d 2

CLI mode 4 (Team batch over athlete subfolders, each with its own TOML):
  $ python vaila_and_jump.py -i <path_to_main_dir> --batch
  $ python vaila_and_jump.py -i <path_to_main_dir> -o <output_dir> -d 4

Input File Format:
-----------------
The input CSV files should have one of the following formats:

1. Time-of-flight based format:
   mass(kg), time_of_flight(s), contact_time(s)[optional]

   Example:
   ```
   mass_kg,time_of_flight_s,contact_time_s
   75.0,0.45,0.22
   80.2,0.42,0.25
   65.5,0.48,0.20
   ```

2. Jump-height based format:
   mass(kg), height(m), contact_time(s)[optional]

   Example:
   ```
   mass_kg,height_m,contact_time_s
   75.0,0.25,0.22
   80.2,0.22,0.25
   65.5,0.28,0.20
   ```

3. MediaPipe pose estimation format:
   CSV file with MediaPipe pose landmark coordinates
   (frame_index, nose_x, nose_y, nose_z, left_eye_inner_x, etc.)

Coordinate System:
-----------------
For MediaPipe data, coordinates are transformed to use the following system:
- Origin: Bottom-left corner
- X-axis: Increases from left to right
- Y-axis: Increases from bottom to top (inverted from screen coordinates)
- Z-axis: Increases from back to front

Output:
-------
The script generates various output files:
- CSV files with jump metrics
- Full processed data with all original and calculated values
- Calibrated data in meters with proper coordinate orientation
- Visualizations of the jump performance
- HTML report summarizing all analysis

Notes:
------
- Ensure that all necessary libraries are installed.
- For accurate results, the MediaPipe landmark detection should be of good quality.

License:
--------
This script is licensed under the GNU General Public License v3.0.
===============================================================================
"""

import base64
import contextlib
import math
import os
import textwrap
import tkinter as tk
import webbrowser
from datetime import datetime
from pathlib import Path
from tkinter import Tk, filedialog, messagebox, simpledialog
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich import print
from scipy.signal import butter, filtfilt

try:
    from .cmj_pods import (
        PODS_DEFAULTS,
        PODS_TEAM_METRICS,
        calculate_pods,
        event_rows_html,
        plot_pods_diagnostic,
        pods_report_html,
    )
except ImportError:  # standalone script
    from cmj_pods import (  # ty: ignore[unresolved-import]
        PODS_DEFAULTS,
        PODS_TEAM_METRICS,
        calculate_pods,
        event_rows_html,
        plot_pods_diagnostic,
        pods_report_html,
    )

try:  # Python 3.11+
    import tomllib as _toml_reader
except Exception:  # pragma: no cover
    _toml_reader = None  # type: ignore[assignment]

CMJ_HEIGHT_HIGH_THRESHOLD_M = 0.60
CMJ_HEIGHT_REVIEW_THRESHOLD_M = 0.80
CMJ_HEIGHT_ERROR_THRESHOLD_M = 1.00
CMJ_HEIGHT_DISCREPANCY_THRESHOLD_M = 0.12
CMJ_HEIGHT_DISCREPANCY_RATIO = 0.25

# Acceptance band for the measured gravitational acceleration recovered from the
# CoM trajectory during flight (see _gravity_consistency_check). +/-15% tolerates
# markerless tracking noise and smoothing while still catching a wrong frame rate
# (a 2x FPS error shows up as a 4x error in g) or a wrong pixel-to-metre scale.
GRAVITY_CHECK_MIN_RATIO = 0.85
GRAVITY_CHECK_MAX_RATIO = 1.15


def _display_path(path: object) -> str:
    """Return a path relative to the current working directory for display.

    Relative paths are portable across operating systems and avoid leaking
    absolute machine paths into logs/reports. Falls back to the original
    path when a relative form is not possible (e.g. different Windows drive).
    """
    if path is None:
        return ""
    try:
        return os.path.relpath(os.fspath(path))
    except (ValueError, TypeError):
        return str(path)


# -----------------------
# Jump context management
# -----------------------
_JUMP_CONTEXT: dict[str, Any] | None = None


def _dialog_parent() -> tuple[tk.Misc, bool]:
    """Return the active Tk parent, creating one only for standalone execution."""
    default_root = tk._default_root  # ty: ignore[attr-defined]
    if default_root is not None and bool(default_root.winfo_exists()):
        return default_root, False

    root = Tk()
    root.withdraw()
    return root, True


def _prepare_dialog_parent(parent: tk.Misc, owns_parent: bool) -> None:
    if owns_parent:
        with contextlib.suppress(Exception):
            parent.attributes("-topmost", True)  # type: ignore[attr-defined]
        return

    with contextlib.suppress(Exception):
        parent.lift()
        parent.focus_force()


def _destroy_dialog_parent(parent: tk.Misc, owns_parent: bool) -> None:
    if owns_parent:
        with contextlib.suppress(Exception):
            parent.destroy()


def _parse_locale_float(value: object) -> float:
    """Parse a float from GUI/TOML input; accepts comma or dot decimals."""
    if isinstance(value, bool):
        raise ValueError("boolean is not a float")
    if isinstance(value, str):
        text = value.strip().replace(",", ".")
        if not text:
            raise ValueError("empty float")
        return float(text)
    if isinstance(value, int | float):
        return float(value)
    text = str(value).strip().replace(",", ".")
    if not text:
        raise ValueError("empty float")
    return float(text)


def _ask_locale_float(
    title: str,
    prompt: str,
    *,
    parent=None,
    initialvalue: float | None = None,
    minvalue: float | None = None,
    maxvalue: float | None = None,
) -> float | None:
    """Like ``simpledialog.askfloat`` but parses with Python (comma or dot OK)."""

    class _LocaleFloatDialog(simpledialog._QueryDialog):  # ty: ignore[unresolved-attribute]
        errormessage = "Not a floating-point value."

        def getresult(self):
            return _parse_locale_float(self.entry.get())

    dialog = _LocaleFloatDialog(
        title,
        prompt,
        initialvalue=initialvalue,
        minvalue=minvalue,
        maxvalue=maxvalue,
        parent=parent,
    )
    return dialog.result


SCALE_METHODS = ("shank", "vertical_reference")
DEFAULT_CALIBRATION_TOML = "vaila_cmj_calibration.toml"


def _jump_context_from_cfg(cfg: dict) -> dict[str, Any] | None:
    """Parse the ``[jump_context]`` table.

    ``scale_method = "shank"`` (default) requires mass, fps and shank length and
    returns exactly ``{"mass_kg", "fps", "shank_length_m"}`` (plus the optional
    ``image_width_px``/``image_height_px`` pair when both are given).
    ``scale_method = "vertical_reference"`` requires only mass and fps; the shank
    length is optional and ``calibration_toml`` defaults to
    ``vaila_cmj_calibration.toml`` next to the data.
    """
    try:
        mass = _parse_locale_float(cfg.get("mass_kg", 0))
        fps = _parse_locale_float(cfg.get("fps", 0))
        shank = _parse_locale_float(cfg.get("shank_length_m", 0.0))
    except (TypeError, ValueError):
        return None
    method = str(cfg.get("scale_method", "shank") or "shank").strip().lower()
    if method not in SCALE_METHODS:
        return None
    if not (mass > 0 and fps > 0):
        return None
    ctx: dict[str, Any] = {"mass_kg": mass, "fps": fps}
    if method == "shank":
        if shank <= 0:
            return None
        ctx["shank_length_m"] = shank
    else:
        ctx["scale_method"] = "vertical_reference"
        if shank > 0:
            ctx["shank_length_m"] = shank
        ctx["calibration_toml"] = str(cfg.get("calibration_toml") or DEFAULT_CALIBRATION_TOML)
    # Optional frame size: lets the shank scale be measured in pixel units so a
    # non-square frame (e.g. 1920x1080) does not distort the normalized shank length.
    try:
        width = _parse_locale_float(cfg.get("image_width_px", 0))
        height = _parse_locale_float(cfg.get("image_height_px", 0))
    except (TypeError, ValueError):
        width = height = 0.0
    if width > 0 and height > 0:
        ctx["image_width_px"] = width
        ctx["image_height_px"] = height
    return ctx


def _open_jump_help() -> None:
    try:
        help_html = Path(__file__).parent / "help" / "vaila_and_jump_help.html"
        help_md = Path(__file__).parent / "help" / "vaila_and_jump_help.md"
        if help_html.exists():
            webbrowser.open_new_tab(help_html.as_uri())
        elif help_md.exists():
            webbrowser.open_new_tab(help_md.as_uri())
        else:
            messagebox.showinfo("Help", "Help file not found.")
    except Exception as e:
        try:
            messagebox.showerror("Help", f"Could not open help file: {e}")
        except Exception:
            print(f"Help open error: {e}")


def _load_jump_context_from_toml(
    base_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Try to load vaila_and_jump_config.toml (prefer the data directory)."""
    search_paths = []
    if base_dir is not None:
        search_paths.append(Path(base_dir) / "vaila_and_jump_config.toml")
    search_paths.extend(
        [
            Path(__file__).parent / "vaila_and_jump_config.toml",
            Path(__file__).parent / "models" / "vaila_and_jump_config.toml",
        ]
    )
    for p in search_paths:
        if p.exists():
            try:
                if _toml_reader is None:
                    import toml

                    data = toml.load(str(p))
                else:
                    with open(p, "rb") as f:
                        data = _toml_reader.load(f)
                cfg = data.get("jump_context", {})
                ctx = _jump_context_from_cfg(cfg)
                if ctx is not None:
                    return ctx
            except Exception:
                pass
    return None


def _load_jump_context_from_file(config_path: str | Path) -> dict[str, Any] | None:
    """Load jump context from an explicit TOML config file path (for CLI)."""
    p = Path(config_path)
    if not p.exists():
        return None
    try:
        if _toml_reader is None:
            import toml

            data = toml.load(str(p))
        else:
            with open(p, "rb") as f:
                data = _toml_reader.load(f)
        cfg = data.get("jump_context", {})
        return _jump_context_from_cfg(cfg)
    except Exception:
        pass
    return None


def _save_jump_context_template(dest: Path, ctx: dict[str, Any]) -> None:
    content = (
        "# ================================================\n"
        "# vaila_and_jump configuration (per-folder)\n"
        "# ================================================\n"
        "# Place this file alongside the CSV files you will analyze.\n"
        "# It will be loaded automatically so you are not prompted every run.\n"
        "#\n"
        "# Fields:\n"
        "# - mass_kg: Subject mass in kilograms (e.g., 75.0)\n"
        "# - fps: Video frame rate (Hz). Use CAPTURE FPS for slow-motion (e.g., 240)\n"
        "# - shank_length_m: Estimated shank length (m), used to scale to meters\n"
        '# - scale_method: "shank" (default) or "vertical_reference" (calibration video\n'
        "#   with a vertical rod; then shank_length_m is optional and calibration_toml\n"
        '#   defaults to "vaila_cmj_calibration.toml" next to the data)\n'
        "#\n"
        "# Optional (informative) fields you may add under [notes]:\n"
        "# [notes]\n"
        '# subject_id = "S01"\n'
        '# session = "pre"\n'
        '# comment = "CMJ test set"\n'
        "# ================================================\n"
        "[jump_context]\n"
        f"mass_kg = {ctx.get('mass_kg', 75.0):.3f}\n"
        f"fps = {float(ctx.get('fps', 240)):.3f}\n"
        f"shank_length_m = {ctx.get('shank_length_m', 0.40):.3f}\n"
        "\n[jump_phase]\n"
        "# Keep robust defaults for CMJ videos with initial MediaPipe jitter.\n"
        "baseline_rectify_start = true\n"
        "baseline_start_frame = 10\n"
        "baseline_end_frame = 20\n"
        "phase_smoothing_window_s = 0.06\n"
        "baseline_tolerance_m = 0.02\n"
        "anchor_events_to_com_peak = true\n"
        "# Refine the 2 cm foot take-off/landing crossings to a noise-based threshold.\n"
        "foot_event_refine = true\n"
    )
    content += "# PODS onset: persistent downward filtered CoM; baseline must be quiet.\n"
    content += "".join(f"{key} = {value}\n" for key, value in PODS_DEFAULTS.items())
    dest.write_text(content, encoding="utf-8")


def _get_or_ask_jump_context(
    base_dir: Path | None = None,
) -> dict[str, Any] | None:
    global _JUMP_CONTEXT
    if _JUMP_CONTEXT is not None:
        return _JUMP_CONTEXT
    # Try TOML first
    ctx = _load_jump_context_from_toml(base_dir=base_dir)
    if ctx:
        _JUMP_CONTEXT = ctx
        shank_text = f"{ctx['shank_length_m']} m" if ctx.get("shank_length_m") else "not used"
        print(
            f"Loaded jump context from TOML: mass={ctx['mass_kg']} kg, fps={ctx['fps']}, "
            f"shank={shank_text}, scale_method={ctx.get('scale_method', 'shank')}"
        )
        return _JUMP_CONTEXT
    # Ask once via dialogs
    root, owns_root = _dialog_parent()
    _prepare_dialog_parent(root, owns_root)
    try:
        mass = _ask_locale_float(
            "Mass (kg)",
            "Enter subject mass (kg):",
            parent=root,
            minvalue=20.0,
            maxvalue=200.0,
        )
        if mass is None:
            return None
        fps = _ask_locale_float(
            "FPS", "Enter video FPS (frames/s):", parent=root, minvalue=1.0, maxvalue=1000.0
        )
        if fps is None:
            fps = 30
        shank = _ask_locale_float(
            "Shank length (m)",
            "Enter shank length in meters (e.g., 0.40 or 0,40):",
            parent=root,
            initialvalue=0.40,
            minvalue=0.1,
            maxvalue=1.0,
        )
        if shank is None:
            shank = 0.40
        _JUMP_CONTEXT = {
            "mass_kg": float(mass),
            "fps": float(fps),
            "shank_length_m": float(shank),
        }
        # Offer to save template
        try:
            if messagebox.askyesno(
                "Save Config",
                "Save these values to vaila_and_jump_config.toml in the data folder for batch runs?",
            ):
                dest_dir = Path(base_dir) if base_dir is not None else Path(__file__).parent
                dest = dest_dir / "vaila_and_jump_config.toml"
                _save_jump_context_template(dest, _JUMP_CONTEXT)
                messagebox.showinfo("Saved", f"Template saved at: {dest}")
        except Exception:
            pass
        return _JUMP_CONTEXT
    finally:
        _destroy_dialog_parent(root, owns_root)


def calculate_force(mass, gravity=9.81):
    """
    Calculate the weight force based on the mass and gravity.

    Args:
        mass (float): The mass of the jumper in kilograms.
        gravity (float, optional): The gravitational acceleration. Default is 9.81 m/s^2.

    Returns:
        float: The weight force in Newtons.
    """
    return mass * gravity


def calculate_jump_height(time_of_flight, gravity=9.81):
    """
    Calculate the jump height from the time of flight.

    Args:
        time_of_flight (float): The time of flight in seconds.
        gravity (float, optional): The gravitational acceleration. Default is 9.81 m/s^2.

    Returns:
        float: The jump height in meters.
    """
    return (gravity * time_of_flight**2) / 8


def calculate_power(force, height, contact_time):
    """
    Calculate the power output during the jump.

    Args:
        force (float): The force exerted during the jump in Newtons.
        height (float): The jump height in meters.
        contact_time (float): The contact time in seconds.

    Returns:
        float: The power output in Watts.
    """
    work = force * height
    return work / contact_time


def calculate_velocity(height, gravity=9.81):
    """
    Calculate the takeoff velocity needed to reach the given height.

    Args:
        height (float): The jump height in meters.
        gravity (float, optional): The gravitational acceleration. Default is 9.81 m/s^2.

    Returns:
        float: The takeoff velocity in meters per second.
    """
    return math.sqrt(2 * gravity * height)


def calculate_kinetic_energy(mass, velocity):
    """
    Calculate the kinetic energy based on mass and velocity.

    Args:
        mass (float): The mass of the jumper in kilograms.
        velocity (float): The velocity in meters per second.

    Returns:
        float: The kinetic energy in Joules.
    """
    return 0.5 * mass * velocity**2


def calculate_potential_energy(mass, height, gravity=9.81):
    """
    Calculate the potential energy based on mass and height.

    Args:
        mass (float): The mass of the jumper in kilograms.
        height (float): The height in meters.
        gravity (float, optional): The gravitational acceleration. Default is 9.81 m/s^2.

    Returns:
        float: The potential energy in Joules.
    """
    return mass * gravity * height


def calculate_average_power(potential_energy, contact_time):
    """
    Calculate the average power output during the contact phase.

    Args:
        potential_energy (float): The potential energy in Joules.
        contact_time (float): The contact time in seconds.

    Returns:
        float: The average power in Watts.
    """
    return potential_energy / contact_time


def calculate_liftoff_force(mass, velocity, contact_time, gravity=9.81):
    """
    Calculate the total liftoff force (thrust) required during the contact phase.

    Args:
        mass (float): The mass of the jumper in kilograms.
        velocity (float): The takeoff velocity in m/s.
        contact_time (float): The contact time in seconds.
        gravity (float, optional): The gravitational acceleration. Default is 9.81 m/s^2.

    Returns:
        float: The liftoff force in Newtons.
    """
    # Calculate the weight force
    weight_force = mass * gravity

    # Calculate the force needed to accelerate to the takeoff velocity
    acceleration_force = (mass * velocity) / contact_time

    # Total liftoff force
    liftoff_force = weight_force + acceleration_force

    return liftoff_force


def calculate_time_of_flight(height, gravity=9.81):
    """
    Calculate the time of flight from the jump height.

    Args:
        height (float): The jump height in meters.
        gravity (float, optional): The gravitational acceleration. Default is 9.81 m/s^2.

    Returns:
        float: The time of flight in seconds.
    """
    return math.sqrt(8 * height / gravity)


_DEFAULT_JUMP_PHASE_OPTIONS: dict[str, float | bool] = {
    "baseline_rectify_start": True,
    "baseline_start_frame": 10.0,
    "baseline_end_frame": 20.0,
    "phase_smoothing_window_s": 0.06,
    "baseline_tolerance_m": 0.02,
    "anchor_events_to_com_peak": True,
    "foot_event_refine": True,
}


def _parse_config_bool(value: object, default: bool) -> bool:
    """Parse bool-like TOML/user values without treating arbitrary text as True."""
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "y", "sim", "on"}:
            return True
        if normalized in {"0", "false", "no", "n", "nao", "não", "off"}:
            return False
    return default


def _jump_phase_options_from_cfg(cfg: dict | None) -> dict[str, float | bool]:
    """Load optional robust CMJ phase-detection settings."""
    opts = {**_DEFAULT_JUMP_PHASE_OPTIONS, **PODS_DEFAULTS}
    if not isinstance(cfg, dict):
        return opts

    opts["baseline_rectify_start"] = _parse_config_bool(
        cfg.get("baseline_rectify_start"), bool(opts["baseline_rectify_start"])
    )
    opts["anchor_events_to_com_peak"] = _parse_config_bool(
        cfg.get("anchor_events_to_com_peak"), bool(opts["anchor_events_to_com_peak"])
    )
    opts["foot_event_refine"] = _parse_config_bool(
        cfg.get("foot_event_refine"), bool(opts["foot_event_refine"])
    )

    numeric_keys = (
        "baseline_start_frame",
        "baseline_end_frame",
        "phase_smoothing_window_s",
        "baseline_tolerance_m",
    )
    for key in numeric_keys:
        if key in cfg:
            try:
                parsed = _parse_locale_float(cfg[key])
            except (TypeError, ValueError):
                continue
            if key.endswith("_frame") or key == "phase_smoothing_window_s":
                opts[key] = max(0.0, parsed)
            elif key == "baseline_tolerance_m":
                opts[key] = max(0.001, parsed)

    for key in PODS_DEFAULTS:
        if key in cfg:
            parsed = _parse_locale_float(cfg[key])
            if not math.isfinite(parsed) or parsed <= 0:
                raise ValueError(f"[jump_phase] {key} must be finite and positive")
            opts[key] = parsed

    if float(opts["baseline_end_frame"]) <= float(opts["baseline_start_frame"]):
        opts["baseline_start_frame"] = _DEFAULT_JUMP_PHASE_OPTIONS["baseline_start_frame"]
        opts["baseline_end_frame"] = _DEFAULT_JUMP_PHASE_OPTIONS["baseline_end_frame"]
    return opts


def _load_jump_phase_options_from_toml(
    base_dir: Path | None = None, *, config_file: Path | None = None
) -> dict[str, float | bool]:
    """Try to load optional [jump_phase] settings, with robust defaults otherwise."""
    search_paths = []
    if config_file is not None:
        search_paths.append(Path(config_file))
    if base_dir is not None:
        search_paths.append(Path(base_dir) / "vaila_and_jump_config.toml")
    search_paths.extend(
        [
            Path(__file__).parent / "vaila_and_jump_config.toml",
            Path(__file__).parent / "models" / "vaila_and_jump_config.toml",
        ]
    )
    for p in search_paths:
        if p.exists():
            try:
                if _toml_reader is None:
                    import toml

                    data = toml.load(str(p))
                else:
                    with open(p, "rb") as f:
                        data = _toml_reader.load(f)
                cfg = data.get("jump_phase", {})
                return _jump_phase_options_from_cfg(cfg)
            except Exception as exc:
                raise ValueError(f"Invalid jump-phase configuration in {p}: {exc}") from exc
    return _jump_phase_options_from_cfg(None)


def _robust_baseline_value(
    values: pd.Series,
    start_frame: int,
    end_frame: int,
    *,
    rectify: bool = True,
) -> float:
    """Return a baseline resistant to short MediaPipe spikes in the initial stance window."""
    series = pd.to_numeric(pd.Series(values), errors="coerce")
    n = len(series)
    if n == 0:
        return 0.0
    start = max(0, min(int(start_frame), n - 1))
    end = max(start + 1, min(int(end_frame), n))
    window = series.iloc[start:end].dropna()
    if window.empty:
        window = series.dropna()
    if window.empty:
        return 0.0
    if not rectify or len(window) < 3:
        return float(window.mean())

    median = float(window.median())
    mad = float((window - median).abs().median())
    if mad <= 1e-12:
        return median
    robust_sigma = 1.4826 * mad
    keep = window[(window - median).abs() <= max(3.0 * robust_sigma, 1e-9)]
    return float(keep.mean()) if not keep.empty else median


def _odd_rolling_window(fps: float, seconds: float, n_samples: int) -> int:
    """Convert a duration to an odd rolling window bounded by the signal length."""
    if seconds <= 0 or n_samples < 3:
        return 1
    frames = max(3, int(round(float(fps) * float(seconds))))
    if frames % 2 == 0:
        frames += 1
    if frames > n_samples:
        frames = n_samples if n_samples % 2 == 1 else n_samples - 1
    return max(1, frames)


def _cmj_phase_signal(series: pd.Series, fps: float, smooth_window_s: float) -> pd.Series:
    """Median-smoothed CG signal used only for event detection, not for reported height."""
    signal = pd.to_numeric(pd.Series(series), errors="coerce")
    signal = signal.interpolate(limit_direction="both").bfill().ffill()
    if signal.empty:
        return signal
    window = _odd_rolling_window(fps, smooth_window_s, len(signal))
    if window <= 1:
        return signal
    return signal.rolling(window=window, center=True, min_periods=1).median()


def _as_float_or_none(value: object) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _as_int_or_none(value: object) -> int | None:
    parsed = _as_float_or_none(value)
    return int(parsed) if parsed is not None else None


def _latest_valid_frame(*frames: object) -> int | None:
    valid = [f for f in (_as_int_or_none(frame) for frame in frames) if f is not None]
    return max(valid) if valid else None


def _earliest_valid_frame(*frames: object) -> int | None:
    valid = [f for f in (_as_int_or_none(frame) for frame in frames) if f is not None]
    return min(valid) if valid else None


def _height_from_flight_frames(
    takeoff_frame: object, landing_frame: object, fps: float
) -> tuple[float | None, float | None]:
    takeoff = _as_int_or_none(takeoff_frame)
    landing = _as_int_or_none(landing_frame)
    fps_value = _as_float_or_none(fps)
    if takeoff is None or landing is None or fps_value is None or fps_value <= 0:
        return None, None
    if landing <= takeoff:
        return None, None
    flight_time = (landing - takeoff) / fps_value
    return flight_time, (9.81 * flight_time**2) / 8


def _cmj_height_status(height_m: float | None) -> tuple[str, str]:
    if height_m is None:
        return "missing", "Missing height value."
    if height_m > CMJ_HEIGHT_ERROR_THRESHOLD_M:
        return "probable_error", "Above 1.00 m: probable scale, phase, or tracking error."
    if height_m > CMJ_HEIGHT_REVIEW_THRESHOLD_M:
        return "manual_review", "Above 0.80 m: verify CMJ trial manually."
    if height_m > CMJ_HEIGHT_HIGH_THRESHOLD_M:
        return (
            "very_high_plausible",
            "Above 0.60 m: very high CMJ; plausible for exceptional athletes.",
        )
    return "plausible", "Within the expected CMJ markerless range."


COM_KINETICS_LOWPASS_HZ = 12.0


def _lowpass_com(signal: np.ndarray, fps: float, cutoff_hz: float | None = None) -> np.ndarray:
    """Zero-lag low-pass filter for a CoM trace before it is differentiated.

    Velocity and acceleration are obtained by numerical differentiation, which
    amplifies high-frequency marker jitter by f and f^2 respectively. Without
    filtering, the "instantaneous peak power" of a markerless trial is a
    differentiation artefact rather than a measurement. A 4th-order zero-lag
    (filtfilt) Butterworth at 12 Hz keeps the CMJ CoM bandwidth while removing
    that jitter.

    Falls back to the unfiltered signal when the trial is too short for filtfilt
    padding or the sampling rate is too low for the cutoff.
    """
    cutoff = float(cutoff_hz or COM_KINETICS_LOWPASS_HZ)
    fps_value = _as_float_or_none(fps)
    if fps_value is None or fps_value <= 0:
        return signal

    nyquist = fps_value / 2.0
    if cutoff >= nyquist:
        return signal

    finite = np.isfinite(signal)
    if not finite.all():
        if not finite.any():
            return signal
        idx = np.arange(len(signal))
        signal = np.interp(idx, idx[finite], signal[finite])

    order = 4
    if len(signal) <= 3 * (2 * order + 1):
        return signal

    try:
        b, a = butter(order, cutoff / nyquist, btype="low")
        return filtfilt(b, a, signal)
    except ValueError:
        return signal


def _gravity_consistency_check(
    cg_y_m: object, takeoff_frame: object, landing_frame: object, fps: float
) -> dict[str, object]:
    """Recover gravity from the CoM trajectory during flight as an independent scale/FPS check.

    During the airborne phase the CoM is a projectile, so its vertical position
    must follow y(t) = y0 + v0*t - g*t^2/2 with g = 9.81 m/s^2. Fitting a
    parabola to the measured CoM therefore recovers a *measured* g that depends
    only on the two calibration inputs the operator supplies:

        g_measured = g_true * (fps_entered / fps_true)^2 * (scale_true / scale_entered)

    A g_measured far from 9.81 is proof that the frame rate or the pixel->metre
    conversion is wrong, and it is the only check in this pipeline that can catch
    it without external reference data. Both implied corrections are reported so
    the operator can see which input to revisit:

      * wrong FPS  -> fps_implied  = fps * sqrt(9.81 / g_measured)
      * wrong scale-> scale_factor = 9.81 / g_measured (multiply conversion factor)

    Args:
        cg_y_m: vertical CoM series in metres (array-like).
        takeoff_frame: first airborne frame (prefer last foot-off).
        landing_frame: first frame back in contact (prefer first foot contact).
        fps: frame rate used for the analysis.

    Returns:
        dict of ``gravity_check_*`` keys; status is one of ``ok``,
        ``suspect_fps_or_scale`` or ``insufficient_data``.
    """
    result: dict[str, object] = {
        "gravity_check_status": "insufficient_data",
        "gravity_check_g_measured_m_s2": None,
        "gravity_check_ratio": None,
        "gravity_check_fps_implied": None,
        "gravity_check_scale_factor": None,
        "gravity_check_n_samples": 0,
        "gravity_check_note": "Flight window too short to fit a projectile trajectory.",
    }

    takeoff = _as_int_or_none(takeoff_frame)
    landing = _as_int_or_none(landing_frame)
    fps_value = _as_float_or_none(fps)
    if takeoff is None or landing is None or not fps_value or fps_value <= 0:
        return result

    try:
        y = np.asarray(cg_y_m, dtype=float)
    except (TypeError, ValueError):
        return result

    start = max(0, takeoff)
    end = min(len(y), landing + 1)
    if end - start < 7:
        return result

    # Trim the first and last 20% of the window: touchdown/foot-off transients and
    # marker smoothing bleed contact dynamics into the edges of the flight phase.
    trim = int(0.2 * (end - start))
    start_fit, end_fit = start + trim, end - trim
    if end_fit - start_fit < 5:
        start_fit, end_fit = start, end

    idx = np.arange(start_fit, end_fit)
    segment = y[start_fit:end_fit]
    finite = np.isfinite(segment)
    if finite.sum() < 5:
        return result

    t = idx[finite] / fps_value
    coeffs = np.polyfit(t, segment[finite], 2)
    g_measured = float(-2.0 * coeffs[0])
    result["gravity_check_n_samples"] = int(finite.sum())
    result["gravity_check_g_measured_m_s2"] = g_measured

    if g_measured <= 0:
        result["gravity_check_status"] = "suspect_fps_or_scale"
        result["gravity_check_note"] = (
            "CoM does not decelerate during the detected flight window: the flight "
            "phase or the vertical axis sign is wrong."
        )
        return result

    ratio = g_measured / 9.81
    result["gravity_check_ratio"] = ratio
    result["gravity_check_fps_implied"] = fps_value * math.sqrt(9.81 / g_measured)
    result["gravity_check_scale_factor"] = 9.81 / g_measured

    if GRAVITY_CHECK_MIN_RATIO <= ratio <= GRAVITY_CHECK_MAX_RATIO:
        result["gravity_check_status"] = "ok"
        result["gravity_check_note"] = (
            f"Measured g = {g_measured:.2f} m/s^2 during flight "
            f"({ratio * 100:.0f}% of 9.81): frame rate and scale are consistent."
        )
    else:
        result["gravity_check_status"] = "suspect_fps_or_scale"
        result["gravity_check_note"] = (
            f"Measured g = {g_measured:.2f} m/s^2 during flight, "
            f"{ratio * 100:.0f}% of 9.81. Every height, velocity and power value is "
            f"affected. Either the frame rate is wrong (implied fps "
            f"~{result['gravity_check_fps_implied']:.0f} instead of {fps_value:.0f}) or the "
            f"pixel-to-metre scale is wrong (multiply the conversion factor by "
            f"{result['gravity_check_scale_factor']:.3f}). Check the video frame rate first."
        )
    return result


def _cmj_height_quality_check(
    phase_results: dict, fps: float, scale_method: str = "shank"
) -> dict[str, object]:
    """Flag implausible CMJ heights and prefer foot-contact flight time when useful."""
    cg_height = _as_float_or_none(phase_results.get("height_cg_method_m"))

    # Take-off referenced CoM rise (peak CoM minus CoM at foot-off). This is the
    # quantity that is dimensionally comparable with a flight-time height; the
    # standing-referenced `height_cg_method_m` additionally contains the CoM rise
    # that happens while the feet are still on the ground, so comparing THAT
    # against the flight-time height compares two different quantities and
    # manufactures a discrepancy even for a perfectly tracked trial.
    takeoff_ref_height = _as_float_or_none(phase_results.get("height_com_takeoff_ref_m"))

    primary_height = takeoff_ref_height if takeoff_ref_height is not None else cg_height
    cg_status, cg_note = _cmj_height_status(primary_height)

    foot_takeoff_frame = _latest_valid_frame(
        phase_results.get("left_takeoff_frame"),
        phase_results.get("right_takeoff_frame"),
    )
    foot_landing_frame = _earliest_valid_frame(
        phase_results.get("left_landing_frame"),
        phase_results.get("right_landing_frame"),
    )
    foot_flight_time, foot_height = _height_from_flight_frames(
        foot_takeoff_frame, foot_landing_frame, fps
    )

    # Default to the take-off referenced CoM rise: that is the jump height, and it
    # is what the 0.80 / 1.00 m plausibility thresholds below are calibrated for.
    # `height_cg_method_m` (peak above standing) is larger by the CoM rise that
    # occurs before the feet leave the ground, so using it as the headline height
    # overestimated the jump and made every trial look closer to the error band.
    if takeoff_ref_height is not None and takeoff_ref_height > 0:
        recommended = takeoff_ref_height
        recommended_source = "com_takeoff_ref"
    else:
        recommended = cg_height
        recommended_source = "cg_method"
    recommended_flight_time = _as_float_or_none(phase_results.get("flight_time_s"))
    recommended_takeoff_frame = _as_int_or_none(phase_results.get("takeoff_frame"))
    recommended_landing_frame = _as_int_or_none(phase_results.get("landing_frame"))
    correction_applied = False
    note_parts = [cg_note]

    max_height_frame = _as_int_or_none(phase_results.get("max_height_frame"))
    takeoff_frame = _as_int_or_none(phase_results.get("takeoff_frame"))
    landing_frame = _as_int_or_none(phase_results.get("landing_frame"))
    temporal_inconsistent = False
    if (
        takeoff_frame is not None
        and max_height_frame is not None
        and takeoff_frame > max_height_frame
    ):
        temporal_inconsistent = True
        note_parts.append("CoM takeoff occurs after CoM peak; phase sequence is inconsistent.")
    if (
        landing_frame is not None
        and max_height_frame is not None
        and landing_frame <= max_height_frame
    ):
        temporal_inconsistent = True
        note_parts.append(
            "CoM landing occurs before or at CoM peak; phase sequence is inconsistent."
        )

    com_landing_after_foot_s = None
    if (
        landing_frame is not None
        and foot_landing_frame is not None
        and landing_frame > foot_landing_frame
    ):
        fps_value = _as_float_or_none(fps)
        if fps_value and fps_value > 0:
            com_landing_after_foot_s = (landing_frame - foot_landing_frame) / fps_value
            note_parts.append(
                f"CoM landing was {com_landing_after_foot_s:.3f} s after first foot contact."
            )

    height_discrepancy = None
    height_discrepancy_ratio = None
    # Compare like with like: flight-phase CoM rise vs flight-time height.
    comparison_height = takeoff_ref_height if takeoff_ref_height is not None else cg_height
    comparison_source = (
        "height_com_takeoff_ref_m" if takeoff_ref_height is not None else "height_cg_method_m"
    )
    if comparison_height is not None and foot_height is not None:
        height_discrepancy = abs(comparison_height - foot_height)
        if max(abs(comparison_height), abs(foot_height)) > 0:
            height_discrepancy_ratio = height_discrepancy / max(
                abs(comparison_height), abs(foot_height)
            )
        if height_discrepancy >= CMJ_HEIGHT_DISCREPANCY_THRESHOLD_M or (
            height_discrepancy_ratio is not None
            and height_discrepancy_ratio >= CMJ_HEIGHT_DISCREPANCY_RATIO
        ):
            note_parts.append(f"CoM and foot-contact heights differ by {height_discrepancy:.3f} m.")

    should_use_foot_contact = (
        foot_height is not None
        and foot_flight_time is not None
        and foot_height > 0
        and foot_height <= CMJ_HEIGHT_REVIEW_THRESHOLD_M
        and (
            cg_status in {"manual_review", "probable_error"}
            or temporal_inconsistent
            or (
                cg_status == "plausible"
                and height_discrepancy is not None
                and height_discrepancy >= CMJ_HEIGHT_DISCREPANCY_THRESHOLD_M
            )
            or (
                cg_status == "plausible"
                and height_discrepancy_ratio is not None
                and height_discrepancy_ratio >= CMJ_HEIGHT_DISCREPANCY_RATIO
            )
        )
    )

    if should_use_foot_contact:
        recommended = foot_height
        recommended_source = "foot_contact_flight_time"
        recommended_flight_time = foot_flight_time
        recommended_takeoff_frame = foot_takeoff_frame
        recommended_landing_frame = foot_landing_frame
        correction_applied = True
        note_parts.append(
            "Recommended height and flight time use last-foot-off to first-foot-contact."
        )
    elif cg_status in {"manual_review", "probable_error"}:
        if foot_height is not None and foot_height > CMJ_HEIGHT_REVIEW_THRESHOLD_M:
            note_parts.append("Foot-contact correction is also above 0.80 m; keep manual review.")
        else:
            if scale_method == "vertical_reference":
                note_parts.append(
                    "Foot-contact correction unavailable; check FPS and the "
                    "vertical-reference calibration, and the trial crop."
                )
            else:
                note_parts.append(
                    "Foot-contact correction unavailable; check scale, FPS, shank_length_m, and trial crop."
                )

    recommended_status, _recommended_note = _cmj_height_status(recommended)
    return {
        "height_qc_status": cg_status,
        "height_qc_recommended_status": recommended_status,
        "height_qc_recommended_m": recommended,
        "height_qc_recommended_source": recommended_source,
        "height_qc_correction_applied": correction_applied,
        "height_qc_note": " ".join(note_parts),
        "height_qc_review_threshold_m": CMJ_HEIGHT_REVIEW_THRESHOLD_M,
        "height_qc_error_threshold_m": CMJ_HEIGHT_ERROR_THRESHOLD_M,
        "height_qc_discrepancy_m": height_discrepancy,
        "height_qc_discrepancy_ratio": height_discrepancy_ratio,
        "phase_temporal_inconsistent": temporal_inconsistent,
        "flight_time_qc_recommended_s": recommended_flight_time,
        "takeoff_frame_qc_recommended": recommended_takeoff_frame,
        "landing_frame_qc_recommended": recommended_landing_frame,
        "takeoff_frame_foot_contact": foot_takeoff_frame,
        "landing_frame_foot_contact": foot_landing_frame,
        "flight_time_foot_contact_s": foot_flight_time,
        "height_foot_contact_method_m": foot_height,
        "com_landing_after_foot_s": com_landing_after_foot_s,
        "height_qc_comparison_m": comparison_height,
        "height_qc_comparison_source": comparison_source,
        "height_com_takeoff_ref_m": takeoff_ref_height,
    }


def calculate_baseline(data, n_frames=10):
    """
    Calculate the baseline using the first n frames.

    Args:
        data (pd.DataFrame): DataFrame with MediaPipe data
        n_frames (int): Number of frames to calculate the baseline average

    Returns:
        tuple: (baseline_feet, baseline_cg)
    """
    # Calculate the average of the first n frames for the feet
    right_foot_baseline = data["right_foot_index_y"].iloc[:n_frames].mean()
    left_foot_baseline = data["left_foot_index_y"].iloc[:n_frames].mean()
    feet_baseline = (right_foot_baseline + left_foot_baseline) / 2

    # Calculate the average of the first n frames for the CG
    cg_y_baseline = data["cg_y"].iloc[:n_frames].mean()

    return feet_baseline, cg_y_baseline


FOOT_EVENT_RAW_TOLERANCE_M = 0.02
FOOT_EVENT_MIN_TOLERANCE_M = 0.005


def _refine_foot_events(
    foot: np.ndarray,
    *,
    takeoff_pos: int | None,
    landing_pos: int | None,
    lower_bound: int,
    feet_baseline: float,
    raw_threshold: float,
    baseline_start: int,
    baseline_end: int,
) -> dict[str, Any]:
    """Refine the 2 cm foot crossings of ONE foot to a noise-based threshold.

    The threshold is ``baseline + max(5 mm, 3 * 1.4826 * MAD)`` where baseline and
    MAD come from the foot height in the standing window ``[baseline_start,
    baseline_end)`` (never above the raw 2 cm threshold, so the refinement can only
    move events outwards, to the real take-off / touch-down).

    * take-off: walk BACK from the crossing while the previous frame is still above
      the threshold; the result is the first airborne frame ``a``.
    * landing: walk FORWARD from the crossing to the first frame at or below the
      threshold; the result is the first frame back in contact ``c``.

    Flight time is then ``(c - a) / fps``, unbiased to within one frame.

    ``takeoff_pos_frac`` is the sub-frame foot-off position: the foot height of the
    first airborne frame is extrapolated back to the baseline with the slope to the
    next frame (clipped to the frame before ``a``), i.e. the instant the foot left
    the floor, used to read the CoM there.
    """
    n = len(foot)
    start = max(0, min(int(baseline_start), n - 1))
    end = max(start + 1, min(int(baseline_end), n))
    window = foot[start:end]
    window = window[np.isfinite(window)]
    if len(window) >= 3:
        own_baseline = float(np.median(window))
        mad = float(np.median(np.abs(window - own_baseline)))
        noise_tol = 3.0 * 1.4826 * mad
    else:
        own_baseline = float(feet_baseline)
        noise_tol = 0.0
    tolerance = max(FOOT_EVENT_MIN_TOLERANCE_M, noise_tol)
    # The raw detector compares against ``feet_baseline`` (mean of both feet); keep the
    # refined threshold below it so the refinement never moves an event inwards.
    threshold = min(own_baseline + tolerance, raw_threshold)
    out: dict[str, Any] = {
        "takeoff_pos": takeoff_pos,
        "takeoff_pos_frac": float(takeoff_pos) if takeoff_pos is not None else None,
        "landing_pos": landing_pos,
        "tolerance_m": float(tolerance),
        "threshold": float(threshold),
    }

    if takeoff_pos is not None and 0 <= takeoff_pos < n:
        j = int(takeoff_pos)
        low = max(0, int(lower_bound))
        while j - 1 >= low and np.isfinite(foot[j - 1]) and foot[j - 1] > threshold:
            j -= 1
        out["takeoff_pos"] = j
        frac = j - 0.5
        if j + 1 < n and np.isfinite(foot[j]) and np.isfinite(foot[j + 1]):
            slope = float(foot[j + 1] - foot[j])
            if slope > 0:
                frac = j - (float(foot[j]) - own_baseline) / slope
        out["takeoff_pos_frac"] = float(min(max(frac, j - 1.0), float(j)))

    if landing_pos is not None and 0 <= landing_pos < n:
        j = int(landing_pos)
        while j < n and np.isfinite(foot[j]) and foot[j] > threshold:
            j += 1
        if j < n and np.isfinite(foot[j]):
            out["landing_pos"] = j
    return out


def identify_jump_phases(
    data,
    feet_baseline,
    _cg_baseline,
    fps,
    *,
    smooth_window_s=0.06,
    baseline_tolerance_m=0.02,
    anchor_events_to_com_peak=True,
    foot_event_refine=True,
    baseline_start_frame=10,
    baseline_end_frame=20,
    foot_events=None,
):
    """
    Robust CMJ phase identification with the CoM peak as an anatomical anchor.

    The CG peak is found first. Propulsion start (deepest countermovement) and
    takeoff are then searched before or at that peak, so landing oscillations or
    late tracking artifacts cannot be misclassified as propulsion/ascent.

    Foot events. The robust detector is a 2 cm crossing of the foot-marker height
    above its standing baseline (first frame above it = take-off crossing, first
    post-peak frame back below it = landing crossing). The foot spends a few frames
    in the first/last 2 cm of the flight, so the raw crossings detect take-off late
    and landing early and under-estimate both flight time and the take-off
    referenced CoM rise (~2 cm for a 0.2 m jump). With ``foot_event_refine`` the
    crossings are refined to ``baseline + max(5 mm, 3*1.4826*MAD)`` (MAD of the foot
    height in the standing-baseline window, frames ``baseline_start_frame`` to
    ``baseline_end_frame``): take-off = first airborne frame (the walk-back from the
    crossing stops at the first frame above that threshold) and landing = first
    frame back in contact (the walk-forward from the crossing stops at the first
    frame at or below it), so flight time = (landing - take-off) / fps. The raw
    crossings are kept in the ``*_thr2cm`` keys.

    ``foot_events`` ({"takeoff_frame", "landing_frame", "source"}) overrides the
    keypoint foot events (e.g. from a silhouette detector) with the same semantics:
    take-off = first airborne frame, landing = first frame back in contact. The
    keypoint-derived frames stay in the ``*_keypoints`` keys.
    """
    empty_result = {
        "propulsion_start_frame": 0,
        "takeoff_frame": 0,
        "max_height_frame": 0,
        "landing_frame": 0,
        "flight_time_s": 0,
        "max_height_m": 0,
        "propulsion_time_s": 0,
        "ascent_time_s": 0,
        "descent_time_s": 0,
        "height_cg_method_m": 0,
        "squat_depth_m": 0,
        "height_flight_time_method_m": 0,
        "height_left_foot_m": None,
        "height_right_foot_m": None,
        "height_avg_feet_m": None,
        "left_takeoff_frame": None,
        "right_takeoff_frame": None,
        "left_landing_frame": None,
        "right_landing_frame": None,
        "left_takeoff_time_s": None,
        "right_takeoff_time_s": None,
        "left_landing_time_s": None,
        "right_landing_time_s": None,
    }
    if len(data) == 0 or "cg_y_normalized" not in data.columns:
        return empty_result

    cg_raw = pd.to_numeric(data["cg_y_normalized"], errors="coerce")
    cg_raw = cg_raw.interpolate(limit_direction="both").bfill().ffill()
    cg_event = _cmj_phase_signal(cg_raw, fps, smooth_window_s)
    cg_values = cg_event.to_numpy(dtype=float)
    raw_values = cg_raw.to_numpy(dtype=float)
    n_samples = len(cg_values)

    if n_samples == 0 or np.all(np.isnan(cg_values)):
        return empty_result

    peak_pos = int(np.nanargmax(cg_values))
    peak_refine_radius = max(1, _odd_rolling_window(fps, smooth_window_s, n_samples) // 2)
    peak_start = max(0, peak_pos - peak_refine_radius)
    peak_end = min(n_samples, peak_pos + peak_refine_radius + 1)
    local_peak_values = raw_values[peak_start:peak_end]
    if np.isfinite(local_peak_values).any():
        peak_pos = peak_start + int(np.nanargmax(local_peak_values))

    max_height_frame = int(data.index[peak_pos])
    max_cg_height = float(raw_values[peak_pos])

    squat_search_end = peak_pos + 1 if anchor_events_to_com_peak else n_samples
    squat_search_end = max(1, min(squat_search_end, n_samples))
    squat_pos = int(np.nanargmin(cg_values[:squat_search_end]))
    squat_frame = int(data.index[squat_pos])
    min_cg_height = float(raw_values[squat_pos])

    baseline_tolerance = max(0.001, float(baseline_tolerance_m))
    takeoff_pos = squat_pos
    if squat_pos <= peak_pos:
        segment = raw_values[squat_pos : peak_pos + 1]
        finite_mask = np.isfinite(segment)
        if finite_mask.any():
            candidates = np.flatnonzero(np.abs(segment) <= baseline_tolerance)
            if len(candidates) > 0:
                takeoff_pos = squat_pos + int(candidates[0])
            else:
                takeoff_pos = squat_pos + int(np.nanargmin(np.abs(segment)))
    takeoff_pos = max(squat_pos, min(takeoff_pos, peak_pos))
    takeoff_frame = int(data.index[takeoff_pos])

    landing_pos = n_samples - 1
    if peak_pos < n_samples - 1:
        post_peak = cg_values[peak_pos + 1 :]
        landing_candidates = np.flatnonzero(post_peak <= baseline_tolerance)
        if len(landing_candidates) > 0:
            landing_pos = peak_pos + 1 + int(landing_candidates[0])
        elif np.isfinite(post_peak).any():
            landing_pos = peak_pos + 1 + int(np.nanargmin(np.abs(post_peak)))
    landing_frame = int(data.index[landing_pos])

    # WARNING ON SEMANTICS: `takeoff_frame` and `landing_frame` above are the
    # frames where the CoM crosses its STANDING baseline going up and coming back
    # down. They are NOT foot-off and foot-contact. The CoM is already above
    # baseline while the feet are still on the ground, and stays above baseline
    # after touchdown until the knees flex, so the interval between them is
    # systematically LONGER than the true flight time. The quantities below are
    # therefore labelled as "com_baseline" and must not be read as flight time /
    # flight height; use `flight_time_foot_contact_s` and
    # `height_com_takeoff_ref_m` for that. They are kept because downstream plots
    # and the team report consume these keys.
    flight_time = 0
    if takeoff_frame is not None and landing_frame is not None and landing_frame > takeoff_frame:
        flight_time = (landing_frame - takeoff_frame) / fps
    height_from_flight_time = (9.81 * flight_time**2) / 8 if flight_time > 0 else 0

    left_foot_height = None
    right_foot_height = None
    avg_feet_height = None

    if "left_foot_index_y_m" in data.columns:
        left_foot_max = data["left_foot_index_y_m"].max()
        left_foot_height = left_foot_max - feet_baseline

    if "right_foot_index_y_m" in data.columns:
        right_foot_max = data["right_foot_index_y_m"].max()
        right_foot_height = right_foot_max - feet_baseline

    if left_foot_height is not None and right_foot_height is not None:
        avg_feet_height = (left_foot_height + right_foot_height) / 2
    elif left_foot_height is not None:
        avg_feet_height = left_foot_height
    elif right_foot_height is not None:
        avg_feet_height = right_foot_height

    left_takeoff_idx = None
    right_takeoff_idx = None
    foot_threshold = feet_baseline + 0.02

    def _first_foot_takeoff(col_name):
        if col_name not in data.columns or n_samples == 0:
            return None
        foot = pd.to_numeric(data[col_name], errors="coerce").reset_index(drop=True)
        start_pos = max(0, min(squat_pos, n_samples - 1))
        end_pos = max(start_pos + 1, min(peak_pos + 1, n_samples))
        candidates = np.flatnonzero(
            foot.iloc[start_pos:end_pos].to_numpy(dtype=float) > foot_threshold
        )
        if len(candidates) == 0:
            return None
        return int(data.index[start_pos + int(candidates[0])])

    left_takeoff_idx = _first_foot_takeoff("left_foot_index_y_m")
    right_takeoff_idx = _first_foot_takeoff("right_foot_index_y_m")

    left_landing_idx = None
    right_landing_idx = None

    post_peak_data_for_feet = (
        data.iloc[peak_pos + 1 :] if peak_pos < n_samples - 1 else pd.DataFrame()
    )

    if "left_foot_index_y_m" in data.columns and not post_peak_data_for_feet.empty:
        left_landing_candidates = post_peak_data_for_feet[
            post_peak_data_for_feet["left_foot_index_y_m"] <= foot_threshold
        ]
        if not left_landing_candidates.empty:
            left_landing_idx = int(left_landing_candidates.index[0])

    if "right_foot_index_y_m" in data.columns and not post_peak_data_for_feet.empty:
        right_landing_candidates = post_peak_data_for_feet[
            post_peak_data_for_feet["right_foot_index_y_m"] <= foot_threshold
        ]
        if not right_landing_candidates.empty:
            right_landing_idx = int(right_landing_candidates.index[0])

    # Raw 2 cm crossings, kept whatever the refinement does.
    left_takeoff_thr2cm = left_takeoff_idx
    right_takeoff_thr2cm = right_takeoff_idx
    left_landing_thr2cm = left_landing_idx
    right_landing_thr2cm = right_landing_idx

    def _pos_of(frame_label):
        if frame_label is None:
            return None
        try:
            pos = data.index.get_loc(frame_label)
        except KeyError:
            return None
        return pos if isinstance(pos, (int, np.integer)) else None

    # Sub-frame foot-off position (in sample positions) of each foot, set by the
    # refinement; used to read the CoM at the instant the foot leaves the floor.
    foot_off_pos_frac: dict[str, float] = {}
    foot_event_tolerance = FOOT_EVENT_RAW_TOLERANCE_M
    if foot_event_refine:
        tolerances: list[float] = []
        for side in ("left", "right"):
            col = f"{side}_foot_index_y_m"
            if col not in data.columns:
                continue
            foot_values = pd.to_numeric(data[col], errors="coerce").to_numpy(dtype=float)
            refined = _refine_foot_events(
                foot_values,
                takeoff_pos=_pos_of(left_takeoff_idx if side == "left" else right_takeoff_idx),
                landing_pos=_pos_of(left_landing_idx if side == "left" else right_landing_idx),
                lower_bound=max(0, min(squat_pos, n_samples - 1)),
                feet_baseline=float(feet_baseline),
                raw_threshold=float(foot_threshold),
                baseline_start=int(baseline_start_frame),
                baseline_end=int(baseline_end_frame),
            )
            tolerances.append(refined["tolerance_m"])
            if refined["takeoff_pos"] is not None:
                label = int(data.index[refined["takeoff_pos"]])
                if side == "left":
                    left_takeoff_idx = label
                else:
                    right_takeoff_idx = label
                foot_off_pos_frac[side] = refined["takeoff_pos_frac"]
            if refined["landing_pos"] is not None:
                label = int(data.index[refined["landing_pos"]])
                if side == "left":
                    left_landing_idx = label
                else:
                    right_landing_idx = label
        if tolerances:
            foot_event_tolerance = float(max(tolerances))

    left_takeoff_keypoints = left_takeoff_idx
    right_takeoff_keypoints = right_takeoff_idx
    left_landing_keypoints = left_landing_idx
    right_landing_keypoints = right_landing_idx

    foot_event_source = "keypoints"
    foot_events_override = False
    if isinstance(foot_events, dict):
        to_frame = _as_int_or_none(foot_events.get("takeoff_frame"))
        ld_frame = _as_int_or_none(foot_events.get("landing_frame"))
        if to_frame is not None and ld_frame is not None and ld_frame > to_frame:
            left_takeoff_idx = right_takeoff_idx = to_frame
            left_landing_idx = right_landing_idx = ld_frame
            foot_event_source = str(foot_events.get("source") or "external")
            foot_events_override = True
            foot_off_pos_frac = {}

    # --- Take-off referenced CoM jump height -------------------------------
    # `height_cg_method_m` is the peak CoM rise above the STANDING reference.
    # That is not the jump height: at foot-off the CoM is already well above
    # standing height (full hip/knee extension, ankle plantarflexion, arm swing),
    # so the standing-referenced peak overestimates the jump by that rise. The
    # flight-phase height is the rise of the CoM AFTER the feet leave the ground:
    #     h_flight = y_peak - y_takeoff
    # This is the value that is comparable with the flight-time estimate
    # g*t^2/8 and with force-plate impulse-momentum heights.
    foot_off_frame = None
    foot_off_frame_sides: list[str] = []
    foot_off_candidates = [f for f in (left_takeoff_idx, right_takeoff_idx) if f is not None]
    if foot_off_candidates:
        # Flight starts when the LAST foot leaves the ground.
        foot_off_frame = max(foot_off_candidates)
        foot_off_frame_sides = [
            side
            for side, frame in (("left", left_takeoff_idx), ("right", right_takeoff_idx))
            if frame == foot_off_frame and side in foot_off_pos_frac
        ]
        if foot_off_frame_sides:
            foot_off_frame_sides.sort(key=lambda sd: -foot_off_pos_frac[sd])
    foot_off_thr2cm_candidates = [
        f for f in (left_takeoff_thr2cm, right_takeoff_thr2cm) if f is not None
    ]
    foot_off_frame_thr2cm = max(foot_off_thr2cm_candidates) if foot_off_thr2cm_candidates else None

    takeoff_ref_frame = foot_off_frame if foot_off_frame is not None else takeoff_frame
    takeoff_ref_source = "last_foot_off" if foot_off_frame is not None else "com_baseline_cross"

    com_y_at_takeoff = None
    height_com_takeoff_ref = None
    takeoff_ref_pos = _pos_of(takeoff_ref_frame)
    if takeoff_ref_pos is not None and 0 <= takeoff_ref_pos < n_samples:
        # Position (in samples) at which the CoM is read. Integer frame by default
        # (legacy behaviour); the refined/external foot-off frame is the FIRST
        # AIRBORNE frame, so the true foot-off lies up to one frame earlier and the
        # CoM there is lower: use the sub-frame foot-off estimate (refinement) or
        # half a frame before the first airborne frame (external events).
        read_pos = float(takeoff_ref_pos)
        if foot_off_frame is not None and foot_event_refine and foot_off_frame_sides:
            read_pos = foot_off_pos_frac.get(foot_off_frame_sides[0], read_pos - 0.5)
        elif foot_off_frame is not None and foot_events_override:
            read_pos = max(0.0, read_pos - 0.5)
        read_pos = min(max(read_pos, 0.0), float(n_samples - 1))
        if read_pos == takeoff_ref_pos:
            value = raw_values[takeoff_ref_pos]
        else:
            positions = np.arange(n_samples, dtype=float)
            finite_cg = np.isfinite(raw_values)
            value = (
                float(np.interp(read_pos, positions[finite_cg], raw_values[finite_cg]))
                if finite_cg.any()
                else np.nan
            )
        if np.isfinite(value):
            com_y_at_takeoff = float(value)
            if takeoff_ref_pos <= peak_pos:
                height_com_takeoff_ref = float(max_cg_height - com_y_at_takeoff)

    propulsion_time_value = 0
    if takeoff_frame is not None and squat_frame is not None and takeoff_frame > squat_frame:
        propulsion_time_value = (takeoff_frame - squat_frame) / fps

    ascent_time_value = 0
    if (
        max_height_frame is not None
        and takeoff_frame is not None
        and max_height_frame > takeoff_frame
    ):
        ascent_time_value = (max_height_frame - takeoff_frame) / fps

    descent_time_value = 0
    if (
        landing_frame is not None
        and max_height_frame is not None
        and landing_frame > max_height_frame
    ):
        descent_time_value = (landing_frame - max_height_frame) / fps

    return {
        "propulsion_start_frame": squat_frame,
        "takeoff_frame": takeoff_frame,
        "max_height_frame": max_height_frame,
        "landing_frame": landing_frame,
        "flight_time_s": flight_time,
        # Unambiguous aliases: these are CoM-baseline crossings, not foot events.
        "com_baseline_up_frame": takeoff_frame,
        "com_baseline_down_frame": landing_frame,
        "com_above_baseline_time_s": flight_time,
        "max_height_m": max_cg_height,
        "propulsion_time_s": propulsion_time_value,
        "ascent_time_s": ascent_time_value,
        "descent_time_s": descent_time_value,
        "height_cg_method_m": max_cg_height,
        # Peak CoM above the standing reference (kept under its historical name).
        "height_com_above_standing_m": max_cg_height,
        # Flight-phase CoM rise: peak CoM minus CoM at foot-off. This is the
        # physically comparable "jump height" from the CoM method.
        "height_com_takeoff_ref_m": height_com_takeoff_ref,
        "com_y_at_takeoff_m": com_y_at_takeoff,
        "takeoff_ref_frame": takeoff_ref_frame,
        "takeoff_ref_source": takeoff_ref_source,
        "foot_off_frame": foot_off_frame,
        "squat_depth_m": abs(min_cg_height),
        "height_flight_time_method_m": height_from_flight_time,
        "height_left_foot_m": left_foot_height,
        "height_right_foot_m": right_foot_height,
        "height_avg_feet_m": avg_feet_height,
        "left_takeoff_frame": left_takeoff_idx,
        "right_takeoff_frame": right_takeoff_idx,
        "left_landing_frame": left_landing_idx,
        "right_landing_frame": right_landing_idx,
        "left_takeoff_time_s": (left_takeoff_idx / fps if left_takeoff_idx is not None else None),
        "right_takeoff_time_s": (
            right_takeoff_idx / fps if right_takeoff_idx is not None else None
        ),
        "left_landing_time_s": (left_landing_idx / fps if left_landing_idx is not None else None),
        "right_landing_time_s": (
            right_landing_idx / fps if right_landing_idx is not None else None
        ),
        "foot_event_refine": bool(foot_event_refine),
        "foot_event_tolerance_m": foot_event_tolerance,
        "foot_event_source": foot_event_source,
        "foot_off_frame_thr2cm": foot_off_frame_thr2cm,
        "left_takeoff_frame_thr2cm": left_takeoff_thr2cm,
        "right_takeoff_frame_thr2cm": right_takeoff_thr2cm,
        "left_landing_frame_thr2cm": left_landing_thr2cm,
        "right_landing_frame_thr2cm": right_landing_thr2cm,
        "left_takeoff_frame_keypoints": left_takeoff_keypoints,
        "right_takeoff_frame_keypoints": right_takeoff_keypoints,
        "left_landing_frame_keypoints": left_landing_keypoints,
        "right_landing_frame_keypoints": right_landing_keypoints,
        "phase_smoothing_window_s": smooth_window_s,
        "baseline_tolerance_m": baseline_tolerance_m,
        "phase_detection_anchored_to_peak": bool(anchor_events_to_com_peak),
    }


def calculate_kinematics(data, results):
    """
    Calculate advanced kinematic metrics for injury screening (Valgus, Stability).

    Based on scientific literature (DOI: 10.1016/j.heliyon.2024 - Figure 4) for clinical validity
    of pre-season assessment.

    Metrics:
    1. Knee-Hip Separation Ratio (Valgus Ratio): dist_knees / dist_hips
    2. FPPA (Frontal Plane Projection Angle): Rigorous 2D vector-based calculation
       - Vector v1: HIP -> KNEE (Femur)
       - Vector v2: KNEE -> ANKLE (Tibia)
       - Angle calculated using atan2 for precise vector angle computation
    3. Landing Stability (Sway): Horizontal CG range in 0.4s post-landing window

    Args:
        data (pd.DataFrame): DataFrame with landmark data.
                             Tries to use '_m' columns if available, else normalized.
        results (dict): Dictionary containing jump phase frames.

    Returns:
        dict: Dictionary with new kinematic metrics added.
    """
    kinematics = {}
    fps = results.get("fps", 30)

    # Helper for Euclidean distance
    def dist_2d(p1_x, p1_y, p2_x, p2_y):
        return math.sqrt((p1_x - p2_x) ** 2 + (p1_y - p2_y) ** 2)

    def get_coords(row, prefix):
        # Prefer meters if available, else normalized
        if f"{prefix}_x_m" in row and f"{prefix}_y_m" in row:
            return row[f"{prefix}_x_m"], row[f"{prefix}_y_m"]
        return row.get(f"{prefix}_x", 0), row.get(f"{prefix}_y", 0)

    def calculate_knee_angle_2d(hip_x, hip_y, knee_x, knee_y, ankle_x, ankle_y):
        """
        Included (internal) hip-knee-ankle angle in the image plane, in degrees.

        180 deg = fully extended limb; smaller values = more flexed. This is a
        projected angle, so it is only a proxy for true 3D knee flexion.
        """
        ba_x, ba_y = hip_x - knee_x, hip_y - knee_y
        bc_x, bc_y = ankle_x - knee_x, ankle_y - knee_y
        mag_ba = math.hypot(ba_x, ba_y)
        mag_bc = math.hypot(bc_x, bc_y)
        if mag_ba < 1e-6 or mag_bc < 1e-6:
            return None
        cos_angle = (ba_x * bc_x + ba_y * bc_y) / (mag_ba * mag_bc)
        cos_angle = max(-1.0, min(1.0, cos_angle))
        return math.degrees(math.acos(cos_angle))

    def calculate_fppa_vector_2d(hip_x, hip_y, knee_x, knee_y, ankle_x, ankle_y, medial_dir_x=None):
        """
        Frontal Plane Projection Angle (FPPA) at the knee, in degrees.

        FPPA is the deviation of the hip-knee-ankle chain from straight
        alignment (internal angle of 180 deg):

            |FPPA| = 180 deg - angle(HIP-KNEE-ANKLE)

        The SIGN is anatomical, not geometric. A cross-product sign flips
        between the left and the right limb for the same anatomical direction,
        so it cannot be used directly for both sides (that produced mirrored
        signs for a symmetric squat). Instead the knee's perpendicular offset
        from the HIP->ANKLE line is projected onto the medial direction of that
        limb, which is the direction from this hip towards the contralateral
        hip. This is mirror-safe and independent of which way the subject faces.

        Args:
            hip_x, hip_y, knee_x, knee_y, ankle_x, ankle_y: joint coordinates.
            medial_dir_x: x-component of the vector from this limb's hip to the
                contralateral hip. Only its sign is used. When None, the sign is
                left unresolved and the magnitude is returned as positive, which
                is why every caller should supply it.

        Returns:
            float: signed FPPA in degrees under a unified convention for both
            limbs:
              0 deg  = straight alignment
              > 0    = VALGUS  (knee collapses medially, towards the midline)
              < 0    = VARUS   (knee deviates laterally, away from the midline)
        """
        internal_angle_deg = calculate_knee_angle_2d(hip_x, hip_y, knee_x, knee_y, ankle_x, ankle_y)
        if internal_angle_deg is None:
            return 0.0

        # Magnitude: deviation from a straight (180 deg) limb.
        deviation = 180.0 - internal_angle_deg
        if abs(deviation) < 0.1:  # Essentially straight
            return 0.0

        # Sign: is the knee medial (valgus) or lateral (varus) relative to the
        # HIP->ANKLE line?
        ha_x, ha_y = ankle_x - hip_x, ankle_y - hip_y
        denom = ha_x * ha_x + ha_y * ha_y
        if denom < 1e-12:
            return abs(deviation)
        t = ((knee_x - hip_x) * ha_x + (knee_y - hip_y) * ha_y) / denom
        offset_x = knee_x - (hip_x + t * ha_x)

        if medial_dir_x is None or abs(medial_dir_x) < 1e-9:
            # Cannot resolve medial/lateral: report magnitude only.
            return abs(deviation)

        medial_component = offset_x * (1.0 if medial_dir_x > 0 else -1.0)
        return abs(deviation) if medial_component > 0 else -abs(deviation)

    propulsion_frame = results.get("propulsion_start_frame", results.get("squat_frame"))
    landing_frame = results.get("landing_frame")

    # Time series for Valgus Ratio and FPPA (For plotting)
    valgus_ratio_series = []
    fppa_left_series = []
    fppa_right_series = []
    knee_sep_series = []
    ankle_sep_series = []

    # Calculate for all frames (for plotting)
    if "left_knee_x" in data.columns:  # Check if we have data
        for i in range(len(data)):
            row = data.iloc[i]
            lh_x, lh_y = get_coords(row, "left_hip")
            rh_x, rh_y = get_coords(row, "right_hip")
            lk_x, lk_y = get_coords(row, "left_knee")
            rk_x, rk_y = get_coords(row, "right_knee")
            la_x, la_y = get_coords(row, "left_ankle")
            ra_x, ra_y = get_coords(row, "right_ankle")

            hip_sep = dist_2d(lh_x, lh_y, rh_x, rh_y)
            knee_sep = dist_2d(lk_x, lk_y, rk_x, rk_y)
            ankle_sep = dist_2d(la_x, la_y, ra_x, ra_y)

            ratio = knee_sep / hip_sep if hip_sep > 0 else np.nan
            valgus_ratio_series.append(ratio)
            knee_sep_series.append(knee_sep)
            ankle_sep_series.append(ankle_sep)

            # Calculate FPPA for time series (unified: positive = valgus, negative = varus)
            fppa_left = calculate_fppa_vector_2d(lh_x, lh_y, lk_x, lk_y, la_x, la_y, rh_x - lh_x)
            fppa_right = calculate_fppa_vector_2d(rh_x, rh_y, rk_x, rk_y, ra_x, ra_y, lh_x - rh_x)
            fppa_right = (
                fppa_right if fppa_right is not None and not math.isnan(fppa_right) else np.nan
            )
            fppa_left_series.append(
                fppa_left if fppa_left is not None and not math.isnan(fppa_left) else np.nan
            )
            fppa_right_series.append(fppa_right)

    kinematics["valgus_ratio_series"] = valgus_ratio_series
    kinematics["fppa_left_series"] = fppa_left_series
    kinematics["fppa_right_series"] = fppa_right_series
    kinematics["knee_sep_series"] = knee_sep_series
    kinematics["ankle_sep_series"] = ankle_sep_series

    # 1. Valgus Ratio & 2. FPPA & Knee Angle
    # Calculate for Initial Contact (landing) and Max Flexion (squat/propulsion)
    # Calculate for Initial Contact (landing) and Max Flexion (squat/propulsion)
    for phase_name, target_frame_idx in [("squat", propulsion_frame), ("landing", landing_frame)]:
        if target_frame_idx is None:
            continue

        # Search for valid frame (with all keypoints) nearby if the specific frame is bad
        # Search window of +/- 20 frames (approx 0.6s at 30fps) to find valid data
        frame_idx = None
        search_window = 20

        # Check target frame first
        frames_to_check = [target_frame_idx]
        # Add neighbors (alternating +1, -1, +2, -2...)
        for offset in range(1, search_window + 1):
            if target_frame_idx + offset < len(data):
                frames_to_check.append(target_frame_idx + offset)
            if target_frame_idx - offset >= 0:
                frames_to_check.append(target_frame_idx - offset)

        for f_idx in frames_to_check:
            if f_idx >= len(data):
                continue

            row = data.iloc[f_idx]

            # Check if all needed points are present
            valid_points = True
            needed_points = [
                "left_hip",
                "right_hip",
                "left_knee",
                "right_knee",
                "left_ankle",
                "right_ankle",
            ]
            for pt in needed_points:
                px, py = get_coords(row, pt)
                if px == 0 and py == 0:
                    # heuristic: if hip/knee/ankle is exactly 0,0 it's likely invalid/missing
                    valid_points = False
                    break

            if valid_points:
                frame_idx = f_idx
                break

        if frame_idx is None:
            # If still no valid frame found, skip
            continue

        row = data.iloc[frame_idx]

        lh_x, lh_y = get_coords(row, "left_hip")
        rh_x, rh_y = get_coords(row, "right_hip")
        lk_x, lk_y = get_coords(row, "left_knee")
        rk_x, rk_y = get_coords(row, "right_knee")
        la_x, la_y = get_coords(row, "left_ankle")
        ra_x, ra_y = get_coords(row, "right_ankle")

        # Valgus Ratio
        hip_sep = dist_2d(lh_x, lh_y, rh_x, rh_y)
        knee_sep = dist_2d(lk_x, lk_y, rk_x, rk_y)

        if hip_sep > 0:
            kinematics[f"valgus_ratio_{phase_name}"] = knee_sep / hip_sep
            kinematics[f"hip_sep_{phase_name}_m"] = hip_sep
            kinematics[f"knee_sep_{phase_name}_m"] = knee_sep
        else:
            kinematics[f"valgus_ratio_{phase_name}"] = None

        # FPPA (Frontal Plane Projection Angle) - unified convention: positive = valgus, negative = varus
        fppa_left = calculate_fppa_vector_2d(lh_x, lh_y, lk_x, lk_y, la_x, la_y, rh_x - lh_x)
        fppa_right = calculate_fppa_vector_2d(rh_x, rh_y, rk_x, rk_y, ra_x, ra_y, lh_x - rh_x)
        fppa_right = fppa_right if fppa_right is not None else None

        kinematics[f"fppa_left_{phase_name}_deg"] = fppa_left
        kinematics[f"fppa_right_{phase_name}_deg"] = fppa_right

        # Projected knee angle (included HIP-KNEE-ANKLE angle, 180 deg = extended).
        # This is a distinct quantity from FPPA; previously it duplicated the FPPA
        # value, which made the exported knee angles meaningless.
        kinematics[f"knee_angle_left_{phase_name}_deg"] = calculate_knee_angle_2d(
            lh_x, lh_y, lk_x, lk_y, la_x, la_y
        )
        kinematics[f"knee_angle_right_{phase_name}_deg"] = calculate_knee_angle_2d(
            rh_x, rh_y, rk_x, rk_y, ra_x, ra_y
        )

        # KASR (Knee-to-Ankle Separation Ratio) & KSD
        ankle_sep = dist_2d(la_x, la_y, ra_x, ra_y)

        if ankle_sep > 0:
            kinematics[f"kasr_{phase_name}"] = knee_sep / ankle_sep
        else:
            kinematics[f"kasr_{phase_name}"] = None

        kinematics[f"ksd_{phase_name}_m"] = knee_sep
        kinematics[f"ankle_sep_{phase_name}_m"] = ankle_sep

    # 3. Landing Phase Analysis (IC, +40ms, +100ms, Max Valgus)
    # Time windows aligned with ACL injury mechanism literature (Koga et al., Am J Sports Med 2010;38:2218-2225)
    if landing_frame is not None and landing_frame < len(data):
        # Calculate FPPA at specific time points after landing
        # IC + 40ms
        frame_40ms = landing_frame + int(0.040 * fps)
        if frame_40ms < len(data):
            row_40ms = data.iloc[frame_40ms]
            lh_x, lh_y = get_coords(row_40ms, "left_hip")
            rh_x, rh_y = get_coords(row_40ms, "right_hip")
            lk_x, lk_y = get_coords(row_40ms, "left_knee")
            rk_x, rk_y = get_coords(row_40ms, "right_knee")
            la_x, la_y = get_coords(row_40ms, "left_ankle")
            ra_x, ra_y = get_coords(row_40ms, "right_ankle")

            fppa_left_40ms = calculate_fppa_vector_2d(
                lh_x, lh_y, lk_x, lk_y, la_x, la_y, rh_x - lh_x
            )
            fppa_right_40ms = calculate_fppa_vector_2d(
                rh_x, rh_y, rk_x, rk_y, ra_x, ra_y, lh_x - rh_x
            )
            fppa_right_40ms = fppa_right_40ms if fppa_right_40ms is not None else None
            kinematics["fppa_left_landing_40ms_deg"] = fppa_left_40ms
            kinematics["fppa_right_landing_40ms_deg"] = fppa_right_40ms
            kinematics["landing_40ms_frame"] = frame_40ms

        # IC + 100ms
        frame_100ms = landing_frame + int(0.100 * fps)
        if frame_100ms < len(data):
            row_100ms = data.iloc[frame_100ms]
            lh_x, lh_y = get_coords(row_100ms, "left_hip")
            rh_x, rh_y = get_coords(row_100ms, "right_hip")
            lk_x, lk_y = get_coords(row_100ms, "left_knee")
            rk_x, rk_y = get_coords(row_100ms, "right_knee")
            la_x, la_y = get_coords(row_100ms, "left_ankle")
            ra_x, ra_y = get_coords(row_100ms, "right_ankle")

            fppa_left_100ms = calculate_fppa_vector_2d(
                lh_x, lh_y, lk_x, lk_y, la_x, la_y, rh_x - lh_x
            )
            fppa_right_100ms = calculate_fppa_vector_2d(
                rh_x, rh_y, rk_x, rk_y, ra_x, ra_y, lh_x - rh_x
            )
            fppa_right_100ms = fppa_right_100ms if fppa_right_100ms is not None else None
            kinematics["fppa_left_landing_100ms_deg"] = fppa_left_100ms
            kinematics["fppa_right_landing_100ms_deg"] = fppa_right_100ms
            kinematics["landing_100ms_frame"] = frame_100ms

        # Max Valgus Calculation
        # Find maximum valgus angle between landing_frame and landing_frame + 0.2s
        window_frames = int(0.2 * fps)  # 0.2 seconds window
        end_window = min(len(data), landing_frame + window_frames)

        # Under the unified convention positive = valgus and negative = varus for
        # BOTH limbs, so the peak valgus is a max() and the peak varus a min().
        # Tracking only max() previously reported the *least* varus value as the
        # "max valgus" for a limb that never went valgus.
        peaks = {
            "valgus": {"left": None, "right": None},
            "varus": {"left": None, "right": None},
        }
        peak_frames = {
            "valgus": {"left": None, "right": None},
            "varus": {"left": None, "right": None},
        }

        if end_window > landing_frame:
            for frame_idx in range(landing_frame, end_window):
                if frame_idx >= len(data):
                    break

                row = data.iloc[frame_idx]

                lh_x, lh_y = get_coords(row, "left_hip")
                rh_x, rh_y = get_coords(row, "right_hip")
                lk_x, lk_y = get_coords(row, "left_knee")
                rk_x, rk_y = get_coords(row, "right_knee")
                la_x, la_y = get_coords(row, "left_ankle")
                ra_x, ra_y = get_coords(row, "right_ankle")

                fppa_by_side = {
                    "left": calculate_fppa_vector_2d(
                        lh_x, lh_y, lk_x, lk_y, la_x, la_y, rh_x - lh_x
                    ),
                    "right": calculate_fppa_vector_2d(
                        rh_x, rh_y, rk_x, rk_y, ra_x, ra_y, lh_x - rh_x
                    ),
                }

                for side, value in fppa_by_side.items():
                    if value is None:
                        continue
                    if peaks["valgus"][side] is None or value > peaks["valgus"][side]:
                        peaks["valgus"][side] = value
                        peak_frames["valgus"][side] = frame_idx
                    if peaks["varus"][side] is None or value < peaks["varus"][side]:
                        peaks["varus"][side] = value
                        peak_frames["varus"][side] = frame_idx

        for side in ("left", "right"):
            kinematics[f"max_valgus_angle_{side}_deg"] = peaks["valgus"][side]
            kinematics[f"max_valgus_frame_{side}"] = peak_frames["valgus"][side]
            kinematics[f"max_varus_angle_{side}_deg"] = peaks["varus"][side]
            kinematics[f"max_varus_frame_{side}"] = peak_frames["varus"][side]
            # Largest absolute frontal-plane deviation in the window, whichever
            # direction it occurred in.
            candidates = [
                (peaks["valgus"][side], peak_frames["valgus"][side]),
                (peaks["varus"][side], peak_frames["varus"][side]),
            ]
            candidates = [c for c in candidates if c[0] is not None]
            if candidates:
                value, frame_of_peak = max(candidates, key=lambda c: abs(c[0]))
                kinematics[f"peak_fppa_deviation_{side}_deg"] = value
                kinematics[f"peak_fppa_deviation_frame_{side}"] = frame_of_peak

    # 4. Landing Stability
    if landing_frame is not None and landing_frame < len(data):
        window_frames = int(0.4 * fps)
        end_window = min(len(data), landing_frame + window_frames)

        if end_window > landing_frame:
            # Prefer meters
            col_to_use = "cg_x_m" if "cg_x_m" in data.columns else "cg_x"
            # Note: cg_x usually exists if cg_y exists
            if col_to_use in data.columns:
                sway_segment = data[col_to_use].iloc[landing_frame:end_window]
                sway = sway_segment.max() - sway_segment.min()
                kinematics["landing_stability_sway_x"] = sway
                kinematics["landing_stability_unit"] = "m" if "_m" in col_to_use else "norm"

    # Validation summary. Printed as an aligned table so left/right asymmetry and
    # the valgus/varus direction are readable at a glance; the previous two-line
    # per-value format buried the sign, which is the clinically meaningful part.
    print("\n" + "=" * 78)
    print("FPPA - Frontal Plane Projection Angle (positive = VALGUS, negative = VARUS)")
    print("=" * 78)
    print(f"{'Event':<26}{'Frame':>7}{'Left':>10}{'Right':>10}  {'Interpretation':<22}")
    print("-" * 78)

    def _fppa_row(label, left_key, right_key, frame_key=None):
        left = kinematics.get(left_key)
        right = kinematics.get(right_key)
        if not isinstance(left, (int, float)) and not isinstance(right, (int, float)):
            return
        frame = kinematics.get(frame_key) if frame_key else None
        frame_text = str(frame) if frame is not None else "-"
        left_text = f"{left:+.1f}" if isinstance(left, (int, float)) else "N/A"
        right_text = f"{right:+.1f}" if isinstance(right, (int, float)) else "N/A"
        worst = max(
            (v for v in (left, right) if isinstance(v, (int, float))),
            key=abs,
            default=None,
        )
        verdict = _fppa_risk_short(worst)
        print(f"{label:<26}{frame_text:>7}{left_text:>10}{right_text:>10}  {verdict:<22}")

    _fppa_row("Squat (propulsion start)", "fppa_left_squat_deg", "fppa_right_squat_deg")
    _fppa_row("Initial contact", "fppa_left_landing_deg", "fppa_right_landing_deg")
    _fppa_row(
        "IC + 40 ms",
        "fppa_left_landing_40ms_deg",
        "fppa_right_landing_40ms_deg",
        "landing_40ms_frame",
    )
    _fppa_row(
        "IC + 100 ms",
        "fppa_left_landing_100ms_deg",
        "fppa_right_landing_100ms_deg",
        "landing_100ms_frame",
    )
    print("-" * 78)

    # Peak excursions in the 0.2 s post-landing window, reported per direction.
    # A limb that never crossed into valgus must not be reported as having a
    # "max valgus": that reversed the clinical meaning of the number.
    for side in ("left", "right"):
        valgus = kinematics.get(f"max_valgus_angle_{side}_deg")
        varus = kinematics.get(f"max_varus_angle_{side}_deg")
        label = side.capitalize()
        if isinstance(valgus, (int, float)) and valgus > 0:
            print(
                f"Peak VALGUS {label:<6} {valgus:+6.1f}deg "
                f"(frame {kinematics.get(f'max_valgus_frame_{side}')})  "
                f"{_fppa_risk_short(valgus)}"
            )
        else:
            print(f"Peak VALGUS {label:<6} none - this limb never crossed into valgus")
        if isinstance(varus, (int, float)) and varus < 0:
            print(
                f"Peak VARUS  {label:<6} {varus:+6.1f}deg "
                f"(frame {kinematics.get(f'max_varus_frame_{side}')})  "
                f"{_fppa_risk_short(varus)}"
            )
    print("=" * 78)

    return kinematics


def plot_valgus_ratio(data, results, output_dir, base_name):
    """
    Generate a plot of the Knee-Hip Separation Ratio over time.
    """
    if "valgus_ratio_series" not in results or not results["valgus_ratio_series"]:
        return None

    import matplotlib.pyplot as plt

    valgus_series = results["valgus_ratio_series"]
    fps = results.get("fps", 30)
    time_axis = [i / fps for i in range(len(valgus_series))]

    plt.figure(figsize=(10, 6))
    plt.plot(
        time_axis, valgus_series, label="Knee-Hip Separation Ratio", color="purple", linewidth=2
    )

    # Threshold line
    plt.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5, label="Knees as wide as hips")
    plt.axhline(
        y=0.8, color="red", linestyle="--", alpha=0.5, label="Valgus screening cut-off (< 0.8)"
    )
    # The ratio DECREASES as the knees collapse inward, so the risk zone is below
    # the cut-off, not above it.
    plt.axhspan(0.0, 0.8, color="red", alpha=0.06)

    # Mark events
    propulsion_frame = results.get("propulsion_start_frame", results.get("squat_frame"))
    landing_frame = results.get("landing_frame")

    if propulsion_frame is not None and propulsion_frame < len(time_axis):
        plt.axvline(
            x=propulsion_frame / fps, color="orange", linestyle=":", label="Squat (Deepest)"
        )
        val = valgus_series[propulsion_frame]
        if not math.isnan(val) and val is not None:
            plt.scatter(propulsion_frame / fps, val, color="orange", zorder=5)

    if landing_frame is not None and landing_frame < len(time_axis):
        plt.axvline(x=landing_frame / fps, color="green", linestyle=":", label="Landing (Initial)")
        val = valgus_series[landing_frame]
        if not math.isnan(val) and val is not None:
            plt.scatter(landing_frame / fps, val, color="green", zorder=5)

    plt.title("Knee-Hip Separation Ratio (below 1 = knees inside hips = valgus pattern)")
    plt.xlabel("Time (s)")
    plt.ylabel("Ratio (Knee Dist / Hip Dist)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    filename = f"{base_name}_valgus_ratio.png"
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=100)
    plt.close()
    return filepath


def plot_fppa_time_series(data, results, output_dir, base_name):
    """
    Generate a time series plot of FPPA (Frontal Plane Projection Angle) showing
    adduction/abduction (valgus) angles over time, similar to Figure 3 from scientific literature.

    Shows left and right FPPA with key events highlighted.
    """
    if "fppa_left_series" not in results or not results["fppa_left_series"]:
        return None

    import matplotlib.pyplot as plt

    fppa_left_series = results["fppa_left_series"]
    fppa_right_series = results.get("fppa_right_series", [])
    fps = results.get("fps", 30)

    # Convert to time in milliseconds relative to landing
    landing_frame = results.get("landing_frame")
    if landing_frame is None:
        return None

    # Create time axis in milliseconds relative to landing
    time_ms = [(i - landing_frame) * (1000.0 / fps) for i in range(len(fppa_left_series))]

    fig, ax = plt.subplots(figsize=(14, 8))

    # Plot FPPA time series
    # Convert to numpy arrays and handle NaN values
    fppa_left_array = np.array(fppa_left_series)
    fppa_right_array = np.array(fppa_right_series) if fppa_right_series else np.array([])

    ax.plot(
        time_ms,
        fppa_left_array,
        label="Left FPPA (Adduction/Abduction)",
        color="blue",
        linewidth=2,
        alpha=0.8,
    )
    if len(fppa_right_array) > 0:
        ax.plot(
            time_ms,
            fppa_right_array,
            label="Right FPPA (Adduction/Abduction)",
            color="red",
            linewidth=2,
            alpha=0.8,
        )

    # Reference line at 0° (straight alignment)
    ax.axhline(y=0, color="gray", linestyle="--", linewidth=1, alpha=0.5, label="Straight (0°)")

    # Risk threshold lines
    ax.axhline(
        y=5, color="orange", linestyle=":", linewidth=1, alpha=0.5, label="Moderate Risk (5°)"
    )
    ax.axhline(y=10, color="red", linestyle=":", linewidth=1, alpha=0.5, label="High Risk (10°)")
    ax.axhline(y=-5, color="orange", linestyle=":", linewidth=1, alpha=0.5)
    ax.axhline(y=-10, color="red", linestyle=":", linewidth=1, alpha=0.5)

    # Mark key events
    propulsion_frame = results.get("propulsion_start_frame", results.get("squat_frame"))
    takeoff_frame = results.get("takeoff_frame")
    landing_40ms_frame = results.get("landing_40ms_frame")
    landing_100ms_frame = results.get("landing_100ms_frame")
    max_valgus_frame_left = results.get("max_valgus_frame_left")
    max_valgus_frame_right = results.get("max_valgus_frame_right")

    # Landing (IC) at 0ms
    ax.axvline(x=0, color="green", linestyle="-", linewidth=2, alpha=0.7, label="IC (Landing)")
    if landing_frame < len(fppa_left_array):
        fppa_l_ic = fppa_left_array[landing_frame]
        if not np.isnan(fppa_l_ic):
            ax.scatter(0, fppa_l_ic, color="green", s=100, zorder=5, marker="o")
        if len(fppa_right_array) > 0 and landing_frame < len(fppa_right_array):
            fppa_r_ic = fppa_right_array[landing_frame]
            if not np.isnan(fppa_r_ic):
                ax.scatter(0, fppa_r_ic, color="green", s=100, zorder=5, marker="s")

    # Squat (Propulsion Start)
    if propulsion_frame is not None:
        time_squat_ms = (propulsion_frame - landing_frame) * (1000.0 / fps)
        ax.axvline(
            x=time_squat_ms,
            color="orange",
            linestyle="--",
            linewidth=2,
            alpha=0.7,
            label="Squat (Propulsion Start)",
        )
        if propulsion_frame < len(fppa_left_array):
            fppa_l_squat = fppa_left_array[propulsion_frame]
            if not np.isnan(fppa_l_squat):
                ax.scatter(time_squat_ms, fppa_l_squat, color="orange", s=100, zorder=5, marker="o")

    # Takeoff
    if takeoff_frame is not None:
        time_takeoff_ms = (takeoff_frame - landing_frame) * (1000.0 / fps)
        ax.axvline(
            x=time_takeoff_ms,
            color="purple",
            linestyle="--",
            linewidth=2,
            alpha=0.7,
            label="Takeoff",
        )
        if takeoff_frame < len(fppa_left_array):
            fppa_l_to = fppa_left_array[takeoff_frame]
            if not np.isnan(fppa_l_to):
                ax.scatter(time_takeoff_ms, fppa_l_to, color="purple", s=100, zorder=5, marker="o")

    # IC + 40ms
    if landing_40ms_frame is not None:
        time_40ms = (landing_40ms_frame - landing_frame) * (1000.0 / fps)
        ax.axvline(
            x=time_40ms, color="cyan", linestyle=":", linewidth=2, alpha=0.7, label="IC + 40ms"
        )
        if landing_40ms_frame < len(fppa_left_array):
            fppa_l_40 = fppa_left_array[landing_40ms_frame]
            if not np.isnan(fppa_l_40):
                ax.scatter(time_40ms, fppa_l_40, color="cyan", s=100, zorder=5, marker="o")
        if len(fppa_right_array) > 0 and landing_40ms_frame < len(fppa_right_array):
            fppa_r_40 = fppa_right_array[landing_40ms_frame]
            if not np.isnan(fppa_r_40):
                ax.scatter(time_40ms, fppa_r_40, color="cyan", s=100, zorder=5, marker="s")

    # IC + 100ms
    if landing_100ms_frame is not None:
        time_100ms = (landing_100ms_frame - landing_frame) * (1000.0 / fps)
        ax.axvline(
            x=time_100ms, color="magenta", linestyle=":", linewidth=2, alpha=0.7, label="IC + 100ms"
        )
        if landing_100ms_frame < len(fppa_left_array):
            fppa_l_100 = fppa_left_array[landing_100ms_frame]
            if not np.isnan(fppa_l_100):
                ax.scatter(time_100ms, fppa_l_100, color="magenta", s=100, zorder=5, marker="o")
        if len(fppa_right_array) > 0 and landing_100ms_frame < len(fppa_right_array):
            fppa_r_100 = fppa_right_array[landing_100ms_frame]
            if not np.isnan(fppa_r_100):
                ax.scatter(time_100ms, fppa_r_100, color="magenta", s=100, zorder=5, marker="s")

    # Max Valgus
    if max_valgus_frame_left is not None:
        time_max_valgus_ms = (max_valgus_frame_left - landing_frame) * (1000.0 / fps)
        if max_valgus_frame_left < len(fppa_left_array):
            fppa_l_max = fppa_left_array[max_valgus_frame_left]
            if not np.isnan(fppa_l_max):
                ax.scatter(
                    time_max_valgus_ms,
                    fppa_l_max,
                    color="red",
                    s=150,
                    zorder=6,
                    marker="*",
                    label="Max Valgus (Left)",
                    edgecolors="black",
                    linewidths=1,
                )

    if max_valgus_frame_right is not None and len(fppa_right_array) > 0:
        time_max_valgus_ms = (max_valgus_frame_right - landing_frame) * (1000.0 / fps)
        if max_valgus_frame_right < len(fppa_right_array):
            fppa_r_max = fppa_right_array[max_valgus_frame_right]
            if not np.isnan(fppa_r_max):
                ax.scatter(
                    time_max_valgus_ms,
                    fppa_r_max,
                    color="red",
                    s=150,
                    zorder=6,
                    marker="*",
                    label="Max Valgus (Right)",
                    edgecolors="black",
                    linewidths=1,
                )

    # Labels and formatting
    ax.set_xlabel("Time (ms) relative to Initial Contact (IC)", fontsize=12)
    ax.set_ylabel(
        "FPPA (degrees)\nPositive = Valgus (medial collapse), Negative = Varus (lateral deviation)",
        fontsize=12,
    )
    ax.set_title(
        "Time Sequence of Knee Adduction/Abduction Angles (FPPA)", fontsize=14, fontweight="bold"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=10, ncol=2)

    # Set x-axis to show key time points
    ax.set_xlim(min(time_ms), max(time_ms))

    filename = f"{base_name}_fppa_time_series.png"
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=100, bbox_inches="tight")
    plt.close()
    return filepath


def plot_valgus_event(data, results, output_dir, base_name):
    """
    Generate annotated stick figure plots for Squat and Landing events.
    Displays alignment and calculated metrics (Ratio, KASR, FPPA).
    Includes full body stick figure with head/neck and proper aspect ratio.
    """
    # #region agent log
    import json

    import matplotlib.pyplot as plt

    log_path = str(Path(__file__).resolve().parents[1] / ".cursor" / "debug.log")

    def log_debug(location, message, data_dict, hypothesis_id):
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "sessionId": "debug-session",
                            "runId": "run1",
                            "hypothesisId": hypothesis_id,
                            "location": location,
                            "message": message,
                            "data": data_dict,
                            "timestamp": datetime.now().timestamp() * 1000,
                        }
                    )
                    + "\n"
                )
        except Exception:
            pass

    # #endregion

    plot_paths = []

    propulsion_frame = results.get("propulsion_start_frame", results.get("squat_frame"))
    landing_frame = results.get("landing_frame")
    fps = results.get("fps", 30)

    events = []
    if propulsion_frame is not None:
        events.append(("Squat", propulsion_frame, "squat"))
    # Landing will be handled separately with multiple moments
    # if landing_frame is not None:
    #     events.append(("Landing", landing_frame, "landing"))

    body_segments = [
        # Legs
        ("left_ankle", "left_knee"),
        ("left_knee", "left_hip"),
        ("right_ankle", "right_knee"),
        ("right_knee", "right_hip"),
        # Feet
        ("left_heel", "left_foot_index"),
        ("right_heel", "right_foot_index"),
        # Pelvis & Trunk
        ("left_hip", "right_hip"),
        ("left_shoulder", "right_shoulder"),
        ("left_hip", "left_shoulder"),
        ("right_hip", "right_shoulder"),
        # Arms
        ("left_shoulder", "left_elbow"),
        ("left_elbow", "left_wrist"),
        ("right_shoulder", "right_elbow"),
        ("right_elbow", "right_wrist"),
    ]

    def get_pt(row, name):
        # Tries to get meter coords, then normalized
        if f"{name}_x_m" in row:
            return row[f"{name}_x_m"], row[f"{name}_y_m"]
        return row.get(f"{name}_x"), row.get(f"{name}_y")

    def dist_2d(p1_x, p1_y, p2_x, p2_y):
        """Calculate Euclidean distance between two 2D points."""
        if p1_x is None or p1_y is None or p2_x is None or p2_y is None:
            return None
        return math.sqrt((p1_x - p2_x) ** 2 + (p1_y - p2_y) ** 2)

    # #region agent log
    log_debug(
        f"vaila_and_jump.py:{903}",
        "plot_valgus_event started",
        {"num_events": len(events), "events": [e[0] for e in events]},
        "START",
    )
    # #endregion

    for title, frame_idx, phase_key in events:
        if frame_idx >= len(data):
            continue

        row = data.iloc[frame_idx]

        # #region agent log
        log_debug(
            f"vaila_and_jump.py:{904}",
            "Processing event",
            {"title": title, "frame_idx": int(frame_idx), "phase_key": phase_key},
            "START",
        )
        # #endregion

        # Check validity of key lower body points first
        check_points = [
            "left_hip",
            "right_hip",
            "left_knee",
            "right_knee",
            "left_ankle",
            "right_ankle",
        ]
        valid_points = True
        for pt in check_points:
            p = get_pt(row, pt)
            if p[0] is None:
                valid_points = False
                break
        if not valid_points:
            continue

        # Calculate data range first to determine appropriate figsize
        temp_x = []
        temp_y = []
        for part_name in [
            "left_hip",
            "right_hip",
            "left_knee",
            "right_knee",
            "left_ankle",
            "right_ankle",
            "left_shoulder",
            "right_shoulder",
            "nose",
            "left_foot_index",
            "right_foot_index",
        ]:
            pt = get_pt(row, part_name)
            if pt[0] is not None:
                temp_x.append(pt[0])
                temp_y.append(pt[1])

        # For equal aspect ratio plots, use a square or near-square figsize
        # When set_aspect('equal') is applied, we want 1:1 data unit scaling
        # Using a square figsize ensures the plot box can be adjusted correctly
        # The actual data will be scaled to fit within the limits we set
        figsize = (8, 8)  # Use square figure for equal aspect ratio

        fig, ax = plt.subplots(figsize=figsize)

        # #region agent log
        # Calculate values for logging
        log_data_x_range = 0
        log_data_y_range = 0
        log_data_aspect = 0
        if temp_x and temp_y:
            log_data_x_range = float(max(temp_x) - min(temp_x)) if temp_x else 0
            log_data_y_range = float(max(temp_y) - min(temp_y)) if temp_y else 0
            if log_data_x_range > 0 and log_data_y_range > 0:
                x_pad = max(log_data_x_range * 0.2, 0.1)
                y_pad = max(log_data_y_range * 0.2, 0.1)
                total_x = log_data_x_range + 2 * x_pad
                total_y = log_data_y_range + 2 * y_pad
                log_data_aspect = float(total_y / total_x) if total_x > 0 else 0
        log_debug(
            f"vaila_and_jump.py:{974}",
            "Figure created",
            {
                "phase": phase_key,
                "figsize": list(figsize),
                "data_x_range": log_data_x_range,
                "data_y_range": log_data_y_range,
                "calculated_aspect": log_data_aspect,
            },
            "FIG",
        )
        # #endregion

        # FIRST: Collect ALL points that will be plotted (including separation lines)
        # This ensures we calculate limits correctly to include all visible elements
        all_x = []
        all_y = []

        # Collect body segment points
        for part_name in [
            "left_hip",
            "right_hip",
            "left_knee",
            "right_knee",
            "left_ankle",
            "right_ankle",
            "left_shoulder",
            "right_shoulder",
            "nose",
            "left_foot_index",
            "right_foot_index",
            "left_heel",
            "right_heel",
            "left_elbow",
            "right_elbow",
            "left_wrist",
            "right_wrist",
        ]:
            pt = get_pt(row, part_name)
            if pt[0] is not None:
                all_x.append(pt[0])
                all_y.append(pt[1])

        # Also include points from separation lines (knee and ankle)
        lk = get_pt(row, "left_knee")
        rk = get_pt(row, "right_knee")
        la = get_pt(row, "left_ankle")
        ra = get_pt(row, "right_ankle")

        if lk[0] is not None and rk[0] is not None:
            all_x.extend([lk[0], rk[0]])
            all_y.extend([lk[1], rk[1]])

        if la[0] is not None and ra[0] is not None:
            all_x.extend([la[0], ra[0]])
            all_y.extend([la[1], ra[1]])

        # Calculate limits with padding BEFORE plotting
        if all_x and all_y:
            x_min, x_max = min(all_x), max(all_x)
            y_min, y_max = min(all_y), max(all_y)

            x_range = x_max - x_min
            y_range = y_max - y_min

            # Use 30% padding (increased from 20%) to ensure all elements are visible
            # Minimum padding of 15cm to ensure enough space
            x_padding = max(x_range * 0.3, 0.15)
            y_padding = max(y_range * 0.5, 0.3)

            # Set limits BEFORE plotting to ensure proper aspect ratio calculation
            ax.set_xlim(x_min - x_padding, x_max + x_padding)
            ax.set_ylim(y_min - y_padding, y_max + y_padding)

        # Plot All Segments
        for start_part, end_part in body_segments:
            p1 = get_pt(row, start_part)
            p2 = get_pt(row, end_part)

            if p1[0] is not None and p2[0] is not None:
                color = "black"  # Default
                linewidth = 2

                # Colorize sides
                if "left" in start_part or "left" in end_part:
                    color = "blue"
                elif "right" in start_part or "right" in end_part:
                    color = "red"

                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, linewidth=linewidth, alpha=0.9)
                ax.plot(p1[0], p1[1], "ko", markersize=3)
                ax.plot(p2[0], p2[1], "ko", markersize=3)

        # Plot Neck/Head (Shoulder Midpoint -> Nose)
        ls = get_pt(row, "left_shoulder")
        rs = get_pt(row, "right_shoulder")
        nose = get_pt(row, "nose")

        if all(x is not None for x in [ls[0], rs[0], nose[0]]):
            mid_should_x = (ls[0] + rs[0]) / 2
            mid_should_y = (ls[1] + rs[1]) / 2
            ax.plot([mid_should_x, nose[0]], [mid_should_y, nose[1]], color="black", linewidth=2)
            ax.plot(nose[0], nose[1], "ko", markersize=4)

        # Get key points for specific annotations
        lk = get_pt(row, "left_knee")
        rk = get_pt(row, "right_knee")
        la = get_pt(row, "left_ankle")
        ra = get_pt(row, "right_ankle")

        # Knee Sep
        if lk[0] is not None and rk[0] is not None:
            ax.plot([lk[0], rk[0]], [lk[1], rk[1]], "m--", linewidth=2, label="Knee Sep")

        # Ankle Sep
        if la[0] is not None and ra[0] is not None:
            ax.plot([la[0], ra[0]], [la[1], ra[1]], "c--", linewidth=2, label="Ankle Sep")

        # Metrics Text
        metrics_text = f"Event: {title}\nTime: {frame_idx / fps:.2f}s\n\n"

        # 1. Valgus Ratio
        valgus_ratio = results.get(f"valgus_ratio_{phase_key}")
        if valgus_ratio:
            status = "HIGH RISK" if valgus_ratio < 0.8 else "Normal"
            # color = "red" if valgus_ratio < 0.8 else "green"
            metrics_text += f"Valgus Ratio: {valgus_ratio:.2f}\n({status})\n"

        # 2. KASR
        kasr = results.get(f"kasr_{phase_key}")
        if kasr:
            metrics_text += f"KASR: {kasr:.2f}\n"

        # 3. KSD
        ksd = results.get(f"ksd_{phase_key}_m")
        if ksd:
            metrics_text += f"KSD: {ksd * 100:.1f} cm\n"

        # 4. Angles
        fppa_l = results.get(f"fppa_left_{phase_key}_deg")
        fppa_r = results.get(f"fppa_right_{phase_key}_deg")
        if fppa_l:
            metrics_text += f"FPPA L: {fppa_l:.1f}°\n"
        if fppa_r:
            metrics_text += f"FPPA R: {fppa_r:.1f}°\n"

        # Add textbox
        # Add textbox outside the plot
        props = {"boxstyle": "round", "facecolor": "white", "alpha": 0.9}
        ax.text(
            1.05,
            1.0,
            metrics_text,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=props,
        )

        # Add legend outside the plot
        ax.legend(bbox_to_anchor=(1.05, 0.45), loc="upper left", borderaxespad=0.0)

        ax.set_title(f"Valgus Analysis - {title}")
        ax.set_xlabel("Medial-Lateral (m)")
        ax.set_ylabel("Vertical (m)")

        # #region agent log
        if all_x and all_y:
            xlim_after = ax.get_xlim()
            ylim_after = ax.get_ylim()
            log_debug(
                f"vaila_and_jump.py:{1120}",
                "After set_xlim/set_ylim (before set_aspect)",
                {
                    "phase": phase_key,
                    "xlim": list(xlim_after),
                    "ylim": list(ylim_after),
                    "x_padding": float(x_padding) if all_x and all_y else 0.15,
                    "y_padding": float(y_padding) if all_x and all_y else 0.15,
                },
                "B",
            )
        # #endregion

        # Set aspect ratio to equal AFTER all elements are plotted and limits are set
        # Using adjustable='box' tells matplotlib to adjust the plot box size, not data limits
        # This ensures all plotted elements remain visible
        ax.set_aspect("equal", adjustable="box")

        # After setting aspect ratio, verify and adjust limits if needed to ensure all elements are visible
        # Get current limits after aspect ratio adjustment
        xlim_current = ax.get_xlim()
        ylim_current = ax.get_ylim()

        # Re-check all plotted points to ensure they're within bounds
        if all_x and all_y:
            x_min_data = min(all_x)
            x_max_data = max(all_x)
            y_min_data = min(all_y)
            y_max_data = max(all_y)

            # If data extends beyond current limits, expand them
            if x_min_data < xlim_current[0] or x_max_data > xlim_current[1]:
                x_padding_extra = max((x_max_data - x_min_data) * 0.1, 0.1)
                ax.set_xlim(
                    min(x_min_data - x_padding_extra, xlim_current[0]),
                    max(x_max_data + x_padding_extra, xlim_current[1]),
                )

            if y_min_data < ylim_current[0] or y_max_data > ylim_current[1]:
                y_padding_extra = max((y_max_data - y_min_data) * 0.1, 0.1)
                ax.set_ylim(
                    min(y_min_data - y_padding_extra, ylim_current[0]),
                    max(y_max_data + y_padding_extra, ylim_current[1]),
                )

            # Re-apply aspect ratio after adjusting limits
            ax.set_aspect("equal", adjustable="box")

        # #region agent log
        aspect_final = ax.get_aspect()
        xlim_final = ax.get_xlim()
        ylim_final = ax.get_ylim()
        log_debug(
            f"vaila_and_jump.py:{1143}",
            "After set_aspect (final)",
            {
                "phase": phase_key,
                "aspect": str(aspect_final),
                "xlim": list(xlim_final),
                "ylim": list(ylim_final),
            },
            "C",
        )
        # #endregion

        filename = f"{base_name}_valgus_event_{phase_key}.png"
        filepath = os.path.join(output_dir, filename)

        # Adjust layout to ensure external text is saved
        fig.tight_layout()
        plt.subplots_adjust(right=0.7)  # increased margin for text

        # #region agent log
        aspect_before_save = ax.get_aspect()
        xlim_before_save = ax.get_xlim()
        ylim_before_save = ax.get_ylim()
        log_debug(
            f"vaila_and_jump.py:{1006}",
            "Before savefig",
            {
                "phase": phase_key,
                "aspect": str(aspect_before_save),
                "xlim": list(xlim_before_save),
                "ylim": list(ylim_before_save),
            },
            "E",
        )
        # #endregion

        # Save the figure - do NOT use tight_layout as it can alter aspect ratio
        # The aspect ratio is already set correctly with adjustable='box'
        plt.savefig(filepath, dpi=100)

        # #region agent log
        aspect_after_save = ax.get_aspect()
        xlim_after_save = ax.get_xlim()
        ylim_after_save = ax.get_ylim()
        log_debug(
            f"vaila_and_jump.py:{1007}",
            "After savefig",
            {
                "phase": phase_key,
                "aspect": str(aspect_after_save),
                "xlim": list(xlim_after_save),
                "ylim": list(ylim_after_save),
            },
            "E",
        )
        # #endregion

        plt.close()
        plot_paths.append(filepath)

    # Special handling for Landing: Create multi-moment figure
    # Based on Mechanisms for Noncontact Anterior Cruciate Ligament Injury
    if landing_frame is not None and landing_frame < len(data):
        # Define moments to plot
        landing_moments = [
            ("IC (Landing)", landing_frame, "landing"),
        ]

        # Add 40ms moment if available
        frame_40ms = landing_frame + int(0.040 * fps)
        if frame_40ms < len(data) and results.get("landing_40ms_frame") is not None:
            landing_moments.append(("IC + 40ms", frame_40ms, "landing_40ms"))

        # Add 100ms moment if available
        frame_100ms = landing_frame + int(0.100 * fps)
        if frame_100ms < len(data) and results.get("landing_100ms_frame") is not None:
            landing_moments.append(("IC + 100ms", frame_100ms, "landing_100ms"))

        # Add Max Valgus moment if available
        max_valgus_frame_left = results.get("peak_fppa_deviation_frame_left")
        max_valgus_frame_right = results.get("peak_fppa_deviation_frame_right")
        if max_valgus_frame_left is not None or max_valgus_frame_right is not None:
            # Use the frame with maximum valgus (could be left or right)
            max_valgus_frame = (
                max_valgus_frame_left
                if max_valgus_frame_left is not None
                else max_valgus_frame_right
            )
            if max_valgus_frame_right is not None and max_valgus_frame_right > max_valgus_frame:
                max_valgus_frame = max_valgus_frame_right
            if max_valgus_frame < len(data):
                landing_moments.append(("Peak Frontal Deviation", max_valgus_frame, "max_valgus"))

        # Create figure with subplots for each moment (2 rows x 2 cols for larger view)
        n_moments = len(landing_moments)
        if n_moments > 0:
            fig, axes = plt.subplots(2, 2, figsize=(12, 16))
            axes_flat = axes.ravel()

            # Collect all points across all moments for consistent scaling
            all_x_global = []
            all_y_global = []

            for _title, frame_idx, _phase_key in landing_moments:
                if frame_idx >= len(data):
                    continue
                row = data.iloc[frame_idx]
                for part_name in [
                    "left_hip",
                    "right_hip",
                    "left_knee",
                    "right_knee",
                    "left_ankle",
                    "right_ankle",
                    "left_shoulder",
                    "right_shoulder",
                    "nose",
                    "left_foot_index",
                    "right_foot_index",
                    "left_heel",
                    "right_heel",
                    "left_elbow",
                    "right_elbow",
                    "left_wrist",
                    "right_wrist",
                ]:
                    pt = get_pt(row, part_name)
                    if pt[0] is not None:
                        all_x_global.append(pt[0])
                        all_y_global.append(pt[1])

            # Calculate global limits
            if all_x_global and all_y_global:
                x_min_global = min(all_x_global)
                x_max_global = max(all_x_global)
                y_min_global = min(all_y_global)
                y_max_global = max(all_y_global)
                x_range_global = x_max_global - x_min_global
                y_range_global = y_max_global - y_min_global
                x_padding_global = max(x_range_global * 0.3, 0.15)
                y_padding_global = max(y_range_global * 0.5, 0.3)
            else:
                x_min_global, x_max_global = -1, 1
                y_min_global, y_max_global = -1, 1
                x_padding_global, y_padding_global = 0.3, 0.3

            # Plot each moment
            for ax_idx, (title, frame_idx, phase_key) in enumerate(landing_moments):
                if frame_idx >= len(data):
                    continue

                ax = axes_flat[ax_idx]
                row = data.iloc[frame_idx]

                # Check validity
                check_points = [
                    "left_hip",
                    "right_hip",
                    "left_knee",
                    "right_knee",
                    "left_ankle",
                    "right_ankle",
                ]
                valid_points = True
                for pt in check_points:
                    p = get_pt(row, pt)
                    if p[0] is None:
                        valid_points = False
                        break
                if not valid_points:
                    ax.text(
                        0.5,
                        0.5,
                        f"Invalid data\n{title}",
                        ha="center",
                        va="center",
                        transform=ax.transAxes,
                    )
                    continue

                # Plot body segments
                for start_part, end_part in body_segments:
                    p1 = get_pt(row, start_part)
                    p2 = get_pt(row, end_part)

                    if p1[0] is not None and p2[0] is not None:
                        color = "black"
                        linewidth = 2

                        if "left" in start_part or "left" in end_part:
                            color = "blue"
                        elif "right" in start_part or "right" in end_part:
                            color = "red"

                        ax.plot(
                            [p1[0], p2[0]],
                            [p1[1], p2[1]],
                            color=color,
                            linewidth=linewidth,
                            alpha=0.9,
                        )
                        ax.plot(p1[0], p1[1], "ko", markersize=3)
                        ax.plot(p2[0], p2[1], "ko", markersize=3)

                # Plot Neck/Head
                ls = get_pt(row, "left_shoulder")
                rs = get_pt(row, "right_shoulder")
                nose = get_pt(row, "nose")

                if all(x is not None for x in [ls[0], rs[0], nose[0]]):
                    mid_should_x = (ls[0] + rs[0]) / 2
                    mid_should_y = (ls[1] + rs[1]) / 2
                    ax.plot(
                        [mid_should_x, nose[0]], [mid_should_y, nose[1]], color="black", linewidth=2
                    )
                    ax.plot(nose[0], nose[1], "ko", markersize=4)

                # Knee and Ankle separation lines
                lk = get_pt(row, "left_knee")
                rk = get_pt(row, "right_knee")
                la = get_pt(row, "left_ankle")
                ra = get_pt(row, "right_ankle")

                if lk[0] is not None and rk[0] is not None:
                    ax.plot([lk[0], rk[0]], [lk[1], rk[1]], "m--", linewidth=2, label="Knee Sep")

                if la[0] is not None and ra[0] is not None:
                    ax.plot([la[0], ra[0]], [la[1], ra[1]], "c--", linewidth=2, label="Ankle Sep")

                # Calculate distances for this frame
                lh = get_pt(row, "left_hip")
                rh = get_pt(row, "right_hip")
                knee_sep = (
                    dist_2d(lk[0], lk[1], rk[0], rk[1])
                    if lk[0] is not None and rk[0] is not None
                    else None
                )
                ankle_sep = (
                    dist_2d(la[0], la[1], ra[0], ra[1])
                    if la[0] is not None and ra[0] is not None
                    else None
                )
                hip_sep = (
                    dist_2d(lh[0], lh[1], rh[0], rh[1])
                    if lh[0] is not None and rh[0] is not None
                    else None
                )
                valgus_ratio = (
                    (knee_sep / hip_sep) if (knee_sep and hip_sep and hip_sep > 0) else None
                )

                # Metrics Text
                metrics_text = f"{title}\nTime: {frame_idx / fps:.3f}s\nFrame: {frame_idx}\n\n"

                # Get FPPA values based on phase_key
                if phase_key == "landing":
                    fppa_l = results.get("fppa_left_landing_deg")
                    fppa_r = results.get("fppa_right_landing_deg")
                elif phase_key == "landing_40ms":
                    fppa_l = results.get("fppa_left_landing_40ms_deg")
                    fppa_r = results.get("fppa_right_landing_40ms_deg")
                elif phase_key == "landing_100ms":
                    fppa_l = results.get("fppa_left_landing_100ms_deg")
                    fppa_r = results.get("fppa_right_landing_100ms_deg")
                elif phase_key == "max_valgus":
                    # Largest frontal-plane deviation in the window, in whichever
                    # direction it occurred. A limb that stayed in varus has no
                    # "max valgus" to show.
                    fppa_l = results.get("peak_fppa_deviation_left_deg")
                    fppa_r = results.get("peak_fppa_deviation_right_deg")
                else:
                    fppa_l = None
                    fppa_r = None

                # Add FPPA values
                if fppa_l is not None:
                    risk_l, color_l = _get_fppa_risk_classification(fppa_l)
                    metrics_text += f"FPPA L: {fppa_l:.1f}°\n({risk_l})\n"
                if fppa_r is not None:
                    risk_r, color_r = _get_fppa_risk_classification(fppa_r)
                    metrics_text += f"FPPA R: {fppa_r:.1f}°\n({risk_r})\n"

                # Add distances and ratios
                if knee_sep is not None:
                    metrics_text += f"\nKnee Sep: {knee_sep * 100:.1f} cm\n"
                if ankle_sep is not None:
                    metrics_text += f"Ankle Sep: {ankle_sep * 100:.1f} cm\n"
                if valgus_ratio is not None:
                    status = "HIGH RISK" if valgus_ratio < 0.8 else "Normal"
                    metrics_text += f"Valgus Ratio: {valgus_ratio:.2f}\n({status})"

                # Add textbox outside (no legend for Knee Sep / Ankle Sep)
                props = {"boxstyle": "round", "facecolor": "white", "alpha": 0.9}
                ax.text(
                    1.05,
                    1.0,
                    metrics_text,
                    transform=ax.transAxes,
                    fontsize=9,
                    verticalalignment="top",
                    bbox=props,
                )

                # Set limits and aspect
                ax.set_xlim(x_min_global - x_padding_global, x_max_global + x_padding_global)
                ax.set_ylim(y_min_global - y_padding_global, y_max_global + y_padding_global)
                ax.set_aspect("equal", adjustable="box")

                ax.set_title(f"{title}", fontsize=11, fontweight="bold")
                if ax_idx in (0, 2):
                    ax.set_ylabel("Vertical (m)", fontsize=10)
                ax.set_xlabel("Medial-Lateral (m)", fontsize=10)
                ax.grid(True, alpha=0.3)

            # Hide unused subplots when fewer than 4 moments
            for i in range(n_moments, 4):
                axes_flat[i].set_visible(False)

            # Overall title
            fig.suptitle(
                "Landing Phase Analysis - Multiple Moments", fontsize=14, fontweight="bold"
            )
            plt.tight_layout(rect=(0, 0, 1, 0.96))

            # Save figure
            # Use the same naming convention as the original landing plot
            filename = f"{base_name}_valgus_event_landing.png"
            filepath = os.path.join(output_dir, filename)
            plt.savefig(filepath, dpi=100, bbox_inches="tight")
            plt.close()
            plot_paths.append(filepath)

    return plot_paths


def generate_jump_plots(data, results, output_dir, base_name):
    plot_files = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Accessing variables from the results dictionary
    fps = results["fps"]
    takeoff_frame = results.get("takeoff_frame", None)
    max_power = results.get("max_power_W", None)
    time_max_power = results.get("time_max_power_s", None)
    power_takeoff = results.get("power_takeoff_W", None)

    squat_frame = results.get("propulsion_start_frame")
    # Instantaneous take-off power is evaluated at the kinetic take-off (GRF = 0),
    # so it has to be drawn there rather than at the CoM-baseline crossing.
    takeoff_frame_kinetic = results.get("takeoff_frame_kinetic", takeoff_frame)
    flight_start = results.get("takeoff_frame_foot_contact")
    flight_end = results.get("landing_frame_foot_contact")

    # Plot the instantaneous power curve
    plt.figure(figsize=(12, 6))
    time_axis = data.index / fps

    # Shade the phases so the curve is read against the movement, not against
    # bare frame numbers.
    if squat_frame is not None and takeoff_frame_kinetic is not None:
        plt.axvspan(
            squat_frame / fps,
            takeoff_frame_kinetic / fps,
            color="tab:green",
            alpha=0.10,
            label="Propulsion",
        )
    if flight_start is not None and flight_end is not None and flight_end > flight_start:
        plt.axvspan(
            flight_start / fps,
            flight_end / fps,
            color="tab:blue",
            alpha=0.10,
            label="Flight (GRF = 0)",
        )

    plt.plot(
        time_axis,
        data["power"],
        label="Instantaneous Power (W)",
        color="purple",
    )
    plt.axhline(0, color="black", linewidth=0.8, alpha=0.6)

    if takeoff_frame_kinetic is not None:
        plt.axvline(
            takeoff_frame_kinetic / fps,
            color="g",
            linestyle="--",
            label="Takeoff (GRF = 0)",
        )

    if max_power is not None and time_max_power is not None:
        plt.scatter(
            time_max_power,
            max_power,
            color="orange",
            zorder=5,
            s=60,
            label=f"Peak power ({max_power:.0f} W)",
        )

    if power_takeoff is not None and takeoff_frame_kinetic is not None:
        plt.scatter(
            takeoff_frame_kinetic / fps,
            power_takeoff,
            color="g",
            zorder=5,
            s=60,
            label=f"Takeoff power ({power_takeoff:.0f} W)",
        )

    plt.xlabel("Time (s)")
    plt.ylabel("Power (W)")
    plt.title("Instantaneous CoM Power (12 Hz low-pass; GRF forced to 0 during flight)")
    plt.legend(loc="upper left", fontsize=8)
    plt.grid(True, alpha=0.3)

    if str(results.get("gravity_check_status")) == "suspect_fps_or_scale":
        plt.gcf().text(
            0.5,
            0.01,
            "CALIBRATION SUSPECT - frame rate or scale is wrong; power values are not valid",
            ha="center",
            fontsize=10,
            color="white",
            bbox={"facecolor": "#b71c1c", "alpha": 0.9, "boxstyle": "round"},
        )

    # Saving the plot
    power_plot_path = os.path.join(output_dir, f"{base_name}_power_curve_{timestamp}.png")
    plt.savefig(power_plot_path, dpi=300, bbox_inches="tight")
    plt.close()
    plot_files.append(power_plot_path)

    return plot_files


def plot_freefall_check(data, results, output_dir, base_name):
    """Plot the measured CoM during flight against an ideal 9.81 m/s^2 parabola.

    This is the visual form of the gravity consistency check: during the airborne
    phase the CoM must be a projectile, so any systematic gap between the measured
    trace and the ideal free-fall curve is proof that the frame rate or the
    pixel-to-metre scale is wrong, independently of any anatomical assumption.
    """
    fps = float(results.get("fps") or 0)
    flight_start = _as_int_or_none(results.get("takeoff_frame_foot_contact"))
    flight_end = _as_int_or_none(results.get("landing_frame_foot_contact"))
    if not fps or flight_start is None or flight_end is None or flight_end <= flight_start:
        return None

    column = "cg_y_m_filtered" if "cg_y_m_filtered" in data.columns else "cg_y_m"
    if column not in data.columns:
        return None

    y = pd.to_numeric(data[column], errors="coerce").to_numpy(dtype=float)
    lo = max(0, flight_start)
    hi = min(len(y), flight_end + 1)
    if hi - lo < 5:
        return None

    t = (np.arange(lo, hi) - lo) / fps
    measured = y[lo:hi]
    finite = np.isfinite(measured)
    if finite.sum() < 5:
        return None

    # Ideal trajectory: same start height, same apex time, but true gravity.
    apex_idx = int(np.nanargmax(measured))
    t_apex = t[apex_idx] if t[apex_idx] > 0 else t[-1] / 2.0
    v0_ideal = 9.81 * t_apex
    ideal = measured[0] + v0_ideal * t - 0.5 * 9.81 * t**2

    g_measured = _as_float_or_none(results.get("gravity_check_g_measured_m_s2"))
    status = str(results.get("gravity_check_status") or "")
    ok = status == "ok"

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(t, measured, color="tab:blue", linewidth=2.5, label="Measured CoM during flight")
    ax.plot(
        t,
        ideal,
        color="tab:red",
        linewidth=2,
        linestyle="--",
        label="Ideal free fall (g = 9.81 m/s²)",
    )
    ax.fill_between(t, measured, ideal, color="tab:red", alpha=0.12)

    ax.set_xlabel("Time since last foot-off (s)")
    ax.set_ylabel("CoM vertical position (m)")
    subtitle = (
        f"measured g = {g_measured:.2f} m/s²" if g_measured is not None else "g not estimated"
    )
    ax.set_title(f"Free-Fall Calibration Check — {subtitle}", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower center", fontsize=9)

    if ok:
        message = "Frame rate and scale are consistent with gravity."
        colour = "#2e7d32"
    else:
        message = str(results.get("gravity_check_note") or "Calibration suspect.")
        colour = "#b71c1c"
    fig.text(
        0.5,
        -0.02,
        "\n".join(textwrap.wrap(message, 95)),
        ha="center",
        va="top",
        fontsize=9,
        color="white",
        bbox={"facecolor": colour, "alpha": 0.92, "boxstyle": "round"},
    )

    filepath = os.path.join(output_dir, f"{base_name}_freefall_check.png")
    fig.savefig(filepath, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return filepath


def plot_jump_phases_analysis(
    data,
    takeoff_frame,
    max_height_frame,
    landing_frame,
    fps,
    output_dir,
    base_name,
    squat_frame=None,
):
    """
    Generate a visualization showing jump phases with colored regions.

    The phases always follow the physiological CMJ sequence:
    Propulsion (squat -> takeoff) -> Ascent (takeoff -> peak) ->
    Descent (peak -> landing). The Flight phase always equals the
    airborne interval (takeoff -> landing) = Ascent + Descent.

    Args:
        data (pd.DataFrame): The jump data
        takeoff_frame (int): Frame where takeoff occurs
        max_height_frame (int): Frame where maximum height is reached
        landing_frame (int): Frame where landing occurs
        fps (int): Frames per second
        output_dir (str): Directory to save the output
        base_name (str): Base name for the output file
        squat_frame (int, optional): Propulsion-start frame (deepest
            countermovement). When omitted it is derived from the CG signal
            restricted to before takeoff, so propulsion is always first.

    Returns:
        str: Path to the saved plot
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Determine the propulsion-start (squat) frame. Prefer the anchored value
    # computed in identify_jump_phases; otherwise search the CG minimum only
    # up to takeoff so the propulsion phase can never be placed after takeoff.
    cg_series = data["cg_y_normalized"]
    if squat_frame is None:
        pre_takeoff = cg_series.loc[cg_series.index <= takeoff_frame]
        squat_frame = (pre_takeoff if not pre_takeoff.empty else cg_series).idxmin()

    # Enforce the correct chronological order of the key events so the colored
    # regions are always Propulsion -> Ascent -> Descent (Flight on top).
    squat_frame = min(squat_frame, takeoff_frame)
    max_height_frame = max(takeoff_frame, min(max_height_frame, landing_frame))
    landing_frame = max(landing_frame, max_height_frame)

    # Create figure
    fig, ax = plt.subplots(figsize=(14, 8))

    # Convert frames to time
    time = data.index / fps

    # Plot CG path
    ax.plot(
        time,
        data["cg_y_normalized"],
        "b-",
        linewidth=3,
        label="CG Path (normalized)",
    )

    # Calculate key times
    squat_time = squat_frame / fps
    takeoff_time = takeoff_frame / fps
    landing_time = landing_frame / fps
    max_height_time = max_height_frame / fps

    # Shade the propulsion phase (from squat to takeoff) — always first
    ax.axvspan(
        squat_time,
        takeoff_time,
        alpha=0.20,
        color="gold",
        label=f"Propulsion Phase: {takeoff_time - squat_time:.3f} s",
        zorder=0,
    )

    # Color the ascent with a light green background (takeoff -> peak)
    ax.axvspan(
        takeoff_time,
        max_height_time,
        alpha=0.15,
        color="lightgreen",
        label=f"Ascent: {max_height_time - takeoff_time:.3f} s",
    )

    # Color the descent with a light red background (peak -> landing)
    ax.axvspan(
        max_height_time,
        landing_time,
        alpha=0.15,
        color="mistyrose",
        label=f"Descent: {landing_time - max_height_time:.3f} s",
    )

    # Outline the flight phase (takeoff -> landing = ascent + descent)
    ax.axvspan(
        takeoff_time,
        landing_time,
        alpha=0.0,
        facecolor="none",
        edgecolor="steelblue",
        linewidth=1.5,
        linestyle="--",
        label=f"Flight Phase: {landing_time - takeoff_time:.3f} s",
    )

    # Mark the highest point
    if max_height_frame in cg_series.index:
        max_height = cg_series.loc[max_height_frame]
    else:
        max_height = cg_series.iloc[max_height_frame]
    ax.plot(
        max_height_time,
        max_height,
        "ro",
        markersize=10,
        label=f"Max Height: {max_height:.3f}m from initial CG",
    )

    # Calculate and add flight time and velocity annotations
    flight_time = landing_time - takeoff_time
    velocity = calculate_velocity(max_height)

    # Add text annotations in boxes
    bbox_props = {"boxstyle": "round,pad=0.5", "fc": "yellow", "alpha": 0.7}
    ax.text(
        max_height_time + 0.1,
        max_height * 0.8,
        f"Flight Time: {flight_time:.3f}s",
        ha="center",
        va="center",
        bbox=bbox_props,
    )
    ax.text(
        max_height_time + 0.1,
        max_height * 0.6,
        f"Velocity: {velocity:.2f} m/s",
        ha="center",
        va="center",
        bbox=bbox_props,
    )

    # Set labels and title
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Position (meters from initial CG)")
    ax.set_title("Jump Phases Analysis - Normalized from Initial CG Position")
    ax.grid(True)
    ax.legend(loc="upper left")

    # Save the plot
    plot_path = os.path.join(output_dir, f"{base_name}_jump_phases_analysis_{timestamp}.png")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    return plot_path


def plot_jump_cg_feet_analysis(
    data, takeoff_frame, max_height_frame, landing_frame, fps, output_dir, base_name
):
    """
    Generate a visualization showing CG and feet positions with phase markers.

    Args:
        data (pd.DataFrame): The jump data
        takeoff_frame (int): Frame where takeoff occurs
        max_height_frame (int): Frame where maximum height is reached
        landing_frame (int): Frame where landing occurs
        fps (int): Frames per second
        output_dir (str): Directory to save the output
        base_name (str): Base name for the output file

    Returns:
        str: Path to the saved plot
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Create figure
    fig, ax = plt.subplots(figsize=(14, 8))

    # Convert frames to time
    time = data.index / fps

    # Plot CG path
    ax.plot(
        time,
        data["cg_y_normalized"],
        "b-",
        linewidth=2,
        label="Center of Gravity (normalized)",
    )

    # Plot feet positions if available
    if "left_foot_index_y_m" in data.columns:
        normalized_left_foot = data["left_foot_index_y_m"] - data["reference_cg_y"]
        ax.plot(
            time,
            normalized_left_foot,
            "g-",
            linewidth=2,
            label="Left Foot (normalized)",
        )

    if "right_foot_index_y_m" in data.columns:
        normalized_right_foot = data["right_foot_index_y_m"] - data["reference_cg_y"]
        ax.plot(
            time,
            normalized_right_foot,
            "r-",
            linewidth=2,
            label="Right Foot (normalized)",
        )

    # Calculate key times
    takeoff_time = takeoff_frame / fps
    max_height_time = max_height_frame / fps
    landing_time = landing_frame / fps

    # Mark the phases with vertical lines
    ax.axvline(
        x=takeoff_time,
        color="green",
        linestyle="--",
        label="Takeoff",
    )
    ax.axvline(
        x=max_height_time,
        color="red",
        linestyle="--",
        label="Max Height",
    )
    ax.axvline(
        x=landing_time,
        color="black",
        linestyle="--",
        label="Landing",
    )

    # Add reference line for initial CG position
    ax.axhline(y=0, color="gray", linestyle="-", label="Initial CG Position (reference)")

    # Set labels and title
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Position (meters from initial CG) - Up is positive")
    ax.set_title("Jump Analysis - Normalized CG and Feet Positions")
    ax.grid(True)
    ax.legend(loc="upper left")

    # Save the plot
    plot_path = os.path.join(output_dir, f"{base_name}_cg_feet_analysis_{timestamp}.png")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    return plot_path


def draw_fppa_overlay(
    ax,
    hip_x,
    hip_y,
    knee_x,
    knee_y,
    ankle_x,
    ankle_y,
    fppa_angle,
    side="left",
    color_segment="blue",
    color_angle="red",
):
    """
    Draw FPPA overlay on a matplotlib axes, similar to scientific figure 4.

    Draws the femur (HIP->KNEE) and tibia (KNEE->ANKLE) segments with the FPPA angle
    displayed at the knee joint.

    This function can be used for visualization in stick figure plots to show
    the FPPA angle calculation visually, similar to Figure 4 in scientific papers.

    Args:
        ax: Matplotlib axes object
        hip_x, hip_y: Hip coordinates
        knee_x, knee_y: Knee coordinates
        ankle_x, ankle_y: Ankle coordinates
        fppa_angle: FPPA angle in degrees
        side: "left" or "right" for labeling
        color_segment: Color for the segments
        color_angle: Color for the angle arc
    """
    import matplotlib.patches as patches

    # Draw femur segment (HIP -> KNEE)
    ax.plot(
        [hip_x, knee_x],
        [hip_y, knee_y],
        color=color_segment,
        linewidth=2.5,
        label=f"{side.capitalize()} Femur",
    )
    ax.plot(hip_x, hip_y, "o", color=color_segment, markersize=8, label="Hip")
    ax.plot(knee_x, knee_y, "o", color=color_segment, markersize=10, label="Knee")

    # Draw tibia segment (KNEE -> ANKLE)
    ax.plot(
        [knee_x, ankle_x],
        [knee_y, ankle_y],
        color=color_segment,
        linewidth=2.5,
        linestyle="--",
        label=f"{side.capitalize()} Tibia",
    )
    ax.plot(ankle_x, ankle_y, "o", color=color_segment, markersize=8, label="Ankle")

    # Draw angle arc at the knee
    # Calculate vectors for angle arc
    v1_x = knee_x - hip_x
    v1_y = knee_y - hip_y
    v2_x = ankle_x - knee_x
    v2_y = ankle_y - knee_y

    # Calculate angles
    angle_v1 = math.atan2(v1_y, v1_x)
    angle_v2 = math.atan2(v2_y, v2_x)

    # Draw arc (from v1 to v2)
    arc_radius = min(math.sqrt(v1_x**2 + v1_y**2), math.sqrt(v2_x**2 + v2_y**2)) * 0.3

    # Determine start and end angles for the arc
    start_angle = math.degrees(angle_v1)
    end_angle = math.degrees(angle_v2)

    # Create arc
    arc = patches.Arc(
        (knee_x, knee_y),
        arc_radius * 2,
        arc_radius * 2,
        angle=0,
        theta1=start_angle,
        theta2=end_angle,
        color=color_angle,
        linewidth=2,
    )
    ax.add_patch(arc)

    # Add angle text near the knee
    mid_angle = (start_angle + end_angle) / 2
    text_x = knee_x + arc_radius * 0.7 * math.cos(math.radians(mid_angle))
    text_y = knee_y + arc_radius * 0.7 * math.sin(math.radians(mid_angle))
    ax.text(
        text_x,
        text_y,
        f"{fppa_angle:.1f}°",
        fontsize=10,
        color=color_angle,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.8},
    )


def _fppa_risk_short(fppa_angle) -> str:
    """Compact risk label for fixed-width terminal tables."""
    if fppa_angle is None:
        return "N/A"
    abs_angle = abs(fppa_angle)
    direction = "valgus" if fppa_angle > 0 else "varus"
    if abs_angle < 5:
        return "aligned"
    if abs_angle <= 10:
        return f"moderate {direction}"
    return "HIGH RISK valgus" if direction == "valgus" else "marked varus"


def _get_fppa_risk_classification(fppa_angle):
    """
    Classify FPPA angle into risk categories based on scientific evidence.

    Args:
        fppa_angle (float): FPPA angle in degrees

    Returns:
        tuple: (classification_text, color_class)
    """
    if fppa_angle is None:
        return ("N/A", "black")

    abs_angle = abs(fppa_angle)
    # Sign convention (see calculate_fppa_vector_2d): positive = valgus (medial
    # knee collapse), negative = varus (lateral deviation). These are different
    # mechanisms, so they must not be collapsed into one label: dynamic valgus is
    # the pattern associated with the non-contact ACL injury mechanism, varus is
    # not. Reporting "valgus or varus" made the output undiagnostic.
    direction = "Valgus" if fppa_angle > 0 else "Varus"

    if abs_angle < 5:
        return ("Good Alignment", "green")
    if abs_angle <= 10:
        return (f"Moderate {direction}", "orange")
    if direction == "Valgus":
        return ("High Risk / Excessive Dynamic Valgus", "red")
    return ("Marked Dynamic Varus (not the ACL valgus pattern)", "purple")


def _format_fppa_with_risk(fppa_angle):
    """
    Format FPPA angle with color coding based on risk classification.

    Args:
        fppa_angle (float): FPPA angle in degrees

    Returns:
        str: HTML formatted string with color
    """
    if fppa_angle is None:
        return "N/A"

    classification, color = _get_fppa_risk_classification(fppa_angle)
    return f'<span style="color: {color}; font-weight: bold;">{fppa_angle:.1f}°</span>'


def _format_optional_float(value: object, digits: int = 3) -> str:
    parsed = _as_float_or_none(value)
    return f"{parsed:.{digits}f}" if parsed is not None else "N/A"


def _gravity_qc_report_html(results: dict) -> str:
    """Render the flight-phase gravity check, the pipeline's calibration alarm."""
    status = str(results.get("gravity_check_status") or "")
    if not status:
        return ""

    colors = {
        "ok": "#2e7d32",
        "suspect_fps_or_scale": "#b71c1c",
        "insufficient_data": "#616161",
    }
    color = colors.get(status, "#616161")
    g_measured = results.get("gravity_check_g_measured_m_s2")
    ratio = results.get("gravity_check_ratio")
    ratio_text = f"{float(ratio) * 100:.1f}%" if ratio is not None else "N/A"

    banner = ""
    if status == "suspect_fps_or_scale":
        banner = (
            '<p style="font-size:1.05em;"><strong>Every height, velocity, energy and '
            "power value in this report is scaled by this error. Correct the frame "
            "rate or the pixel-to-metre scale and re-run before interpreting the "
            "results.</strong></p>"
        )

    return f"""
        <h2>Calibration Check (Gravity During Flight)</h2>
        <div class="note" style="border-left-color: {color};">
            <p><strong>Status:</strong> <span style="color: {color}; font-weight: bold;">{status}</span></p>
            <p>During the airborne phase the centre of mass is a projectile, so fitting
            a parabola to it must return <em>g</em> = 9.81 m/s&sup2;. This is the only
            check here that is independent of the operator-supplied frame rate and
            pixel-to-metre scale, because an error in either one shows up directly in
            the recovered <em>g</em>:
            <code>g<sub>measured</sub> = 9.81 &middot; (fps<sub>entered</sub>/fps<sub>true</sub>)&sup2; &middot; (scale<sub>true</sub>/scale<sub>entered</sub>)</code>.</p>
            <p><strong>Note:</strong> {results.get("gravity_check_note", "N/A")}</p>
            {banner}
        </div>
        <table>
            <tr><th>Metric</th><th>Value</th><th>Unit / Meaning</th></tr>
            <tr><td>Measured g during flight</td><td>{_format_optional_float(g_measured, 2)}</td><td>m/s&sup2; (expected 9.81)</td></tr>
            <tr><td>Ratio to 9.81</td><td>{ratio_text}</td><td>acceptance band 85-115%</td></tr>
            <tr><td>Implied frame rate</td><td>{_format_optional_float(results.get("gravity_check_fps_implied"), 1)}</td><td>fps, if the scale is correct (entered: {results.get("fps", "N/A")})</td></tr>
            <tr><td>Implied scale correction</td><td>{_format_optional_float(results.get("gravity_check_scale_factor"), 3)}</td><td>multiply the conversion factor, if the fps is correct</td></tr>
            <tr><td>Samples fitted</td><td>{results.get("gravity_check_n_samples", "N/A")}</td><td>frames inside the flight window</td></tr>
        </table>
    """


def _calibration_report_html(results: dict) -> str:
    """Render how the pixel-to-metre scale was obtained (panel next to the gravity check)."""
    method = str(results.get("scale_method") or "")
    if not method:
        return ""
    if method == "vertical_reference":
        mpp = _as_float_or_none(results.get("meters_per_pixel"))
        mm_per_px = f"{mpp * 1000:.3f}" if mpp is not None else "N/A"
        rows = [
            (
                "Scale method",
                "vertical reference (calibration video)",
                "pole of known length in the plane of motion",
            ),
            ("Metres per pixel", _format_optional_float(mpp, 6), "m/px"),
            ("Millimetres per pixel", mm_per_px, "mm/px"),
            ("Fit residual", _format_optional_float(results.get("fit_residual_mm"), 2), "mm"),
            (
                "Pole angle",
                _format_optional_float(results.get("rod_angle_deg"), 2),
                "degrees from vertical",
            ),
            (
                "Calibration points",
                results.get("calibration_n_points", "N/A"),
                "frames/points used",
            ),
            ("Calibration video", results.get("calibration_video") or "N/A", ""),
        ]
    elif method == "monocular_depth":
        mpp = _as_float_or_none(results.get("meters_per_pixel"))
        focal = _as_float_or_none(results.get("scale_focal_px"))
        rows = [
            (
                "Scale method",
                "monocular depth network (not the pole)",
                "metres come from the estimated depth of the body, not from a reference "
                "of known length; treat as an estimate to be checked against the pole",
            ),
            ("Depth model", results.get("scale_depth_model") or "N/A", ""),
            (
                "Focal length",
                _format_optional_float(focal, 1),
                f"px ({results.get('scale_focal_source') or 'source not recorded'})",
            ),
            (
                "Implied metres per pixel",
                _format_optional_float(mpp, 6),
                "m/px at the athlete (depth / focal length), for comparison with the pole",
            ),
        ]
    else:
        shank = _as_float_or_none(results.get("shank_length_m"))
        rows = [
            ("Scale method", "shank length", "median right-shank length, frames 5-30"),
            ("Shank length", _format_optional_float(shank, 3), "m (operator input)"),
            (
                "Conversion factor",
                _format_optional_float(results.get("conversion_factor_m_per_unit"), 6),
                f"m per {results.get('conversion_factor_unit') or 'unit'}",
            ),
        ]
    body = "".join(
        f"<tr><td>{label}</td><td>{value}</td><td>{meaning}</td></tr>"
        for label, value, meaning in rows
    )
    return f"""
        <h2>Calibration</h2>
        <div class="note">
            <p>The pixel-to-metre scale used in this report. The gravity check below is
            the independent validation of this scale: a wrong scale shows up directly as
            a measured <em>g</em> different from 9.81 m/s&sup2;.</p>
        </div>
        <table>
            <tr><th>Item</th><th>Value</th><th>Unit / Meaning</th></tr>
            {body}
        </table>
    """


def _height_methods_report_html(results: dict) -> str:
    """Side-by-side comparison of every jump-height estimate, with what each means."""
    rows = [
        (
            "CoM rise, flight phase",
            results.get("height_com_takeoff_ref_m"),
            "peak CoM &minus; CoM at foot-off. <strong>The comparable jump height.</strong>",
        ),
        (
            "CoM rise above standing",
            results.get("height_com_above_standing_m", results.get("height_cg_method_m")),
            "peak CoM &minus; standing CoM. Includes the rise that happens while the "
            "feet are still on the ground, so it is larger than the jump height.",
        ),
        (
            "Flight time (foot contact)",
            results.get("height_foot_contact_method_m"),
            "g&middot;t&sup2;/8 with t = last foot-off &rarr; first foot contact.",
        ),
        (
            "CoM above baseline (not flight)",
            results.get("height_flight_time_method_m"),
            "g&middot;t&sup2;/8 over the CoM-baseline crossing interval. <strong>Not a "
            "flight time</strong>; shown only to expose the difference.",
        ),
        (
            "Foot marker (left / right)",
            None,
            "peak foot-marker rise; sensitive to tracking noise.",
        ),
    ]

    body = ""
    for label, value, meaning in rows:
        if label.startswith("Foot marker"):
            shown = (
                f"{_format_optional_float(results.get('height_left_foot_m'))} / "
                f"{_format_optional_float(results.get('height_right_foot_m'))}"
            )
        else:
            shown = _format_optional_float(value)
        body += f"<tr><td>{label}</td><td>{shown}</td><td>{meaning}</td></tr>"

    return f"""
        <h2>Jump Height: All Methods</h2>
        <div class="note">
            <p>These methods measure different things and only the first and third are
            expected to agree. A large gap between them means the phase detection or the
            calibration is wrong, not that one method is "better".</p>
        </div>
        <table>
            <tr><th>Method</th><th>Height (m)</th><th>What it actually measures</th></tr>
            {body}
        </table>
    """


def _height_qc_report_html(results: dict) -> str:
    status = results.get("height_qc_status")
    if not status:
        return ""

    colors = {
        "plausible": "#2e7d32",
        "very_high_plausible": "#ef6c00",
        "manual_review": "#c62828",
        "probable_error": "#b71c1c",
        "calibration_error": "#b71c1c",
        "missing": "#616161",
    }
    color = colors.get(str(status), "#616161")
    correction = "Yes" if results.get("height_qc_correction_applied") else "No"
    return f"""
        <h2>CMJ Height Quality Control</h2>
        <div class="note" style="border-left-color: {color};">
            <p><strong>Status:</strong> <span style="color: {color}; font-weight: bold;">{status}</span></p>
            <p><strong>Rule:</strong> &gt;0.80 m = manual review; &gt;1.00 m = probable error.</p>
            <p><strong>Note:</strong> {results.get("height_qc_note", "N/A")}</p>
        </div>
        <table>
            <tr><th>Metric</th><th>Value</th><th>Unit / Source</th></tr>
            <tr><td>Recommended height</td><td>{_format_optional_float(results.get("height_qc_recommended_m"))}</td><td>m ({results.get("height_qc_recommended_source", "N/A")})</td></tr>
            <tr><td>Recommended flight time</td><td>{_format_optional_float(results.get("flight_time_qc_recommended_s"))}</td><td>s ({results.get("height_qc_recommended_source", "N/A")})</td></tr>
            <tr><td>Recommended takeoff / landing frames</td><td>{results.get("takeoff_frame_qc_recommended", "N/A")} / {results.get("landing_frame_qc_recommended", "N/A")}</td><td>frames used for corrected flight time</td></tr>
            <tr><td>Original CG height</td><td>{_format_optional_float(results.get("height_cg_method_m"))}</td><td>m (raw CoM method)</td></tr>
            <tr><td>CoM vs foot height difference</td><td>{_format_optional_float(results.get("height_qc_discrepancy_m"))}</td><td>m</td></tr>
            <tr><td>Foot-contact flight-time height</td><td>{_format_optional_float(results.get("height_foot_contact_method_m"))}</td><td>m</td></tr>
            <tr><td>Foot-contact flight time</td><td>{_format_optional_float(results.get("flight_time_foot_contact_s"))}</td><td>s</td></tr>
            <tr><td>Foot takeoff / landing frames</td><td>{results.get("takeoff_frame_foot_contact", "N/A")} / {results.get("landing_frame_foot_contact", "N/A")}</td><td>last foot off / first foot contact</td></tr>
            <tr><td>CoM landing after foot contact</td><td>{_format_optional_float(results.get("com_landing_after_foot_s"))}</td><td>s</td></tr>
            <tr><td>Correction applied</td><td>{correction}</td><td>recommended height used for velocity/energy/power</td></tr>
        </table>
    """


def _phase_frame_rows_html(results: dict) -> str:
    """Rows for the phase table, each labelled with the event definition used."""
    fps = _as_float_or_none(results.get("fps")) or 0.0
    if "takeoff_frame_selected" in results:
        return event_rows_html(results, fps)
    rows = [
        (
            "Countermovement bottom",
            results.get("propulsion_start_frame"),
            "lowest smoothed CoM before the peak",
        ),
        (
            "CoM crosses standing height (up)",
            results.get("com_baseline_up_frame", results.get("takeoff_frame")),
            "CoM returns to standing height &mdash; <strong>not</strong> take-off",
        ),
        (
            "Take-off (last foot-off)",
            results.get("takeoff_frame_foot_contact"),
            "last foot marker rises above the standing foot height",
        ),
        (
            "Take-off (kinetic, GRF = 0)",
            results.get("takeoff_frame_kinetic"),
            "last propulsion frame with a positive modelled GRF",
        ),
        ("CoM peak", results.get("max_height_frame"), "maximum CoM height"),
        (
            "Landing (first foot contact)",
            results.get("landing_frame_foot_contact"),
            "first foot marker back at the standing foot height",
        ),
        (
            "CoM crosses standing height (down)",
            results.get("com_baseline_down_frame", results.get("landing_frame")),
            "CoM back at standing height, after touchdown",
        ),
    ]

    html = ""
    for label, frame, definition in rows:
        frame_value = _as_int_or_none(frame)
        frame_text = str(frame_value) if frame_value is not None else "N/A"
        time_text = f"{frame_value / fps:.3f}" if (frame_value is not None and fps) else "N/A"
        html += (
            f"<tr><td>{label}</td><td>{frame_text}</td>"
            f"<td>{time_text}</td><td>{definition}</td></tr>"
        )
    return html


def generate_html_report(data, results, plot_files, output_dir, base_name):
    """
    Generate an HTML report with jump metrics and plots.

    Args:
        data (pd.DataFrame): DataFrame with processed data
        results (dict): Dictionary with jump metrics
        plot_files (list): List of paths to plot files
        output_dir (str): Directory to save the report
        base_name (str): Base name for the output file

    Returns:
        str: Path to the generated HTML report
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(output_dir, f"{base_name}_report_{timestamp}.html")

    # Try to load VAILA logo
    logo_b64 = ""
    try:
        # Assuming typical project structure: vaila/vaila/vaila_and_jump.py -> vaila/docs/images/vaila.png
        current_file = Path(__file__).resolve()
        project_root = current_file.parent.parent
        logo_path = project_root / "docs" / "images" / "vaila.png"

        if logo_path.exists():
            with open(logo_path, "rb") as img_file:
                logo_data = img_file.read()
                logo_b64 = base64.b64encode(logo_data).decode("utf-8")
    except Exception as e:
        print(f"Warning: Could not load logo: {e}")

    # Note: Valgus plots should already be generated and included in plot_files
    # before calling this function

    # Create HTML content
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>vailá - Jump Analysis Report - {base_name}</title>
        <style>
            body {{
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                line-height: 1.6;
                max-width: 1200px;
                margin: 0 auto;
                padding: 20px;
                color: #333;
                background-color: #fcfcfc;
            }}
            h1 {{
                color: #2c3e50;
                border-bottom: 3px solid #3498db;
                padding-bottom: 10px;
                margin-top: 0;
            }}
            h2 {{
                color: #2980b9;
                margin-top: 40px;
                border-bottom: 1px solid #eee;
                padding-bottom: 5px;
            }}
            h3 {{
                color: #34495e;
                margin-top: 25px;
            }}
            table {{
                border-collapse: collapse;
                width: 100%;
                margin: 20px 0;
                box-shadow: 0 1px 3px rgba(0,0,0,0.1);
                background-color: white;
            }}
            th, td {{
                border: 1px solid #e0e0e0;
                padding: 12px 15px;
                text-align: left;
            }}
            th {{
                background-color: #f8f9fa;
                font-weight: 600;
                color: #2c3e50;
            }}
            tr:nth-child(even) {{
                background-color: #f9f9f9;
            }}
            tr:hover {{
                background-color: #f1f1f1;
            }}
            .img-container {{
                text-align: center;
                margin: 30px 0;
                background: white;
                padding: 10px;
                border-radius: 4px;
                box-shadow: 0 2px 5px rgba(0,0,0,0.05);
            }}
            .img-container img {{
                max-width: 100%;
                height: auto;
                border-radius: 2px;
            }}
            .note {{
                background-color: #e8f5e9;
                border-left: 5px solid #4caf50;
                padding: 15px;
                margin: 20px 0;
                border-radius: 0 4px 4px 0;
            }}
            .references {{
                margin-top: 60px;
                background-color: #f8f9fa;
                border-left: 5px solid #3498db;
                padding: 20px;
                font-size: 0.9em;
            }}
            .references h3 {{
                margin-top: 0;
            }}
            .footer {{
                margin-top: 50px;
                border-top: 1px solid #ddd;
                padding-top: 20px;
                color: #7f8c8d;
                font-size: 0.85em;
                text-align: center;
            }}
            .warning {{
                color: #c0392b;
                font-weight: bold;
            }}
            .logo-container {{
                position: absolute;
                top: 20px;
                right: 20px;
                z-index: 1000;
            }}
            .logo-img {{
                width: 150px;
                height: auto;
                opacity: 0.9;
            }}
        </style>
    </head>
    <body>
        <div class="logo-container">
            {f'<img src="data:image/png;base64,{logo_b64}" class="logo-img" alt="VAILA Logo">' if logo_b64 else ""}
        </div>
        <h1>Jump Analysis Report</h1>
        <p><strong>Subject ID:</strong> {base_name}</p>
        <p><strong>Date:</strong> {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>

        <div class="note">
            <h3>Methodology & Coordinate System</h3>
            <p>This analysis utilizes a biomechanical coordinate system:</p>
            <ul>
                <li><strong>Origin:</strong> Bottom-left corner (0,0)</li>
                <li><strong>X-axis:</strong> Positive to the right (Medial-Lateral)</li>
                <li><strong>Y-axis:</strong> Positive upward (Vertical)</li>
                <li><strong>Z-axis:</strong> Positive forward (Anterior-Posterior)</li>
                <li><strong>Units:</strong> Meters (m)</li>
            </ul>
            <p><strong>Height Calculation:</strong> Jump height is measured relative to the <em>initial center of gravity (CG) position</em> (averaged over the first 10-20 frames). This initial height is treated as the zero reference.</p>

            <h3>Outcome Variables and Clinical Metrics</h3>
            <p>The following variables are derived from 2D frontal-plane kinematics and are commonly used for screening dynamic knee valgus and patellofemoral risk in landing and squat tasks.</p>

            <h4>FPPA — Frontal Plane Projection Angle</h4>
            <p><strong>FPPA</strong> is the angle at the knee in the frontal plane, formed by the projection of the hip–knee–ankle segment lines onto the 2D image. It quantifies the deviation from neutral alignment: <strong>positive values</strong> indicate <em>valgus</em> (knee moving inward / medial collapse), and <strong>negative values</strong> indicate <em>varus</em> (knee moving outward). It is computed here using a vector-based method from hip, knee, and ankle marker positions. FPPA has been validated for reliability in 2D video assessment during dynamic tasks (Munro et al., 2012), for differences between single-leg squat and landing in male and female populations (Herrington, 2011), for criterion validity when obtained with digital tools (Atkins et al., 2022), and as a reliable and valid measure of knee valgus during single-leg squat (Gwynne & Curran, 2014). It is widely used in patellofemoral pain and injury screening.</p>

            <h4>Valgus Ratio (Knee–Hip Separation Ratio)</h4>
            <p>The <strong>Valgus Ratio</strong> is the ratio of knee separation distance to hip separation distance in the frontal plane. Values below approximately 0.8 are often used as a screening threshold for high risk of dynamic valgus. It provides a simple 2D index of trunk–knee alignment without requiring angular calculation.</p>

            <h4>KASR — Knee-to-Ankle Separation Ratio</h4>
            <p><strong>KASR</strong> is the ratio of knee separation to ankle separation in the frontal plane. It complements the Valgus Ratio by relating knee position to the base of support and is used in the assessment of lower-limb alignment during landing and squatting.</p>

            <h4>Knee and Ankle Separation Distances</h4>
            <p><strong>Knee separation</strong> and <strong>ankle separation</strong> are the horizontal (frontal-plane) distances between left and right knee and ankle markers, respectively. They are reported in meters and used both as raw measures and to compute the ratios above.</p>

            <h4>Sign Convention (FPPA)</h4>
            <p>In this report, FPPA uses a unified convention for both legs: <strong>positive = valgus</strong> (medial collapse), <strong>negative = varus</strong> (lateral deviation). Maximum valgus angle within the first 200 ms after landing is often used for risk classification.</p>

            <h3>Vertical Jump Power Estimation</h3>
            <p>
            Three power metrics are estimated based on Center of Mass (CG) kinematics:
            </p>

            <h4>1. Instantaneous Power</h4>
            <p>
              Calculated at each time step <em>t</em> during propulsion:<br>
              <code>P(t) = F(t) · v(t)</code><br>
              Where:
              <ul>
                <li><code>F(t) = m · (a(t) + g)</code> : Total vertical ground reaction force</li>
                <li><code>v(t)</code> : Vertical velocity of the CG</li>
              </ul>
            </p>

            <h4>2. Takeoff Power</h4>
            <p>
              Power output at the precise moment of takeoff (toes leave ground).
            </p>

            <h4>3. Average Propulsion Power</h4>
            <p>
              <code>P<sub>avg</sub> = m&middot;g&middot;h / t<sub>propulsion</sub></code> (energy method; reported as <code>power_avg_propulsion_W</code>).<br>
              Note that KE at take-off and PE at the apex are the <em>same</em> energy measured at two instants (v<sub>takeoff</sub> is derived from h), so they must not be summed.<br>
              <code>power_avg_propulsion_work_W</code> additionally includes the work needed to raise the CoM from the bottom of the countermovement: <code>(m&middot;g&middot;h + m&middot;g&middot;d<sub>squat</sub>) / t<sub>propulsion</sub></code>.<br>
              The CSV also exports <code>power_avg_propulsion_phase_W</code>: mean of instantaneous power over the propulsion phase.
            </p>
        </div>

        {pods_report_html(results) if "mrsi_qc_status" in results else ""}
        {_calibration_report_html(results)}
        {_gravity_qc_report_html(results)}
        {_height_methods_report_html(results)}
        {_height_qc_report_html(results)}

        <h2>Jump Metrics</h2>
        <table>
            <tr>
                <th>Metric</th>
                <th>Value</th>
                <th>Unit</th>
            </tr>
            <tr>
                <td>Mass</td>
                <td>{results["mass_kg"]}</td>
                <td>kg</td>
            </tr>
            <tr>
                <td>Jump Height - QC Recommended</td>
                <td>{_format_optional_float(results.get("height_qc_recommended_m"))}</td>
                <td>m ({results.get("height_qc_recommended_source", "N/A")})</td>
            </tr>
            <tr>
                <td>Jump Height - CG Method</td>
                <td>{results.get("height_cg_method_m", "N/A")}</td>
                <td>m (from initial CG position; raw CoM)</td>
            </tr>
            <tr>
                <td>Jump Height - Flight Time Method</td>
                <td>{results.get("height_flight_time_method_m", "N/A")}</td>
                <td>m (calculated from flight time)</td>
            </tr>
            <tr>
                <td>Jump Height - Left Foot Method</td>
                <td>{results.get("height_left_foot_m", "N/A")}</td>
                <td>m (maximum left foot height)</td>
            </tr>
            <tr>
                <td>Jump Height - Right Foot Method</td>
                <td>{results.get("height_right_foot_m", "N/A")}</td>
                <td>m (maximum right foot height)</td>
            </tr>
            <tr>
                <td>Jump Height - Average Feet Method</td>
                <td>{results.get("height_avg_feet_m", "N/A")}</td>
                <td>m (average of left and right feet)</td>
            </tr>
            <tr>
                <td>Squat Depth</td>
                <td>{results.get("squat_depth_m", "N/A")}</td>
                <td>m (maximum downward CG displacement)</td>
            </tr>
            <tr>
                <td>Flight Time</td>
                <td>{f"{results['flight_time_s']:.3f}" if results["flight_time_s"] is not None else "N/A"}</td>
                <td>s</td>
            </tr>
            <tr>
                <td>Takeoff Velocity</td>
                <td>{results["velocity_m/s"] if results["velocity_m/s"] is not None else "N/A"}</td>
                <td>m/s</td>
            </tr>
            <tr>
                <td>Potential Energy</td>
                <td>{results["potential_energy_J"] if results["potential_energy_J"] is not None else "N/A"}</td>
                <td>J</td>
            </tr>
            <tr>
                <td>Kinetic Energy</td>
                <td>{results["kinetic_energy_J"] if results["kinetic_energy_J"] is not None else "N/A"}</td>
                <td>J</td>
            </tr>
            <tr>
                <td>Maximum Power in the Propulsion</td>
                <td>{results.get("max_power_W", "—")}</td>
                <td>W</td>
            </tr>
            <tr>
                <td>Power at Takeoff</td>
                <td>{results.get("power_takeoff_W", "—")}</td>
                <td>W</td>
            </tr>
            <tr>
                <td>Average Power in the Propulsion</td>
                <td>{results.get("power_avg_propulsion_W", "—")}</td>
                <td>W</td>
            </tr>
            <tr>
                <td>Propulsion Time</td>
                <td>{f"{results.get('propulsion_time_s', '—'):.3f}" if results.get("propulsion_time_s") is not None and results.get("propulsion_time_s") != "—" else "—"}</td>
                <td>s</td>
            </tr>
            <tr>
                <td>Ascent Time</td>
                <td>{f"{results.get('ascent_time_s', '—'):.3f}" if results.get("ascent_time_s") is not None and results.get("ascent_time_s") != "—" else "—"}</td>
                <td>s</td>
            </tr>
            <tr>
                <td>Descent Time</td>
                <td>{f"{results.get('descent_time_s', '—'):.3f}" if results.get("descent_time_s") is not None and results.get("descent_time_s") != "—" else "—"}</td>
                <td>s</td>
            </tr>
        </table>

        <h2>Bilateral Foot Analysis</h2>
        <table>
            <tr>
                <th>Parameter</th>
                <th>Left Foot</th>
                <th>Right Foot</th>
                <th>Difference</th>
            </tr>
            <tr>
                <td>Takeoff Time</td>
                <td>{f"{results.get('left_takeoff_time_s', 'N/A'):.3f}" if results.get("left_takeoff_time_s") is not None and results.get("left_takeoff_time_s") != "N/A" else "N/A"}</td>
                <td>{f"{results.get('right_takeoff_time_s', 'N/A'):.3f}" if results.get("right_takeoff_time_s") is not None and results.get("right_takeoff_time_s") != "N/A" else "N/A"}</td>
                <td>{round(abs(results.get("left_takeoff_time_s", 0) - results.get("right_takeoff_time_s", 0)), 3) if results.get("left_takeoff_time_s") and results.get("right_takeoff_time_s") else "N/A"}</td>
            </tr>
            <tr>
                <td>Landing Time</td>
                <td>{f"{results.get('left_landing_time_s', 'N/A'):.3f}" if results.get("left_landing_time_s") is not None and results.get("left_landing_time_s") != "N/A" else "N/A"}</td>
                <td>{f"{results.get('right_landing_time_s', 'N/A'):.3f}" if results.get("right_landing_time_s") is not None and results.get("right_landing_time_s") != "N/A" else "N/A"}</td>
                <td>{round(abs(results.get("left_landing_time_s", 0) - results.get("right_landing_time_s", 0)), 3) if results.get("left_landing_time_s") and results.get("right_landing_time_s") else "N/A"}</td>
            </tr>
            <tr>
                <td>Max Height</td>
                <td>{f"{results.get('height_left_foot_m', 'N/A'):.3f}" if results.get("height_left_foot_m") is not None and results.get("height_left_foot_m") != "N/A" else "N/A"}</td>
                <td>{f"{results.get('height_right_foot_m', 'N/A'):.3f}" if results.get("height_right_foot_m") is not None and results.get("height_right_foot_m") != "N/A" else "N/A"}</td>
                <td>{round(abs(results.get("height_left_foot_m", 0) - results.get("height_right_foot_m", 0)), 3) if results.get("height_left_foot_m") and results.get("height_right_foot_m") else "N/A"}</td>
            </tr>
        </table>

        <h2>Kinematics & Risk Screening</h2>

        <h3>Stability at Landing (0.4s)</h3>
        <table>
            <tr>
                   <th>Metric</th>
                   <th>Valor</th>
                   <th>Status</th>
            </tr>
            <tr>
                <td>Landing Sway (Medi-Lateral)</td>
                <td>{f"{results.get('landing_stability_sway_x', 0) * 100:.2f}" if results.get("landing_stability_unit") == "m" else f"{results.get('landing_stability_sway_x', 0):.4f}"}</td>
                <td>{"cm" if results.get("landing_stability_unit") == "m" else "normalized"}</td>
            </tr>
        </table>

        <h3>Dynamic Valgus & Alignment</h3>
        <p>Reference values: <strong>Ratio < 0.8</strong> indicates excessive knee approximation (Valgus).</p>
        <p><strong>FPPA Risk Classification:</strong> &lt; 5° = Good alignment (Green), 5°-10° = Moderate risk (Yellow), &gt; 10° = High risk / Excessive dynamic valgus or varus (Red)</p>
        <p><strong>FPPA Convention:</strong> Positive = Valgus (medial collapse), Negative = Varus (lateral deviation)</p>

        <table>
            <tr>
                <th>Phase</th>
                <th>Knee-Hip Separation Ratio</th>
                <th>FPPA Left (degrees)</th>
                <th>FPPA Right (degrees)</th>
            </tr>
            <tr>
                <td><strong>Squat (Propulsion Start)</strong></td>
                <td>
                    <span style="color: {"red" if results.get("valgus_ratio_squat") is not None and results.get("valgus_ratio_squat") < 0.8 else "black"}; font-weight: bold;">
                        {f"{results.get('valgus_ratio_squat', 0):.2f}" if results.get("valgus_ratio_squat") is not None else "N/A"}
                    </span>
                </td>
                <td>
                    {_format_fppa_with_risk(results.get("fppa_left_squat_deg"))}
                </td>
                <td>
                    {_format_fppa_with_risk(results.get("fppa_right_squat_deg"))}
                </td>
            </tr>
            <tr>
                <td><strong>Landing (Initial Contact)</strong></td>
                <td>
                    <span style="color: {"red" if results.get("valgus_ratio_landing") is not None and results.get("valgus_ratio_landing") < 0.8 else "black"}; font-weight: bold;">
                        {f"{results.get('valgus_ratio_landing', 0):.2f}" if results.get("valgus_ratio_landing") is not None else "N/A"}
                    </span>
                </td>
                <td>
                    {_format_fppa_with_risk(results.get("fppa_left_landing_deg"))}
                </td>
                <td>
                    {_format_fppa_with_risk(results.get("fppa_right_landing_deg"))}
                </td>
            </tr>
        </table>

        <h3>Landing Phase Analysis - Multiple Moments</h3>
        <p><em>Based on Mechanisms for Noncontact Anterior Cruciate Ligament Injury</em></p>
        <table>
            <tr>
                <th>Moment</th>
                <th>FPPA Left (degrees)</th>
                <th>FPPA Right (degrees)</th>
                <th>Frame</th>
                <th>Time (s)</th>
            </tr>
            <tr>
                <td><strong>IC (Initial Contact)</strong></td>
                <td>{_format_fppa_with_risk(results.get("fppa_left_landing_deg"))}</td>
                <td>{_format_fppa_with_risk(results.get("fppa_right_landing_deg"))}</td>
                <td>{results.get("landing_frame", "N/A")}</td>
                <td>{f"{results.get('landing_frame', 0) / results.get('fps', 30):.3f}" if results.get("landing_frame") is not None else "N/A"}</td>
            </tr>
            <tr>
                <td><strong>IC + 40ms</strong></td>
                <td>{_format_fppa_with_risk(results.get("fppa_left_landing_40ms_deg"))}</td>
                <td>{_format_fppa_with_risk(results.get("fppa_right_landing_40ms_deg"))}</td>
                <td>{results.get("landing_40ms_frame", "N/A")}</td>
                <td>{f"{results.get('landing_40ms_frame', 0) / results.get('fps', 30):.3f}" if results.get("landing_40ms_frame") is not None else "N/A"}</td>
            </tr>
            <tr>
                <td><strong>IC + 100ms</strong></td>
                <td>{_format_fppa_with_risk(results.get("fppa_left_landing_100ms_deg"))}</td>
                <td>{_format_fppa_with_risk(results.get("fppa_right_landing_100ms_deg"))}</td>
                <td>{results.get("landing_100ms_frame", "N/A")}</td>
                <td>{f"{results.get('landing_100ms_frame', 0) / results.get('fps', 30):.3f}" if results.get("landing_100ms_frame") is not None else "N/A"}</td>
            </tr>
            <tr>
                <td><strong>Peak deviation (0.2 s window)</strong></td>
                <td>{_format_fppa_with_risk(results.get("peak_fppa_deviation_left_deg"))}</td>
                <td>{_format_fppa_with_risk(results.get("peak_fppa_deviation_right_deg"))}</td>
                <td>L: {results.get("peak_fppa_deviation_frame_left", "N/A")}, R: {results.get("peak_fppa_deviation_frame_right", "N/A")}</td>
                <td>L: {f"{results.get('peak_fppa_deviation_frame_left', 0) / results.get('fps', 30):.3f}" if results.get("peak_fppa_deviation_frame_left") is not None else "N/A"}, R: {f"{results.get('peak_fppa_deviation_frame_right', 0) / results.get('fps', 30):.3f}" if results.get("peak_fppa_deviation_frame_right") is not None else "N/A"}</td>
            </tr>
        </table>

        <h2>Jump Phase Frames</h2>
        <div class="note">
            <p>Three different event definitions appear below and they do not coincide.
            Reading a CoM-baseline crossing as "take-off" is the single most common way
            to overestimate flight time and jump height in this pipeline, so each row
            states what it actually detects.</p>
        </div>
        <table>
            <tr>
                <th>Event</th>
                <th>Frame</th>
                <th>Time (s)</th>
                <th>How it is detected</th>
            </tr>
            {_phase_frame_rows_html(results)}
        </table>

        <h2>Jump Analysis Visualizations</h2>
    """

    # Add images to the report. Captions explain what each figure shows; the bare
    # file name told the reader nothing.
    plot_captions = {
        "cmj_pods": (
            "CMJ Performance Profile — phase diagnostic",
            "Shared CSV/HTML events on filtered CoM, velocity and estimated force/power. "
            "Shaded phases are half-open intervals; inspect PODS QC before using kinetic values.",
        ),
        "freefall_check": (
            "Free-fall calibration check",
            "Measured CoM during flight against an ideal 9.81 m/s&sup2; parabola. A visible "
            "gap means the frame rate or the pixel-to-metre scale is wrong.",
        ),
        "power_curve": (
            "Instantaneous CoM power",
            "CoM low-pass filtered at 12 Hz before differentiation; ground reaction force "
            "is forced to zero during the flight phase, where it is physically zero.",
        ),
        "jump_phases_analysis": (
            "Jump phases",
            "CoM trajectory with the detected phase boundaries.",
        ),
        "cg_feet_analysis": (
            "CoM and feet",
            "CoM against foot-marker height; foot-off and foot-contact are read from the feet.",
        ),
        "normalized_diagnostic": (
            "Normalised diagnostic",
            "Tracking-quality overview of the normalised signals.",
        ),
        "stickfigures_phases": (
            "Stick figures by phase",
            "One posture per detected phase, using the same frames as the results table.",
        ),
        "stickfigures_cg": (
            "Stick figures with CoM path",
            "Postures overlaid on the CoM trajectory.",
        ),
        "valgus_ratio": (
            "Knee-hip separation ratio",
            "Knee separation divided by hip separation. Values BELOW 1 mean the knees are "
            "closer together than the hips (valgus pattern); values above 1 mean the knees "
            "are wider than the hips (varus pattern).",
        ),
        "valgus_event_squat": (
            "Frontal-plane alignment at the squat",
            "Knee alignment at the deepest point of the countermovement.",
        ),
        "valgus_event_landing": (
            "Frontal-plane alignment at landing",
            "Knee alignment at initial contact and the following landing window.",
        ),
        "fppa_time_series": (
            "FPPA over time",
            "Frontal Plane Projection Angle for both knees. Positive = valgus (medial "
            "collapse), negative = varus (lateral deviation).",
        ),
    }

    for plot_file in plot_files:
        plot_filename = os.path.basename(plot_file)
        title, caption = next(
            (v for k, v in plot_captions.items() if k in plot_filename),
            (plot_filename, ""),
        )
        # Use relative paths in the HTML
        html_content += f"""
        <div class="img-container">
            <h3>{title}</h3>
            <img src="{plot_filename}" alt="{title}">
            <p><em>{caption or plot_filename}</em></p>
        </div>
        """

    # Try to embed an animated GIF if it exists in the output directory
    try:
        maybe_gifs = [p for p in os.listdir(output_dir) if p.lower().endswith(".gif")]
        if maybe_gifs:
            gif_name = sorted(maybe_gifs)[0]
            html_content += f"""
            <div class="img-container">
                <img src="{gif_name}" alt="Jump animation (stick figure)">
                <p><em>{gif_name} — compact stick-figure animation over the jump</em></p>
            </div>
            """
    except Exception:
        pass

    # Add single references section at the end (toolbox, jump power, landing windows, FPPA/valgus)
    html_content += """
        <div class="references">
            <h2>References</h2>
            <ul>
              <li>Santiago, P. R. P., Chinaglia, A. G., Flanagan, K., Bedo, B. L., Mochida, L. Y., Aceros, J., ... &amp; Cesar, G. M. (2024). vailá: Versatile Anarcho Integrated Liberation Ánalysis in Multimodal Toolbox. arXiv preprint arXiv:2410.07238. <a href="https://doi.org/10.48550/arXiv.2410.07238" target="_blank" rel="noopener">https://doi.org/10.48550/arXiv.2410.07238</a></li>
              <li>Samozino, P., Morin, J. B., Hintzy, F., &amp; Belli, A. (2008). A simple method for measuring force, velocity and power output during squat jump. <em>Journal of Biomechanics</em>, 41(14), 2940-2945.</li>
              <li>Aragón-Vargas, L. F., &amp; Gross, M. M. (1997). Kinesiological factors in vertical jump performance: differences among individuals. <em>Journal of Applied Biomechanics</em>, 13(1), 24-44.</li>
              <li>Harman, E. A., Rosenstein, M. T., Frykman, P. N., &amp; Rosenstein, R. M. (1991). Estimation of human power output from vertical jump. <em>Journal of Applied Sport Science Research</em>, 5(3), 116-120.</li>
              <li>Sayers, S. P., Harackiewicz, D. V., Harman, E. A., Frykman, P. N., &amp; Rosenstein, M. T. (1999). Cross-validation of three jump power equations. <em>Medicine &amp; Science in Sports &amp; Exercise</em>, 31(4), 572-577.</li>
              <li>Koga H, Nakamae A, Shima Y, Iwasa J, Myklebust G, Engebretsen L, Bahr R &amp; Krosshaug T. (2010). Mechanisms for noncontact anterior cruciate ligament injuries: knee joint kinematics in 10 injury situations from female team handball and basketball. <em>Am J Sports Med</em>, 38(11), 2218-2225. <a href="https://doi.org/10.1177/0363546510373570" target="_blank" rel="noopener">doi:10.1177/0363546510373570</a></li>
              <li>Atkins, L. T., Van Bastian, B., et al. (2022). Criterion Validity and Reliability of Knee Frontal Plane Projection Angle Measures Obtained by Clinicians Using a Tablet Application. <em>Journal of Sport Rehabilitation</em>, 31(7), 915–920. <a href="https://doi.org/10.1123/jsr.2021-0356" target="_blank" rel="noopener">doi:10.1123/jsr.2021-0356</a></li>
              <li>Gwynne, C. R., &amp; Curran, S. A. (2014). 2D real-time knee frontal plane projection angle (FPPA) during a single leg squat, a reliable and valid measure of knee valgus? <em>The Knee</em>, 21(1), 201–205. <a href="https://doi.org/10.1016/j.knee.2013.04.015" target="_blank" rel="noopener">doi:10.1016/j.knee.2013.04.015</a></li>
              <li>Herrington, L. (2011). The difference in a 2D frontal plane projection angle between single leg squat and landing tasks in male and female populations. <em>The Knee</em>, 18(1), 27–30. <a href="https://doi.org/10.1016/j.knee.2010.01.005" target="_blank" rel="noopener">doi:10.1016/j.knee.2010.01.005</a></li>
              <li>Munro, A., Herrington, L., &amp; Carolan, M. (2012). Reliability of 2-dimensional video assessment of frontal-plane knee projection angle during dynamic tasks. <em>Journal of Sport Rehabilitation</em>, 21(1), 56–64. <a href="https://doi.org/10.1123/jsr.21.1.56" target="_blank" rel="noopener">doi:10.1123/jsr.21.1.56</a> <a href="https://pubmed.ncbi.nlm.nih.gov/22104115/" target="_blank" rel="noopener">PubMed</a></li>
            </ul>
        </div>
    """

    # Close the HTML content
    html_content += """
        <div class="footer">
            <p>Generated by vailá - Vertical Jump Analysis Tool</p>
        </div>
    </body>
    </html>
    """

    # Write the HTML file with UTF-8 encoding
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    return report_path


_SCALE_REQUIRED_KEYS = ("meters_per_pixel", "video_width_px", "video_height_px")


def _normalize_scale(scale: object) -> dict[str, Any] | None:
    """Return the vertical-reference scale as a plain dict (or None for the shank path).

    Accepts a mapping or any object with ``to_scale_dict()`` (e.g. the
    ``VerticalCalibration`` of ``vaila/cmj_calibration.py``).
    """
    if scale is None:
        return None
    to_dict = getattr(scale, "to_scale_dict", None)
    info = to_dict() if callable(to_dict) else scale
    if not isinstance(info, dict):
        raise ValueError("scale must be a mapping or provide to_scale_dict()")
    info = dict(info)
    missing = [k for k in _SCALE_REQUIRED_KEYS if info.get(k) in (None, "")]
    if missing:
        raise ValueError(f"scale is missing required keys: {', '.join(missing)}")
    for key in _SCALE_REQUIRED_KEYS:
        value = _as_float_or_none(info[key])
        if value is None or value <= 0:
            raise ValueError(f"scale[{key!r}] must be a positive number, got {info[key]!r}")
        info[key] = value
    info.setdefault("source", "vertical_reference")
    return info


def _metric_scale_info(scale: object) -> dict[str, Any]:
    """Scale record of ``coords="metric"`` data (metres, y up, straight from a depth network).

    ``scale`` may be None, a mapping or an object with ``to_scale_dict()``; it only carries
    provenance (``source`` defaults to ``"monocular_depth"``, plus optional ``depth_model``,
    ``focal_px``, ``focal_source``, ``meters_per_pixel`` as an implied value, ...). No number in
    it is used to scale the data and none comes from gravity.
    """
    if scale is None:
        info: dict[str, Any] = {}
    else:
        to_dict = getattr(scale, "to_scale_dict", None)
        raw = to_dict() if callable(to_dict) else scale
        if not isinstance(raw, dict):
            raise ValueError("scale must be a mapping or provide to_scale_dict()")
        info = dict(raw)
    if not info.get("source"):
        info["source"] = "monocular_depth"
    return info


def _load_vertical_scale_from_context(ctx: dict[str, Any], data_folder: Path) -> dict[str, Any]:
    """Resolve the vertical-reference scale named by ``[jump_context] calibration_toml``.

    Uses ``vaila/cmj_calibration.py`` (lazy dual import). Raises ``ValueError`` when the
    calibration file or a loader is not available.
    """
    try:
        from .cmj_calibration import VerticalCalibration
    except ImportError:  # standalone execution
        from cmj_calibration import VerticalCalibration  # ty: ignore[unresolved-import]

    calib_path = Path(str(ctx.get("calibration_toml") or DEFAULT_CALIBRATION_TOML))
    if not calib_path.is_absolute():
        calib_path = Path(data_folder) / calib_path
    if not calib_path.exists():
        raise ValueError(
            f"scale_method is 'vertical_reference' but the calibration file was not found: "
            f"{calib_path}"
        )
    scale = _normalize_scale(VerticalCalibration.load_toml(calib_path))
    assert scale is not None
    return scale


def _apply_vertical_reference_scale(
    data: pd.DataFrame, scale: dict[str, Any], coords: str
) -> pd.DataFrame:
    """Convert landmark columns (and a provided CoM) to metres with a vertical reference.

    x_m = (x_px - spot_x) * mpp ; y_m = (floor_row - y_px) * mpp (y UP, no 1-y flip).
    ``coords == "normalized"`` first multiplies x by the video width and y by its height.

    z: MediaPipe z is expressed in the same units as the normalized x (fractions of the
    image WIDTH, hip-relative), and ``*_mp_pixel.csv`` of markerless_2d_analysis keeps
    that raw z (only x/y are scaled to pixels). So z_m = z * video_width_px * mpp for
    BOTH coordinate modes.
    """
    mpp = float(scale["meters_per_pixel"])
    width = float(scale["video_width_px"])
    height = float(scale["video_height_px"])
    spot_x = _as_float_or_none(scale.get("spot_x_px"))
    if spot_x is None:
        spot_x = width / 2.0
    floor_row = _as_float_or_none(scale.get("floor_row_px"))
    if floor_row is None:
        floor_row = height
    out = data.copy()
    for col in [c for c in out.columns if c.endswith("_x")]:
        px = out[col] * width if coords == "normalized" else out[col]
        out[col] = (px - spot_x) * mpp
    for col in [c for c in out.columns if c.endswith("_y")]:
        py = out[col] * height if coords == "normalized" else out[col]
        out[col] = (floor_row - py) * mpp
    for col in [c for c in out.columns if c.endswith("_z")]:
        out[col] = out[col] * width * mpp
    return out


def process_mediapipe_data(
    input_file,
    output_dir,
    *,
    phase_options=None,
    context=None,
    scale=None,
    coords="normalized",
    foot_events=None,
):
    """
    Process MediaPipe data and generate visualizations and report.

    Args:
        input_file (str): Path to the input CSV file
        output_dir (str): Path to the output directory
        phase_options (dict, optional): ``[jump_phase]`` options (see
            ``_jump_phase_options_from_cfg``); loaded from the data folder when None.
        context (dict, optional): ``{"mass_kg", "fps", ["shank_length_m"]}``. When given
            it is used as is: no prompt and the module-level context is never touched.
        scale (dict | object, optional): None for the shank scale, or the
            vertical-reference scale (mapping or object with ``to_scale_dict()``) with
            keys ``meters_per_pixel``, ``video_width_px``, ``video_height_px`` and
            optionally ``floor_row_px``, ``spot_x_px``, ``calibration_video``,
            ``fit_residual_mm``, ``rod_angle_deg``, ``n_points``.
        coords (str): ``"normalized"`` (0-1, MediaPipe ``*_mp_norm.csv``), ``"pixel"``
            (``*_mp_pixel.csv``: x/y in pixels, z still in normalized-width units) or
            ``"metric"`` (``<name>_x/_y/_z`` already in metres, y UP, x right, z depth, y = 0 at
            the floor: nothing is scaled, ``conversion_factor`` is 1 and ``scale_method`` is
            ``scale["source"]``, default ``"monocular_depth"``; the scale then comes from the
            depth network, not from the pole, and gravity is only a check).
        foot_events (dict, optional): ``{"takeoff_frame", "landing_frame", "source"}``
            overriding the keypoint foot events; take-off = first airborne frame, landing
            = first frame back in contact (flight time = (landing - take-off) / fps).

    Columns ``cg_x``/``cg_y`` already present in the CSV (same coordinate system as the
    keypoints, e.g. from a 3D body model) are used as the CoM instead of the Winter
    2009 2D model.

    Returns:
        bool: True when the analysis ran, False on error (None when cancelled).
    """
    try:
        # Generate timestamp at the beginning
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if coords not in ("normalized", "pixel", "metric"):
            raise ValueError(f"coords must be 'normalized', 'pixel' or 'metric', got {coords!r}")
        metric_input = coords == "metric"
        scale_info = _metric_scale_info(scale) if metric_input else _normalize_scale(scale)

        # Load the .csv file
        data = pd.read_csv(input_file)
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        data_folder = Path(input_file).parent

        # Mass/FPS(/shank): an explicit context wins and is never stored globally;
        # otherwise ask once per batch via the shared context.
        if context is not None:
            ctx = dict(context)
            if not (
                (_as_float_or_none(ctx.get("mass_kg")) or 0) > 0
                and (_as_float_or_none(ctx.get("fps")) or 0) > 0
            ):
                raise ValueError("context needs mass_kg > 0 and fps > 0")
        else:
            ctx = _get_or_ask_jump_context(base_dir=data_folder)
            if ctx is None:
                print("Cancelled by user (context).")
                return
        mass = ctx["mass_kg"]
        fps = ctx["fps"]
        shank_length_real = _as_float_or_none(ctx.get("shank_length_m"))

        if scale_info is None and str(ctx.get("scale_method", "shank")) == "vertical_reference":
            scale_info = _load_vertical_scale_from_context(ctx, data_folder)
        if metric_input:
            assert scale_info is not None
            scale_method = str(scale_info["source"])
        else:
            scale_method = "vertical_reference" if scale_info is not None else "shank"

        has_provided_com = "cg_x" in data.columns and "cg_y" in data.columns
        com_model = "provided" if has_provided_com else "winter2009_2d"

        image_w = _as_float_or_none(ctx.get("image_width_px"))
        image_h = _as_float_or_none(ctx.get("image_height_px"))
        has_image_size = bool(image_w and image_h and image_w > 0 and image_h > 0)

        if metric_input:
            # Already metres, y up, x right, z depth (e.g. the monocular depth network):
            # nothing to scale, nothing to flip.
            conversion_factor = 1.0
            conversion_unit = "m"
            print(f"Metric input (scale source: {scale_method}); no pixel scaling applied")
        elif scale_info is not None:
            # Metric coordinates straight from the calibration (y up): the rest of the
            # pipeline sees metres and a unit conversion factor.
            data = _apply_vertical_reference_scale(data, scale_info, coords)
            conversion_factor = 1.0
            conversion_unit = "m"
            print(
                f"Vertical-reference scale: {scale_info['meters_per_pixel']:.6f} m/px "
                f"({scale_info['meters_per_pixel'] * 1000:.3f} mm/px)"
            )
        else:
            if shank_length_real is None or shank_length_real <= 0:
                raise ValueError("shank scale needs shank_length_m in the context")
            if coords == "pixel":
                if not has_image_size:
                    raise ValueError(
                        "coords='pixel' needs a vertical-reference scale or "
                        "image_width_px/image_height_px in the context"
                    )
                # Back to normalized so the legacy y flip and unit handling apply.
                for col in [c for c in data.columns if c.endswith("_x")]:
                    data[col] = data[col] / image_w
                for col in [c for c in data.columns if c.endswith("_y")]:
                    data[col] = data[col] / image_h
            # Invert all y coordinates (1.0 - y) to fix orientation
            for col in [c for c in data.columns if c.endswith("_y")]:
                data[col] = 1.0 - data[col]
            conversion_unit = "normalized"
            if has_image_size:
                # Measure the shank in pixel units (x*W, y*H): a normalized unit is
                # anisotropic on a non-square frame and distorts the shank length.
                for col in [c for c in data.columns if c.endswith(("_x", "_z"))]:
                    data[col] = data[col] * image_w
                for col in [c for c in data.columns if c.endswith("_y")]:
                    data[col] = data[col] * image_h
                conversion_unit = "px"

        if phase_options is None:
            phase_options = _load_jump_phase_options_from_toml(base_dir=data_folder)
        baseline_rectify_start = bool(phase_options["baseline_rectify_start"])
        baseline_start_frame = int(phase_options["baseline_start_frame"])
        baseline_end_frame = int(phase_options["baseline_end_frame"])
        phase_smoothing_window_s = float(phase_options["phase_smoothing_window_s"])
        baseline_tolerance_m = float(phase_options["baseline_tolerance_m"])
        anchor_events_to_com_peak = bool(phase_options["anchor_events_to_com_peak"])
        foot_event_refine = bool(phase_options.get("foot_event_refine", True))

        if scale_info is None:
            # Calculate the conversion factor for normalized pixels to meters
            # Use keyword argument to avoid misplacing into 'knee'
            conversion_factor = calc_fator_convert_mediapipe(
                data,
                shank_length_real=shank_length_real,
            )
            print(f"Conversion factor: {conversion_factor:.6f} m/{conversion_unit}")

        # Processing to calculate the CG (already in meters)
        if has_provided_com:
            cg_x_m_list = (data["cg_x"] * conversion_factor).tolist()
            cg_y_m_list = (data["cg_y"] * conversion_factor).tolist()
        else:
            cg_x_m_list = []
            cg_y_m_list = []

            # Process in chunks to calculate the CG
            chunk_size = 50
            for i in range(0, len(data), chunk_size):
                chunk = data.iloc[i : i + chunk_size]
                for _, row in chunk.iterrows():
                    temp_df = pd.DataFrame([row])
                    # Calculate CG and store the results
                    cg_x, cg_y = calculate_cg_frame(temp_df, conversion_factor)
                    # Fix the issue of Series vs scalar
                    cg_x_m_list.append(
                        float(cg_x.iloc[0]) if hasattr(cg_x, "iloc") else float(cg_x)
                    )
                    cg_y_m_list.append(
                        float(cg_y.iloc[0]) if hasattr(cg_y, "iloc") else float(cg_y)
                    )

        # Add the CG columns in meters to the DataFrame
        data["cg_x_m"] = cg_x_m_list
        data["cg_y_m"] = cg_y_m_list

        # Convert all coordinates to meters (a provided CoM was converted above)
        cols_to_convert = {}
        com_cols = {"cg_x", "cg_y", "cg_z"}

        # Convert x coordinates
        for col in [c for c in data.columns if c.endswith("_x") and c not in com_cols]:
            base_name_coord = col[:-2]
            cols_to_convert[f"{base_name_coord}_x_m"] = data[col] * conversion_factor

        # Convert y coordinates
        for col in [c for c in data.columns if c.endswith("_y") and c not in com_cols]:
            base_name_coord = col[:-2]
            cols_to_convert[f"{base_name_coord}_y_m"] = data[col] * conversion_factor

        # Convert z coordinates
        for col in [c for c in data.columns if c.endswith("_z") and c not in com_cols]:
            base_name_coord = col[:-2]
            cols_to_convert[f"{base_name_coord}_z_m"] = data[col] * conversion_factor

        # Add all converted columns at once
        conv_df = pd.DataFrame(cols_to_convert)
        data = pd.concat([data, conv_df], axis=1)

        # Calculate a robust reference for the initial quiet stance.
        cg_y_ref = _robust_baseline_value(
            data["cg_y_m"],
            baseline_start_frame,
            baseline_end_frame,
            rectify=baseline_rectify_start,
        )
        cg_x_ref = _robust_baseline_value(
            data["cg_x_m"],
            baseline_start_frame,
            baseline_end_frame,
            rectify=baseline_rectify_start,
        )

        # Add this block to create relative versions of all y-coordinates
        print("Creating relative coordinates referenced to initial CG position...")
        # Collect all columns in dictionaries
        rel_cols = {}

        # Y coordinates relative to CG reference
        for col in [c for c in data.columns if c.endswith("_y_m")]:
            rel_cols[f"{col}_rel"] = data[col] - cg_y_ref
            # print(f"  Created {col}_rel column")

        # X coordinates relative to CG reference
        for col in [c for c in data.columns if c.endswith("_x_m")]:
            rel_cols[f"{col}_rel"] = data[col] - cg_x_ref
            # print(f"  Created {col}_rel column")

        # Add all column
        data = pd.concat([data, pd.DataFrame(rel_cols)], axis=1)

        # Normalize CG so that the reference is zero
        data["cg_x_normalized"] = data["cg_x_m"] - cg_x_ref
        data["cg_y_normalized"] = data["cg_y_m"] - cg_y_ref

        # Reconfirm reference values before phase detection.
        cg_y_ref = _robust_baseline_value(
            data["cg_y_m"],
            baseline_start_frame,
            baseline_end_frame,
            rectify=baseline_rectify_start,
        )
        cg_x_ref = _robust_baseline_value(
            data["cg_x_m"],
            baseline_start_frame,
            baseline_end_frame,
            rectify=baseline_rectify_start,
        )
        data["cg_x_normalized"] = data["cg_x_m"] - cg_x_ref
        data["cg_y_normalized"] = data["cg_y_m"] - cg_y_ref

        # Calculate baseline for the feet
        has_left_foot = "left_foot_index_y_m" in data.columns
        has_right_foot = "right_foot_index_y_m" in data.columns

        if has_left_foot and has_right_foot:
            feet_y_values = (data["left_foot_index_y_m"] + data["right_foot_index_y_m"]) / 2
        elif has_left_foot:
            feet_y_values = data["left_foot_index_y_m"]
        elif has_right_foot:
            feet_y_values = data["right_foot_index_y_m"]
        else:
            # Fallback to ankles
            if "left_ankle_y_m" in data.columns and "right_ankle_y_m" in data.columns:
                feet_y_values = (data["left_ankle_y_m"] + data["right_ankle_y_m"]) / 2
            elif "left_ankle_y_m" in data.columns:
                feet_y_values = data["left_ankle_y_m"]
            elif "right_ankle_y_m" in data.columns:
                feet_y_values = data["right_ankle_y_m"]
            else:
                feet_y_values = data["cg_y_m"] * 0.8  # Estimate

        feet_baseline = _robust_baseline_value(
            feet_y_values,
            baseline_start_frame,
            baseline_end_frame,
            rectify=baseline_rectify_start,
        )

        # Add basic information
        data["mass_kg"] = mass
        data["fps"] = fps
        data["reference_cg_y"] = cg_y_ref
        data["reference_cg_x"] = cg_x_ref
        data["reference_feet_y"] = feet_baseline

        # --- Identify all jump phases using the robust function ---
        jump_phase_results = identify_jump_phases(
            data,
            feet_baseline,
            cg_y_ref,
            fps,
            smooth_window_s=phase_smoothing_window_s,
            baseline_tolerance_m=baseline_tolerance_m,
            anchor_events_to_com_peak=anchor_events_to_com_peak,
            foot_event_refine=foot_event_refine,
            baseline_start_frame=baseline_start_frame,
            baseline_end_frame=baseline_end_frame,
            foot_events=foot_events,
        )
        height_qc_results = _cmj_height_quality_check(
            jump_phase_results, fps, scale_method=scale_method
        )
        jump_phase_results.update(height_qc_results)

        # Independent scale/frame-rate check: gravity recovered from the CoM
        # trajectory during the airborne phase. Prefer the foot-contact window,
        # which is a real flight phase; fall back to the CoM-baseline window.
        gravity_takeoff = jump_phase_results.get(
            "takeoff_frame_foot_contact"
        ) or jump_phase_results.get("takeoff_frame")
        gravity_landing = jump_phase_results.get(
            "landing_frame_foot_contact"
        ) or jump_phase_results.get("landing_frame")
        gravity_results = _gravity_consistency_check(
            data["cg_y_m"].to_numpy() if "cg_y_m" in data.columns else None,
            gravity_takeoff,
            gravity_landing,
            fps,
        )
        jump_phase_results.update(gravity_results)

        # A failed gravity check invalidates every scaled quantity, so it must
        # override the height verdict. Otherwise a trial whose frame rate is off
        # by 2x still reports "plausible" simply because the (wrongly scaled)
        # number happens to land inside the expected range.
        if gravity_results.get("gravity_check_status") == "suspect_fps_or_scale":
            gated_note = (
                f"{height_qc_results.get('height_qc_note', '')} "
                f"CALIBRATION: {gravity_results.get('gravity_check_note')}"
            ).strip()
            height_qc_results["height_qc_status"] = "calibration_error"
            height_qc_results["height_qc_recommended_status"] = "calibration_error"
            height_qc_results["height_qc_note"] = gated_note
            jump_phase_results.update(height_qc_results)

        if gravity_results.get("gravity_check_status") == "suspect_fps_or_scale":
            print("\n*** CALIBRATION WARNING ***")
            print(f"  {gravity_results.get('gravity_check_note')}")
            print("***************************\n")

        # Calculate power metrics first.
        # Low-pass the CoM before differentiating twice. Markerless CoM traces
        # carry per-frame jitter; differentiation amplifies it by f and double
        # differentiation by f^2, so an unfiltered acceleration is dominated by
        # noise and the resulting "peak power" is a noise spike rather than a
        # physiological value. 12 Hz zero-lag Butterworth is above the CMJ signal
        # bandwidth and is the usual choice for jump CoM kinematics.
        dt = 1 / fps
        cg_y_for_kinetics = _lowpass_com(data["cg_y_m"].to_numpy(dtype=float), fps)
        data["cg_y_m_filtered"] = cg_y_for_kinetics
        vel_cg = np.gradient(cg_y_for_kinetics, dt)
        data["cg_vy"] = vel_cg
        acc_cg = np.gradient(vel_cg, dt)
        data["cg_ay"] = acc_cg

        # Vertical GRF from the CoM equation of motion: F_grf - m*g = m*a  =>
        # F_grf = m*(a + g). This only holds while the athlete is in contact with
        # the ground. During flight the true GRF is exactly zero, and the formula
        # instead returns m*(a_measured + 9.81), i.e. pure differentiation noise
        # (and a large phantom force whenever the measured flight acceleration is
        # not -9.81). Those phantom values were being carried into the power
        # curve and plotted as if they were real, so mask the airborne frames.
        force_vertical = mass * (acc_cg + 9.81)
        power = force_vertical * vel_cg

        airborne = np.zeros(len(data), dtype=bool)
        flight_start = _as_int_or_none(
            jump_phase_results.get("takeoff_frame_foot_contact")
        ) or _as_int_or_none(jump_phase_results.get("takeoff_ref_frame"))
        flight_end = _as_int_or_none(
            jump_phase_results.get("landing_frame_foot_contact")
        ) or _as_int_or_none(jump_phase_results.get("landing_frame"))
        if flight_start is not None and flight_end is not None and flight_end > flight_start:
            lo = max(0, flight_start + 1)
            hi = min(len(data), flight_end)
            airborne[lo:hi] = True
            force_vertical[airborne] = 0.0
            power[airborne] = 0.0

        data["force_vertical"] = force_vertical
        data["power"] = power
        data["airborne"] = airborne

        # Calculate power metrics during propulsion.
        # Propulsion runs from the bottom of the countermovement to foot-off, so
        # it must end at the real take-off frame. Ending it at the CoM-baseline
        # crossing truncated the phase before peak power in many trials.
        takeoff_frame = jump_phase_results["takeoff_frame"]
        squat_frame = jump_phase_results["propulsion_start_frame"]
        propulsion_end_frame = (
            _as_int_or_none(jump_phase_results.get("takeoff_ref_frame")) or takeoff_frame
        )

        if propulsion_end_frame is not None and squat_frame is not None:
            propulsion_end_frame = min(propulsion_end_frame, len(power) - 1)
            propulsion_frames = range(squat_frame, propulsion_end_frame + 1)
            power_propulsion = power[propulsion_frames]
            # Max power restricted to propulsion phase only (not landing eccentric phase)
            max_power = np.max(power_propulsion) if len(power_propulsion) > 0 else 0
            # Calculate average power during propulsion phase
            avg_power_propulsion = np.mean(power_propulsion) if len(power_propulsion) > 0 else 0

            # Index of max power within propulsion phase, then global frame index
            idx_max_power = (
                squat_frame + np.argmax(power_propulsion)
                if len(power_propulsion) > 0
                else squat_frame
            )
            time_max_power = idx_max_power / fps

            # Instantaneous power at foot-off.
            #
            # `takeoff_frame` is only the frame where the CoM crosses its standing
            # baseline, far too early. But the marker-based foot-off frame is also
            # not exact: it is detected from a 2 cm marker-height threshold, so it
            # lands a few frames AFTER the athlete stopped pushing, where the CoM
            # is already decelerating and m*(a+g) is negative. Evaluating power
            # there returned a large negative "take-off power".
            #
            # Kinetic foot-off is when the vertical GRF reaches zero, so use the
            # last frame of the propulsion phase at which the modelled GRF is
            # still positive.
            marker_takeoff_frame = (
                _as_int_or_none(jump_phase_results.get("takeoff_ref_frame")) or takeoff_frame
            )
            power_takeoff_frame = min(marker_takeoff_frame, len(power) - 1)
            search_lo = max(0, squat_frame)
            positive_grf = np.flatnonzero(force_vertical[search_lo : power_takeoff_frame + 1] > 0)
            if len(positive_grf) > 0:
                power_takeoff_frame = search_lo + int(positive_grf[-1])
            power_takeoff = power[power_takeoff_frame] if power_takeoff_frame < len(power) else 0
            jump_phase_results["takeoff_frame_kinetic"] = int(power_takeoff_frame)
        else:
            max_power = 0
            avg_power_propulsion = 0
            idx_max_power = 0
            time_max_power = 0
            power_takeoff = 0

        # PODS extends the legacy pipeline after both raw takeoff candidates exist.
        # Keep one canonical dictionary for plots, scalar export and the event table.
        pods_events, pods_metrics, pods_frames = calculate_pods(
            data, jump_phase_results, mass, fps, phase_options
        )
        data = pd.concat([data, pods_frames], axis=1)

        # Calculate energies. Use QC-recommended height when CoM height is implausible.
        raw_jump_height = _as_float_or_none(jump_phase_results.get("height_cg_method_m")) or 0
        jump_height = _as_float_or_none(jump_phase_results.get("height_qc_recommended_m"))
        if jump_height is None:
            jump_height = raw_jump_height
        velocity_takeoff = calculate_velocity(jump_height) if jump_height else 0
        potential_energy = calculate_potential_energy(mass, jump_height) if jump_height else 0
        kinetic_energy = calculate_kinetic_energy(mass, velocity_takeoff)

        # Total mechanical energy of the jump.
        #
        # NOTE: potential_energy and kinetic_energy are NOT independent here.
        # velocity_takeoff is derived from the height as v = sqrt(2*g*h), so
        # KE_takeoff = 0.5*m*v^2 = m*g*h = PE_apex exactly. They are the same
        # energy measured at two instants (all kinetic at take-off, all potential
        # at the apex), so summing them double-counted it and doubled every
        # quantity derived from the sum.
        total_energy = potential_energy if potential_energy else 0.0

        # Net propulsion work also has to raise the CoM back up from the bottom of
        # the countermovement, so it exceeds m*g*h by m*g*squat_depth.
        squat_depth_m = _as_float_or_none(jump_phase_results.get("squat_depth_m")) or 0.0
        propulsion_work = total_energy + mass * 9.81 * squat_depth_m

        # Calculate average propulsion power
        propulsion_time = jump_phase_results.get("propulsion_time_s", 0)
        power_avg_propulsion = total_energy / propulsion_time if propulsion_time > 0 else 0
        power_avg_propulsion_work = propulsion_work / propulsion_time if propulsion_time > 0 else 0

        # Prepare comprehensive results
        results = {
            "mass_kg": mass,
            "fps": fps,
            "conversion_factor": round(conversion_factor, 6),
            "flight_time_s": (
                round(jump_phase_results.get("flight_time_qc_recommended_s", 0), 3)
                if jump_phase_results.get("flight_time_qc_recommended_s") is not None
                else None
            ),
            "flight_time_com_method_s": (
                round(jump_phase_results.get("flight_time_s", 0), 3)
                if jump_phase_results.get("flight_time_s") is not None
                else None
            ),
            "velocity_m/s": (round(velocity_takeoff, 3) if velocity_takeoff is not None else None),
            "potential_energy_J": (
                round(potential_energy, 3) if potential_energy is not None else None
            ),
            "kinetic_energy_J": (round(kinetic_energy, 3) if kinetic_energy is not None else None),
            "power_takeoff_W": (round(power_takeoff, 3) if power_takeoff is not None else None),
            "power_avg_propulsion_W": (
                round(power_avg_propulsion, 3) if power_avg_propulsion is not None else None
            ),
            "power_avg_propulsion_phase_W": (
                round(avg_power_propulsion, 3) if avg_power_propulsion is not None else None
            ),
            "max_power_W": round(max_power, 3) if max_power is not None else None,
            "frame_max_power": (int(idx_max_power) if idx_max_power is not None else None),
            "time_max_power_s": (round(time_max_power, 3) if time_max_power is not None else None),
            "propulsion_start_frame": (
                int(jump_phase_results.get("propulsion_start_frame"))
                if jump_phase_results.get("propulsion_start_frame") is not None
                else None
            ),
            "squat_frame": (
                int(jump_phase_results.get("propulsion_start_frame"))
                if jump_phase_results.get("propulsion_start_frame") is not None
                else None
            ),
            "takeoff_frame": (
                int(jump_phase_results.get("takeoff_frame_qc_recommended"))
                if jump_phase_results.get("takeoff_frame_qc_recommended") is not None
                else None
            ),
            "takeoff_frame_com_method": int(takeoff_frame) if takeoff_frame is not None else None,
            "max_height_frame": (
                int(jump_phase_results.get("max_height_frame"))
                if jump_phase_results.get("max_height_frame") is not None
                else None
            ),
            "landing_frame": (
                int(jump_phase_results.get("landing_frame_qc_recommended"))
                if jump_phase_results.get("landing_frame_qc_recommended") is not None
                else None
            ),
            "landing_frame_com_method": (
                int(jump_phase_results.get("landing_frame"))
                if jump_phase_results.get("landing_frame") is not None
                else None
            ),
            "propulsion_time_s": (
                round(propulsion_time, 3) if propulsion_time is not None else None
            ),
            "ascent_time_s": (
                round(jump_phase_results.get("ascent_time_s", 0), 3)
                if jump_phase_results.get("ascent_time_s") is not None
                else None
            ),
            "descent_time_s": (
                round(jump_phase_results.get("descent_time_s", 0), 3)
                if jump_phase_results.get("descent_time_s") is not None
                else None
            ),
            "squat_depth_m": (
                round(jump_phase_results.get("squat_depth_m", 0), 3)
                if jump_phase_results.get("squat_depth_m") is not None
                else None
            ),
            "height_cg_method_m": (
                round(jump_phase_results.get("height_cg_method_m", 0), 3)
                if jump_phase_results.get("height_cg_method_m") is not None
                else None
            ),
            "height_flight_time_method_m": (
                round(jump_phase_results.get("height_flight_time_method_m", 0), 3)
                if jump_phase_results.get("height_flight_time_method_m") is not None
                else None
            ),
            "height_left_foot_m": (
                round(jump_phase_results.get("height_left_foot_m", 0), 3)
                if jump_phase_results.get("height_left_foot_m") is not None
                else None
            ),
            "height_right_foot_m": (
                round(jump_phase_results.get("height_right_foot_m", 0), 3)
                if jump_phase_results.get("height_right_foot_m") is not None
                else None
            ),
            "height_avg_feet_m": (
                round(jump_phase_results.get("height_avg_feet_m", 0), 3)
                if jump_phase_results.get("height_avg_feet_m") is not None
                else None
            ),
            "left_takeoff_time_s": (
                round(jump_phase_results.get("left_takeoff_time_s", 0), 3)
                if jump_phase_results.get("left_takeoff_time_s") is not None
                else None
            ),
            "right_takeoff_time_s": (
                round(jump_phase_results.get("right_takeoff_time_s", 0), 3)
                if jump_phase_results.get("right_takeoff_time_s") is not None
                else None
            ),
            "left_landing_time_s": (
                round(jump_phase_results.get("left_landing_time_s", 0), 3)
                if jump_phase_results.get("left_landing_time_s") is not None
                else None
            ),
            "right_landing_time_s": (
                round(jump_phase_results.get("right_landing_time_s", 0), 3)
                if jump_phase_results.get("right_landing_time_s") is not None
                else None
            ),
            "height_used_for_power_m": round(jump_height, 3) if jump_height is not None else None,
        }
        results.update(height_qc_results)
        results.update(gravity_results)
        results.update(pods_metrics)
        for key in (
            "height_com_above_standing_m",
            "height_com_takeoff_ref_m",
            "com_y_at_takeoff_m",
            "takeoff_ref_frame",
            "takeoff_ref_source",
            "foot_off_frame",
            "com_baseline_up_frame",
            "com_baseline_down_frame",
            "com_above_baseline_time_s",
            "takeoff_frame_kinetic",
            "foot_event_refine",
            "foot_event_tolerance_m",
            "foot_event_source",
            "foot_off_frame_thr2cm",
            "left_takeoff_frame_thr2cm",
            "right_takeoff_frame_thr2cm",
            "left_landing_frame_thr2cm",
            "right_landing_frame_thr2cm",
            "left_takeoff_frame_keypoints",
            "right_takeoff_frame_keypoints",
            "left_landing_frame_keypoints",
            "right_landing_frame_keypoints",
        ):
            results[key] = jump_phase_results.get(key)

        # Scale / calibration provenance (also feeds the "Calibration" HTML panel).
        scale_meta = scale_info or {}
        results["scale_method"] = scale_method
        results["meters_per_pixel"] = _as_float_or_none(scale_meta.get("meters_per_pixel"))
        results["conversion_factor_m_per_unit"] = (
            float(conversion_factor) if scale_info is None else None
        )
        results["conversion_factor_unit"] = conversion_unit if scale_info is None else None
        results["shank_length_m"] = shank_length_real
        results["calibration_video"] = scale_meta.get("calibration_video")
        results["fit_residual_mm"] = _as_float_or_none(scale_meta.get("fit_residual_mm"))
        results["rod_angle_deg"] = _as_float_or_none(scale_meta.get("rod_angle_deg"))
        results["calibration_n_points"] = _as_int_or_none(scale_meta.get("n_points"))
        results["scale_source"] = scale_meta.get("source") if scale_info is not None else None
        results["scale_depth_model"] = scale_meta.get("depth_model")
        results["scale_focal_px"] = _as_float_or_none(scale_meta.get("focal_px"))
        results["scale_focal_source"] = scale_meta.get("focal_source")
        if metric_input:
            results["conversion_factor_m_per_unit"] = 1.0
            results["conversion_factor_unit"] = "m"
        results["com_model"] = com_model

        # Collect all relevant data for the database (complete CSV)
        db_row = {
            "file_name": base_name,
            "timestamp": timestamp,
            "mass_kg": mass,
            "fps": fps,
            "conversion_factor": conversion_factor,
            "shank_length_real_m": shank_length_real,
            "reference_cg_y": cg_y_ref,
            "reference_cg_x": cg_x_ref,
            "reference_feet_y": feet_baseline,
            # Frames of the CG phases
            "squat_frame": jump_phase_results.get("propulsion_start_frame"),
            "takeoff_frame": jump_phase_results.get("takeoff_frame"),
            "max_height_frame": jump_phase_results.get("max_height_frame"),
            "landing_frame": jump_phase_results.get("landing_frame"),
            # Times of the CG phases
            "squat_time_s": (
                jump_phase_results.get("propulsion_start_frame", 0) / fps
                if jump_phase_results.get("propulsion_start_frame") is not None
                else None
            ),
            "takeoff_time_s": (
                jump_phase_results.get("takeoff_frame", 0) / fps
                if jump_phase_results.get("takeoff_frame") is not None
                else None
            ),
            "max_height_time_s": (
                jump_phase_results.get("max_height_frame", 0) / fps
                if jump_phase_results.get("max_height_frame") is not None
                else None
            ),
            "landing_time_s": (
                jump_phase_results.get("landing_frame", 0) / fps
                if jump_phase_results.get("landing_frame") is not None
                else None
            ),
            # Frames and times of the feet
            "left_takeoff_frame": jump_phase_results.get("left_takeoff_frame"),
            "right_takeoff_frame": jump_phase_results.get("right_takeoff_frame"),
            "left_landing_frame": jump_phase_results.get("left_landing_frame"),
            "right_landing_frame": jump_phase_results.get("right_landing_frame"),
            "left_takeoff_time_s": jump_phase_results.get("left_takeoff_time_s"),
            "right_takeoff_time_s": jump_phase_results.get("right_takeoff_time_s"),
            "left_landing_time_s": jump_phase_results.get("left_landing_time_s"),
            "right_landing_time_s": jump_phase_results.get("right_landing_time_s"),
            # Bilateral differences
            "bilateral_takeoff_diff_s": (
                abs(
                    jump_phase_results.get("left_takeoff_time_s", 0)
                    - jump_phase_results.get("right_takeoff_time_s", 0)
                )
                if jump_phase_results.get("left_takeoff_time_s")
                and jump_phase_results.get("right_takeoff_time_s")
                else None
            ),
            "bilateral_landing_diff_s": (
                abs(
                    jump_phase_results.get("left_landing_time_s", 0)
                    - jump_phase_results.get("right_landing_time_s", 0)
                )
                if jump_phase_results.get("left_landing_time_s")
                and jump_phase_results.get("right_landing_time_s")
                else None
            ),
            "bilateral_height_diff_m": (
                abs(
                    jump_phase_results.get("height_left_foot_m", 0)
                    - jump_phase_results.get("height_right_foot_m", 0)
                )
                if jump_phase_results.get("height_left_foot_m")
                and jump_phase_results.get("height_right_foot_m")
                else None
            ),
            # Heights by different methods
            "height_cg_method_m": jump_phase_results.get("height_cg_method_m"),
            "height_flight_time_method_m": jump_phase_results.get("height_flight_time_method_m"),
            "height_left_foot_m": jump_phase_results.get("height_left_foot_m"),
            "height_right_foot_m": jump_phase_results.get("height_right_foot_m"),
            "height_avg_feet_m": jump_phase_results.get("height_avg_feet_m"),
            "squat_depth_m": jump_phase_results.get("squat_depth_m"),
            # Times of phases
            "flight_time_s": jump_phase_results.get("flight_time_s"),
            "propulsion_time_s": jump_phase_results.get("propulsion_time_s"),
            "ascent_time_s": jump_phase_results.get("ascent_time_s"),
            "descent_time_s": jump_phase_results.get("descent_time_s"),
            # Kinematics
            "velocity_takeoff_m/s": velocity_takeoff,
            # Energies
            "potential_energy_J": potential_energy,
            "kinetic_energy_J": kinetic_energy,
            # Total mechanical energy = m*g*h. PE_apex and KE_takeoff are the same
            # energy at two instants, so they must not be added together.
            "total_energy_J": total_energy,
            "propulsion_work_J": propulsion_work,
            "power_avg_propulsion_work_W": power_avg_propulsion_work,
            # Powers
            "power_takeoff_W": power_takeoff,
            "power_avg_propulsion_W": power_avg_propulsion,
            "max_power_W": max_power,
            "frame_max_power": idx_max_power,
            "time_max_power_s": time_max_power,
            # Specific powers (per kg)
            "power_takeoff_W_per_kg": power_takeoff / mass if power_takeoff else None,
            "power_avg_propulsion_W_per_kg": (
                power_avg_propulsion / mass if power_avg_propulsion else None
            ),
            "max_power_W_per_kg": max_power / mass if max_power else None,
        }

        # Generate plots
        plot_files = [
            plot_pods_diagnostic(
                data, pods_events, fps, Path(output_dir) / f"{base_name}_cmj_pods_{timestamp}.png"
            )
        ]

        # 1. Generate diagnostic plot
        diagnostic_plot = generate_normalized_diagnostic_plot(
            data,
            jump_phase_results.get("takeoff_frame"),
            jump_phase_results.get("landing_frame"),
            jump_phase_results.get("max_height_frame"),
            jump_phase_results.get("propulsion_start_frame"),
            fps,
            output_dir,
            base_name,
            jump_phase_results=jump_phase_results,
        )
        plot_files.append(diagnostic_plot)

        # 2. Generate jump phases analysis plot
        phases_plot = plot_jump_phases_analysis(
            data,
            takeoff_frame,
            jump_phase_results.get("max_height_frame"),
            jump_phase_results.get("landing_frame"),
            fps,
            output_dir,
            base_name,
            squat_frame=jump_phase_results.get("propulsion_start_frame"),
        )
        plot_files.append(phases_plot)

        # 3. Generate CG and feet positions analysis plot
        cg_feet_plot = plot_jump_cg_feet_analysis(
            data,
            takeoff_frame,
            jump_phase_results.get("max_height_frame"),
            jump_phase_results.get("landing_frame"),
            fps,
            output_dir,
            base_name,
        )
        plot_files.append(cg_feet_plot)

        # 4. Generate other jump plots (power curves, etc.)
        other_plot_files = generate_jump_plots(data, results, output_dir, base_name)
        plot_files.extend(other_plot_files)

        # 5. Generate compact animated GIF over the jump cycle (key frames + intermediates)
        generate_jump_animation_gif(
            data,
            jump_phase_results,
            output_dir,
            base_name,
            frames_between=3,
            figsize=(5, 5),
        )

        # Save calibrated data
        orig_cols = list(data.columns)
        rel_cols = [c for c in data.columns if c.endswith("_rel")]
        norm_cols = [c for c in data.columns if "normalized" in c]
        metadata_cols = [
            "mass_kg",
            "fps",
            "reference_cg_y",
            "reference_cg_x",
            "reference_feet_y",
        ]

        final_cols = []
        for col in orig_cols:
            if col.endswith(("_x", "_y", "_z")):
                metr = (
                    f"{col[:-2]}_x_m"
                    if col.endswith("_x")
                    else f"{col[:-2]}_y_m"
                    if col.endswith("_y")
                    else f"{col[:-2]}_z_m"
                )
                if metr in data.columns:
                    final_cols.append(metr)
            else:
                if col in data.columns:
                    final_cols.append(col)

        final_cols += rel_cols + norm_cols + metadata_cols

        cg_columns = ["cg_x_normalized", "cg_y_normalized"]
        for col in cg_columns:
            if col in data.columns and col not in final_cols:
                final_cols.append(col)

        # Add power and kinematic columns
        kinematic_cols = ["cg_vy", "cg_ay", "force_vertical", "power"]
        for col in kinematic_cols:
            if col in data.columns and col not in final_cols:
                final_cols.append(col)

        calibrated_data = data[list(dict.fromkeys(final_cols))].copy()
        output_calibrated_file = os.path.join(output_dir, f"{base_name}_calibrated_{timestamp}.csv")
        calibrated_data.to_csv(output_calibrated_file, index=False, float_format="%.6f")
        print(f"Calibrated data saved: {output_calibrated_file}")

        # Generate stick figures.
        # Pass the phase frames from the analysis: both plotting helpers used to
        # re-detect the phases themselves with a cruder, unsmoothed rule, so the
        # figures were annotated with frames that did not match the numbers in the
        # results CSV and the HTML report.
        phase_frames_for_plots = [
            0,
            jump_phase_results.get("propulsion_start_frame"),
            jump_phase_results.get("takeoff_ref_frame") or jump_phase_results.get("takeoff_frame"),
            jump_phase_results.get("max_height_frame"),
            jump_phase_results.get("landing_frame_foot_contact")
            or jump_phase_results.get("landing_frame"),
        ]
        if any(f is None for f in phase_frames_for_plots):
            phase_frames_for_plots = None
        else:
            phase_frames_for_plots = [int(f) for f in phase_frames_for_plots]

        stickfig_phases_file = os.path.join(
            output_dir, f"{base_name}_stickfigures_phases_{timestamp}.png"
        )
        plot_jump_stickfigures_subplot(
            output_calibrated_file, stickfig_phases_file, frames_plot=phase_frames_for_plots
        )
        plot_files.append(stickfig_phases_file)

        stickfig_output_file = os.path.join(
            output_dir, f"{base_name}_stickfigures_cg_{timestamp}.png"
        )
        plot_jump_stickfigures_with_cg(
            output_calibrated_file, stickfig_output_file, frames_plot=phase_frames_for_plots
        )
        plot_files.append(stickfig_output_file)

        # Calculate Kinematics (after processing and calibration)
        # Note: data should have '_m' columns by now if calibration succeeded
        kinematic_results = calculate_kinematics(data, results)
        results.update(kinematic_results)

        # Free-fall calibration check plot (before the HTML report so it is embedded)
        freefall_plot = plot_freefall_check(data, results, output_dir, base_name)
        if freefall_plot:
            plot_files.append(freefall_plot)

        # Generate valgus plots (before HTML report so they're included)
        valgus_plot = plot_valgus_ratio(data, results, output_dir, base_name)
        if valgus_plot:
            plot_files.append(valgus_plot)

        valgus_event_plots = plot_valgus_event(data, results, output_dir, base_name)
        if valgus_event_plots:
            plot_files.extend(valgus_event_plots)

        # Generate FPPA time series plot
        fppa_time_series_plot = plot_fppa_time_series(data, results, output_dir, base_name)
        if fppa_time_series_plot:
            plot_files.append(fppa_time_series_plot)

        # Generate HTML report
        report_path = generate_html_report(data, results, plot_files, output_dir, base_name)

        # Save combined results CSV (scalars only; time series go to a separate file)
        _SERIES_KEYS = (
            "valgus_ratio_series",
            "fppa_left_series",
            "fppa_right_series",
            "knee_sep_series",
            "ankle_sep_series",
        )
        combined_row = {**db_row}
        for k in results:
            if k not in combined_row:
                combined_row[k] = results[k]
        # Remove time-series keys so they are not written to the main CSV
        for k in _SERIES_KEYS:
            combined_row.pop(k, None)
        output_results_file = os.path.join(output_dir, f"{base_name}_jump_results_{timestamp}.csv")
        pd.DataFrame([combined_row]).to_csv(output_results_file, index=False, float_format="%.6f")
        print(f"Jump results (scalars) saved at: {_display_path(output_results_file)}")

        # Save time series in a separate CSV: one row per frame, columns = series names (same layout as calibrated CSV)
        _SERIES_COLUMNS = [
            "valgus_ratio_series",
            "fppa_left_series",
            "fppa_right_series",
            "knee_sep_series",
            "ankle_sep_series",
        ]
        series_arrays = {}
        for key in _SERIES_COLUMNS:
            vals = results.get(key)
            if vals is not None and isinstance(vals, (list, np.ndarray)) and len(vals) > 0:
                series_arrays[key] = np.asarray(vals, dtype=float)
        if series_arrays:
            max_len = max(len(arr) for arr in series_arrays.values())
            ts_data = {"frame_index": np.arange(max_len)}
            for key in _SERIES_COLUMNS:
                arr = series_arrays.get(key)
                if arr is not None:
                    pad = np.full(max_len, np.nan, dtype=float)
                    pad[: len(arr)] = arr
                    ts_data[key] = pad
                else:
                    ts_data[key] = np.full(max_len, np.nan, dtype=float)
            ts_df = pd.DataFrame(ts_data)
            output_ts_file = os.path.join(
                output_dir, f"{base_name}_jump_timeseries_{timestamp}.csv"
            )
            ts_df.to_csv(output_ts_file, index=False, float_format="%.6f")
            print(f"Jump time series (one row per frame) saved at: {_display_path(output_ts_file)}")
        print(f"Calibrated data (in meters) saved at: {_display_path(output_calibrated_file)}")
        print(f"Jump analysis plots saved in: {_display_path(output_dir)}")
        print(f"HTML report generated: {_display_path(report_path)}")

        # Print diagnostic information
        print("Diagnostic info:")
        print(f"  Reference CG position: {cg_y_ref:.3f} m")
        print(f"  Jump height (CG method): {jump_phase_results.get('height_cg_method_m', 0):.3f} m")
        print(
            f"  Jump height (QC recommended): {jump_phase_results.get('height_qc_recommended_m', 0):.3f} m "
            f"[{jump_phase_results.get('height_qc_status', 'N/A')}]"
        )
        if jump_phase_results.get("height_qc_correction_applied"):
            print(f"  Height QC correction: {jump_phase_results.get('height_qc_note')}")
        print(f"  Flight time: {jump_phase_results.get('flight_time_s', 0):.3f} s")
        print(f"  Max power: {max_power:.1f} W")
        print(
            f">> vaila/jump: PODS phases={pods_metrics['cmj_phase_qc_status']}, "
            f"takeoff={pods_metrics['takeoff_source']}, mRSI={pods_metrics['mrsi_AU']:.3f} "
            f"({pods_metrics['mrsi_qc_status']}), kinetics={pods_metrics['kinetic_metrics_qc_status']}"
        )

        return True

    except Exception as e:
        print(f"Error processing {input_file} (MediaPipe): {str(e)}")
        import traceback

        traceback.print_exc()
        return False


def process_all_mediapipe_files(target_dir):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(target_dir, f"vaila_mediapipejump_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)

    csv_files = [os.path.join(target_dir, f) for f in os.listdir(target_dir) if f.endswith(".csv")]

    for input_file in csv_files:
        print(f"Processing MediaPipe file: {_display_path(input_file)}")
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        per_file_dir = os.path.join(output_dir, base_name)
        os.makedirs(per_file_dir, exist_ok=True)
        process_mediapipe_data(input_file, per_file_dir)
    print("All MediaPipe files have been processed successfully.")


# =============================================================================
# Team batch (walk subdirectories, one TOML per data folder, team-level report)
# =============================================================================

# Output-file suffixes produced by vailá that must never be re-analyzed as input
_VAILA_OUTPUT_CSV_SUFFIXES = (
    "_calibrated_",
    "_jump_results_",
    "_jump_timeseries_",
    "_vjump_",
)
# Names of vailá output directories to skip while walking the tree
_VAILA_OUTPUT_DIR_PREFIXES = (
    "vaila_team_jump_",
    "vaila_mediapipejump_",
    "vaila_verticaljump_",
    "mediapipe_",
)

# Metrics highlighted in the team report (column -> human label)
_TEAM_METRICS = {
    **PODS_TEAM_METRICS,
    "height_qc_recommended_m": "Recommended jump height [m]",
    "height_cg_method_m": "Jump height (CG raw) [m]",
    "flight_time_s": "Flight time [s]",
    "flight_time_com_method_s": "Flight time (CoM raw) [s]",
    "flight_time_foot_contact_s": "Flight time (foot contact) [s]",
    "height_qc_discrepancy_m": "CoM vs foot height difference [m]",
    "velocity_takeoff_m/s": "Takeoff velocity [m/s]",
    "max_power_W": "Peak power [W]",
    "max_power_W_per_kg": "Peak power [W/kg]",
    "power_avg_propulsion_W": "Avg propulsion power [W]",
    "squat_depth_m": "Countermovement depth [m]",
    "bilateral_height_diff_m": "Bilateral height asymmetry [m]",
    "mass_kg": "Mass [kg]",
}


def _looks_like_vaila_output_csv(path: Path) -> bool:
    """True when a CSV looks like a vailá result file rather than raw input."""
    name = path.name
    return any(s in name for s in _VAILA_OUTPUT_CSV_SUFFIXES)


def _iter_jump_data_dirs(main_dir: Path) -> list[Path]:
    """Return data folders under main_dir that hold a config TOML + raw CSV(s).

    A data folder is any directory containing ``vaila_and_jump_config.toml`` and
    at least one non-output ``.csv``. vailá output directories are skipped.
    """
    found: list[Path] = []
    main_dir = Path(main_dir)
    for root, dirs, files in os.walk(main_dir):
        # Prune vailá output directories in-place so os.walk does not descend
        dirs[:] = [d for d in dirs if not d.startswith(_VAILA_OUTPUT_DIR_PREFIXES)]
        if "vaila_and_jump_config.toml" not in files:
            continue
        root_path = Path(root)
        csvs = [
            root_path / f
            for f in files
            if f.lower().endswith(".csv") and not _looks_like_vaila_output_csv(root_path / f)
        ]
        if csvs:
            found.append(root_path)
    return sorted(found)


def _read_latest_results_row(out_dir: Path) -> dict | None:
    """Read the scalar ``*_jump_results_*.csv`` produced for one jump."""
    matches = sorted(Path(out_dir).glob("*_jump_results_*.csv"))
    if not matches:
        return None
    latest = matches[-1]
    try:
        df = pd.read_csv(latest)
        if df.empty:
            return None
        return df.iloc[0].to_dict()
    except Exception as e:
        print(f"Warning: could not read results from {latest}: {e}")
        return None


def process_team_batch(main_dir, output_parent=None):
    """Batch-process every athlete folder under ``main_dir`` and build a team report.

    Each athlete folder must contain ``vaila_and_jump_config.toml`` (with its own
    [jump_context]) and one or more MediaPipe CSV files. Per-jump artifacts are
    written under ``vaila_team_jump_<timestamp>/<athlete>/<file>/`` and a
    consolidated team report (CSV + summary + HTML) is saved at the root of the
    batch output directory.

    Returns the path to the HTML team report, or None when nothing was processed.
    """
    global _JUMP_CONTEXT

    main_dir = Path(main_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parent = Path(output_parent) if output_parent else main_dir
    batch_out = parent / f"vaila_team_jump_{timestamp}"
    batch_out.mkdir(parents=True, exist_ok=True)

    data_dirs = _iter_jump_data_dirs(main_dir)
    if not data_dirs:
        print(
            "No data folders found. Each athlete folder needs a "
            "'vaila_and_jump_config.toml' plus at least one MediaPipe CSV."
        )
        return None

    print(f"Found {len(data_dirs)} data folder(s) under {_display_path(main_dir)}")

    team_rows: list[dict] = []
    saved_context = _JUMP_CONTEXT
    try:
        for data_dir in data_dirs:
            toml_path = data_dir / "vaila_and_jump_config.toml"
            ctx = _load_jump_context_from_file(toml_path)
            if ctx is None:
                print(
                    f"Skipping {_display_path(data_dir)}: invalid [jump_context] in {toml_path.name}."
                )
                continue
            athlete = data_dir.name
            csv_files = sorted(
                p for p in data_dir.glob("*.csv") if not _looks_like_vaila_output_csv(p)
            )
            for csv_file in csv_files:
                # Force this folder's context so process_mediapipe_data never prompts
                _JUMP_CONTEXT = dict(ctx)
                out_dir = batch_out / athlete / csv_file.stem
                out_dir.mkdir(parents=True, exist_ok=True)
                print(f"Processing {athlete} / {csv_file.name} ...")
                ok = process_mediapipe_data(str(csv_file), str(out_dir))
                if not ok:
                    print(f"  Failed to process {csv_file}")
                    continue
                row = _read_latest_results_row(out_dir)
                if row is None:
                    print(f"  No results row produced for {csv_file}")
                    continue
                team_rows.append(
                    {
                        "athlete": athlete,
                        "trial": csv_file.stem,
                        "data_dir": _display_path(data_dir),
                        **row,
                    }
                )
    finally:
        _JUMP_CONTEXT = saved_context

    if not team_rows:
        print("No jumps were successfully processed; team report not generated.")
        return None

    report_path = generate_team_report(team_rows, batch_out, timestamp)
    print(f"Processed {len(team_rows)} jump(s) across {len(data_dirs)} folder(s).")
    print(f"Team report: {_display_path(report_path)}")
    return report_path


def _team_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics (n, mean, std, min, median, max) per team metric."""
    rows = []
    for col, label in _TEAM_METRICS.items():
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue
        rows.append(
            {
                "metric": label,
                "n": int(series.count()),
                "mean": round(float(series.mean()), 3),
                "std": round(float(series.std(ddof=0)), 3),
                "min": round(float(series.min()), 3),
                "median": round(float(series.median()), 3),
                "max": round(float(series.max()), 3),
            }
        )
    return pd.DataFrame(rows)


def _team_bar_plot(df: pd.DataFrame, metric: str, label: str, output_path: Path) -> str | None:
    """Horizontal bar chart of one metric per athlete/trial; returns PNG path."""
    if metric not in df.columns:
        return None
    values = pd.to_numeric(df[metric], errors="coerce")
    mask = values.notna()
    if not mask.any():
        return None
    sub = df.loc[mask].copy()
    sub["_val"] = values[mask]
    sub = sub.sort_values("_val", ascending=True)
    labels = [f"{a} | {t}" for a, t in zip(sub["athlete"], sub["trial"], strict=False)]

    fig_h = max(2.5, 0.45 * len(sub) + 1.2)
    fig, ax = plt.subplots(figsize=(9, fig_h))
    bars = ax.barh(labels, sub["_val"], color="#3498db", edgecolor="#2c3e50")
    mean_val = float(sub["_val"].mean())
    ax.axvline(
        mean_val, color="#e74c3c", linestyle="--", linewidth=1.5, label=f"mean = {mean_val:.3f}"
    )
    ax.set_xlabel(label)
    ax.set_title(label)
    ax.legend(loc="lower right", fontsize=8)
    for bar, val in zip(bars, sub["_val"], strict=False):
        ax.text(
            bar.get_width(),
            bar.get_y() + bar.get_height() / 2,
            f" {val:.3f}",
            va="center",
            ha="left",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return str(output_path)


def _series_zscore(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    mean = values.mean(skipna=True)
    std = values.std(skipna=True, ddof=0)
    if pd.isna(std) or std == 0:
        return pd.Series(0.0, index=series.index).where(values.notna())
    return (values - mean) / std


def _team_quality_table(df: pd.DataFrame) -> pd.DataFrame:
    table = df.copy()
    metrics = [
        ("height_qc_recommended_m", "height_zscore"),
        ("flight_time_s", "flight_time_zscore"),
        ("max_power_W_per_kg", "power_zscore"),
    ]
    score_parts = []
    for metric, z_col in metrics:
        if metric in table.columns:
            table[z_col] = _series_zscore(table[metric])
            score_parts.append(table[z_col])
    # PODS descriptors do not enter the legacy composite or imply higher is better.
    for metric in PODS_TEAM_METRICS:
        if metric in table:
            table[f"{metric}_zscore"] = _series_zscore(table[metric])
    if score_parts:
        table["jump_composite_zscore"] = pd.concat(score_parts, axis=1).mean(axis=1)
    else:
        table["jump_composite_zscore"] = 0.0

    correction = table.get("height_qc_correction_applied", False)
    correction_mask = pd.Series(correction, index=table.index).fillna(False).astype(bool)
    discrepancy = pd.to_numeric(table.get("height_qc_discrepancy_m", np.nan), errors="coerce")
    status = table.get("height_qc_status", "")
    status_text = pd.Series(status, index=table.index).astype(str)
    table["team_qc_flag"] = "ok"
    table.loc[correction_mask, "team_qc_flag"] = "corrected_by_feet"
    table.loc[
        (table["team_qc_flag"] == "ok")
        & (
            discrepancy.ge(CMJ_HEIGHT_DISCREPANCY_THRESHOLD_M)
            | status_text.isin(["manual_review", "probable_error", "calibration_error"])
        ),
        "team_qc_flag",
    ] = "review"
    table = table.sort_values("jump_composite_zscore", ascending=False).reset_index(drop=True)
    table.index += 1
    return table


def _team_zscore_html_table(quality_df: pd.DataFrame) -> str:
    def z_color(z: object) -> tuple[str, str]:
        val = _as_float_or_none(z)
        if val is None:
            return "#ffffff", "#111111"
        if val > 1.5:
            return "#1e8449", "#ffffff"
        if val > 0.5:
            return "#27ae60", "#ffffff"
        if val > -0.5:
            return "#f9e79f", "#111111"
        if val > -1.5:
            return "#e67e22", "#111111"
        return "#922b21", "#ffffff"

    cols = [
        ("athlete", "Athlete"),
        ("trial", "Trial"),
        ("height_qc_recommended_m", "Height [m]"),
        ("height_zscore", "Height Z"),
        ("flight_time_s", "Flight [s]"),
        ("flight_time_zscore", "Flight Z"),
        ("max_power_W_per_kg", "Power [W/kg]"),
        ("power_zscore", "Power Z"),
        ("jump_composite_zscore", "Composite Z"),
        ("team_qc_flag", "QC"),
    ]
    cols += [(f"{key}_zscore", f"{label} Z") for key, label in PODS_TEAM_METRICS.items()]
    cols = [(c, label) for c, label in cols if c in quality_df.columns]
    html = '<table class="zscore-table"><thead><tr><th>#</th>'
    html += "".join(f"<th>{label}</th>" for _, label in cols)
    html += "</tr></thead><tbody>"
    for idx, row in quality_df.iterrows():
        flag = str(row.get("team_qc_flag", "ok"))
        row_class = (
            "qc-corrected"
            if flag == "corrected_by_feet"
            else "qc-review"
            if flag == "review"
            else ""
        )
        html += f'<tr class="{row_class}"><td><strong>{idx}</strong></td>'
        for col, _label in cols:
            val = row.get(col)
            if col.endswith("_zscore"):
                bg, fg = z_color(val)
                if col in {f"{key}_zscore" for key in PODS_TEAM_METRICS}:
                    bg, fg = "#eef3f8", "#111111"
                text = "" if pd.isna(val) else f"{float(val):+.2f}"
                html += f'<td style="background:{bg};color:{fg};font-weight:700;">{text}</td>'
            elif isinstance(val, (int, float)) and pd.notna(val):
                html += f"<td>{val:.3f}</td>"
            else:
                html += f"<td>{'' if pd.isna(val) else val}</td>"
        html += "</tr>"
    html += "</tbody></table>"
    return html


def _team_beeswarm_plot(df: pd.DataFrame, output_path: Path) -> str | None:
    required = {"height_qc_recommended_m", "athlete", "trial"}
    if not required.issubset(df.columns):
        return None
    sub = df.copy()
    sub["_height"] = pd.to_numeric(sub["height_qc_recommended_m"], errors="coerce")
    sub = sub.dropna(subset=["_height"])
    if sub.empty:
        return None
    sub["_z"] = _series_zscore(sub["_height"])
    sub["_x"] = 1.0
    if len(sub) > 1:
        sub["_x"] += np.linspace(-0.18, 0.18, len(sub))
    correction_mask = (
        pd.Series(sub.get("height_qc_correction_applied", False), index=sub.index)
        .fillna(False)
        .astype(bool)
    )
    colors = np.where(
        correction_mask,
        "#e67e22",
        np.where(sub["_z"].abs() >= 1.5, "#c0392b", "#2980b9"),
    )

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(sub["_x"], sub["_height"], s=90, c=colors, edgecolor="#2c3e50", alpha=0.9)
    mean_val = float(sub["_height"].mean())
    std_val = float(sub["_height"].std(ddof=0)) if len(sub) > 1 else 0.0
    ax.axhline(
        mean_val, color="#2c3e50", linestyle="-", linewidth=1.5, label=f"mean {mean_val:.3f} m"
    )
    if std_val > 0:
        ax.axhspan(
            mean_val - std_val, mean_val + std_val, color="#27ae60", alpha=0.12, label="±1 SD"
        )
        ax.axhspan(mean_val + std_val, mean_val + 2 * std_val, color="#f1c40f", alpha=0.10)
        ax.axhspan(mean_val - 2 * std_val, mean_val - std_val, color="#f1c40f", alpha=0.10)
    for _, row in sub.iterrows():
        ax.annotate(
            str(row["athlete"]),
            (row["_x"], row["_height"]),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=8,
        )
    ax.set_xlim(0.55, 1.45)
    ax.set_xticks([])
    ax.set_ylabel("Recommended jump height [m]")
    ax.set_title("Team Height Distribution with QC Highlights")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(output_path)


def _team_heatmap_plot(quality_df: pd.DataFrame, output_path: Path) -> str | None:
    z_cols = [
        c
        for c in ["height_zscore", "flight_time_zscore", "power_zscore", "jump_composite_zscore"]
        if c in quality_df.columns
    ]
    if not z_cols:
        return None
    matrix = quality_df[z_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    if matrix.empty:
        return None
    labels = [f"{r['athlete']} | {r['trial']}" for _, r in quality_df.iterrows()]
    fig_h = max(3.5, 0.42 * len(matrix) + 1.4)
    fig, ax = plt.subplots(figsize=(9, fig_h))
    im = ax.imshow(matrix.to_numpy(dtype=float), aspect="auto", cmap="RdYlGn", vmin=-2, vmax=2)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xticks(np.arange(len(z_cols)))
    ax.set_xticklabels(
        [c.replace("_zscore", " Z").replace("jump_composite", "composite") for c in z_cols],
        rotation=25,
        ha="right",
    )
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix.iat[i, j]:+.1f}", ha="center", va="center", fontsize=8)
    ax.set_title("Team Jump Z-score Matrix")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Z-score")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(output_path)


def _img_to_base64(path: str | Path) -> str:
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except Exception:
        return ""


def generate_team_report(team_rows: list[dict], output_dir: Path, timestamp: str) -> str:
    """Build the consolidated team report (CSV + summary CSV + HTML with plots).

    Returns the path to the generated HTML report.
    """
    output_dir = Path(output_dir)
    df = pd.DataFrame(team_rows)
    correction_mask = (
        pd.Series(df.get("height_qc_correction_applied", False), index=df.index)
        .fillna(False)
        .astype(bool)
    )
    discrepancy = pd.to_numeric(df.get("height_qc_discrepancy_m", np.nan), errors="coerce")
    status_text = pd.Series(df.get("height_qc_status", ""), index=df.index).astype(str)
    df["team_qc_flag"] = "ok"
    df.loc[correction_mask, "team_qc_flag"] = "corrected_by_feet"
    df.loc[
        (df["team_qc_flag"] == "ok")
        & (
            discrepancy.ge(CMJ_HEIGHT_DISCREPANCY_THRESHOLD_M)
            | status_text.isin(["manual_review", "probable_error", "calibration_error"])
        ),
        "team_qc_flag",
    ] = "review"

    # 1) Full consolidated table (one row per processed jump)
    team_csv = output_dir / f"team_jump_results_{timestamp}.csv"
    df.to_csv(team_csv, index=False, float_format="%.6f")
    print(f"Team results CSV: {_display_path(team_csv)}")

    # 2) Descriptive summary across the whole team
    summary_df = _team_summary_table(df)
    summary_csv = output_dir / f"team_jump_summary_{timestamp}.csv"
    summary_df.to_csv(summary_csv, index=False, float_format="%.6f")
    print(f"Team summary CSV: {_display_path(summary_csv)}")

    quality_df = _team_quality_table(df)
    quality_csv = output_dir / f"team_jump_quality_zscores_{timestamp}.csv"
    quality_df.to_csv(quality_csv, index=True, index_label="rank", float_format="%.6f")
    print(f"Team quality/z-score CSV: {_display_path(quality_csv)}")

    # 3) Bar charts for the most relevant metrics
    plots_dir = output_dir / "team_plots"
    plots_dir.mkdir(exist_ok=True)
    plot_specs = [
        *[
            (key, label)
            for key, label in PODS_TEAM_METRICS.items()
            if key != "jump_momentum_selected_kg_m_s"
        ],
        ("height_qc_recommended_m", "Recommended jump height [m]"),
        ("height_cg_method_m", "Jump height (CG raw) [m]"),
        ("max_power_W_per_kg", "Peak power [W/kg]"),
        ("flight_time_s", "Flight time [s]"),
        ("flight_time_com_method_s", "Flight time (CoM raw) [s]"),
        ("velocity_takeoff_m/s", "Takeoff velocity [m/s]"),
    ]
    plot_files = []
    for metric, label in plot_specs:
        png = plots_dir / f"team_{metric.replace('/', '_per_')}_{timestamp}.png"
        made = _team_bar_plot(df, metric, label, png)
        if made:
            plot_files.append((label, made))

    beeswarm = _team_beeswarm_plot(df, plots_dir / f"team_height_beeswarm_qc_{timestamp}.png")
    if beeswarm:
        plot_files.insert(0, ("Height distribution with QC", beeswarm))
    heatmap = _team_heatmap_plot(quality_df, plots_dir / f"team_jump_zscore_matrix_{timestamp}.png")
    if heatmap:
        plot_files.insert(1 if beeswarm else 0, ("Team Z-score matrix", heatmap))

    # 4) HTML report
    report_path = output_dir / f"team_jump_report_{timestamp}.html"
    _write_team_html(df, summary_df, quality_df, plot_files, report_path, timestamp)
    return str(report_path)


def _write_team_html(
    df: pd.DataFrame,
    summary_df: pd.DataFrame,
    quality_df: pd.DataFrame,
    plot_files: list[tuple[str, str]],
    report_path: Path,
    timestamp: str,
) -> None:
    logo_b64 = ""
    try:
        logo_path = Path(__file__).resolve().parent.parent / "docs" / "images" / "vaila.png"
        if logo_path.exists():
            logo_b64 = _img_to_base64(logo_path)
    except Exception:
        pass

    n_athletes = df["athlete"].nunique() if "athlete" in df.columns else 0
    n_jumps = len(df)
    corrected_count = (
        int(
            pd.Series(df.get("height_qc_correction_applied", False))
            .fillna(False)
            .astype(bool)
            .sum()
        )
        if n_jumps
        else 0
    )
    review_count = int((quality_df.get("team_qc_flag", pd.Series(dtype=str)) == "review").sum())

    # Ranking tables (best to worst)
    def ranking_html(metric: str, label: str, ascending: bool = False) -> str:
        if metric not in df.columns:
            return ""
        sub = df.copy()
        sub[metric] = pd.to_numeric(sub[metric], errors="coerce")
        sub = sub.dropna(subset=[metric]).sort_values(metric, ascending=ascending)
        if sub.empty:
            return ""
        rows = "".join(
            f"<tr><td>{i + 1}</td><td>{r['athlete']}</td><td>{r['trial']}</td>"
            f"<td>{r[metric]:.3f}</td></tr>"
            for i, (_, r) in enumerate(sub.iterrows())
        )
        return (
            f"<h3>{label}</h3><table><tr><th>#</th><th>Athlete</th>"
            f"<th>Trial</th><th>{label}</th></tr>{rows}</table>"
        )

    summary_rows = "".join(
        "<tr>"
        f"<td>{r['metric']}</td><td>{int(r['n'])}</td><td>{r['mean']:.3f}</td>"
        f"<td>{r['std']:.3f}</td><td>{r['min']:.3f}</td><td>{r['median']:.3f}</td>"
        f"<td>{r['max']:.3f}</td></tr>"
        for _, r in summary_df.iterrows()
    )
    summary_table = (
        "<table><tr><th>Metric</th><th>n</th><th>Mean</th><th>SD</th>"
        "<th>Min</th><th>Median</th><th>Max</th></tr>"
        f"{summary_rows}</table>"
        if not summary_df.empty
        else "<p>No numeric metrics available.</p>"
    )

    plots_html = "".join(
        f'<div class="img-container"><h3>{label}</h3>'
        f'<img src="data:image/png;base64,{_img_to_base64(path)}" alt="{label}"></div>'
        for label, path in plot_files
    )

    logo_html = (
        f'<img src="data:image/png;base64,{logo_b64}" alt="vailá" style="height:60px;">'
        if logo_b64
        else "<h2 style='margin:0;'>vailá</h2>"
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>vailá - Team Jump Report</title>
<style>
  body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; line-height: 1.6;
         max-width: 1200px; margin: 0 auto; padding: 20px; color: #333; background: #fcfcfc; }}
  h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
  h2 {{ color: #2980b9; margin-top: 40px; border-bottom: 1px solid #eee; padding-bottom: 5px; }}
  h3 {{ color: #34495e; margin-top: 25px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 20px 0;
           box-shadow: 0 1px 3px rgba(0,0,0,0.1); background: #fff; }}
  th, td {{ border: 1px solid #e0e0e0; padding: 8px 12px; text-align: left; }}
  th {{ background: #f8f9fa; font-weight: 600; color: #2c3e50; }}
  tr:nth-child(even) {{ background: #f9f9f9; }}
  tr:hover {{ background: #f1f1f1; }}
  .header {{ display: flex; align-items: center; gap: 20px; }}
  .meta {{ background: #e8f5e9; border-left: 5px solid #4caf50; padding: 15px;
           margin: 20px 0; border-radius: 0 4px 4px 0; }}
  .img-container {{ text-align: center; margin: 30px 0; background: #fff; padding: 10px;
                    border-radius: 4px; box-shadow: 0 2px 5px rgba(0,0,0,0.05); }}
  .img-container img {{ max-width: 100%; height: auto; }}
  .cols {{ display: flex; gap: 30px; flex-wrap: wrap; }}
  .cols > div {{ flex: 1; min-width: 320px; }}
  .qc-corrected td {{ border-left: 4px solid #e67e22; }}
  .qc-review td {{ border-left: 4px solid #c0392b; }}
  .qc-note {{ background: #fff8e1; border-left: 5px solid #f39c12; padding: 12px 14px;
              border-radius: 0 4px 4px 0; }}
</style>
</head>
<body>
  <div class="header">{logo_html}<h1>Team Jump Analysis Report</h1></div>
  <div class="meta">
    <strong>Generated:</strong> {timestamp}<br>
    <strong>Athletes:</strong> {n_athletes} &nbsp;|&nbsp; <strong>Jumps analyzed:</strong> {n_jumps}<br>
    <strong>Corrected by foot-contact flight time:</strong> {corrected_count}
    &nbsp;|&nbsp; <strong>Needs manual review:</strong> {review_count}
  </div>
  <div class="qc-note">
    Orange rows were recalculated from last-foot-off to first-foot-contact because CoM height,
    CoM timing, or CoM-vs-feet agreement was inconsistent. Raw CoM values remain in the CSV/table
    for audit.
  </div>

  <h2>Overview — Height &amp; Flight Time</h2>
  {_team_overview_table_html(df)}

  <h2>Team Summary</h2>
  <h2>CMJ Performance Profile — PODS (team)</h2>
  <p>Descriptive within-team comparisons only. Larger strategy or force values are not universally better.
  Markerless force and power estimates are not force-platform measurements. No study-specific strength
  categories or normative cutoffs are applied. Invalid new metrics remain unavailable.</p>
  {df[[c for c in ["athlete", "trial", "mass_kg", "height_qc_recommended_m", *PODS_TEAM_METRICS, "cmj_phase_qc_status", "kinetic_metrics_qc_status"] if c in df.columns]].to_html(index=False, na_rep="N/A", float_format=lambda x: f"{x:.3f}")}
  <h2>Descriptive Statistics</h2>
  {summary_table}

  <h2>Performance Charts</h2>
  {plots_html if plots_html else "<p>No charts available.</p>"}

  <h2>Group Comparison and QC Z-scores</h2>
  {_team_zscore_html_table(quality_df)}

  <h2>Rankings</h2>
  <div>{ranking_html("mrsi_AU", "mRSI [AU]")}</div>
  <div class="cols">
    <div>{ranking_html("height_qc_recommended_m", "Recommended jump height [m]")}</div>
    <div>{ranking_html("max_power_W_per_kg", "Peak power [W/kg]")}</div>
  </div>
  <div class="cols">
    <div>{ranking_html("flight_time_s", "Flight time [s]")}</div>
    <div>{ranking_html("bilateral_height_diff_m", "Bilateral asymmetry [m] (lower is better)", ascending=True)}</div>
  </div>

  <h2>All Trials</h2>
  {_team_full_table_html(df)}

  <p style="margin-top:40px; font-size:0.85em; color:#777;">
    Generated by vailá — vaila_and_jump.py team batch.
  </p>
</body>
</html>"""

    report_path.write_text(html, encoding="utf-8")
    print(f"Team HTML report: {_display_path(report_path)}")


def _team_overview_table_html(df: pd.DataFrame) -> str:
    """Simple per-analysis table with only jump height and flight time.

    Shown at the top of the team report as a quick overview before the
    detailed summaries and charts.
    """
    height_col = (
        "height_qc_recommended_m"
        if "height_qc_recommended_m" in df.columns
        else ("height_m" if "height_m" in df.columns else None)
    )
    flight_col = "flight_time_s" if "flight_time_s" in df.columns else None

    body_rows = []
    for _, r in df.iterrows():
        athlete = "" if "athlete" not in df.columns or pd.isna(r["athlete"]) else r["athlete"]
        trial = "" if "trial" not in df.columns or pd.isna(r["trial"]) else r["trial"]
        height_val = pd.to_numeric(r[height_col], errors="coerce") if height_col else np.nan
        flight_val = pd.to_numeric(r[flight_col], errors="coerce") if flight_col else np.nan
        height_cell = f"{height_val:.3f}" if pd.notna(height_val) else ""
        flight_cell = f"{flight_val:.3f}" if pd.notna(flight_val) else ""
        body_rows.append(
            f"<tr><td>{athlete}</td><td>{trial}</td>"
            f"<td>{height_cell}</td><td>{flight_cell}</td></tr>"
        )

    if not body_rows:
        return "<p>No analyses available.</p>"

    return (
        "<table><tr><th>Athlete</th><th>Trial</th>"
        "<th>Jump height [m]</th><th>Flight time [s]</th></tr>"
        f"{''.join(body_rows)}</table>"
    )


def _team_full_table_html(df: pd.DataFrame) -> str:
    """Compact per-trial table with the headline metrics."""
    cols = [
        "athlete",
        "trial",
        "height_qc_status",
        "height_qc_recommended_source",
        "height_qc_correction_applied",
        "gravity_check_status",
        "gravity_check_g_measured_m_s2",
        "team_qc_flag",
        "mass_kg",
        "flight_time_com_method_s",
        "flight_time_foot_contact_s",
        "height_qc_discrepancy_m",
        *[c for c in _TEAM_METRICS if c not in ("mass_kg",)],
    ]
    cols = [c for c in cols if c in df.columns]
    headers = "".join(f"<th>{c}</th>" for c in cols)
    body_rows = []
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (int, float)) and pd.notna(v):
                cells.append(f"<td>{v:.3f}</td>")
            else:
                cells.append(f"<td>{'' if pd.isna(v) else v}</td>")
        body_rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><tr>{headers}</tr>{''.join(body_rows)}</table>"


def process_jump_data(input_file, output_dir, use_time_of_flight):
    """
    Process the jump data from an input file and save results to the output directory.
    """
    try:
        # Read data from the input file
        data = pd.read_csv(input_file)
        results = []

        # Auto-detect column names
        columns = list(data.columns)

        # Look for appropriate columns by name pattern
        mass_col = next((col for col in columns if "mass" in col.lower()), columns[0])

        if use_time_of_flight:
            value_col = next(
                (col for col in columns if "time" in col.lower() and "contact" not in col.lower()),
                columns[1],
            )
        else:
            value_col = next(
                (col for col in columns if "height" in col.lower() or "heigth" in col.lower()),
                columns[1],
            )

        contact_col = next((col for col in columns if "contact" in col.lower()), None)

        print(
            f"Using columns: Mass={mass_col}, {'Time' if use_time_of_flight else 'Height'}={value_col}, Contact={contact_col}"
        )

        for _index, row in data.iterrows():
            # Get values using detected column names
            mass = row[mass_col]
            second_value = row[value_col]
            contact_time = row[contact_col] if contact_col else None

            # Determine height based on whether we are using time_of_flight or height directly
            if use_time_of_flight:
                # Calculate height based on time_of_flight
                time_of_flight = second_value
                height = calculate_jump_height(time_of_flight)
            else:
                # Use height directly and calculate time_of_flight from it
                height = second_value
                time_of_flight = calculate_time_of_flight(height)

            # Perform calculations
            height_status, height_note = _cmj_height_status(_as_float_or_none(height))
            if height_status in {"manual_review", "probable_error"}:
                height_note += " Foot-contact correction is unavailable in this input mode."
            velocity = calculate_velocity(height)
            potential_energy = calculate_potential_energy(mass, height)
            kinetic_energy = calculate_kinetic_energy(mass, velocity)
            liftoff_force = (
                calculate_liftoff_force(mass, velocity, contact_time) if contact_time else None
            )
            average_power = (
                calculate_average_power(potential_energy, contact_time) if contact_time else None
            )
            relative_power = (average_power / mass) if average_power else None
            jump_performance_index = (
                (average_power * time_of_flight) if average_power and time_of_flight else None
            )
            total_time = time_of_flight + contact_time if time_of_flight and contact_time else None

            # Append the results for each row
            results.append(
                {
                    "height_m": round(height, 3) if height is not None else None,
                    "height_qc_status": height_status,
                    "height_qc_recommended_m": round(height, 3) if height is not None else None,
                    "height_qc_recommended_source": (
                        "time_of_flight" if use_time_of_flight else "input_height"
                    ),
                    "height_qc_correction_applied": False,
                    "height_qc_note": height_note,
                    "height_qc_review_threshold_m": CMJ_HEIGHT_REVIEW_THRESHOLD_M,
                    "height_qc_error_threshold_m": CMJ_HEIGHT_ERROR_THRESHOLD_M,
                    "liftoff_force_N": (
                        round(liftoff_force, 3) if liftoff_force is not None else None
                    ),
                    "velocity_m/s": (round(velocity, 3) if velocity is not None else None),
                    "potential_energy_J": (
                        round(potential_energy, 3) if potential_energy is not None else None
                    ),
                    "kinetic_energy_J": (
                        round(kinetic_energy, 3) if kinetic_energy is not None else None
                    ),
                    "average_power_W": (
                        round(average_power, 3) if average_power is not None else None
                    ),
                    "relative_power_W/kg": (
                        round(relative_power, 3) if relative_power is not None else None
                    ),
                    "jump_performance_index": (
                        round(jump_performance_index, 3)
                        if jump_performance_index is not None
                        else None
                    ),
                    "total_time_s": (round(total_time, 3) if total_time is not None else None),
                }
            )

        # Convert results to DataFrame
        results_df = pd.DataFrame(results)

        # Generate output file name with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        output_file_path = os.path.join(output_dir, f"{base_name}_vjump_{timestamp}.csv")
        results_df.to_csv(output_file_path, index=False)

        print(f"Results saved successfully at: {_display_path(output_file_path)}")
    except Exception as e:
        print(f"An error occurred while processing {input_file}: {str(e)}")


def calc_fator_convert_mediapipe(df, knee="right_knee", ankle="right_ankle", shank_length_real=0.4):
    # Use median shank length over frames 5-30 to reduce sensitivity to bad tracking in frame 0
    start_f, end_f = 5, min(31, len(df))
    if end_f <= start_f:
        start_f, end_f = 0, min(1, len(df))
    lengths = []
    for i in range(start_f, end_f):
        rkx = df[f"{knee}_x"].iloc[i]
        rky = df[f"{knee}_y"].iloc[i]
        rax = df[f"{ankle}_x"].iloc[i]
        ray = df[f"{ankle}_y"].iloc[i]
        lengths.append(np.sqrt((rkx - rax) ** 2 + (rky - ray) ** 2))
    normalized_length = (
        float(np.median(lengths))
        if lengths
        else (
            np.sqrt(
                (df[f"{knee}_x"].iloc[0] - df[f"{ankle}_x"].iloc[0]) ** 2
                + (df[f"{knee}_y"].iloc[0] - df[f"{ankle}_y"].iloc[0]) ** 2
            )
        )
    )
    factor = shank_length_real / normalized_length
    return factor


def calc_fator_convert_mediapipe_simple(df, shank_length_real):
    # Use median over frames 5-30 for robustness (avoid single-frame noise)
    start_f, end_f = 5, min(31, len(df))
    if end_f <= start_f:
        start_f, end_f = 0, min(1, len(df))
    lengths = []
    for i in range(start_f, end_f):
        rkx, rky = df["right_knee_x"].iloc[i], df["right_knee_y"].iloc[i]
        rax, ray = df["right_ankle_x"].iloc[i], df["right_ankle_y"].iloc[i]
        lengths.append(np.sqrt((rkx - rax) ** 2 + (rky - ray) ** 2))
    normalized_length = (
        float(np.median(lengths))
        if lengths
        else (
            np.sqrt(
                (df["right_knee_x"].iloc[0] - df["right_ankle_x"].iloc[0]) ** 2
                + (df["right_knee_y"].iloc[0] - df["right_ankle_y"].iloc[0]) ** 2
            )
        )
    )
    factor = shank_length_real / normalized_length
    return factor


def midpoint(df, p1, p2):
    return (df[f"{p1}_x"] + df[f"{p2}_x"]) / 2, (df[f"{p1}_y"] + df[f"{p2}_y"]) / 2


def calculate_cg_frame(df, factor):
    # Segment CG locations and relative masses (Winter, 2009: Biomechanics and Motor Control of Human Movement, 4th Ed.)
    locations = {
        "head": 0.5,
        "trunk": 0.5,
        "upperarm": 0.436,
        "forearm": 0.430,
        "hand": 0.506,
        "thigh": 0.433,
        "shank": 0.433,
        "foot": 0.5,
    }
    # Relative masses
    masses = {
        "head": 0.081,
        "trunk": 0.497,
        "upperarm": 0.028,
        "forearm": 0.016,
        "hand": 0.006,
        "thigh": 0.100,
        "shank": 0.047,
        "foot": 0.014,
    }
    # Note: y coordinates have already been inverted (1.0 - y) at the beginning of processing

    # Head: midpoint between eyes and shoulders
    head_prox_x, head_prox_y = midpoint(df, "left_eye", "right_eye")
    head_dist_x, head_dist_y = midpoint(df, "left_shoulder", "right_shoulder")
    cg_head_x = head_prox_x + locations["head"] * (head_dist_x - head_prox_x)
    cg_head_y = head_prox_y + locations["head"] * (head_dist_y - head_prox_y)
    # Trunk: midpoint shoulders and hips
    trunk_prox_x, trunk_prox_y = midpoint(df, "left_shoulder", "right_shoulder")
    trunk_dist_x, trunk_dist_y = midpoint(df, "left_hip", "right_hip")
    cg_trunk_x = trunk_prox_x + locations["trunk"] * (trunk_dist_x - trunk_prox_x)
    cg_trunk_y = trunk_prox_y + locations["trunk"] * (trunk_dist_y - trunk_prox_y)
    # Upper left limb segments
    cg_upperarm_l_x = df["left_shoulder_x"] + locations["upperarm"] * (
        df["left_elbow_x"] - df["left_shoulder_x"]
    )
    cg_upperarm_l_y = df["left_shoulder_y"] + locations["upperarm"] * (
        df["left_elbow_y"] - df["left_shoulder_y"]
    )
    cg_forearm_l_x = df["left_elbow_x"] + locations["forearm"] * (
        df["left_wrist_x"] - df["left_elbow_x"]
    )
    cg_forearm_l_y = df["left_elbow_y"] + locations["forearm"] * (
        df["left_wrist_y"] - df["left_elbow_y"]
    )
    cg_hand_l_x = df["left_wrist_x"] + locations["hand"] * (
        midpoint(df, "left_pinky", "left_index")[0] - df["left_wrist_x"]
    )
    cg_hand_l_y = df["left_wrist_y"] + locations["hand"] * (
        midpoint(df, "left_pinky", "left_index")[1] - df["left_wrist_y"]
    )
    # Upper right limb segments
    cg_upperarm_r_x = df["right_shoulder_x"] + locations["upperarm"] * (
        df["right_elbow_x"] - df["right_shoulder_x"]
    )
    cg_upperarm_r_y = df["right_shoulder_y"] + locations["upperarm"] * (
        df["right_elbow_y"] - df["right_shoulder_y"]
    )
    cg_forearm_r_x = df["right_elbow_x"] + locations["forearm"] * (
        df["right_wrist_x"] - df["right_elbow_x"]
    )
    cg_forearm_r_y = df["right_elbow_y"] + locations["forearm"] * (
        df["right_wrist_y"] - df["right_elbow_y"]
    )
    cg_hand_r_x = df["right_wrist_x"] + locations["hand"] * (
        midpoint(df, "right_pinky", "right_index")[0] - df["right_wrist_x"]
    )
    cg_hand_r_y = df["right_wrist_y"] + locations["hand"] * (
        midpoint(df, "right_pinky", "right_index")[1] - df["right_wrist_y"]
    )
    # Left thigh, shank, foot
    cg_thigh_l_x = df["left_hip_x"] + locations["thigh"] * (df["left_knee_x"] - df["left_hip_x"])
    cg_thigh_l_y = df["left_hip_y"] + locations["thigh"] * (df["left_knee_y"] - df["left_hip_y"])
    cg_shank_l_x = df["left_knee_x"] + locations["shank"] * (df["left_ankle_x"] - df["left_knee_x"])
    cg_shank_l_y = df["left_knee_y"] + locations["shank"] * (df["left_ankle_y"] - df["left_knee_y"])
    cg_foot_l_x = df["left_heel_x"] + locations["foot"] * (
        df["left_foot_index_x"] - df["left_heel_x"]
    )
    cg_foot_l_y = df["left_heel_y"] + locations["foot"] * (
        df["left_foot_index_y"] - df["left_heel_y"]
    )
    # Right thigh, shank, foot
    cg_thigh_r_x = df["right_hip_x"] + locations["thigh"] * (df["right_knee_x"] - df["right_hip_x"])
    cg_thigh_r_y = df["right_hip_y"] + locations["thigh"] * (df["right_knee_y"] - df["right_hip_y"])
    cg_shank_r_x = df["right_knee_x"] + locations["shank"] * (
        df["right_ankle_x"] - df["right_knee_x"]
    )
    cg_shank_r_y = df["right_knee_y"] + locations["shank"] * (
        df["right_ankle_y"] - df["right_knee_y"]
    )
    cg_foot_r_x = df["right_heel_x"] + locations["foot"] * (
        df["right_foot_index_x"] - df["right_heel_x"]
    )
    cg_foot_r_y = df["right_heel_y"] + locations["foot"] * (
        df["right_foot_index_y"] - df["right_heel_y"]
    )
    # Vectors of the coordinates of the CGs of the segments
    cg_x = (
        masses["head"] * cg_head_x
        + masses["trunk"] * cg_trunk_x
        + masses["upperarm"] * (cg_upperarm_l_x + cg_upperarm_r_x)
        + masses["forearm"] * (cg_forearm_l_x + cg_forearm_r_x)
        + masses["hand"] * (cg_hand_l_x + cg_hand_r_x)
        + masses["thigh"] * (cg_thigh_l_x + cg_thigh_r_x)
        + masses["shank"] * (cg_shank_l_x + cg_shank_r_x)
        + masses["foot"] * (cg_foot_l_x + cg_foot_r_x)
    ) / 1.0

    cg_y = (
        masses["head"] * cg_head_y
        + masses["trunk"] * cg_trunk_y
        + masses["upperarm"] * (cg_upperarm_l_y + cg_upperarm_r_y)
        + masses["forearm"] * (cg_forearm_l_y + cg_forearm_r_y)
        + masses["hand"] * (cg_hand_l_y + cg_hand_r_y)
        + masses["thigh"] * (cg_thigh_l_y + cg_thigh_r_y)
        + masses["shank"] * (cg_shank_l_y + cg_shank_r_y)
        + masses["foot"] * (cg_foot_l_y + cg_foot_r_y)
    ) / 1.0
    # Apply conversion factor to meters
    cg_x_m = cg_x * factor
    cg_y_m = cg_y * factor
    return cg_x_m, cg_y_m


def jump_height_mediapipe(df, shank_length_real):
    factor = calc_fator_convert_mediapipe_simple(df, shank_length_real)
    cg_x, cg_y = calculate_cg_frame(df, factor)
    # Now y increases upward, so the highest value is the peak!
    jump_height = cg_y.max() - cg_y.iloc[:10].mean()
    return jump_height, cg_x, cg_y


def process_all_files_in_directory(target_dir, use_time_of_flight, output_parent=None):
    """
    Process all .csv files in the specified directory and save the results in a new output directory.

    Args:
        target_dir (str): The path to the target directory containing .csv files.
        use_time_of_flight (bool): Whether to use time of flight data.
        output_parent (str, optional): If set, results are written under this directory
            (output_parent/vaila_verticaljump_<timestamp>). If None, output is under target_dir.
    """
    # Generate the output directory with the current timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parent = output_parent if output_parent is not None else target_dir
    output_dir = os.path.join(parent, f"vaila_verticaljump_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)

    # List all .csv files in the target directory
    csv_files = [os.path.join(target_dir, f) for f in os.listdir(target_dir) if f.endswith(".csv")]

    # Process each .csv file
    for input_file in csv_files:
        print(f"Processing file: {_display_path(input_file)}")
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        per_file_dir = os.path.join(output_dir, base_name)
        os.makedirs(per_file_dir, exist_ok=True)
        process_jump_data(input_file, per_file_dir, use_time_of_flight)

    print("All files have been processed successfully.")


def generate_normalized_diagnostic_plot(
    data,
    takeoff_frame,
    landing_frame,
    max_height_frame,
    squat_frame,
    fps,
    output_dir,
    base_name,
    jump_phase_results=None,
):
    """
    Generate a diagnostic plot showing the normalized CG position and jump phases.
    With corrected orientation: y increases upward, so jump appears as a peak.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    fig, ax = plt.subplots(figsize=(14, 10))

    # Convert frames to time
    time = data.index / fps

    # Plot normalized CG trajectory
    ax.plot(
        time,
        data["cg_y_normalized"],
        "b-",
        linewidth=2,
        label="CG Position (normalized m)",
    )

    # Plot feet positions
    if "left_foot_index_y_m" in data.columns:
        normalized_left_foot = data["left_foot_index_y_m"] - data["reference_cg_y"]
        ax.plot(
            time,
            normalized_left_foot,
            "g-",
            linewidth=1,
            alpha=0.7,
            label="Left Foot (normalized)",
        )
    if "right_foot_index_y_m" in data.columns:
        normalized_right_foot = data["right_foot_index_y_m"] - data["reference_cg_y"]
        ax.plot(
            time,
            normalized_right_foot,
            "r-",
            linewidth=1,
            alpha=0.7,
            label="Right Foot (normalized)",
        )

    # Plot reference line (zero)
    ax.axhline(y=0, color="gray", linestyle="-", label="Reference Position")

    # Mark important frames
    squat_time = squat_frame / fps
    takeoff_time = takeoff_frame / fps
    landing_time = landing_frame / fps
    max_height_time = max_height_frame / fps

    ax.axvline(x=squat_time, color="brown", linestyle="-", label=f"Squat (Frame {squat_frame})")
    ax.axvline(
        x=takeoff_time,
        color="purple",
        linestyle="-",
        label=f"Takeoff (Frame {takeoff_frame})",
    )
    ax.axvline(
        x=landing_time,
        color="orange",
        linestyle="-",
        label=f"Landing (Frame {landing_frame})",
    )
    ax.axvline(
        x=max_height_time,
        color="red",
        linestyle="-",
        label=f"Max Height (Frame {max_height_frame})",
    )

    # Shade the flight phase
    ax.axvspan(
        takeoff_time,
        landing_time,
        alpha=0.2,
        color="yellow",
        label=f"Flight Phase: {landing_time - takeoff_time:.3f} s",
    )

    # Add annotations
    jump_height = data["cg_y_normalized"].iloc[max_height_frame]
    ax.annotate(
        f"Jump Height: {jump_height:.3f} m (from initial CG position)",
        xy=(max_height_time, jump_height),
        xytext=(max_height_time, jump_height * 0.8),
        arrowprops={"facecolor": "black", "shrink": 0.05},
        ha="center",
    )

    # Add frame numbers at regular intervals
    frames_to_show = np.arange(0, len(data), 20)
    # Position frame numbers at bottom of plot
    y_pos = min(data["cg_y_normalized"]) - 0.05
    for frame in frames_to_show:
        ax.text(frame / fps, y_pos, f"{frame}", fontsize=8, ha="center")

    # Set labels and title
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Position (meters from reference) - Up is positive")
    ax.set_title("Jump Analysis - Normalized CG Position (Corrected Orientation)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    # Save plot
    plot_path = os.path.join(output_dir, f"{base_name}_normalized_diagnostic_{timestamp}.png")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    return plot_path


def plot_jump_stickfigures_with_cg(
    csv_file,
    output_file,
    frames_plot=None,
    labels_plot=None,
    colors=None,
    body_segments=None,
    figsize=(10, 7),
):
    """
    Plot stick figures at key jump frames and the path of the center of gravity (CG).
    Uses normalized/relative coordinates for consistency with subplot.
    """
    df = pd.read_csv(csv_file)

    # Forçar uso de coordenadas relativas e frames iguais ao subplot
    print("STICK FIGURES: Forcing use of relative coordinates and frame logic from subplot...")

    # Checa se temos coordenadas relativas
    rel_segments_available = ("left_shoulder_x_rel" in df.columns) and (
        "left_shoulder_y_rel" in df.columns
    )

    # Prioritize relative coordinates for consistency with plots
    if rel_segments_available:
        suffix = "_rel"
        possible_cg_y = [c for c in ["cg_y_normalized", "cg_y_m_rel"] if c in df.columns]
        possible_cg_x = [c for c in ["cg_x_normalized", "cg_x_m_rel"] if c in df.columns]
        print("Using relative coordinates (_rel) for combined visualization")
    else:
        # If no relative coordinates, create them from meter coordinates
        print("Creating relative coordinates from meter coordinates...")
        if "reference_cg_y" in df.columns and "reference_cg_x" in df.columns:
            ref_cg_y = df["reference_cg_y"].iloc[0]
            ref_cg_x = df["reference_cg_x"].iloc[0]

            # Create relative coordinates for all landmarks
            for col in df.columns:
                if col.endswith("_y_m"):
                    base_name = col[:-4]  # Remove "_y_m"
                    df[f"{base_name}_y_rel"] = df[col] - ref_cg_y
                elif col.endswith("_x_m"):
                    base_name = col[:-4]  # Remove "_x_m"
                    df[f"{base_name}_x_rel"] = df[col] - ref_cg_x

            suffix = "_rel"
            possible_cg_y = ["cg_y_normalized"]
            possible_cg_x = ["cg_x_normalized"]
        else:
            # Fallback to meter coordinates but warn user
            suffix = "_m"
            possible_cg_y = [c for c in ["cg_y_m"] if c in df.columns]
            possible_cg_x = [c for c in ["cg_x_m"] if c in df.columns]
            print("WARNING: Using meter coordinates (_m) - scale may not match other plots")

    if not possible_cg_x or not possible_cg_y:
        raise ValueError("Cannot find CG coordinates in the CSV file")

    cg_x_col = possible_cg_x[0]
    cg_y_col = possible_cg_y[0]

    # Identify key frames for jump phases if not provided
    if frames_plot is None:
        frame_initial = 0
        frame_squat = df[cg_y_col].idxmin()  # Lowest position (squat)
        frame_peak = df[cg_y_col].idxmax()  # Highest position (peak)

        # Find takeoff between squat and peak, closest to baseline (0)
        squat_to_peak_range = df.loc[frame_squat:frame_peak]
        frame_takeoff = frame_squat  # Default fallback
        baseline_tolerance = 0.02

        if not squat_to_peak_range.empty:
            baseline_candidates = squat_to_peak_range[
                abs(squat_to_peak_range[cg_y_col]) <= baseline_tolerance
            ]
            if len(baseline_candidates) > 0:
                frame_takeoff = baseline_candidates.index[0]
            elif not squat_to_peak_range[cg_y_col].empty:
                frame_takeoff = (squat_to_peak_range[cg_y_col]).abs().idxmin()

        # Find landing after peak when CG returns near baseline
        post_peak_data = df[df.index > frame_peak]
        frame_landing = len(df) - 1 if not df.empty else 0  # Default fallback

        if not post_peak_data.empty:
            landing_candidates = post_peak_data[abs(post_peak_data[cg_y_col]) <= baseline_tolerance]
            if len(landing_candidates) > 0:
                frame_landing = landing_candidates.index[0]
            elif not post_peak_data[cg_y_col].empty:
                frame_landing = (post_peak_data[cg_y_col]).abs().idxmin()

        frames_plot = [
            frame_initial,
            frame_squat,
            frame_takeoff,
            frame_peak,
            frame_landing,
        ]

    if labels_plot is None:
        labels_plot = ["Initial", "Squat", "Takeoff", "Peak", "Landing"]

    if colors is None:
        colors = ["black", "red", "blue", "green", "purple"]

    if body_segments is None:
        body_segments = [
            # Legs
            ("left_ankle", "left_knee"),
            ("left_knee", "left_hip"),
            ("right_ankle", "right_knee"),
            ("right_knee", "right_hip"),
            # Feet
            ("left_heel", "left_foot_index"),
            ("right_heel", "right_foot_index"),
            # Pelvis & Trunk
            ("left_hip", "right_hip"),
            ("left_shoulder", "right_shoulder"),
            ("left_hip", "left_shoulder"),
            ("right_hip", "right_shoulder"),
            # Arms
            ("left_shoulder", "left_elbow"),
            ("left_elbow", "left_wrist"),
            ("right_shoulder", "right_elbow"),
            ("right_elbow", "right_wrist"),
        ]

    # Check which segments are available with the current suffix
    available_segments = []
    for start, end in body_segments:
        x_start = f"{start}_x{suffix}"
        y_start = f"{start}_y{suffix}"
        x_end = f"{end}_x{suffix}"
        y_end = f"{end}_y{suffix}"

        if all(col in df.columns for col in [x_start, y_start, x_end, y_end]):
            available_segments.append((start, end))

    if len(available_segments) == 0:
        print(
            "WARNING: No body segments could be matched. Creating a simple plot with CG points only."
        )
    else:
        body_segments = available_segments

    # Get common y limits to ensure consistent scaling
    all_y_values = []
    all_x_values = []

    for frame in frames_plot:
        if frame >= len(df):
            print(f"WARNING: Frame {frame} exceeds DataFrame length ({len(df)})")
            continue

        row = df.iloc[frame]

        # Add CG to the limits calculation
        if cg_x_col in row and cg_y_col in row:
            all_x_values.append(float(row[cg_x_col]))
            all_y_values.append(float(row[cg_y_col]))

        # Add body segments to the limits calculation
        for start, end in body_segments:
            x_start = f"{start}_x{suffix}"
            y_start = f"{start}_y{suffix}"
            x_end = f"{end}_x{suffix}"
            y_end = f"{end}_y{suffix}"

            if all(col in row.index for col in [x_start, y_start, x_end, y_end]) and not any(
                pd.isna(row[col]) for col in [x_start, y_start, x_end, y_end]
            ):
                all_x_values.extend([float(row[x_start]), float(row[x_end])])
                all_y_values.extend([float(row[y_start]), float(row[y_end])])

    # Calculate plot limits with padding
    if all_y_values and all_x_values:
        y_min, y_max = min(all_y_values), max(all_y_values)
        x_min, x_max = min(all_x_values), max(all_x_values)
        y_range = y_max - y_min
        x_range = x_max - x_min
        y_padding = y_range * 0.2
        x_padding = x_range * 0.2
        y_min -= y_padding
        y_max += y_padding
        x_min -= x_padding
        x_max += x_padding

    plt.figure(figsize=figsize)

    # Plot CG trajectory
    plt.plot(df[cg_x_col], df[cg_y_col], "--", color="gray", label="CG Path", alpha=0.5)

    # Plot stick figures at key frames
    for frame, label, color in zip(frames_plot, labels_plot, colors, strict=False):
        if frame >= len(df):
            continue

        row = df.iloc[frame]

        # Draw body segments
        for start, end in body_segments:
            x_start = f"{start}_x{suffix}"
            y_start = f"{start}_y{suffix}"
            x_end = f"{end}_x{suffix}"
            y_end = f"{end}_y{suffix}"

            if all(col in row.index for col in [x_start, y_start, x_end, y_end]) and not any(
                pd.isna(row[col]) for col in [x_start, y_start, x_end, y_end]
            ):
                plt.plot(
                    [row[x_start], row[x_end]],
                    [row[y_start], row[y_end]],
                    color=color,
                    lw=2,
                )

        # Add neck segment from shoulders midpoint to nose
        left_shoulder_x = f"left_shoulder_x{suffix}"
        left_shoulder_y = f"left_shoulder_y{suffix}"
        right_shoulder_x = f"right_shoulder_x{suffix}"
        right_shoulder_y = f"right_shoulder_y{suffix}"
        nose_x = f"nose_x{suffix}"
        nose_y = f"nose_y{suffix}"

        if all(
            col in row.index
            for col in [
                left_shoulder_x,
                left_shoulder_y,
                right_shoulder_x,
                right_shoulder_y,
                nose_x,
                nose_y,
            ]
        ) and not any(
            pd.isna(row[col])
            for col in [
                left_shoulder_x,
                left_shoulder_y,
                right_shoulder_x,
                right_shoulder_y,
                nose_x,
                nose_y,
            ]
        ):
            # Calculate shoulders midpoint
            mid_shoulder_x = (row[left_shoulder_x] + row[right_shoulder_x]) / 2
            mid_shoulder_y = (row[left_shoulder_y] + row[right_shoulder_y]) / 2

            # Plot line from midpoint to nose
            plt.plot(
                [mid_shoulder_x, row[nose_x]],
                [mid_shoulder_y, row[nose_y]],
                color=color,
                lw=2,
            )

        # Plot CG point
        if cg_x_col in row and cg_y_col in row:
            plt.plot(
                row[cg_x_col],
                row[cg_y_col],
                "o",
                color=color,
                label=f"{label} (frame {frame})",
                markersize=10,
            )

    # Set consistent plot limits
    if all_y_values and all_x_values:
        plt.ylim(y_min, y_max)
        plt.xlim(x_min, x_max)

    plt.xlabel("X (m) - relative to initial CG")
    plt.ylabel("Y (m) - relative to initial CG")
    plt.title("Stick Figures and CG Pathway during Counter-Movement Jump")
    plt.grid(True)
    plt.legend()
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()

    return output_file


def generate_jump_animation_gif(
    data,
    jump_phase_results,
    output_dir,
    base_name,
    frames_between: int = 3,
    figsize=(6, 6),
):
    try:
        import imageio
    except Exception:
        print("Warning: imageio not available; skipping GIF generation")
        return None

    frame_initial = 0
    frame_squat = int(jump_phase_results.get("propulsion_start_frame", 0))
    frame_takeoff = int(jump_phase_results.get("takeoff_frame", frame_squat))
    frame_peak = int(jump_phase_results.get("max_height_frame", frame_takeoff))
    frame_landing = int(jump_phase_results.get("landing_frame", len(data) - 1))

    key_frames = [frame_initial, frame_squat, frame_takeoff, frame_peak, frame_landing]
    key_frames = [int(max(0, min(len(data) - 1, f))) for f in key_frames]

    frames = []
    for a, b in zip(key_frames[:-1], key_frames[1:], strict=False):
        if a > b:
            a, b = b, a
        frames.append(a)
        if b > a:
            step = (b - a) / (frames_between + 1)
            for i in range(1, frames_between + 1):
                frames.append(int(round(a + i * step)))
    frames.append(key_frames[-1])
    frames = sorted(set(frames))

    # Use scalar references (first row) if columns exist; fall back to 0.0
    try:
        ref_cg_x = (
            float(data["reference_cg_x"].iloc[0]) if "reference_cg_x" in data.columns else 0.0
        )
    except Exception:
        ref_cg_x = 0.0
    try:
        ref_cg_y = (
            float(data["reference_cg_y"].iloc[0]) if "reference_cg_y" in data.columns else 0.0
        )
    except Exception:
        ref_cg_y = 0.0

    body_segments = [
        # Legs
        ("left_ankle", "left_knee"),
        ("left_knee", "left_hip"),
        ("right_ankle", "right_knee"),
        ("right_knee", "right_hip"),
        # Feet
        ("left_heel", "left_foot_index"),
        ("right_heel", "right_foot_index"),
        # Pelvis & Trunk
        ("left_hip", "right_hip"),
        ("left_shoulder", "right_shoulder"),
        ("left_hip", "left_shoulder"),
        ("right_hip", "right_shoulder"),
        # Arms
        ("left_shoulder", "left_elbow"),
        ("left_elbow", "left_wrist"),
        ("right_shoulder", "right_elbow"),
        ("right_elbow", "right_wrist"),
    ]

    def get_point(row, name, suffix="_m"):
        x_col = f"{name}_x{suffix}"
        y_col = f"{name}_y{suffix}"
        if (
            x_col in row.index
            and y_col in row.index
            and not (pd.isna(row[x_col]) or pd.isna(row[y_col]))
        ):
            return float(row[x_col]) - ref_cg_x, float(row[y_col]) - ref_cg_y
        return None

    # Determine axis limits across all frames
    xs, ys = [], []
    for f in frames:
        row = data.iloc[int(f)]
        for a, b in body_segments:
            pa = get_point(row, a)
            pb = get_point(row, b)
            if pa and pb:
                xs.extend([pa[0], pb[0]])
                ys.extend([pa[1], pb[1]])
    if xs and ys:
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        xr = x_max - x_min
        yr = y_max - y_min
        x_pad = xr * 0.2 if xr > 0 else 0.2
        y_pad = yr * 0.2 if yr > 0 else 0.2
        x_min -= x_pad
        x_max += x_pad
        y_min -= y_pad
        y_max += y_pad
    else:
        x_min, x_max, y_min, y_max = -1, 1, -1, 1

    images = []
    for f in frames:
        row = data.iloc[int(f)]
        fig, ax = plt.subplots(figsize=figsize)
        for a, b in body_segments:
            pa = get_point(row, a)
            pb = get_point(row, b)
            if pa and pb:
                ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color="black", lw=2)

        # Add neck line from shoulders midpoint to nose if available
        ls = get_point(row, "left_shoulder")
        rs = get_point(row, "right_shoulder")
        nose = get_point(row, "nose")
        if ls and rs and nose:
            mid = ((ls[0] + rs[0]) / 2.0, (ls[1] + rs[1]) / 2.0)
            ax.plot([mid[0], nose[0]], [mid[1], nose[1]], color="black", lw=2)

        # Draw Center of Gravity (relative to reference)
        try:
            if "cg_x_m" in data.columns and "cg_y_m" in data.columns:
                cgx = float(row["cg_x_m"]) - ref_cg_x
                cgy = float(row["cg_y_m"]) - ref_cg_y
                ax.plot(cgx, cgy, "o", color="orange", markersize=6, markeredgecolor="black")
        except Exception:
            pass

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect("equal")
        ax.axis("off")
        # Render using Agg canvas to reliably extract pixel buffer
        try:
            from matplotlib.backends.backend_agg import (
                FigureCanvasAgg as _FigureCanvasAgg,
            )

            canvas = _FigureCanvasAgg(fig)
            canvas.draw()
            w, h = canvas.get_width_height()
            buf = canvas.buffer_rgba()
            img = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)
            images.append(img[:, :, :3].copy())  # drop alpha
        except Exception as e:
            print(f"GIF frame render failed at frame {f}: {e}")
        plt.close(fig)

    if not images:
        print("GIF generation skipped: no images rendered")
        return None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    gif_path = os.path.join(output_dir, f"{base_name}_jump_anim_{timestamp}.gif")
    try:
        # loop=0 makes the GIF loop infinitely
        imageio.mimsave(gif_path, images, duration=0.08, loop=0)
        print(f"Saved GIF animation: {_display_path(gif_path)}")
        return gif_path
    except Exception as e:
        print(f"Failed to save GIF: {e}")
        return None


def plot_jump_stickfigures_subplot(
    csv_file,
    output_file,
    frames_plot=None,
    labels_plot=None,
    colors=None,
    body_segments=None,
    figsize=(20, 7),
):
    """
    Plot a sequence of stick figures (one per subplot) with the CG at each phase.
    Uses normalized coordinates for consistency.
    """
    df = pd.read_csv(csv_file)

    # Get FPS for time calculation
    fps = float(df["fps"].iloc[0]) if "fps" in df.columns else 30.0

    # CORRECTED: Force use of relative coordinates (_rel) or normalized coordinates for consistency
    # Check if we have _rel columns for body segments
    rel_segments_available = ("left_shoulder_x_rel" in df.columns) and (
        "left_shoulder_y_rel" in df.columns
    )

    # Prioritize relative coordinates for consistency with plots
    if rel_segments_available:
        suffix = "_rel"
        possible_cg_y = [c for c in ["cg_y_normalized", "cg_y_m_rel"] if c in df.columns]
        possible_cg_x = [c for c in ["cg_x_normalized", "cg_x_m_rel"] if c in df.columns]
        print("Using relative coordinates (_rel) for combined visualization")
    else:
        # If no relative coordinates, create them from meter coordinates
        print("Creating relative coordinates from meter coordinates...")
        if "reference_cg_y" in df.columns and "reference_cg_x" in df.columns:
            ref_cg_y = df["reference_cg_y"].iloc[0]
            ref_cg_x = df["reference_cg_x"].iloc[0]

            # Create relative coordinates for all landmarks
            for col in df.columns:
                if col.endswith("_y_m"):
                    base_name = col[:-4]  # Remove "_y_m"
                    df[f"{base_name}_y_rel"] = df[col] - ref_cg_y
                elif col.endswith("_x_m"):
                    base_name = col[:-4]  # Remove "_x_m"
                    df[f"{base_name}_x_rel"] = df[col] - ref_cg_x

            suffix = "_rel"
            possible_cg_y = ["cg_y_normalized"]
            possible_cg_x = ["cg_x_normalized"]
        else:
            # Fallback to meter coordinates but warn user
            suffix = "_m"
            possible_cg_y = [c for c in ["cg_y_m"] if c in df.columns]
            possible_cg_x = [c for c in ["cg_x_m"] if c in df.columns]
            print("WARNING: Using meter coordinates (_m) - scale may not match other plots")

    if not possible_cg_x or not possible_cg_y:
        raise ValueError("Cannot find CG coordinates in the CSV file")

    cg_x_col = possible_cg_x[0]
    cg_y_col = possible_cg_y[0]
    print(f"Using CG columns: {cg_x_col} / {cg_y_col} for stick figure plot")
    print(f"Using body segment suffix: '{suffix}'")

    # Identify key frames for jump phases if not provided
    if frames_plot is None:
        frame_initial = 0
        frame_squat = df[cg_y_col].idxmin()  # Lowest position (squat)
        frame_peak = df[cg_y_col].idxmax()  # Highest position (peak)

        # Find takeoff: first frame after squat where CG rises above initial position
        takeoff_candidates = df.index[
            (df.index > frame_squat) & (df[cg_y_col] > df[cg_y_col].iloc[frame_initial])
        ]
        frame_takeoff = takeoff_candidates.min() if len(takeoff_candidates) > 0 else frame_squat

        # Find landing: first frame after peak where CG returns near initial position
        landing_candidates = df.index[
            (df.index > frame_peak) & (df[cg_y_col] < df[cg_y_col].iloc[frame_initial] + 0.01)
        ]
        frame_landing = landing_candidates.min() if len(landing_candidates) > 0 else df.index[-1]

        frames_plot = [
            frame_initial,
            frame_squat,
            frame_takeoff,
            frame_peak,
            frame_landing,
        ]
        print(
            f"Auto-detected frames - Initial: {frame_initial}, Squat: {frame_squat}, "
            f"Takeoff: {frame_takeoff}, Peak: {frame_peak}, Landing: {frame_landing}"
        )

    if labels_plot is None:
        labels_plot = ["Initial", "Squat", "Takeoff", "Peak", "Landing"]

    if colors is None:
        colors = ["black", "red", "blue", "green", "purple"]

    if body_segments is None:
        body_segments = [
            # Legs
            ("left_ankle", "left_knee"),
            ("left_knee", "left_hip"),
            ("right_ankle", "right_knee"),
            ("right_knee", "right_hip"),
            # Feet (new)
            ("left_heel", "left_foot_index"),
            ("right_heel", "right_foot_index"),
            # Pelvis & Trunk
            ("left_hip", "right_hip"),
            ("left_shoulder", "right_shoulder"),
            ("left_hip", "left_shoulder"),
            ("right_hip", "right_shoulder"),
            # Arms
            ("left_shoulder", "left_elbow"),
            ("left_elbow", "left_wrist"),
            ("right_shoulder", "right_elbow"),
            ("right_elbow", "right_wrist"),
            # Removing direct connections to nose
            # ("left_shoulder", "nose"),
            # ("right_shoulder", "nose"),
        ]

        # Note: We'll add special handling for shoulder midpoint to nose (neck/head)

    # Check which segments are available with the current suffix
    available_segments = []
    for start, end in body_segments:
        x_start = f"{start}_x{suffix}"
        y_start = f"{start}_y{suffix}"
        x_end = f"{end}_x{suffix}"
        y_end = f"{end}_y{suffix}"

        if all(col in df.columns for col in [x_start, y_start, x_end, y_end]):
            available_segments.append((start, end))

    print(
        f"Available segments with suffix '{suffix}': {len(available_segments)} of {len(body_segments)}"
    )

    # If no segments available with current suffix, try alternative
    if len(available_segments) == 0:
        alt_suffix = "_m" if suffix == "_rel" else "_rel"
        print(f"No segments available with '{suffix}', trying '{alt_suffix}'")

        alt_available_segments = []
        for start, end in body_segments:
            x_start = f"{start}_x{alt_suffix}"
            y_start = f"{start}_y{alt_suffix}"
            x_end = f"{end}_x{alt_suffix}"
            y_end = f"{end}_y{alt_suffix}"

            if all(col in df.columns for col in [x_start, y_start, x_end, y_end]):
                alt_available_segments.append((start, end))

        print(
            f"Available segments with '{alt_suffix}': {len(alt_available_segments)} of {len(body_segments)}"
        )

        if len(alt_available_segments) > 0:
            suffix = alt_suffix
            available_segments = alt_available_segments

            # Update CG columns to match the suffix type
            if suffix == "_rel":
                possible_cg_y = [c for c in ["cg_y_normalized", "cg_y_m_rel"] if c in df.columns]
                possible_cg_x = [c for c in ["cg_x_normalized", "cg_x_m_rel"] if c in df.columns]
            else:
                possible_cg_y = [c for c in ["cg_y_m"] if c in df.columns]
                possible_cg_x = [c for c in ["cg_x_m"] if c in df.columns]

            cg_x_col = possible_cg_x[0] if possible_cg_x else cg_x_col
            cg_y_col = possible_cg_y[0] if possible_cg_y else cg_y_col
            print(f"Updated to use CG columns: {cg_x_col} / {cg_y_col}")

    # If still no segments available, report error
    if len(available_segments) == 0:
        print(
            "WARNING: No body segments could be matched. Creating a simple plot with CG points only."
        )
    else:
        body_segments = available_segments

    # Create figure with subplots - one for each phase
    n_phases = len(frames_plot)
    fig, axes = plt.subplots(1, n_phases, figsize=figsize)

    # Ensure axes is always an array (even with a single subplot)
    if n_phases == 1:
        axes = [axes]

    # Get common y limits to ensure consistent scaling
    all_y_values = []
    all_x_values = []

    for frame in frames_plot:
        if frame >= len(df):
            print(f"WARNING: Frame {frame} exceeds DataFrame length ({len(df)})")
            continue

        row = df.iloc[frame]

        # Add CG to the limits calculation
        if cg_x_col in row and cg_y_col in row:
            all_x_values.append(float(row[cg_x_col]))
            all_y_values.append(float(row[cg_y_col]))

        # Add body segments to the limits calculation
        for start, end in body_segments:
            x_start = f"{start}_x{suffix}"
            y_start = f"{start}_y{suffix}"
            x_end = f"{end}_x{suffix}"
            y_end = f"{end}_y{suffix}"

            if all(col in row.index for col in [x_start, y_start, x_end, y_end]) and not any(
                pd.isna(row[col]) for col in [x_start, y_start, x_end, y_end]
            ):
                all_x_values.extend([float(row[x_start]), float(row[x_end])])
                all_y_values.extend([float(row[y_start]), float(row[y_end])])

    if all_y_values and all_x_values:
        y_min, y_max = min(all_y_values), max(all_y_values)
        x_min, x_max = min(all_x_values), max(all_x_values)
        # Add padding
        y_range = y_max - y_min
        x_range = x_max - x_min
        y_padding = y_range * 0.2  # Increased padding for better visualization
        x_padding = x_range * 0.2
        y_min -= y_padding
        y_max += y_padding
        x_min -= x_padding
        x_max += x_padding

    # Plot each phase in its own subplot
    for i, (ax, frame, label, color) in enumerate(
        zip(axes, frames_plot, labels_plot, colors, strict=False)
    ):
        if frame >= len(df):
            ax.text(
                0.5,
                0.5,
                f"Frame {frame} out of range",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            continue

        row = df.iloc[frame]

        # Draw body segments (stick figure)
        for start, end in body_segments:
            x_start = f"{start}_x{suffix}"
            y_start = f"{start}_y{suffix}"
            x_end = f"{end}_x{suffix}"
            y_end = f"{end}_y{suffix}"

            if all(col in row.index for col in [x_start, y_start, x_end, y_end]) and not any(
                pd.isna(row[col]) for col in [x_start, y_start, x_end, y_end]
            ):
                ax.plot(
                    [row[x_start], row[x_end]],
                    [row[y_start], row[y_end]],
                    color=color,
                    lw=2,
                )

        # Add neck segment from shoulders midpoint to nose
        left_shoulder_x = f"left_shoulder_x{suffix}"
        left_shoulder_y = f"left_shoulder_y{suffix}"
        right_shoulder_x = f"right_shoulder_x{suffix}"
        right_shoulder_y = f"right_shoulder_y{suffix}"
        nose_x = f"nose_x{suffix}"
        nose_y = f"nose_y{suffix}"

        if all(
            col in row.index
            for col in [
                left_shoulder_x,
                left_shoulder_y,
                right_shoulder_x,
                right_shoulder_y,
                nose_x,
                nose_y,
            ]
        ) and not any(
            pd.isna(row[col])
            for col in [
                left_shoulder_x,
                left_shoulder_y,
                right_shoulder_x,
                right_shoulder_y,
                nose_x,
                nose_y,
            ]
        ):
            # Calculate shoulders midpoint
            mid_shoulder_x = (row[left_shoulder_x] + row[right_shoulder_x]) / 2
            mid_shoulder_y = (row[left_shoulder_y] + row[right_shoulder_y]) / 2

            # Plot line from midpoint to nose
            ax.plot(
                [mid_shoulder_x, row[nose_x]],
                [mid_shoulder_y, row[nose_y]],
                color=color,
                lw=2,
            )

        # Plot the CG with a distinct marker
        if cg_x_col in row and cg_y_col in row:
            cg_x = row[cg_x_col]
            cg_y = row[cg_y_col]
            if not pd.isna(cg_x) and not pd.isna(cg_y):
                ax.plot(
                    cg_x,
                    cg_y,
                    "o",
                    color="orange",
                    markersize=12,
                    markeredgecolor="black",
                    markeredgewidth=1,
                    label="CG",
                )

        # Set common limits for consistent scale across subplots
        if all_y_values and all_x_values:
            ax.set_ylim(y_min, y_max)
            ax.set_xlim(x_min, x_max)

        # Add frame info and title
        time_s = frame / fps
        ax.set_title(f"{label}\nFrame: {frame} | Time: {time_s:.3f}s", fontsize=12)
        ax.set_xlabel("X (m) - relative to initial CG")
        ax.set_aspect("equal")  # Force equal aspect ratio

        # Only add y-label to the first subplot
        if i == 0:
            ax.set_ylabel("Y (m) - relative to initial CG")

        # Add grid for better visibility
        ax.grid(True, linestyle="--", alpha=0.7)

        # Add legend only to the first subplot to avoid redundancy
        if i == 0:
            ax.legend(loc="upper right", fontsize=10)

    # Add overall title.
    # Report BOTH CoM heights, because they answer different questions and the
    # standing-referenced one alone reads as an inflated jump height.
    try:
        peak_height = float(df[cg_y_col].max())
    except Exception:
        peak_height = 0.0

    flight_height = None
    try:
        takeoff_frame_for_title = frames_plot[2]
        cg_at_takeoff = float(df[cg_y_col].iloc[takeoff_frame_for_title])
        if peak_height >= cg_at_takeoff:
            flight_height = peak_height - cg_at_takeoff
    except Exception:
        flight_height = None

    title = f"Vertical Jump Phases with Center of Gravity (CG) — CoM above standing: {peak_height:.3f} m"
    if flight_height is not None:
        title += f"  |  CoM rise after take-off (jump height): {flight_height:.3f} m"
    fig.suptitle(title, fontsize=15)

    # Adjust layout
    plt.tight_layout(rect=(0, 0, 1, 0.95))  # Leave space for suptitle

    # Save the figure
    plt.savefig(output_file, dpi=300)
    plt.close(fig)

    print(f"Stick figure phases visualization saved: {output_file}")
    return output_file


def vaila_and_jump():
    print(f"Running script: {Path(__file__).name}")
    print(f"Script directory: {Path(__file__).parent.resolve()}")
    root, owns_root = _dialog_parent()
    _prepare_dialog_parent(root, owns_root)

    try:
        # The data type is asked first: mode 5 (video) does its own file dialogs.
        data_type = simpledialog.askinteger(
            "Select Data Type",
            "Select the type of data in your CSV files:\n\n"
            "1. Time of Flight Data\n"
            "2. Jump Height Data\n"
            "3. MediaPipe Shank Length Data\n"
            "4. Team Batch (MediaPipe; one config TOML per athlete folder)\n"
            "5. Video + vertical reference (calibration video, AI pose)",
            parent=root,  # Set parent window
            minvalue=1,
            maxvalue=5,
        )
        with contextlib.suppress(Exception):
            root.lift()

        if data_type is None:
            messagebox.showwarning("Warning", "No data type selected. Exiting.", parent=root)
            return

        if data_type == 5:
            try:
                try:
                    from .cmj_video import run_cmj_video_gui
                except ImportError:
                    from cmj_video import run_cmj_video_gui  # ty: ignore[unresolved-import]
            except ImportError as exc:
                messagebox.showerror(
                    "Video mode unavailable",
                    f"Could not load the CMJ video module (cmj_video): {exc}",
                    parent=root,
                )
                return
            run_cmj_video_gui(root)
            return

        target_dir = filedialog.askdirectory(
            title="Select the target directory containing .csv files", parent=root
        )
        with contextlib.suppress(Exception):
            root.lift()

        if not target_dir:
            messagebox.showwarning("Warning", "No target directory selected.", parent=root)
            return

        team_report = None
        if data_type == 1 or data_type == 2:
            use_time_of_flight = data_type == 1
            process_all_files_in_directory(target_dir, use_time_of_flight)
        elif data_type == 3:
            process_all_mediapipe_files(target_dir)
        elif data_type == 4:
            team_report = process_team_batch(target_dir)

        if data_type == 4:
            if team_report:
                msg = (
                    "Team batch finished.\n\n"
                    f"Team report (HTML): {team_report}\n"
                    "Per-athlete results are inside the same vaila_team_jump_* folder."
                )
                messagebox.showinfo("Success", msg, parent=root)
                with contextlib.suppress(Exception):
                    webbrowser.open_new_tab(Path(team_report).as_uri())
            else:
                messagebox.showwarning(
                    "Warning",
                    "No athlete folders with 'vaila_and_jump_config.toml' + CSV were found.",
                    parent=root,
                )
            return

        msg = "All CSV files have been processed and results saved.\n\n"
        if data_type == 1:
            msg += "Input data type: Time of Flight\n"
        elif data_type == 2:
            msg += "Input data type: Jump Height\n"
        else:
            msg += "Input data type: MediaPipe Shank Length\n"
        msg += (
            f"Output directory: {_display_path(os.path.join(target_dir, 'vaila_verticaljump_*'))}"
        )
        messagebox.showinfo("Success", msg, parent=root)
    finally:
        _destroy_dialog_parent(root, owns_root)


def _run_cli_mediapipe(args):
    """Run MediaPipe jump analysis from CLI (single CSV + config TOML)."""
    global _JUMP_CONTEXT
    ctx = _load_jump_context_from_file(args.config)
    if ctx is None:
        print(f"Error: Could not load jump context from config file: {args.config}")
        print(
            "Expected [jump_context] with mass_kg, fps and shank_length_m "
            '(or scale_method = "vertical_reference" with mass_kg and fps).'
        )
        return 1
    _JUMP_CONTEXT = ctx
    shank_text = f"{ctx['shank_length_m']} m" if ctx.get("shank_length_m") else "not used"
    print(
        f"Loaded config: mass={ctx['mass_kg']} kg, fps={ctx['fps']}, shank={shank_text}, "
        f"scale_method={ctx.get('scale_method', 'shank')}"
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output:
        output_dir = os.path.join(args.output, f"vaila_mediapipejump_{timestamp}")
    else:
        output_dir = os.path.join(
            os.path.dirname(os.path.abspath(args.input)),
            f"vaila_mediapipejump_{timestamp}",
        )
    base_name = os.path.splitext(os.path.basename(args.input))[0]
    per_file_dir = os.path.join(output_dir, base_name)
    os.makedirs(per_file_dir, exist_ok=True)
    try:
        phase_options = _load_jump_phase_options_from_toml(config_file=Path(args.config))
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1
    ok = process_mediapipe_data(args.input, per_file_dir, phase_options=phase_options)
    return 0 if ok else 1


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="vaila_and_jump: Vertical jump and MediaPipe jump analysis (GUI or CLI)."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=str,
        help="Input: CSV file (mode 3) or directory of CSVs (modes 1 and 2).",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        help="Path to vaila_and_jump_config.toml (required for mode 3 MediaPipe).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Output directory for results (default: next to input, timestamped).",
    )
    parser.add_argument(
        "-d",
        "--data-type",
        type=int,
        choices=[1, 2, 3, 4, 5],
        default=None,
        help=(
            "Data type: 1=Time of Flight, 2=Jump Height, 3=MediaPipe (single CSV + -c), "
            "4=Team batch MediaPipe (walk subfolders, one config TOML per athlete folder), "
            "5=Video + vertical reference (-i video directory, optional -c calibration TOML, "
            "runs vaila.cmj_video). Default: 3 when -i and -c given."
        ),
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Shortcut for -d 4: team batch over subfolders of -i (each with its own TOML).",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Force GUI mode (ignore -i/-c/-d).",
    )
    args = parser.parse_args()

    if args.gui or (not args.input and not args.config and not args.batch):
        vaila_and_jump()
        exit(0)

    # Infer data type when -i and -c given but -d omitted (backward compatible)
    data_type = args.data_type
    if args.batch and data_type is None:
        data_type = 4
    if data_type is None and args.input and args.config:
        data_type = 3

    if data_type == 5:
        if not args.input:
            print("For mode 5 (video + vertical reference), provide -i (video directory).")
            exit(1)
        try:
            try:
                from . import cmj_video
            except ImportError:
                import cmj_video  # ty: ignore[unresolved-import]
        except ImportError as exc:
            print(f"Error: could not load the CMJ video module (cmj_video): {exc}")
            exit(1)
        cmj_argv = ["run", "-i", args.input]
        if args.output:
            cmj_argv += ["-o", args.output]
        if args.config:
            cmj_argv += ["--calib", args.config]
        exit(cmj_video.main(cmj_argv))
    elif data_type == 4:
        if not args.input:
            print("For mode 4 (Team batch), provide -i (main directory of athlete folders).")
            exit(1)
        if not os.path.isdir(args.input):
            print(f"Error: -i must be a directory for mode 4, got: {args.input}")
            exit(1)
        report = process_team_batch(args.input, output_parent=args.output)
        exit(0 if report else 1)
    elif data_type == 3:
        if not args.input or not args.config:
            print("For mode 3 (MediaPipe), provide both -i (input CSV) and -c (config TOML).")
            exit(1)
        exit(_run_cli_mediapipe(args))
    elif data_type == 1:
        if not args.input:
            print("For mode 1 (Time of Flight), provide -i (directory containing CSVs).")
            exit(1)
        if not os.path.isdir(args.input):
            print(f"Error: -i must be a directory for mode 1, got: {args.input}")
            exit(1)
        process_all_files_in_directory(
            args.input, use_time_of_flight=True, output_parent=args.output
        )
        exit(0)
    elif data_type == 2:
        if not args.input:
            print("For mode 2 (Jump Height), provide -i (directory containing CSVs).")
            exit(1)
        if not os.path.isdir(args.input):
            print(f"Error: -i must be a directory for mode 2, got: {args.input}")
            exit(1)
        process_all_files_in_directory(
            args.input, use_time_of_flight=False, output_parent=args.output
        )
        exit(0)
    else:
        print(
            "For CLI mode, use -d 1 (Time of Flight), -d 2 (Jump Height), -d 3 (MediaPipe with -i and -c), "
            "-d 4 (team batch) or -d 5 (video + vertical reference)."
        )
        print("Use --gui to run the graphical interface.")
        exit(1)
