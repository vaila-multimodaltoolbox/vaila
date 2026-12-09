"""
================================================================================
Script: blender_viz.py
================================================================================

vailá - Multimodal Toolbox
© Paulo Santiago, Guilherme Cesar, Ligia Mochida, Bruno Bedo
https://github.com/vaila-multimodaltoolbox/vaila
Please see AUTHORS for contributors.

Author: Paulo Santiago
Version: 0.4.19
Created: 05 August 2026
Last Updated: 09 December 2026

Description:
    Launches Blender directly from vailá with a rec3d reconstruction or a
    SAM3+DINOv3 Visualize ID folder already imported and the scene correctly
    configured — the "Animation Blender" button in Frame C-C (Visualization).
    A camera-frame mesh (+Y down) is regenerated upright on Blender Z before
    launch; a lab DLT run that is already Z-up is left as written.

    Every rec3d run (rec3d.py and rec3d_one_dlt3d.py alike) writes a
    ``<base>_blender_skeleton_viz.py`` companion script next to its outputs.
    That script imports the BVH, builds the OBJ/PLY mesh sequence without any
    add-on, draws the skeleton bones, and — crucially — sets the scene rate
    and frame range LAST, which Blender's own BVH importer does not do
    (``update_scene_fps``/``update_scene_duration`` default to False, leaving
    a 631-frame 120 Hz capture in a 24 fps scene that stops at frame 250).

    Until now the user had to open Blender, load that script in the Text
    Editor and press Run Script. This module removes that step: it finds the
    companion script, discovers Blender (via ``VAILA_BLENDER`` env var, saved
    config, or standard system install paths), and launches it with
    ``--python <script>``.

Usage:
    # Open the latest rec3d reconstruction in a folder
    uv run python -m vaila.blender_viz -i /path/to/vaila_rec3d_YYYYMMDD_HHMMSS

    # Point directly at the companion script
    uv run python -m vaila.blender_viz -i /path/to/rec3d_..._blender_skeleton_viz.py

    # Force a companion script rebuild (e.g. if the folder was moved)
    uv run python -m vaila.blender_viz -i /path/to/run --regenerate

    # Headless / smoke-test mode (runs Blender in background, exits)
    uv run python -m vaila.blender_viz -i /path/to/run --background

    # GUI: omit arguments, or Frame C-C -> Visualization -> Animation Blender

License:
    This program is licensed under the GNU Affero General Public License v3.0.
================================================================================
"""

from __future__ import annotations

import glob
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

try:
    from .cli_highlight import print_gui_cli_mirror
    from .rec3d import (
        AXIS_CORRECTION_MONOCULAR,
        find_unreconstructed_markers,
        generate_blender_companion_script,
    )
except ImportError:  # standalone execution
    from cli_highlight import print_gui_cli_mirror  # ty: ignore[unresolved-import]
    from rec3d import (  # ty: ignore[unresolved-import]
        AXIS_CORRECTION_MONOCULAR,
        find_unreconstructed_markers,
        generate_blender_companion_script,
    )

COMPANION_SUFFIX = "_blender_skeleton_viz.py"
# Token the monocular companion writes. A stale script without it is rebuilt.
MONOCULAR_AXIS_MARKER = "AXIS_CORRECTION = 'monocular_y_down'"
CAMERA_FRAME_README_MARK = "Camera-frame mono (+Y down)"
# Metres. Ankles sit in +Y relative to the nose, and the head is not above
# the feet on Z — the camera frame, where +Y is down and Z is depth.
_CAMERA_ANKLE_NOSE_Y_MIN = 0.25
_CAMERA_NOSE_ANKLE_Z_MAX = 0.25

# Marker count -> preset in vaila/skeletons/. The count is the only reliable
# discriminator: the MAX marker index does not work, because
# sapiens2_goliath308's connection list tops out at p63 even though the layout
# has 308 markers.
SKELETON_PRESET_BY_MARKER_COUNT = {
    15: "fifa_body15.json",
    17: "yolo_coco17.json",
    21: "mediapipe_hand21.json",
    25: "openpose_body25.json",
    26: "halpe26.json",
    29: "soccerfield_calib29.json",
    32: "soccerfield_pitch32.json",
    33: "mediapipe_pose33.json",
    42: "mediapipe_hands42.json",
    70: "sam3dinov3_mhr70.json",
    75: "mediapipe_holistic75.json",
    133: "coco_wholebody133.json",
    308: "sapiens2_goliath308.json",
}


# ---------------------------------------------------------------------------
# User configuration (~/.vaila/vaila_config.toml)
# ---------------------------------------------------------------------------


def vaila_config_path() -> Path:
    """Location of the per-user vailá config file."""
    return Path.home() / ".vaila" / "vaila_config.toml"


def load_vaila_config() -> dict:
    """Read the user config, returning {} when absent or unreadable.

    Deliberately never raises: a corrupt config must not stop a user from
    opening Blender, it just falls back to auto-detection.
    """
    path = vaila_config_path()
    if not path.is_file():
        return {}
    try:
        import toml

        return toml.load(path)
    except Exception as exc:  # noqa: BLE001
        print(f">> vaila/blender_viz: ignoring unreadable config {path}: {exc}")
        return {}


def save_vaila_config(config: dict) -> bool:
    """Write the user config, returning whether it succeeded."""
    path = vaila_config_path()
    try:
        import toml

        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            toml.dump(config, fh)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f">> vaila/blender_viz: could not save config {path}: {exc}")
        return False


def remember_blender_executable(executable: str) -> bool:
    """Persist a Blender path so the user is only ever asked once."""
    config = load_vaila_config()
    config.setdefault("blender", {})["executable"] = str(executable)
    return save_vaila_config(config)


# ---------------------------------------------------------------------------
# Blender discovery
# ---------------------------------------------------------------------------


def blender_version(executable: str) -> str | None:
    """Return the reported version string, or None if this is not Blender.

    Running ``--version`` is what turns a wrong pick (a folder, a launcher
    script, the wrong binary) into an immediate, explainable failure instead
    of a window that never opens.
    """
    try:
        result = subprocess.run(
            [executable, "--version"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"Blender\s+([0-9][^\s]*)", result.stdout or "")
    return match.group(1) if match else None


def candidate_blender_paths() -> list[str]:
    """Plausible Blender locations for this OS, in preference order."""
    system = platform.system()
    candidates: list[str] = []
    which = shutil.which("blender")
    if which:
        candidates.append(which)
    if system == "Darwin":
        candidates += [
            "/Applications/Blender.app/Contents/MacOS/Blender",
            str(Path.home() / "Applications/Blender.app/Contents/MacOS/Blender"),
        ]
    elif system == "Windows":
        for root in (
            os.environ.get("PROGRAMFILES", r"C:\Program Files"),
            os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
        ):
            candidates += sorted(
                glob.glob(os.path.join(root, "Blender Foundation", "Blender *", "blender.exe")),
                reverse=True,  # newest version first
            )
    else:  # Linux / BSD
        candidates += [
            "/snap/bin/blender",
            "/usr/bin/blender",
            "/usr/local/bin/blender",
            "/var/lib/flatpak/exports/bin/org.blender.Blender",
            str(Path.home() / ".local/share/flatpak/exports/bin/org.blender.Blender"),
        ]
    # Preserve order while dropping duplicates.
    return list(dict.fromkeys(candidates))


def find_blender_executable(gui: bool = False, explicit: str | None = None) -> str | None:
    """Locate a working Blender executable.

    Order: ``--blender`` argument, ``VAILA_BLENDER``, the saved user config,
    ``PATH``, then this OS's usual install locations. In GUI mode a file
    dialog is the last resort, and whatever the user picks is remembered so
    the question is never asked twice.
    """
    ordered: list[str] = []
    if explicit:
        ordered.append(explicit)
    env = os.environ.get("VAILA_BLENDER")
    if env:
        ordered.append(env)
    saved = load_vaila_config().get("blender", {}).get("executable")
    if saved:
        ordered.append(str(saved))
    ordered += candidate_blender_paths()

    for candidate in dict.fromkeys(ordered):
        version = blender_version(candidate)
        if version:
            print(f">> vaila/blender_viz: using Blender {version} at {candidate}")
            return candidate

    if not gui:
        return None

    from tkinter import filedialog, messagebox

    messagebox.showwarning(
        "Blender not found",
        "vailá could not find Blender automatically.\n\n"
        "Select the Blender executable (on macOS it is inside "
        "Blender.app/Contents/MacOS/Blender).\n\n"
        "The choice is saved, so you will only be asked once.",
    )
    chosen = filedialog.askopenfilename(title="Select the Blender executable")
    if not chosen:
        return None
    version = blender_version(chosen)
    if not version:
        messagebox.showerror(
            "Not a Blender executable",
            f"{chosen}\n\ndid not respond to --version as Blender. "
            "Pick the executable itself, not a folder or a shortcut.",
        )
        return None
    remember_blender_executable(chosen)
    print(f">> vaila/blender_viz: using Blender {version} at {chosen} (saved to config)")
    return chosen


# ---------------------------------------------------------------------------
# Companion-script resolution and regeneration
# ---------------------------------------------------------------------------


def parse_bvh_header(bvh_path) -> tuple[int, float] | None:
    """Recover ``(n_frames, point_rate)`` from a BVH MOTION header.

    The exporter writes ``Frame Time`` with 9 decimals precisely so fractional
    capture rates (NTSC-derived 119.88012001 Hz, say) survive this round trip;
    6 decimals would read back as 119.875330 Hz.
    """
    n_frames = None
    frame_time = None
    try:
        with open(bvh_path, encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped.startswith("Frames:"):
                    n_frames = int(stripped.split(":", 1)[1])
                elif stripped.startswith("Frame Time:"):
                    frame_time = float(stripped.split(":", 1)[1])
                    break  # Frame Time always follows Frames; motion data next
    except (OSError, ValueError) as exc:
        print(f">> vaila/blender_viz: could not read BVH header from {bvh_path}: {exc}")
        return None
    if not n_frames or not frame_time or frame_time <= 0:
        return None
    return n_frames, 1.0 / frame_time


def read_c3d_rate(c3d_path) -> float | None:
    """POINT:RATE from a C3D, or None if it cannot be read.

    Preferred over the BVH-derived rate when the two agree: the BVH stores a
    frame *time* that has to be inverted, so 120 Hz comes back as
    120.0000048, whereas the C3D stores the rate itself.
    """
    try:
        import ezc3d

        c3d = ezc3d.c3d(str(c3d_path))
        rate = float(c3d["parameters"]["POINT"]["RATE"]["value"][0])
    except Exception:  # noqa: BLE001 - optional refinement, never fatal
        return None
    return rate if rate > 0 else None


def skeletons_dir() -> Path:
    """Directory holding the shipped skeleton connection presets."""
    return Path(__file__).resolve().parent / "skeletons"


def infer_skeleton_preset(n_markers: int) -> str | None:
    """Path to the preset matching this marker count, or None if unknown.

    An unknown count is not an error: the generator falls back to its built-in
    MediaPipe connections, which is better than refusing to open Blender.
    """
    filename = SKELETON_PRESET_BY_MARKER_COUNT.get(n_markers)
    if not filename:
        return None
    path = skeletons_dir() / filename
    return str(path) if path.is_file() else None


def find_run_file_base(run_dir) -> str | None:
    """The ``rec3d_<timestamp>`` base name shared by a run's output files."""
    run_dir = Path(run_dir)
    for bvh in sorted(run_dir.glob("*.bvh")):
        if (run_dir / f"{bvh.stem}.csv").is_file():
            return bvh.stem
    csvs = [p for p in sorted(run_dir.glob("*.csv")) if not p.stem.endswith("_mesh_alignment")]
    return csvs[0].stem if csvs else None


def _read_text_head(path: Path, limit: int | None = 65536) -> str:
    try:
        with path.open(encoding="utf-8", errors="replace") as fh:
            return fh.read(limit)
    except OSError:
        return ""


def run_is_lab_align(run_dir) -> bool:
    """True when the folder is a lab align that is already Z-up.

    ``monocular_dlt_align`` and ``monocular_planar_align`` write their own
    README and a BVH that Blender's importer already stands up. Those runs
    must not get the camera-frame rotation.
    """
    run_dir = Path(run_dir)
    for pattern in ("README_monocular_dlt*", "README_monocular_planar*"):
        if any(path.is_file() for path in run_dir.glob(pattern)):
            return True
    return False


def _readme_says_camera_y_down(run_dir: Path) -> bool:
    for readme in run_dir.glob("README*"):
        if readme.is_file() and CAMERA_FRAME_README_MARK in _read_text_head(readme):
            return True
    return False


def _mhr70_csv_is_camera_y_down(path: Path) -> bool:
    """Ankles in +Y vs the nose, and the head not above the feet on Z."""
    try:
        import pandas as pd

        frame = pd.read_csv(path)
        needed = ["p0_y", "p0_z", "p13_y", "p13_z", "p14_y", "p14_z"]
        if any(column not in frame.columns for column in needed):
            return False
        nose_y = pd.to_numeric(frame["p0_y"], errors="coerce")
        nose_z = pd.to_numeric(frame["p0_z"], errors="coerce")
        ankle_y = pd.concat(
            [
                pd.to_numeric(frame["p13_y"], errors="coerce"),
                pd.to_numeric(frame["p14_y"], errors="coerce"),
            ],
            axis=1,
        ).mean(axis=1)
        ankle_z = pd.concat(
            [
                pd.to_numeric(frame["p13_z"], errors="coerce"),
                pd.to_numeric(frame["p14_z"], errors="coerce"),
            ],
            axis=1,
        ).mean(axis=1)
        dy = (ankle_y - nose_y).median()
        dz = (nose_z - ankle_z).median()
        if pd.isna(dy) or pd.isna(dz):
            return False
        return float(dy) > _CAMERA_ANKLE_NOSE_Y_MIN and float(dz) < _CAMERA_NOSE_ANKLE_Z_MAX
    except (OSError, ValueError, ImportError):
        return False


def camera_frame_needs_monocular_correction(run_dir) -> bool:
    """True when this folder's 3D is camera-frame (+Y down), not lab Z-up.

    A lab-align README wins outright. Otherwise the Visualize ID README
    phrase is enough, and so is an MHR70 CSV whose ankles sit in +Y
    relative to the nose while the head is not above the feet on Z.
    """
    run_dir = Path(run_dir)
    if not run_dir.is_dir() or run_is_lab_align(run_dir):
        return False
    if _readme_says_camera_y_down(run_dir):
        return True
    csvs = list(run_dir.glob("*_mhr70_rec3d.csv")) + list(run_dir.glob("*_mhr70_3d.csv"))
    return any(_mhr70_csv_is_camera_y_down(path) for path in csvs)


def companion_has_monocular_correction(script_path) -> bool:
    """True when the companion already applies the camera-frame rotation."""
    return MONOCULAR_AXIS_MARKER in _read_text_head(Path(script_path), limit=None)


def regenerate_companion_script(run_dir) -> str | None:
    """Rebuild the Blender companion script from a run's own output files.

    Everything the generator needs is recoverable from the folder: the frame
    count and capture rate from the BVH header, the marker layout and the
    never-reconstructed markers from the reconstruction CSV, and the mesh
    directory by name. This is what lets the button work on runs produced
    before the companion script existed, or whose script was lost.
    """
    import pandas as pd

    run_dir = Path(run_dir)
    file_base = find_run_file_base(run_dir)
    if not file_base:
        print(f">> vaila/blender_viz: no rec3d output found in {run_dir}")
        return None

    csv_path = run_dir / f"{file_base}.csv"
    if not csv_path.is_file():
        print(f">> vaila/blender_viz: missing {csv_path.name}; cannot regenerate the script")
        return None
    df = pd.read_csv(csv_path)
    markers = [c for c in df.columns if c.endswith("_x") and c.startswith("p")]

    header = parse_bvh_header(run_dir / f"{file_base}.bvh")
    if header:
        n_frames, point_rate = header
    else:
        n_frames, point_rate = len(df), 120.0
        print(
            f">> vaila/blender_viz: no readable BVH header; assuming {point_rate} Hz "
            f"over {n_frames} frames"
        )
    # Refine with the C3D's stored rate when the two describe the same take;
    # a large disagreement means the C3D belongs to something else, so keep
    # the BVH value, which is what the animation itself was written against.
    c3d_rate = read_c3d_rate(run_dir / f"{file_base}_m.c3d")
    if c3d_rate and abs(c3d_rate - point_rate) / point_rate < 0.005:
        point_rate = c3d_rate

    mesh_dir = None
    for name in ("meshes_obj", "meshes_ply"):
        if (run_dir / name).is_dir():
            mesh_dir = name
            break

    skeleton = infer_skeleton_preset(len(markers))
    print(
        f">> vaila/blender_viz: regenerating companion script for {file_base} "
        f"({len(markers)} markers, {n_frames} frames, {point_rate:.6f} Hz, "
        f"skeleton={os.path.basename(skeleton) if skeleton else 'default'}, "
        f"mesh={mesh_dir or 'none'})"
    )
    axis_correction = (
        AXIS_CORRECTION_MONOCULAR if camera_frame_needs_monocular_correction(run_dir) else None
    )
    if axis_correction:
        print(f">> vaila/blender_viz: camera-frame (+Y down) -> Blender Z-up ({axis_correction})")
    return generate_blender_companion_script(
        str(run_dir),
        file_base,
        skeleton_json_path=skeleton,
        point_rate=point_rate,
        n_frames=n_frames,
        mesh_dir=mesh_dir,
        unreconstructed_markers=find_unreconstructed_markers(df),
        axis_correction=axis_correction,
    )


def resolve_companion_script(target, regenerate: bool = False) -> str | None:
    """Turn a user selection into a runnable companion script.

    `target` may be the script itself or a rec3d run directory. For a
    directory the newest ``*_blender_skeleton_viz.py`` wins, and one is
    generated when none exists (or when `regenerate` forces a rebuild, which
    is the fix for a script whose recorded paths point somewhere stale).
    """
    path = Path(target)
    if path.is_file():
        if path.suffix != ".py":
            print(f">> vaila/blender_viz: {path} is not a Python script")
            return None
        if path.name.endswith(COMPANION_SUFFIX) and _stale_camera_companion(path.parent, path):
            rebuilt = regenerate_companion_script(path.parent)
            return rebuilt or str(path)
        return str(path)
    if not path.is_dir():
        print(f">> vaila/blender_viz: no such file or directory: {path}")
        return None

    if regenerate:
        return regenerate_companion_script(path)
    scripts = sorted(path.glob(f"*{COMPANION_SUFFIX}"), key=lambda p: p.stat().st_mtime)
    if scripts and _stale_camera_companion(path, scripts[-1]):
        rebuilt = regenerate_companion_script(path)
        return rebuilt or str(scripts[-1])
    if scripts:
        return str(scripts[-1])
    return regenerate_companion_script(path)


def _stale_camera_companion(run_dir, script_path) -> bool:
    """A camera-frame folder whose companion still loads the mesh lying down."""
    if not camera_frame_needs_monocular_correction(run_dir):
        return False
    if companion_has_monocular_correction(script_path):
        return False
    print(
        ">> vaila/blender_viz: camera-frame companion is +Y down; "
        "regenerating it upright before Blender opens"
    )
    return True


# ---------------------------------------------------------------------------
# Launch
# ---------------------------------------------------------------------------


def build_blender_argv(script_path, blender_executable, background: bool = False) -> list[str]:
    """Argv that makes Blender run the companion script on startup.

    The companion script calls ``main()`` at module bottom, so ``--python`` is
    all it takes — no ``--python-expr`` wrapper and no add-on.
    """
    argv = [str(blender_executable)]
    if background:
        argv.append("-b")
    argv += ["--python", str(script_path)]
    return argv


def launch_blender(script_path, blender_executable, background: bool = False):
    """Start Blender without blocking the caller.

    Non-blocking on purpose: the vailá Tk main loop has to keep running while
    Blender is open, and Blender's own window is where the user works next.
    """
    argv = build_blender_argv(script_path, blender_executable, background=background)
    print(">> vaila/blender_viz: " + " ".join(argv))
    return subprocess.Popen(argv)


def format_blender_viz_cli(target, blender_executable=None, background=False, regenerate=False):
    """Copy-pasteable CLI equivalent of a GUI run.

    Uses the ``>>`` prefix convention rather than ``[brackets]``: absl logging,
    pulled in by mediapipe/opencv, silently eats bracketed stdout prefixes.
    """
    parts = ["uv run python -m vaila.blender_viz", f"-i {target}"]
    if blender_executable:
        parts.append(f"--blender {blender_executable}")
    if regenerate:
        parts.append("--regenerate")
    if background:
        parts.append("--background")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def run_blender_viz() -> None:
    """GUI entry point — called from vaila.py (Frame C-C: Animation Blender)."""
    from tkinter import filedialog, messagebox

    print("=" * 80)
    print("vailá - Animation Blender")
    print("=" * 80)

    target = filedialog.askdirectory(
        title="Select a rec3d or Visualize ID directory (vaila_rec3d_* or *_visualized_id_*)"
    )
    if not target:
        # Second chance for users who would rather point at the script itself.
        target = filedialog.askopenfilename(
            title="Or select a *_blender_skeleton_viz.py script",
            filetypes=[("Blender companion script", "*.py"), ("All files", "*.*")],
        )
    if not target:
        print(">> vaila/blender_viz: cancelled")
        return

    script_path = resolve_companion_script(target)
    if not script_path:
        messagebox.showerror(
            "No visualization script",
            f"Could not find or build a Blender companion script for:\n{target}\n\n"
            "Select a rec3d or Visualize ID directory (the one holding the .bvh, "
            "the .csv, or meshes_obj/) or the *_blender_skeleton_viz.py script itself.",
        )
        return

    blender_executable = find_blender_executable(gui=True)
    if not blender_executable:
        messagebox.showerror(
            "Blender not found",
            "vailá needs Blender to show this animation.\n\n"
            "Install it from https://www.blender.org/download/ , or set the "
            "VAILA_BLENDER environment variable to its full path.",
        )
        return

    print_gui_cli_mirror("vaila/blender_viz", format_blender_viz_cli(target, blender_executable))

    try:
        launch_blender(script_path, blender_executable)
    except OSError as exc:
        messagebox.showerror("Could not start Blender", f"{blender_executable}\n\n{exc}")
        return

    messagebox.showinfo(
        "Blender launching",
        f"Blender is opening with:\n{os.path.basename(script_path)}\n\n"
        "The BVH, mesh sequence, skeleton bones, scene rate and frame range "
        "are all set up automatically — just press SPACE to play.",
    )


def main(argv=None) -> int:
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Open a vailá rec3d reconstruction or a SAM3+DINOv3 Visualize ID "
            "folder in Blender, fully set up."
        ),
    )
    parser.add_argument(
        "-i",
        "--input",
        dest="target",
        help=("rec3d run directory, a Visualize ID folder, or a *_blender_skeleton_viz.py script"),
    )
    parser.add_argument(
        "--blender",
        dest="blender",
        default=None,
        help="Path to the Blender executable (otherwise auto-detected)",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Rebuild the companion script from the run's own files before launching",
    )
    parser.add_argument(
        "--background",
        action="store_true",
        help="Run Blender headless (-b): useful to verify a scene without a window",
    )
    args = parser.parse_args(argv)

    if not args.target:
        run_blender_viz()
        return 0

    script_path = resolve_companion_script(args.target, regenerate=args.regenerate)
    if not script_path:
        print(">> vaila/blender_viz: no companion script could be resolved")
        return 1

    blender_executable = find_blender_executable(gui=False, explicit=args.blender)
    if not blender_executable:
        print(">> vaila/blender_viz: Blender not found. Pass --blender PATH or set VAILA_BLENDER.")
        return 1

    process = launch_blender(script_path, blender_executable, background=args.background)
    if args.background:
        return process.wait()
    return 0


if __name__ == "__main__":
    sys.exit(main())
