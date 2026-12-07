"""
================================================================================
Pixel Coordinate Tool - getpixelvideo.py
================================================================================
*vailá* – Multimodal Toolbox
Authors: Prof. Dr. Paulo R. P. Santiago and Rafael L. M. Monteiro
https://github.com/vaila-multimodaltoolbox/vaila
Date: 22 July 2025
Update: 07 December 2026
Version: 0.4.19
Python Version: 3.12.16

Description:
------------
Mark and save pixel coordinates on video frames or still-image sequences
(PNG, JPEG, BMP, TIFF, WebP), with zoom,
pan, frame navigation, and multiple marker modes. CSV coordinates are saved as
integers where applicable. Marker backups go to ``.vaila_markers_history/`` (latest
100 per video).

Frame numbers are video timestamps (round(t * fps), first frame 0) whether paused,
stepping, or playing, so videos with dropped frames (gaps in the timestamps) show the
same image for a frame number in every mode (``VideoFrameSource``).

AI Track & JIT Online Learning (toolbar AI Track button / T key):
  - Semi-automatic tracking: NCC + sub-pixel parabolic refinement + 2D Gaussian
    spatial prior + Kalman-filter velocity prediction + online linear appearance model.
  - JIT Training & Checkpoint Persistence: every manual marker placement/adjustment
    retrains the online model on-the-fly. The network lives in the AI models folder you
    choose (``--ai-models DIR``, else ``VAILA_AI_MODELS_HOME``, else ``~/.vaila/ai_models.json``,
    asked once in a dialog the first time AI Track saves; without any of them the legacy
    ``vaila/models/ai_tracker`` inside vailá is used, with no backup): one checkpoint per
    feature space, ``<folder>/ai_tracker/discriminators/discriminator_<profile>__<key>.npz``
    (key ``classic``, or ``<backbone>-<sha8>`` with Deep), plus the points you placed by hand
    as samples for retraining (``<folder>/ai_tracker/samples/``), with up to 10 previous
    versions in ``history/``. It is saved when AI Track is turned OFF, on Save (Ctrl+S), when
    the Net button opens its window and when the window closes or switches video, even with
    AI Track still ON. The **Net** toolbar button (right of Deep) opens the AI Track network
    window (``python -m vaila.ai_tracker_hub gui``): folder, Hugging Face download/upload,
    retrain, restore a version.
    Subsequent sessions load and incrementally update the checkpoint via sample-count
    weighted averaging (transfer learning), preventing catastrophic forgetting.
  - Deep NN Features: optional ResNet50/ResNet152/MobileNetV3/EfficientNet semantic
    embedding via PyTorch/CUDA. Backbone weights live under ``vaila/models/ai_tracker/``
    (browse or download clean official ImageNet checkpoints when missing); also
    optionally concatenated into the retrained online discriminator's feature vector.
  - Track CSV at start-up: ``--track-csv PATH`` loads a tracking CSV without the dialog (the
    FreeKiki "Ball track in getpixelvideo" button passes the ball pixel track this way); save the
    corrections with Save and run ``freekiki.py detect-3d --ball-csv <markers.csv>``.
  - Shape & Batch: point/circle/box region features, Shift+T batch RTS smoothing.
  - Ground Truth Preservation: existing manual coordinates are never overwritten.

Template Marker Mode (toolbar Template / ``Tpl:`` button):
  - **Free** — variable-length markers
  - **Soccer-Kiki** — pitch guide (``soccerfield_kiki.csv`` / dataset keypoints;
    internal mode id ``fifa`` kept for TOML/CLI compatibility)
  - **FreeKiki** — kiki49 (49 field KPs) correction session. **Load** a freekiki
    detect output (its CSV or folder) to edit its predictions. Right-click picks a
    point, left-click places it, Del / Del Range = "not visible", F10 accept ghost,
    F3 frame OK, X discard a bad frame (hidden from navigation; Shift+X shows them), PgDn next draft, F9 save dataset folder (F2 predict, F4 save
    session). **Tpl: → L = FreeKiki Load** / ``--freekiki-run DIR``: point at a
    freekiki detect run or batch folder; the original video opens in correction mode. Ghosts: cyan circle = AI point below kp_conf,
    pink cross = field-homography projection. Only complete frames (every visible
    point labelled or hidden) can be marked reviewed / exported.
  - Pose / hand presets from ``vaila/skeletons/`` via dialog (MediaPipe 33,
    YOLO 17, OpenPose 25, Halpe 26, FIFA Body-15, SAM3+DINOv3 70, Sapiens2 308,
    Hand 21 / Hands 42 / Holistic 75, COCO WholeBody 133)

FIFA mode (``--fifa`` / ``--fifa-dataset DIR`` / **Template:FIFA** toolbar button or ``K`` / TOML):
  Configure fixed keypoint count, start index, and 0/1-based headers via a
  **TOML** template (no Tk config dialog).
  Default FIFA slot layout uses **48** pitch keypoints (idx **0 = top_left_corner**).
  Save writes a **sparse** matrix (empty cells for unmarked KPs).

  **CALIB** toolbar button (``Shift+Q``) builds/loads planar calibration
  (line / plane DLT2D / REF3D→planar); **MEASURE** (``Q``) is measure-only.
  Pitch Guide (``G`` or button):
  **Visual only** — field overlay + optional reference image (``V`` toggles).
  Soccer-field Guide loads ``vaila/models/soccerfield_kiki.csv`` (49 pts) so you
  can walk and mark those named points; FIFA-dataset labeling still uses
  ``soccerfield_ref3d_fifa_dataset.csv`` when ``prefer_fifa_dataset=True``.
  Same left/right click, TAB, and **Ctrl+G** (Go KP) behaviour as with the guide off.

1-line mode (``C`` / toolbar **Mode: 1-line**), one row of points p0..pN:
  The pixel file of a DLT2D / DLT3D calibration (``dlt2d.py`` / ``dlt3d.py``). Left
  click adds the next point, right click removes the last one, TAB selects a point
  to re-place or remove. Every point shows on every frame (green = clicked in this
  frame, cyan ring = another frame or video). **F8** with 1-line on opens the next
  video (**Add video** button) and keeps the points, so one row can be built over
  several videos (fixed camera, calibration object moved between them);
  ``--one-line CSV`` opens a video
  with the points of a saved file. Save writes ``<video>_markers_1_line.csv`` next
  to the video open at that moment, plus a ``.toml`` with the video and frame of
  each point.

Quick Measure / CALIB + MEASURE (see ``vaila/quickmeasure.py``):
  **CALIB** first (optional): Line (2 clicks + length), Plane (4 clicks +
  width/height → DLT2D), REF3D (``.ref3d`` + drop axis → planar ``rec2d``),
  load file, or skip. Scope: **default** (whole video) or **this frame**.
  Line/Plane clicks show named points, live edge previews, and dimension labels;
  after the last click, review the completed geometry and press ``Enter`` to
  type the real measurement(s), or right-click to correct a point.
  Future DLT3D (11 params) is reserved. **MEASURE** then uses digit keys:
  ``1`` distance, ``2`` area, ``3`` angle, ``4`` velocity, ``5`` acceleration,
  ``6`` level (H+V laser guide + axis-snapped tape). Kick Measure modes (need a
  ``camera3d`` calibration, i.e. ``--kick-run``): ``7`` height (base + top), ``8`` line
  plane (distance along the kick line + height of every ball click), ``9`` event time,
  ``0`` ball spin (rps / rpm), ``,`` arc / curve, ``.`` height guide lines.
  Each completed set is drawn on the image with its value. ``Enter`` closes an
  area polygon or opens the save menu. Toolbar **Clear** / Backspace wipe drawn
  feedback (keeps calib). ``Ctrl+Z`` / ``Ctrl+Y`` undo/redo measure actions while
  MEASURE is on. Hover shows pixel and real-world coords when calibrated. The
  first save creates one ``processed_quickmeasure_<timestamp>/`` for the session
  and later saves update its CSVs and didactic HTML report. Velocity/accel need
  FPS: metadata supplies it automatically; ``I`` or the **FPS … Hz** button
  overrides it. Recompute via
  ``uv run python -m vaila.quickmeasure --points-csv POINTS.csv --measure distance``.

Kick Measure (``--kick-run DIR`` or ``Tpl: -> K``):
  Open a FreeKiki ``kick_analysis_*`` folder to measure on its reference (or other) camera,
  in any frame, in metres of the pitch: ``uv run --no-sync vaila/getpixelvideo.py
  --kick-run DIR -f VIDEO`` (``-f`` optional: the reference video is used). The camera of every
  frame (DLT3D of the pipeline, or solved / approximate where it had none) becomes one
  ``camera3d`` calibration, so keys ``1``-``6`` give real metres; the ball track becomes the
  editable marker p0 (AI Track still works) and the SAM people are drawn with box, ID, foot
  point and ``ID n . (x, y) m``. Hover shows ``Real: (x, y) m`` (``[approx. camera]`` when the
  frame had no calibration); in mode ``8`` the HUD shows s, z, v and a of the current frame.
  The ball is an actor: the **BALL** row above the people list (or a click on the ball) selects
  it, and Speed, **Position on the pitch** (x, y m) and distance to a person work for it on every
  frame (flight frames missing in ``ball_3d.csv`` come from the pixel track, marked ``~``); with
  the ball as the active actor a click on the video places it (marker p0) and the metrics and the
  export follow.   The panel also has the metric **Ball speed** (no person needed, written next to
  the ball),
  **Ball track -> plane** (the whole ball track goes into the plane of the line of mode ``8``:
  s, z, speed and acceleration with no click per frame) and, in step 1, **Load DLT2D / DLT3D**
  (a fixed-camera one-row ``.dlt3d`` / ``.dlt2d`` or a per-frame file, for the free measures;
  **Back to the run camera** undoes it). An export of a run with no ``<stem>_3d_*`` folder uses
  the newest one next to the video or asks for it. Speed display has 3 states: **m/s and
  km/h together** (default, ``11.2 m/s (40.3 km/h)``), **m/s**, **km/h**. The toolbar **Spd** button (top
  row, next to FPS, always there) cycles them and Kick panel step 3 shares the same state; start in
  one with ``--speed-unit {both,m/s,km/h}``. The choice survives F8; stored CSVs stay in m/s.

Per-frame calibration (``--calib-frames FILE``):
  ``<stem>_frames.dlt3d`` (the camera of every video frame) / ``<stem>_frames.dlt2d`` written next
  to the SAM 3 outputs calibrate the video in metres in any frame (``camera3d``). Loaded by
  ``--calib-frames``, CALIB ``L``, ``--kick-run``, Load Tracking CSV of the SAM 3 folder, or on
  opening a video that has ``kick_analysis_*/work/<stem>/sam3dinov3/...`` next to it (only when the
  session has no calibration yet). Frames whose camera is ``approximate`` show a HUD warning.

Pose / ML:
  **F9** exports a YOLO-pose layout (``data.yaml``, train/val/test, may write
  ``keypoints.json`` when names are known). **Ctrl+E** / Save ML: choose
  **pose** or **detect**, split presets, **PNG** images, plus ``all_labels/``.
  **Rename** (toolbar / Ctrl+N outside labeling): map ``p0/p1…`` slots to COCO-80
  or custom class/keypoint names before Save ML. Detect datasets train via
  ``yolotrain``; both pose and detect feed **Train AI Tracker**
  (``vaila/ai_tracker_train.py``) for backbone ``.pth`` / discriminator ``.npz``.

How to use:
------------
1. Run ``uv run vaila/getpixelvideo.py`` (no args opens one file picker), or pass CLI paths.
   Video / single still image / image sequence are auto-detected (pick any frame in a
   folder of PNG, JPEG, BMP, TIFF, or WebP).
2. Optional: Load existing markers (Load button).
3. Mark, TAB between slots, **Ctrl+G** to jump to a keypoint number, Save.

Load Track CSV (smart loader, button next to the Load Track CSV button):
  - Auto-detects: SAM3 ``sam_tracks.csv`` / ``sam_bbox_tracks.csv`` / ``sam_frames_meta.csv``
    (normalised) / ``sam_points.csv``, Sapiens2 ``sapiens_bbox_tracks.csv`` /
    ``*_sapiens_vaila.csv`` (long pose, pick ``person_id``), vailá YOLO
    ``all_id_detection.csv``, per-id YOLO ``person_id_NN.csv``.
  - Sapiens2 wide pose: use the regular **Load** button on
    ``<stem>_id_NN_sapiens_pose.csv`` or ``<stem>_getpixelvideo_pose.csv``.
  - For bbox formats, a dialog first chooses overlay text:
    ``1=colored boxes only 2=ID 3=ID+confidence``. A second dialog asks the
    anchor for bbox -> marker conversion: ``1=center 2=bottom 3=top 4=left
    5=right``. **Enter now defaults to SKIP** (keep the boxes): this is the
    right choice for SAM/YOLO multi-object tracks, because Save then exports a
    one-box-per-player YOLO **DETECTION** dataset. Converting boxes to markers
    is only for keypoints; F9 would then make a single-object POSE dataset that
    cannot detect players individually (yolotrain blocks it). For per-player
    detection prefer ``uv run python -m vaila.sam_to_yolo build --sam-tracks
    sam_tracks.csv --video VIDEO.mp4 --class-name person``.

CLI (non-exhaustive; ``-h`` / ``--help`` prints a short summary):
  ``-f, --file`` — video, single still image (png/jpg/jpeg/bmp/tif/tiff/webp),
  or a directory of those frames (a subfolder with images is resolved).
  ``-d, --dir`` / ``--sequence DIR`` — still-image sequence folder.
  ``--dataset DIR``, ``--fifa``, ``--fifa-dataset [DIR]``.

Examples::

    uv run vaila/getpixelvideo.py --help
    uv run vaila/getpixelvideo.py -f VIDEO.mp4
    uv run vaila/getpixelvideo.py -d /path/to/image_frames
    uv run vaila/getpixelvideo.py -f VIDEO.mp4 --fifa-dataset /path/to/unified

Key bindings (see in-app **H** help for full list):
  Ctrl+G                Go to keypoint (Go KP dialog)
  Del Range button      Delete marker list/range (e.g. 0,3,7 or 1:10) across frames
  Swap Range button     Swap paired marker lists/ranges across frames
  Ctrl+E                Save ML dataset (pose|detect + split + PNG + all_labels)
  Ctrl+N                Rename marker slots (COCO/custom) when not in Labeling
  F9                    Export YOLO-pose dataset from markers
  Shift+← / Shift+→     Jump prev/next frame that has markers
  Marker timeline strip Click or drag (above scrub bar) to jump
  Marker toolbar       Template (``Tpl:`` dialog: Free / Soccer-Kiki / skeletons); TOML via ``K`` when Soccer-Kiki; Mode (Mark/Seq/1-line)
  Ctrl+I / EditMode    Toggle VISUAL (safe browse) ↔ INSERT (edit markers)
  Ctrl+Z               Undo last marker edit (INSERT); in MEASURE undo last measure
  Ctrl+Y               Redo last measure action (MEASURE mode only)
  Clear (toolbar)      Wipe MEASURE draft / points / drawn results (keeps calib)
  Restore button       Revert markers to session open / last successful Save

New in 0.4.3:
  CALIB / CALIB-scope option dialogs use a multi-line column layout (one option
  per line) so long prompts fit the pygame window; ``show_input_dialog`` renders
  newline-separated prompts.
  ``Tpl:`` opens a column dialog listing Free, Soccer-Kiki, and all pose
  presets from ``vaila/skeletons/`` (SAM3D70, Sapiens308, OpenPose, …).
  Pitch-guide mode shows button caption ``Soccer-Kiki`` (no FIFA / no Tpl:).

New in 0.4.2:
  VISUAL mode (default on open) blocks marker edits; INSERT enables normal marking.
  Ctrl+Z undoes discrete marker edits; Restore jumps to last Save (or open).

New in 0.3.65:
  YOLO dataset exports (detect + pose) now default to a **temporal** split
  (chronological train/val/test blocks) instead of a random shuffle, so
  near-duplicate consecutive video frames no longer leak between train and val
  and inflate mAP. Pass ``split_mode="random"`` to restore the old behaviour.

New in 0.5.x / earlier:
  F9 pose export; labeling mode; swap markers; playback tweaks.

License:
--------
This program is licensed under the GNU Affero General Public License v3.0.
For more details, visit: https://www.gnu.org/licenses/agpl-3.0.html
Visit the project repository: https://github.com/vaila-multimodaltoolbox/vaila

================================================================================
"""

import bisect
import contextlib
import copy
import dataclasses
import glob
import io
import json
import math
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from contextlib import redirect_stderr, suppress
from pathlib import Path
from typing import Any, cast

from rich import print

try:
    from .cli_highlight import highlight
except ImportError:
    from cli_highlight import highlight  # ty: ignore[unresolved-import]

try:
    from . import quickmeasure
except ImportError:
    import quickmeasure  # ty: ignore[unresolved-import]

try:
    from . import kick_measure
except ImportError:
    import kick_measure  # ty: ignore[unresolved-import]

try:
    from . import kick_panel
except ImportError:
    import kick_panel  # ty: ignore[unresolved-import]

try:
    from . import skeleton_catalog
except ImportError:
    import skeleton_catalog  # ty: ignore[unresolved-import]

try:
    from . import getpixelvideo_help as gpv_help
except ImportError:
    import getpixelvideo_help as gpv_help  # ty: ignore[unresolved-import]

try:
    from . import ref3d_builder
except ImportError:
    import ref3d_builder  # ty: ignore[unresolved-import]

try:
    from . import ai_tracker_store
except ImportError:
    # Script mode (``uv run vaila/getpixelvideo.py``): take the PACKAGE module, the one
    # ``vaila.tracking`` imports, so ``--ai-models`` (set_session_home) reaches the tracker.
    from vaila import ai_tracker_store

if platform.system() == "Linux":
    os.environ["SDL_VIDEODRIVER"] = "x11"
    os.environ["SDL_RENDER_DRIVER"] = "software"
    # Additional variables to suppress OpenGL/EGL warnings
    os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
    os.environ["SDL_VIDEO_X11_FORCE_EGL"] = "0"
    os.environ["QT_LOGGING_RULES"] = "*.debug=false;qt.qpa.*=false"

    # Suppress stderr during imports to hide EGL warnings
    # These warnings come from both pygame and cv2 on some Linux systems
    f = io.StringIO()
    with redirect_stderr(f):
        import cv2
        import pygame

    # Import cv2 again normally to ensure it's available in the global scope
    import cv2
else:
    import cv2
    import pygame

# Optional imports for advanced features
try:
    import mediapipe as mp

    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    print("Warning: MediaPipe not found. Pose estimation features will be disabled.")

try:
    import ultralytics

    # Mute YOLO unnecessary logs
    def _mute_ultralytics_checks(verbose=True, device=""):
        return None

    ultralytics.checks = cast(Any, _mute_ultralytics_checks)
    from ultralytics import YOLO

    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("Warning: Ultralytics (YOLO) not found. Advanced pose estimation will be limited.")

import os
from datetime import datetime

import numpy as np
import pandas as pd

try:
    from .ffmpeg_utils import numbering_fps, timestamp_frame_number
except ImportError:
    from ffmpeg_utils import (  # ty: ignore[unresolved-import]
        numbering_fps,
        timestamp_frame_number,
    )

try:
    from .scout_getpixel_sync import write_sync_state as _write_scout_sync
except ImportError:
    try:
        from scout_getpixel_sync import write_sync_state as _write_scout_sync
    except ImportError:
        _write_scout_sync = None  # type: ignore[assignment]

# Optional import for TOML support (Python 3.11+)
try:
    import tomllib

    TOML_AVAILABLE = True
except ImportError:
    TOML_AVAILABLE = False
    print("Warning: tomllib not found. TOML configuration features will be disabled.")

# Product mark: always lowercase with acute accent; use italic=True when drawing with pygame.font.
VAILA_MARK = "vailá"

# Visible build stamp (keep aligned with the module docstring header).
GETPIXELVIDEO_VERSION = "0.4.19"
# FreeKiki review panel / point list background opacity (0 = invisible, 255 = solid).
FREEKIKI_PANEL_ALPHA = 140


def blit_translucent(surface, rect, rgb, alpha: int) -> None:
    """Fill ``rect`` on ``surface`` with a semi-transparent colour (image stays visible)."""
    box = pygame.Surface(rect.size, pygame.SRCALPHA)
    box.fill((*rgb, alpha))
    surface.blit(box, rect.topleft)


# Toolbar buttons as last drawn: id -> rect in window coordinates. The hint shown when
# the mouse is over a button looks it up here (ids are the keys of
# ``getpixelvideo_help.TOOLBAR_HINTS``).
TOOLBAR_HIT_RECTS: dict[str, Any] = {}

# Language of the H help screen and of the toolbar hints ("en" | "pt"); L in the help
# screen changes it, and it stays for the videos opened afterwards with F8.
HELP_STATE: dict[str, str] = {"lang": "en"}


def ref3d_guide_page(lang: str) -> str:
    """The illustrated REF3D calibration guide (vaila/help) in the help language."""
    return "ref3d_guide_pt.html" if lang == "pt" else "ref3d_guide.html"


def open_help_page(name: str) -> str:
    """Open ``vaila/help/<name>`` in the web browser; returns the file path."""
    import webbrowser

    path = os.path.abspath(os.path.join(os.path.dirname(__file__), "help", name))
    webbrowser.open(f"file://{path}")
    return path


def display_size(default: tuple[int, int] = (800, 600)) -> tuple[int, int]:
    """Size of the open window; ``default`` when there is no display surface.

    pygame-ce types ``display.get_surface()`` as ``Surface | None``.
    """
    surface = pygame.display.get_surface() if pygame.display.get_init() else None
    return surface.get_size() if surface is not None else default


def clipboard_text() -> str:
    """Text on the clipboard ("" when none or unavailable).

    pygame-ce reads it with ``scrap.get_text()`` (no ``init`` needed); the older pygame
    has only ``scrap.get(SCRAP_TEXT)``, which also needs ``scrap.init()`` after the
    window is open.
    """
    scrap = pygame.scrap
    try:
        if hasattr(scrap, "get_text"):
            return str(scrap.get_text() or "").rstrip("\x00").strip()
        scrap.init()
        data = scrap.get(pygame.SCRAP_TEXT)
        return data.decode("utf-8", errors="ignore").rstrip("\x00").strip() if data else ""
    except Exception:
        return ""


def open_in_editor(path: str) -> None:
    """Open a text file (the REF3D template) in the editor of the system."""
    if sys.platform.startswith("win"):
        os.startfile(path)
        return
    opener = "open" if sys.platform == "darwin" else "xdg-open"
    subprocess.Popen(
        [opener, path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True
    )


_KEYCAP_H = 18


def keycaps_width(font, combos: tuple[str, ...]) -> int:
    """Width in pixels of ``draw_keycaps`` for these key combinations."""
    width = 0
    for n, combo in enumerate(combos):
        if n:
            width += font.size(" / ")[0]
        tokens = combo.split("+") if len(combo) > 1 else [combo]
        for t, token in enumerate(tokens):
            if t:
                width += font.size("+")[0] + 4
            width += font.size(token)[0] + 12
    return width


def draw_keycaps(surface, font, combos: tuple[str, ...], x: int, y: int) -> int:
    """Draw key combinations as keyboard keys ("Ctrl" + "I"); returns the x after them.

    Alternatives are separated by "/": ``("Right", "Left")`` reads Right / Left.
    """
    for n, combo in enumerate(combos):
        if n:
            sep = font.render(" / ", True, (150, 160, 180))
            surface.blit(sep, (x, y + (_KEYCAP_H - sep.get_height()) // 2))
            x += sep.get_width()
        tokens = combo.split("+") if len(combo) > 1 else [combo]
        for t, token in enumerate(tokens):
            if t:
                plus = font.render("+", True, (150, 160, 180))
                surface.blit(plus, (x + 2, y + (_KEYCAP_H - plus.get_height()) // 2))
                x += plus.get_width() + 4
            label = font.render(token, True, (20, 24, 32))
            cap = pygame.Rect(x, y, label.get_width() + 12, _KEYCAP_H)
            pygame.draw.rect(surface, (232, 236, 244), cap, border_radius=4)
            pygame.draw.rect(surface, (120, 130, 150), cap, width=1, border_radius=4)
            pygame.draw.line(  # a darker lower edge, so it reads as a key and not a label
                surface,
                (120, 130, 150),
                (cap.x + 3, cap.bottom - 2),
                (cap.right - 4, cap.bottom - 2),
            )
            surface.blit(label, label.get_rect(center=(cap.centerx, cap.centery - 1)))
            x = cap.right
    return x


def draw_help_chip(surface, font, text: str, x: int, y: int, *, mouse: bool = False) -> int:
    """Draw a toolbar-button label (or a mouse action) as a chip; returns the x after it."""
    label = font.render(text, True, (255, 255, 255))
    chip = pygame.Rect(x, y, label.get_width() + 14, _KEYCAP_H)
    if mouse:
        pygame.draw.rect(surface, (38, 96, 70), chip, border_radius=9)
        pygame.draw.rect(surface, (90, 170, 130), chip, width=1, border_radius=9)
    else:
        pygame.draw.rect(surface, (70, 82, 112), chip)
        pygame.draw.rect(surface, (120, 135, 170), chip, width=1)
    surface.blit(label, label.get_rect(center=chip.center))
    return chip.right


GETPIXELVIDEO_UPDATE_DATE = "07 December 2026"
GETPIXELVIDEO_BUILD_LINE = f"Update: {GETPIXELVIDEO_UPDATE_DATE} Version: {GETPIXELVIDEO_VERSION}"
GETPIXELVIDEO_WINDOW_TITLE = f"{VAILA_MARK} getpixelvideo — {GETPIXELVIDEO_BUILD_LINE}"
_current_window_title = GETPIXELVIDEO_WINDOW_TITLE  # last title set; dialogs restore this one


def getpixelvideo_window_title(video_path=None, fps=None) -> str:
    """Window title: the video file name and its FPS first, then the build line.

    ``<mark> getpixelvideo — <file name> · <fps> fps — Update: … Version: …``. The file name
    comes first so it stays visible when the OS cuts a long title; an image-sequence folder
    shows the folder name. Without a video (or with no usable FPS) those parts are left out.
    """
    parts: list[str] = []
    name = Path(str(video_path)).name if video_path else ""
    if name:
        parts.append(name)
    try:
        fps_value = float(fps) if fps is not None else 0.0
    except (TypeError, ValueError):
        fps_value = 0.0
    if fps_value > 0 and fps_value != float("inf"):
        parts.append(f"{fps_value:.5g} fps")
    if not parts:
        return GETPIXELVIDEO_WINDOW_TITLE
    return f"{VAILA_MARK} getpixelvideo — {' · '.join(parts)} — {GETPIXELVIDEO_BUILD_LINE}"


def apply_window_title(video_path=None, fps=None) -> str:
    """Set the OS window title for ``video_path`` / ``fps`` and remember it."""
    global _current_window_title
    _current_window_title = getpixelvideo_window_title(video_path, fps)
    pygame.display.set_caption(_current_window_title)
    return _current_window_title


# In-memory undo depth for INSERT-mode marker edits (Ctrl+Z).
MARKER_UNDO_STACK_MAX = 50


def clone_marker_editor_state(
    *,
    coordinates: dict[int, list] | None,
    deleted_positions: dict[int, set[int]] | None,
    one_line_markers: list,
    deleted_markers: set[int],
    bboxes: dict,
    selected_marker_idx: int,
) -> dict[str, Any]:
    """Deep-copy marker editor state for undo / restore checkpoints."""
    coords_copy: dict[int, list] = {}
    if isinstance(coordinates, dict):
        for frame_idx, pts in coordinates.items():
            coords_copy[int(frame_idx)] = [tuple(p) if p is not None else (None, None) for p in pts]
    deleted_copy: dict[int, set[int]] = {}
    if isinstance(deleted_positions, dict):
        for frame_idx, idxs in deleted_positions.items():
            deleted_copy[int(frame_idx)] = set(idxs)
    bboxes_copy: dict[int, list] = {}
    if isinstance(bboxes, dict):
        for frame_idx, boxes in bboxes.items():
            bboxes_copy[int(frame_idx)] = [dict(box) for box in boxes]
    return {
        "coordinates": coords_copy,
        "deleted_positions": deleted_copy,
        "one_line_markers": [tuple(m) for m in one_line_markers],
        "deleted_markers": set(deleted_markers),
        "bboxes": bboxes_copy,
        "selected_marker_idx": int(selected_marker_idx),
    }


def push_marker_undo(stack: list[dict[str, Any]], state: dict[str, Any]) -> list[dict[str, Any]]:
    """Append ``state`` to undo stack, trimming to ``MARKER_UNDO_STACK_MAX``."""
    stack.append(state)
    if len(stack) > MARKER_UNDO_STACK_MAX:
        del stack[: len(stack) - MARKER_UNDO_STACK_MAX]
    return stack


def pop_marker_undo(stack: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Pop and return the last undo state, or None if empty."""
    if not stack:
        return None
    return stack.pop()


def clamp_selected_marker_index(
    selected_marker_idx: int,
    marker_selection_locked: bool,
    n_markers: int,
) -> int:
    """Clamp an out-of-range marker selection after a delete attempt.

    A locked selection (Lock / B) must stay pinned to whatever marker was
    selected when it was locked, even if that marker has no slot yet in
    the current frame's coordinate list — it must never be silently
    reassigned to a different, already-measured marker.
    """
    if marker_selection_locked:
        return selected_marker_idx
    if n_markers <= 0:
        return -1
    if selected_marker_idx >= n_markers:
        return n_markers - 1
    return selected_marker_idx


def clamp_selected_marker_index_sparse(
    selected_marker_idx: int,
    marker_selection_locked: bool,
    marker_indices: list[int],
) -> int:
    """Clamp an out-of-range marker selection for sparse (one_line_mode) indexing.

    one_line_mode's ``selected_marker_idx`` is a global position in
    ``one_line_markers`` (append-order), not a dense 0..N-1 per-frame slot
    count — a just-created marker's index can legitimately exceed the
    number of markers present in its own frame. Membership, not count,
    is the correct bound: keep the selection if it still names a marker
    present in the current frame, otherwise fall back to the last marker
    present there. A locked selection stays pinned unconditionally.
    """
    if marker_selection_locked:
        return selected_marker_idx
    if not marker_indices:
        return -1
    if selected_marker_idx in marker_indices:
        return selected_marker_idx
    return marker_indices[-1]


# --- 1-line mode -------------------------------------------------------------------
# One output row of points p0..pN, in click order. A marker is ``(frame, x, y)`` when
# it was clicked in the open video and ``(frame, x, y, source)`` when it came from
# another video (F8 with 1-line on, ``--one-line``, or Load of another video's file):
# ``source`` is that video's file name. A slot whose x/y are None is empty.
# ``selected_marker_idx`` is a slot of this list, or -1: the next left click appends
# and the next right click removes the last point.

ONE_LINE_CSV_SUFFIX = "_markers_1_line"


def one_line_marker_source(marker: Any) -> str | None:
    """File name of the video a carried 1-line marker came from, else None."""
    if len(marker) > 3 and marker[3]:
        return str(marker[3])
    return None


def one_line_marker_in_frame(marker: Any, frame: int) -> bool:
    """True when the marker was clicked in this frame of the open video."""
    if one_line_marker_source(marker) is not None:
        return False
    try:
        return int(marker[0]) == int(frame)
    except (TypeError, ValueError, IndexError):
        return False


def one_line_live_indices(markers: list[Any], deleted: set[int] | None) -> list[int]:
    """Slots that hold a point (not removed, not empty), in order."""
    gone = deleted or set()
    return [
        idx
        for idx, m in enumerate(markers)
        if idx not in gone and len(m) > 2 and m[1] is not None and m[2] is not None
    ]


def one_line_selectable_indices(markers: list[Any], selected_marker_idx: int) -> list[int]:
    """Slots the selection may stay on: itself when it names a slot, else none (-1)."""
    if 0 <= selected_marker_idx < len(markers):
        return [selected_marker_idx]
    return []


def one_line_place(
    markers: list[Any],
    deleted: set[int],
    selected_marker_idx: int,
    frame: int,
    x: float,
    y: float,
) -> int:
    """Left click in 1-line mode; returns the slot written.

    With a slot selected the click re-places that point (also an empty or removed
    one, which keeps its number); with no selection it appends the next point.
    """
    if 0 <= selected_marker_idx < len(markers):
        markers[selected_marker_idx] = (int(frame), x, y)
        deleted.discard(selected_marker_idx)
        return selected_marker_idx
    markers.append((int(frame), x, y))
    return len(markers) - 1


def one_line_remove_target(
    markers: list[Any], deleted: set[int] | None, selected_marker_idx: int
) -> int | None:
    """Slot a right click removes: the selected point, else the last point."""
    live = one_line_live_indices(markers, deleted)
    if 0 <= selected_marker_idx < len(markers):
        return selected_marker_idx if selected_marker_idx in live else None
    return live[-1] if live else None


def one_line_remove(
    markers: list[Any], deleted: set[int], selected_marker_idx: int
) -> tuple[int | None, int]:
    """Right click in 1-line mode; returns ``(removed slot or None, new selection)``.

    The last point is dropped from the list, with any empty slot left before it, so
    the next click takes its number again. A point in the middle leaves an empty slot
    that stays selected: the other points keep their numbers and the next click
    re-places it.
    """
    target = one_line_remove_target(markers, deleted, selected_marker_idx)
    if target is None:
        return None, selected_marker_idx
    deleted.add(target)
    live = one_line_live_indices(markers, deleted)
    keep = live[-1] + 1 if live else 0
    if target < keep:
        return target, target
    del markers[keep:]
    for idx in [i for i in deleted if i >= keep]:
        deleted.discard(idx)
    return target, -1


def one_line_remove_frame(markers: list[Any], deleted: set[int], frame: int) -> int:
    """Remove every point clicked in this frame of the open video; returns how many."""
    hit = [
        idx
        for idx in one_line_live_indices(markers, deleted)
        if one_line_marker_in_frame(markers[idx], frame)
    ]
    deleted.update(hit)
    live = one_line_live_indices(markers, deleted)
    keep = live[-1] + 1 if live else 0
    del markers[keep:]
    for idx in [i for i in deleted if i >= keep]:
        deleted.discard(idx)
    return len(hit)


def one_line_carry(markers: list[Any], media_path: str | None) -> list[Any]:
    """Markers as they travel to another video: each one names the video it is from."""
    name = os.path.basename(str(media_path).rstrip(os.sep)) if media_path else ""
    carried = []
    for m in markers:
        source = one_line_marker_source(m) or name
        carried.append((m[0], m[1], m[2], source) if source else (m[0], m[1], m[2]))
    return carried


def one_line_points(
    markers: list[Any], deleted: set[int] | None, media_path: str | None
) -> list[dict[str, Any]]:
    """One record per point: its number, the video and frame it was clicked in, x, y."""
    name = os.path.basename(str(media_path).rstrip(os.sep)) if media_path else ""
    return [
        {
            "marker": idx,
            "video": one_line_marker_source(markers[idx]) or name,
            "frame": int(markers[idx][0]),
            "x": float(markers[idx][1]),
            "y": float(markers[idx][2]),
        }
        for idx in one_line_live_indices(markers, deleted)
    ]


def write_one_line_files(
    media_path: str, markers: list[Any], deleted: set[int] | None = None
) -> str | None:
    """Save the 1-line points next to the open media; returns the CSV path.

    ``<base>_markers_1_line.csv`` is the one row DLT2D/DLT3D read (``frame`` and
    ``pN_x``/``pN_y`` in whole pixels, an empty slot left blank). The ``.toml`` with
    the same name records where each point was clicked (video, frame, exact x/y), so
    a set built over several videos can be checked and loaded again.
    """
    points = one_line_points(markers, deleted, media_path)
    if not points:
        print("No 1-line points to save.")
        return None

    path = str(media_path).rstrip(os.sep)
    base_name = os.path.splitext(os.path.basename(path))[0]
    stem = os.path.join(os.path.dirname(path), f"{base_name}{ONE_LINE_CSV_SUFFIX}")
    output_file = f"{stem}.csv"

    n_slots = points[-1]["marker"] + 1
    header = ["frame"]
    for i in range(n_slots):
        header.extend([f"p{i}_x", f"p{i}_y"])
    row: list[int | str] = [points[0]["frame"]] + [""] * (2 * n_slots)
    for p in points:
        row[2 * p["marker"] + 1] = int(round(p["x"]))
        row[2 * p["marker"] + 2] = int(round(p["y"]))
    pd.DataFrame([row], columns=pd.Index(header)).to_csv(output_file, index=False)

    lines = [
        "# vaila getpixelvideo, 1-line mode: where each point of the CSV was clicked.",
        "# frame is 0-based; x and y are pixels of that video.",
        f"csv = {json.dumps(os.path.basename(output_file), ensure_ascii=False)}",
    ]
    for p in points:
        lines += [
            "",
            "[[point]]",
            f"marker = {p['marker']}",
            f"video = {json.dumps(p['video'], ensure_ascii=False)}",
            f"frame = {p['frame']}",
            f"x = {p['x']!r}",
            f"y = {p['y']!r}",
        ]
    with open(f"{stem}.toml", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    videos = sorted({p["video"] for p in points})
    print(f"1-line points saved to: {output_file}")
    print(f"  {len(points)} points from {len(videos)} video(s): {', '.join(videos)}")
    print(f"  where each point was clicked: {stem}.toml")
    return output_file


def read_one_line_csv(csv_path: str, media_path: str | None) -> tuple[list[Any], set[int]]:
    """Load a 1-line CSV as ``(markers, deleted)``, keeping every point's number.

    A blank ``pN`` stays an empty slot. Points clicked in another video come back
    as carried markers (shown on every frame); which video and frame each point is
    from is read from the ``.toml`` saved with the CSV, when it still matches it.
    """
    df = pd.read_csv(csv_path)
    if df.empty or "frame" not in df.columns:
        raise ValueError(f"not a 1-line CSV (needs a 'frame' column and one row): {csv_path}")
    row = df.iloc[0]
    csv_frame = int(row["frame"])

    found: dict[int, tuple[float, float]] = {}
    for col in df.columns:
        m = re.fullmatch(r"p(\d+)_?x", str(col))
        if m is None:
            continue
        y_col = str(col)[:-1] + "y"
        if y_col in df.columns and pd.notna(row[col]) and pd.notna(row[y_col]):
            found[int(m.group(1))] = (float(row[col]), float(row[y_col]))
    if not found:
        raise ValueError(f"no pN_x / pN_y points in {csv_path}")

    media_name = os.path.basename(str(media_path).rstrip(os.sep)) if media_path else ""
    media_stem = os.path.splitext(media_name)[0]
    csv_stem = os.path.splitext(os.path.basename(csv_path))[0]
    owner = csv_stem.removesuffix(ONE_LINE_CSV_SUFFIX)

    origin: dict[int, dict[str, Any]] = {}
    sidecar = os.path.splitext(csv_path)[0] + ".toml"
    if os.path.isfile(sidecar):
        try:
            with open(sidecar, "rb") as fh:
                entries = tomllib.load(fh).get("point", [])
            origin = {int(p["marker"]): p for p in entries}
        except (OSError, ValueError, KeyError, TypeError):
            origin = {}

    markers: list[Any] = []
    for idx in range(max(found) + 1):
        if idx not in found:
            markers.append((csv_frame, None, None))
            continue
        x, y = found[idx]
        frame, video = csv_frame, (media_name if owner == media_stem else owner)
        rec = origin.get(idx)
        # The CSV is what DLT reads: a .toml that no longer agrees with it is ignored.
        if rec is not None and abs(rec["x"] - x) <= 1.0 and abs(rec["y"] - y) <= 1.0:
            x, y = float(rec["x"]), float(rec["y"])
            frame, video = int(rec["frame"]), str(rec["video"])
        if video == media_name:
            markers.append((frame, x, y))
        else:
            markers.append((frame, x, y, video))
    return markers, set()


def template_button_caption(
    template_mode: str,
    labels: dict[str, str] | None = None,
) -> str:
    """Format the toolbar caption for the Template button.

    Pitch-guide mode (``fifa``) displays only ``Soccer-Kiki`` (no ``Tpl:`` prefix,
    no FIFA mention). All other modes use the standard ``Tpl: <Label>`` format.
    """
    mode = str(template_mode or "").strip().lower()
    if mode == "fifa":
        return "Soccer-Kiki"
    if labels is None:
        try:
            labels = skeleton_catalog.template_labels()
        except Exception:
            labels = {}
    label = labels.get(template_mode, template_mode)
    return f"Tpl: {label}"


def compute_letterbox_pads(
    zoomed_width: int, zoomed_height: int, window_width: int, window_height: int
) -> tuple[int, int]:
    """Return (pad_x, pad_y) to center zoomed media inside the video viewport."""
    pad_x = max(0, (int(window_width) - int(zoomed_width)) // 2)
    pad_y = max(0, (int(window_height) - int(zoomed_height)) // 2)
    return pad_x, pad_y


def letterbox_frame_to_canvas(frame: np.ndarray, canvas_w: int, canvas_h: int) -> np.ndarray:
    """Fit ``frame`` into a ``canvas_w`` × ``canvas_h`` BGR canvas without stretching.

    Uniform scale (never anisotropic). Letterbox / pillarbox with black bars when
    the frame aspect differs from the canvas. Same-size frames are returned as a
    copy so callers can mutate safely.
    """
    canvas_w = max(1, int(canvas_w))
    canvas_h = max(1, int(canvas_h))
    fh, fw = frame.shape[:2]
    if fw == canvas_w and fh == canvas_h:
        return frame.copy()
    scale = min(canvas_w / max(1, fw), canvas_h / max(1, fh))
    new_w = max(1, int(round(fw * scale)))
    new_h = max(1, int(round(fh * scale)))
    # Clamp rounding so the fitted image never exceeds the canvas.
    new_w = min(new_w, canvas_w)
    new_h = min(new_h, canvas_h)
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (new_w, new_h), interpolation=interp)
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=frame.dtype)
    pad_x = (canvas_w - new_w) // 2
    pad_y = (canvas_h - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas


def marked_count_hud_pos(
    window_width: int,
    text_width: int,
    text_height: int,
    *,
    margin_right: int = 10,
    cluster_y_top: int = 4,
    button_height: int = 20,
    clear_left_of: int | None = None,
) -> tuple[int, int]:
    """Top-right control-panel coords for the green ``M0:… · other:…`` strip hint.

    Prefer the empty margin right of the centered toolbar. When that margin is too
    narrow, still right-align but never sit left of ``clear_left_of`` (toolbar edge),
    so Go KP / Lock / Help stay uncovered.
    """
    x = int(window_width) - int(text_width) - int(margin_right)
    if clear_left_of is not None:
        x = max(x, int(clear_left_of) + 8)
    y = int(cluster_y_top) + max(0, (int(button_height) - int(text_height)) // 2)
    return x, y


def screen_to_video_coords(
    sx: float,
    sy: float,
    *,
    zoom_level: float,
    crop_x: float,
    crop_y: float,
    pad_x: float = 0,
    pad_y: float = 0,
) -> tuple[float, float]:
    """Map screen (viewport) pixels to video/frame coordinates."""
    z = float(zoom_level) if zoom_level else 1.0
    return (
        (float(sx) - float(pad_x) + float(crop_x)) / z,
        (float(sy) - float(pad_y) + float(crop_y)) / z,
    )


def video_to_screen_coords(
    vx: float,
    vy: float,
    *,
    zoom_level: float,
    crop_x: float,
    crop_y: float,
    pad_x: float = 0,
    pad_y: float = 0,
) -> tuple[int, int]:
    """Map video/frame coordinates to integer screen (viewport) pixels."""
    z = float(zoom_level) if zoom_level else 1.0
    return (
        int(float(vx) * z - float(crop_x) + float(pad_x)),
        int(float(vy) * z - float(crop_y) + float(pad_y)),
    )


# Numpad keys are not contiguous in pygame/SDL; map explicitly for input dialogs.
_PYGAME_KP_DIGIT: dict[int, str] = {
    pygame.K_KP0: "0",
    pygame.K_KP1: "1",
    pygame.K_KP2: "2",
    pygame.K_KP3: "3",
    pygame.K_KP4: "4",
    pygame.K_KP5: "5",
    pygame.K_KP6: "6",
    pygame.K_KP7: "7",
    pygame.K_KP8: "8",
    pygame.K_KP9: "9",
}

# Removed native_file_dialog imports - now using Tkinter directly for all dialogs


# ---------------------------------------------------------------------------
# Frame source abstraction (video, single still image, image sequence)
# ---------------------------------------------------------------------------

STILL_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"})
_EXIF_ORIENTATION_TAG = 274
_EXIF_TRANSPOSE_SUFFIXES = frozenset({".jpg", ".jpeg", ".tif", ".tiff", ".webp"})


def _is_still_image(name: str) -> bool:
    """True when ``name`` is a still OpenCV can open (png/jpg/jpeg/bmp/tif/tiff/webp)."""
    return Path(name).suffix.lower() in STILL_IMAGE_EXTENSIONS


def _still_image_dialog_globs() -> str:
    """Space-separated ``*.ext`` patterns, both cases, for file dialogs."""
    parts: list[str] = []
    for ext in sorted(STILL_IMAGE_EXTENSIONS):
        parts.append(f"*{ext}")
        parts.append(f"*{ext.upper()}")
    return " ".join(parts)


def _natural_sort_key(s):
    """Sort key for natural ordering (e.g. 000000001.png, 000000010.jpg)."""
    parts = re.split(r"(\d+)", str(s))
    return [int(p) if p.isdigit() else p.lower() for p in parts if p]


def _list_still_images(directory: str | Path) -> list[Path]:
    """Natural-sorted still images directly inside ``directory``."""
    directory = Path(directory)
    try:
        names = os.listdir(directory)
    except OSError:
        return []
    return sorted(
        (directory / name for name in names if _is_still_image(name)),
        key=_natural_sort_key,
    )


def _imread_exif_oriented(path: Path):
    """BGR array when EXIF orientation must be applied, else None."""
    try:
        from PIL import Image, ImageOps
    except ImportError:
        return None
    try:
        with Image.open(path) as im:
            orientation = im.getexif().get(_EXIF_ORIENTATION_TAG)
            if not orientation or int(orientation) == 1:
                return None
            rgb = ImageOps.exif_transpose(im)
            if rgb is None:
                return None
            rgb = rgb.convert("RGB")
            return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    except (OSError, ValueError, TypeError):
        return None


def _imread_still(path: str | Path):
    """Read a still image as BGR.

    PNG and images without a rotated EXIF orientation use ``cv2.imread``.
    JPEG, TIFF, and WebP with Orientation other than 1 are transposed with
    Pillow so phone photos match the gallery before measurement.
    """
    path = Path(path)
    if path.suffix.lower() in _EXIF_TRANSPOSE_SUFFIXES:
        oriented = _imread_exif_oriented(path)
        if oriented is not None:
            return oriented
    return cv2.imread(str(path))


class FrameSource:
    """Abstract interface compatible with cv2.VideoCapture for frame access.

    Implementations: video (VideoCapture), single still image, image sequence directory.
    """

    def isOpened(self):  # noqa: N802 (match cv2.VideoCapture API)
        raise NotImplementedError

    def read(self):
        """Return (ret: bool, frame: np.ndarray | None) in BGR."""
        raise NotImplementedError

    def set(self, prop, value):
        raise NotImplementedError

    def get(self, prop):
        raise NotImplementedError

    def release(self):
        raise NotImplementedError


class VideoFrameSource(FrameSource):
    """Wraps cv2.VideoCapture with one frame numbering for seeking and playing.

    OpenCV numbers a frame reached by seeking (``set(CAP_PROP_POS_FRAMES, n)``) by its
    timestamp, round(t * fps), but counts frames one by one while playing. When the camera
    dropped frames (gaps in the timestamps, common with network cameras) the same frame
    number showed a different image paused and playing, and OpenCV's seek landed a few
    frames late for a short stretch after each gap. Here playing and seeking both use the
    timestamp number, every seek is checked and corrected, and a frame number that the
    camera dropped shows the previous image (as a constant-frame-rate copy would). The
    step is the nominal frame rate when the average rate is only lowered by drops (see
    ``ffmpeg_utils.numbering_fps``). The last frame is kept, so redrawing a paused frame
    does not decode the video again. Videos without usable timestamps keep OpenCV's own
    behaviour.
    """

    def __init__(self, video_path):
        self._cap = cv2.VideoCapture(str(video_path))
        self._metadata = get_precise_video_metadata(video_path)
        self._cv_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self._fps = (
            numbering_fps(
                self._cv_fps,
                self._metadata.get("r_frame_rate"),
                self._metadata.get("avg_frame_rate"),
            )
            if self._cv_fps > 0
            else 0.0
        )
        self._queue: list[tuple[int, np.ndarray]] = []  # frames read() returns first
        self._last: tuple[int, np.ndarray] | None = None
        self._pos = 0  # number of the frame the next read() returns
        self._first = 0
        self._timestamps = False
        if self._cap.isOpened() and self._fps > 0:
            ok0, f0 = self._cap.read()
            ms0 = self._cap.get(cv2.CAP_PROP_POS_MSEC)
            ok1, f1 = self._cap.read()
            ms1 = self._cap.get(cv2.CAP_PROP_POS_MSEC)
            if ok0 and ok1 and f0 is not None and f1 is not None and ms1 > ms0:
                self._timestamps = True
                self._first = timestamp_frame_number(ms0, self._fps)
                self._queue = [(0, f0), (self._number(ms1), f1)]
            else:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def _number(self, pos_msec: float) -> int:
        return timestamp_frame_number(pos_msec, self._fps) - self._first

    def _opencv_number(self, number: int) -> int:
        """OpenCV's frame number (its own rate) for the same time."""
        return int(number * self._cv_fps / self._fps + 0.5)

    @property
    def timestamps(self) -> bool:
        """True when frames are numbered by their timestamps."""
        return self._timestamps

    @property
    def numbering_fps(self) -> float:
        return self._fps if self._timestamps else self._cv_fps

    def frame_span(self) -> int:
        """Frame numbers 0 .. span-1 cover the video."""
        n = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if not self._timestamps:
            return n
        return int(round(n * self._fps / self._cv_fps))

    def isOpened(self):  # noqa: N802 (match cv2.VideoCapture API)
        return self._cap.isOpened()

    def read(self):
        if not self._timestamps:
            ret, frame = self._cap.read()
            if ret and frame is not None:
                frame = check_and_rotate_frame(frame, self._metadata)
            return ret, frame
        if self._queue:
            number, frame = self._queue.pop(0)
        else:
            ret, frame = self._cap.read()
            if not ret or frame is None:
                return False, None
            number = self._number(self._cap.get(cv2.CAP_PROP_POS_MSEC))
        self._last = (number, frame)
        self._pos = number + 1
        return True, check_and_rotate_frame(frame.copy(), self._metadata)

    def _seek(self, target: int) -> bool:
        """Queue the frame shown at ``target``: the last one whose number is <= target."""
        best: tuple[int, np.ndarray] | None = None
        after: tuple[int, np.ndarray] | None = None
        for back in (0, 32, 128, 512):
            start = max(0, target - back)
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, self._opencv_number(start))
            best, after = None, None
            while True:
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    break
                number = self._number(self._cap.get(cv2.CAP_PROP_POS_MSEC))
                if number > target:
                    after = (number, frame)
                    break
                best = (number, frame)
                if number == target:
                    break
            if best is not None or after is None or start == 0:
                break  # found, past the end, or nothing earlier to try
        if best is None:
            if after is None:
                return False  # past the last frame
            # seek unusable: OpenCV's own guess
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, self._opencv_number(target))
            return True
        if after is None and best[0] < target:
            return False  # past the last frame
        self._queue = [(target, best[1])]
        if after is not None:
            self._queue.append(after)
        return True

    def set(self, prop, value):
        if prop != cv2.CAP_PROP_POS_FRAMES or not self._timestamps:
            return self._cap.set(prop, value)
        target = max(0, int(value))
        self._pos = target
        if self._last is not None and self._last[0] == target:
            self._queue = [self._last]
            return True
        self._queue = []
        return self._seek(target)

    def get(self, prop):
        if self._timestamps:
            if prop == cv2.CAP_PROP_POS_FRAMES:
                return float(self._pos)
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return float(self.frame_span())
            if prop == cv2.CAP_PROP_FPS:
                return self._fps
        return self._cap.get(prop)

    def release(self):
        self._queue = []
        self._last = None
        self._cap.release()


class SinglePngFrameSource(FrameSource):
    """Single still image (png/jpg/jpeg/bmp/tif/tiff/webp) as one-frame source."""

    def __init__(self, image_path):
        self._path = Path(image_path)
        self._frame = _imread_still(self._path)
        self._current = 0
        self._opened = self._frame is not None

    def isOpened(self):  # noqa: N802 (match cv2.VideoCapture API)
        return self._opened

    def read(self):
        if not self._opened or self._frame is None:
            return False, None
        self._current = 0
        return True, self._frame.copy()

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_POS_FRAMES:
            self._current = int(value) if value == 0 else 0

    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return 1
        if prop == cv2.CAP_PROP_POS_FRAMES:
            return self._current
        if prop == cv2.CAP_PROP_FRAME_WIDTH and self._frame is not None:
            return self._frame.shape[1]
        if prop == cv2.CAP_PROP_FRAME_HEIGHT and self._frame is not None:
            return self._frame.shape[0]
        return 0

    def release(self):
        self._frame = None
        self._opened = False


class PngSequenceFrameSource(FrameSource):
    """Directory of still images (png/jpg/jpeg/bmp/tif/tiff/webp) as a frame sequence."""

    def __init__(self, directory, start_index: int = 0):
        self._dir = Path(directory)
        paths = _list_still_images(self._dir)
        self._paths = [str(p) for p in paths]
        n = len(self._paths)
        if n:
            self._current = max(0, min(int(start_index), n - 1))
        else:
            self._current = 0
        self._opened = n > 0
        self._width = 0
        self._height = 0
        if self._paths:
            # Probe dimensions from the start frame (not always frame 0).
            probe = _imread_still(self._paths[self._current])
            if probe is not None:
                self._height, self._width = probe.shape[:2]

    def isOpened(self):  # noqa: N802 (match cv2.VideoCapture API)
        return self._opened

    def read(self):
        if not self._opened or self._current >= len(self._paths):
            return False, None
        frame = _imread_still(self._paths[self._current])
        if frame is None:
            return False, None
        self._current += 1  # Advance so next read() returns next frame (like VideoCapture)
        return True, frame

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_POS_FRAMES:
            idx = int(value)
            self._current = max(0, min(idx, len(self._paths) - 1)) if self._paths else 0

    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return len(self._paths)
        if prop == cv2.CAP_PROP_POS_FRAMES:
            return self._current
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return self._width
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return self._height
        return 0

    def path_at(self, index: int) -> str | None:
        """Return the still-image path for frame ``index`` (0-based)."""
        if not self._paths:
            return None
        i = max(0, min(int(index), len(self._paths) - 1))
        return self._paths[i]

    def release(self):
        self._paths = []
        self._opened = False


def align_video_metadata(frame_source, metadata: dict) -> dict:
    """Use the frame source's timestamp numbering for ``fps`` and ``nb_frames``.

    For a constant-rate video with dropped frames saved as MP4, ffprobe reports
    count / duration as the rate and the decoded count as ``nb_frames``; frame numbers
    follow the camera rate, so both are replaced. Other media are returned unchanged.
    """
    if isinstance(frame_source, VideoFrameSource) and frame_source.timestamps:
        metadata["fps"] = frame_source.numbering_fps
        metadata["nb_frames"] = max(int(metadata.get("nb_frames") or 0), frame_source.frame_span())
    return metadata


def create_frame_source(path, source_type, start_index: int = 0):
    """Create a FrameSource from path and source_type.

    source_type: "video" | "single_png" | "png_sequence"
    start_index: initial frame for still-image sequences (ignored otherwise).
    ``single_png`` / ``png_sequence`` also cover jpg, jpeg, bmp, tif, tiff, and webp.
    """
    if source_type == "video":
        return VideoFrameSource(path)
    if source_type == "single_png":
        return SinglePngFrameSource(path)
    if source_type == "png_sequence":
        return PngSequenceFrameSource(path, start_index=start_index)
    raise ValueError(f"Unknown source_type: {source_type}")


def _png_sequence_index_for_file(directory: str | Path, selected_file: str | Path) -> int:
    """Natural-sorted index of ``selected_file`` within still frames in ``directory``."""
    directory = Path(directory)
    selected = Path(selected_file)
    paths = _list_still_images(directory)
    selected_name = selected.name
    for i, p in enumerate(paths):
        if p.name == selected_name:
            return i
    # Absolute-path match fallback (same file via different string form).
    try:
        selected_resolved = selected.resolve()
    except OSError:
        return 0
    for i, p in enumerate(paths):
        try:
            if p.resolve() == selected_resolved:
                return i
        except OSError:
            continue
    return 0


def get_image_sequence_metadata(path, source_type, start_index: int = 0):
    """Get metadata for a single still or an image sequence (same shape as video metadata).

    source_type: "single_png" | "png_sequence"
    start_index: selected frame in a sequence, clamped to the available images.
    ``codec`` stays ``"png"`` for every still so image-source paths (measure, no audio)
    stay on for JPEG and the other still extensions.
    """
    path = Path(path)
    if source_type == "single_png":
        img = _imread_still(path)
        if img is None:
            return {"fps": 1.0, "width": 0, "height": 0, "nb_frames": 0}
        h, w = img.shape[:2]
        return {
            "fps": 1.0,
            "width": w,
            "height": h,
            "nb_frames": 1,
            "duration": None,
            "codec": "png",
        }
    # png_sequence: directory of still images
    paths = _list_still_images(path)
    nb_frames = len(paths)
    width = height = 0
    fps = 30.0
    info_file = path / "video_info.txt"
    if info_file.exists():
        try:
            with open(info_file, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("FPS:"):
                        fps = float(line.split(":", 1)[1].strip())
                    elif line.startswith("Resolution:"):
                        part = line.split(":", 1)[1].strip()
                        if "x" in part:
                            w_s, h_s = part.split("x", 1)
                            width, height = int(w_s.strip()), int(h_s.strip())
                    elif line.startswith("Total frames:"):
                        nb_frames = int(line.split(":", 1)[1].strip())
        except (ValueError, OSError):
            pass
    if paths:
        selected_index = max(0, min(int(start_index), len(paths) - 1))
        selected = _imread_still(paths[selected_index])
        if selected is not None:
            height, width = selected.shape[:2]
    return {
        "fps": fps,
        "width": width,
        "height": height,
        "nb_frames": nb_frames,
        "duration": nb_frames / fps if fps > 0 else None,
        "codec": "png",
    }


def get_precise_video_metadata(video_path):
    """
    Get precise video metadata using ffprobe to avoid rounding errors.
    Returns dict with fps (float), width, height, codec, etc.
    """
    try:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(video_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(result.stdout)

        # Find video stream
        video_stream = None
        for stream in data.get("streams", []):
            if stream.get("codec_type") == "video":
                video_stream = stream
                break

        if not video_stream:
            # Fallback to OpenCV if ffprobe fails
            cap = cv2.VideoCapture(str(video_path))
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            return {
                "fps": fps,
                "width": width,
                "height": height,
                "codec": "unknown",
                "r_frame_rate": None,
                "avg_frame_rate": None,
            }

        # Get precise FPS from r_frame_rate or avg_frame_rate
        r_frame_rate_str = video_stream.get("r_frame_rate", "0/0")
        avg_frame_rate_str = video_stream.get("avg_frame_rate", "0/0")

        # Convert fraction strings to float
        def fraction_to_float(frac_str):
            try:
                if "/" in frac_str:
                    num, den = map(int, frac_str.split("/"))
                    return float(num) / den if den != 0 else 0.0
                return float(frac_str)
            except (ValueError, ZeroDivisionError):
                return None

        r_fps = fraction_to_float(r_frame_rate_str)
        avg_fps = fraction_to_float(avg_frame_rate_str)

        # Use avg_frame_rate if available, otherwise r_frame_rate
        fps = avg_fps if avg_fps and avg_fps > 0 else (r_fps if r_fps and r_fps > 0 else 30.0)

        # Get frame count if available
        nb_frames = None
        try:
            if "nb_frames" in video_stream and video_stream["nb_frames"] not in (None, "N/A", ""):
                nb_frames = int(video_stream["nb_frames"])
        except (ValueError, TypeError):
            nb_frames = None

        # Calculate frame count from duration and FPS if nb_frames not available
        duration = float(data.get("format", {}).get("duration", 0))
        if nb_frames is None and duration > 0 and fps > 0:
            nb_frames = int(round(duration * fps))

        # Extract rotation angle
        rotation = 0
        for sd in video_stream.get("side_data_list", []):
            if sd.get("side_data_type") == "Display Matrix" and "rotation" in sd:
                try:
                    rotation = int(float(sd["rotation"]))
                    break
                except (ValueError, TypeError):
                    pass
        if rotation == 0 and "tags" in video_stream:
            rotate_tag = video_stream["tags"].get("rotate")
            if rotate_tag:
                with suppress(ValueError, TypeError):
                    rotation = int(float(rotate_tag))

        rotation = rotation % 360
        raw_width = int(video_stream.get("width"))
        raw_height = int(video_stream.get("height"))

        # Swap width and height if rotated by 90 or 270 degrees
        if rotation in (90, 270):
            width = raw_height
            height = raw_width
        else:
            width = raw_width
            height = raw_height

        return {
            "fps": fps,
            "width": width,
            "height": height,
            "codec": video_stream.get("codec_name", "unknown"),
            "r_frame_rate": r_frame_rate_str,
            "avg_frame_rate": avg_frame_rate_str,
            "duration": duration if duration > 0 else None,
            "nb_frames": nb_frames,
            "rotation": rotation,
        }
    except (subprocess.CalledProcessError, json.JSONDecodeError, FileNotFoundError) as e:
        # Fallback to OpenCV if ffprobe is not available
        print(f"Warning: ffprobe not available or failed, using OpenCV fallback: {e}")
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        return {
            "fps": fps,
            "width": width,
            "height": height,
            "codec": "unknown",
            "r_frame_rate": None,
            "avg_frame_rate": None,
            "rotation": 0,
        }


def _parse_fps_hz(raw_value: str) -> float:
    """Parse a positive FPS frequency in Hz from decimal or fraction text."""
    text = str(raw_value).strip()
    if not text:
        raise ValueError("FPS cannot be empty.")
    if "/" in text:
        parts = text.split("/")
        if len(parts) != 2:
            raise ValueError("Use one fraction such as 60000/1001.")
        numerator = float(parts[0].strip())
        denominator = float(parts[1].strip())
        if denominator == 0:
            raise ValueError("FPS fraction denominator cannot be zero.")
        value = numerator / denominator
    else:
        value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("FPS must be a positive finite frequency in Hz.")
    return value


def check_and_rotate_frame(frame, metadata):
    """
    Ensure the frame matches display dimensions by rotating if OpenCV didn't do it.
    """
    if frame is None or not metadata or "rotation" not in metadata:
        return frame
    rot = metadata["rotation"] % 360
    if rot in (90, 180, 270):
        h, w = frame.shape[:2]
        target_w = metadata["width"]
        target_h = metadata["height"]
        if w == target_w and h == target_h:
            # Already auto-rotated by OpenCV
            return frame
        # Apply manual rotation
        if rot == 90:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif rot == 180:
            return cv2.rotate(frame, cv2.ROTATE_180)
        elif rot == 270:
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def _save_banner(title: str, detail: str = "") -> None:
    """Print a clearly-formatted "save in progress" banner to stdout.

    Used by the slow ML-dataset writers (``export_labeling_dataset``,
    ``export_pose_dataset``, ``_export_all_labels_view``) so the user sees in
    the terminal that the process is running, not hung. The pygame window
    will appear frozen while Python is blocked writing thousands of files,
    so terminal feedback is the only reliable signal.

    Note: we avoid a ``[bracket]`` prefix here because absl logging (pulled
    in by mediapipe / opencv) eats square-bracket tags from stdout on import.
    Plain ``>>`` prefixes survive intact.
    """
    bar = "=" * 70
    print(f"\n{bar}", flush=True)
    print(f">> vaila/getpixelvideo: {title}", flush=True)
    if detail:
        print(f"   {detail}", flush=True)
    print(f"{bar}", flush=True)


def _save_done(message: str) -> None:
    """Print a 'done' tail after a slow ML-dataset save."""
    print(f">> vaila/getpixelvideo DONE: {message}\n", flush=True)


def _try_import_tqdm():
    """Return tqdm class or None. Kept local so the module still works
    without the optional tqdm dependency (it ships as a transitive of
    ultralytics / pytorch, so in practice it is always present)."""
    try:
        from tqdm import tqdm

        return tqdm
    except Exception:
        return None


def _flush_save_message(screen: pygame.Surface | None, text: str) -> None:
    """Paint a single "Saving..." banner on top of the current frame.

    Called before long-running save operations (``save_coordinates`` on a
    huge marker grid, or ``export_labeling_dataset`` which extracts every
    annotated frame) so the user sees a status line BEFORE the pygame loop
    blocks. Without this, the GUI looks frozen and people end up running
    ``sudo kill -9`` mid-write.
    """
    if screen is None:
        return
    try:
        sw, sh = screen.get_size()
        banner_h = 36
        banner = pygame.Surface((sw, banner_h))
        banner.set_alpha(220)
        banner.fill((30, 30, 30))
        screen.blit(banner, (0, sh - banner_h))
        font = pygame.font.SysFont("Arial", 18, bold=True)
        msg = font.render(text, True, (255, 215, 0))
        screen.blit(msg, (10, sh - banner_h + 8))
        pygame.display.flip()
        pygame.event.pump()
    except Exception:
        pass


def _run_blocking_with_loading_banner(screen, message, work_fn):
    """Run ``work_fn`` (no-arg callable) off the main thread while this thread
    keeps pumping pygame events and repainting a "Loading..." banner.

    AI Track's first-time deep-feature backbone construction (torch model
    build, local checkpoint load, or a fresh Torch Hub download on first use
    of a given variant) can take anywhere from a couple seconds to over a
    minute. Calling it directly inside a pygame click handler blocks the
    event loop for that whole time; the window manager then shows an "App
    Not Responding / Wait / Force Quit" dialog even though nothing is
    actually hung -- it's just busy and never pumped an event. Running the
    call on a background thread while this loop keeps draining
    ``pygame.event.get()`` and repainting keeps the OS satisfied that the
    app is alive.

    Returns ``(result, error)``; exactly one of the two is ``None``.
    """
    outcome: dict[str, Any] = {}

    def _target() -> None:
        try:
            outcome["result"] = work_fn()
        except Exception as exc:  # noqa: BLE001 - surfaced to caller, not swallowed
            outcome["error"] = exc

    thread = threading.Thread(target=_target, daemon=True)
    thread.start()
    clock = pygame.time.Clock()
    start_t = time.time()
    dots = 0
    while thread.is_alive():
        pygame.event.get()  # drain input queue so clicks/keys don't pile up
        dots = (dots + 1) % 4
        elapsed = time.time() - start_t
        _flush_save_message(screen, f"{message}{'.' * dots} ({elapsed:.0f}s)")
        clock.tick(15)
    thread.join()
    return outcome.get("result"), outcome.get("error")


def get_color_for_id(marker_id):
    """Generate a consistent color for a given marker ID."""
    colors = [
        (0, 255, 0),  # Green
        (255, 0, 0),  # Red
        (0, 0, 255),  # Blue
        (255, 255, 0),  # Yellow
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Cyan
        (255, 128, 0),  # Orange
        (128, 0, 255),  # Purple
        (0, 128, 255),  # Light Blue
        (128, 255, 0),  # Lime
    ]
    return colors[int(marker_id) % len(colors)]


def _bbox_xywh(bbox: dict[str, Any]) -> tuple[float, float, float, float] | None:
    """Return bbox as x, y, w, h for labeling export and dataset writes."""
    try:
        if all(k in bbox for k in ("x", "y", "w", "h")):
            x = float(bbox["x"])
            y = float(bbox["y"])
            w = float(bbox["w"])
            h = float(bbox["h"])
        elif all(k in bbox for k in ("x1", "y1", "x2", "y2")):
            x = float(bbox["x1"])
            y = float(bbox["y1"])
            w = float(bbox["x2"]) - x
            h = float(bbox["y2"]) - y
        else:
            return None
    except (TypeError, ValueError):
        return None
    if not (np.isfinite([x, y, w, h]).all() and w > 0 and h > 0):
        return None
    return x, y, w, h


def normalize_bboxes_for_labeling(
    bboxes_by_frame: dict[int, list[dict[str, Any]]],
    *,
    label_fallback: str = "object",
) -> dict[int, list[dict[str, Any]]]:
    """Convert tracking or labeling bboxes into the canonical x/y/w/h layout."""
    out: dict[int, list[dict[str, Any]]] = {}
    for frame_num, frame_boxes in (bboxes_by_frame or {}).items():
        norm_boxes: list[dict[str, Any]] = []
        for bbox in frame_boxes or []:
            xywh = _bbox_xywh(bbox)
            if xywh is None:
                continue
            x, y, w, h = xywh
            norm = {
                "x": int(round(x)),
                "y": int(round(y)),
                "w": int(round(w)),
                "h": int(round(h)),
                "label": str(bbox.get("label") or label_fallback),
            }
            if bbox.get("id") is not None:
                norm["id"] = bbox.get("id")
            if bbox.get("conf") is not None:
                norm["conf"] = bbox.get("conf")
            norm_boxes.append(norm)
        if norm_boxes:
            out[int(frame_num)] = norm_boxes
    return out


def tracking_bbox_label_text(box: dict[str, Any], display_mode: str = "id_conf") -> str:
    """Return compact overlay text for loaded tracking bboxes."""
    mode = str(display_mode or "id_conf").strip().lower()
    if mode in {"none", "box", "boxes", "colors", "color"}:
        return ""
    tracker_id = box.get("id")
    label = str(box.get("label") or "object")
    if tracker_id is not None:
        try:
            base = f"ID {int(float(tracker_id))}"
        except (TypeError, ValueError):
            base = f"ID {tracker_id}"
    elif label.lower().startswith("id"):
        base = label.upper().replace("ID", "ID ", 1).strip()
    else:
        base = label
    if mode in {"id", "ids"}:
        return base
    conf = box.get("conf")
    if conf is not None:
        try:
            return f"{base} {float(conf):.2f}"
        except (TypeError, ValueError):
            pass
    return base


def apply_swap_config(coordinates, swap_config):
    """
    Apply marker swapping based on configuration list.
    swap_config: list of dicts with keys: start_frame, end_frame, marker_1, marker_2
    """
    if not swap_config:
        return coordinates

    count = 0
    for rule in swap_config:
        start = rule.get("start_frame", 0)
        end = rule.get("end_frame", float("inf"))
        m1_idx = rule.get("marker_1")
        m2_idx = rule.get("marker_2")  # logic uses 0-indexed internally if these are indices

        # Validation
        if m1_idx is None or m2_idx is None:
            continue

        # User input is likely 1-based (Marker 1, Marker 2...), convert to 0-based for internal list
        # If config is from internal logic, assume 0-based.
        # Let's assume input is 0-based for internal consistency, GUI handles conversion.

        for frame_idx, markers in coordinates.items():
            if start <= frame_idx <= end and len(markers) > max(m1_idx, m2_idx):
                # Check if markers exist at these indices (not None)
                # The markers list is [(x,y), (x,y), ...]. Some might be None or placeholders?
                # getpixelvideo structure seems to be list of tuples.

                # Swap
                try:
                    temp = markers[m1_idx]
                    markers[m1_idx] = markers[m2_idx]
                    markers[m2_idx] = temp
                    count += 1
                except IndexError:
                    pass

    print(f"Applied {count} marker swaps across frames.")
    return coordinates


def load_swap_toml(toml_path):
    """Load swap configuration from TOML file."""
    if not TOML_AVAILABLE:
        print("TOML library not available.")
        return []

    try:
        with open(toml_path, "rb") as f:
            data = tomllib.load(f)
            raw_rules = data.get("swap", [])
            # Convert 1-based (User/TOML) to 0-based (Internal)
            corrected_rules = []
            for r in raw_rules:
                try:
                    corrected_rules.append(
                        {
                            "start_frame": int(r.get("start_frame", 1)) - 1,
                            "end_frame": int(r.get("end_frame", 1)) - 1,
                            "marker_1": int(r.get("marker_1", 1)) - 1,
                            "marker_2": int(r.get("marker_2", 2)) - 1,
                        }
                    )
                except (ValueError, TypeError):
                    continue
            return corrected_rules
    except Exception as e:
        print(f"Error loading TOML: {e}")
        return []


def save_swap_toml(toml_path, swap_rules):
    """Save swap configuration to TOML file with 1-based indexing."""
    if not swap_rules:
        return

    try:
        # Prepare data: Convert 0-based (Internal) to 1-based (User/TOML)
        export_rules = []
        for r in swap_rules:
            export_rules.append(
                {
                    "start_frame": r["start_frame"] + 1,
                    "end_frame": r["end_frame"] + 1,
                    "marker_1": r["marker_1"] + 1,
                    "marker_2": r["marker_2"] + 1,
                }
            )

        # Manually construct TOML string to avoid external dependency for writing if possible
        # but tomli_w is standard. Since we only have 'tomllib' (read-only) in stdlib 3.11+,
        # and simple structure, let's write manually to avoid adding 'tomli-w' dependency if not needed.

        with open(toml_path, "w") as f:
            f.write("# Marker Swap Configuration\n")
            f.write(f"# Generated by {VAILA_MARK} getpixelvideo.py\n\n")

            for r in export_rules:
                f.write("[[swap]]\n")
                f.write(f"start_frame = {r['start_frame']}\n")
                f.write(f"end_frame = {r['end_frame']}\n")
                f.write(f"marker_1 = {r['marker_1']}\n")
                f.write(f"marker_2 = {r['marker_2']}\n")
                f.write("\n")

        print(f"Swap config with {len(export_rules)} rules saved to {toml_path}")
        return True
    except Exception as e:
        print(f"Error saving TOML: {e}")
        return False


POSE_LANDMARKER = None
YOLO_MODEL = None

# MediaPipe Pose Connections (Standard 33-keypoint topology)
POSE_CONNECTIONS = frozenset(
    [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 7),
        (0, 4),
        (4, 5),
        (5, 6),
        (6, 8),
        (9, 10),
        (11, 12),
        (11, 13),
        (13, 15),
        (15, 17),
        (15, 19),
        (15, 21),
        (17, 19),
        (12, 14),
        (14, 16),
        (16, 18),
        (16, 20),
        (16, 22),
        (18, 20),
        (11, 23),
        (12, 24),
        (23, 24),
        (23, 25),
        (24, 26),
        (25, 27),
        (26, 28),
        (27, 29),
        (28, 30),
        (29, 31),
        (30, 32),
        (27, 31),
        (28, 32),
    ]
)

# YOLO Pose (COCO-17) skeleton connections (match vaila/markerless2d_yolo26.py draw_yolo_pose()).
# Ref (dataset): https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco-pose.yaml
COCO17_CONNECTIONS = frozenset(
    {
        (15, 13),
        (13, 11),
        (16, 14),
        (14, 12),
        (11, 12),
        (5, 11),
        (6, 12),
        (5, 6),
        (5, 7),
        (6, 8),
        (7, 9),
        (8, 10),
        (1, 2),
        (0, 1),
        (0, 2),
        (1, 3),
        (2, 4),
        (3, 5),
        (4, 6),
    }
)

# COCO-80 detection class names (Ultralytics / MS COCO order).
COCO80_CLASS_NAMES: tuple[str, ...] = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)

# Default soft-box size (normalized) when converting a marker point to a detect box.
_DEFAULT_DETECT_BOX_W_FRAC = 0.08
_DEFAULT_DETECT_BOX_H_FRAC = 0.142222


def download_or_load_yolo_model(model_name=None):
    """Download or load YOLO model for pose detection"""
    if not YOLO_AVAILABLE:
        return None

    # Default to pose model if not specified
    if model_name is None:
        model_name = "yolo11x-pose.pt"  # Extra large pose model for accuracy

    # Use vaila/models directory
    models_dir = Path(__file__).parent / "models"
    models_dir.mkdir(exist_ok=True)
    model_path = models_dir / model_name

    # Check if we need to download (Ultralytics handles downloads automatically if we pass the name,
    # but we want to control where it goes to keep it self-contained)

    # If the file exists at our path, load it directly
    if model_path.exists():
        try:
            # Load the model
            print(f"Loading YOLO model from {model_path}...")
            return YOLO(str(model_path))
        except Exception as e:
            print(f"Error loading local YOLO model: {e}")
            return None

    # If not, let YOLO download it (it usually puts it in current dir or cache)
    # To be safe and clean, we can try to download it ourselves or let YOLO do it and then move it?
    # Simpler: Just rely on YOLO's auto download which is robust.
    # However, to store it in our models folder, we can use the same logic as markerless2d

    try:
        print(f"Loading/Downloading YOLO model {model_name}...")
        model = YOLO(str(model_path))

        source_path = getattr(model, "ckpt_path", None)
        if source_path and os.path.exists(source_path):
            src = Path(source_path).resolve()
            if src != model_path.resolve():
                shutil.copy2(source_path, str(model_path))
            try:
                abs_src = os.path.abspath(source_path)
                if (
                    os.path.basename(abs_src) == model_name
                    and abs_src.startswith(os.getcwd())
                    and Path(abs_src).resolve() != model_path.resolve()
                ):
                    os.remove(abs_src)
            except OSError:
                pass

        cwd_model = Path.cwd() / model_name
        if cwd_model.exists() and not model_path.exists():
            print(f"Moving downloaded model to {models_dir}...")
            shutil.move(str(cwd_model), str(model_path))

        return model
    except Exception as e:
        if "model" in locals() and model is not None:
            return model
        print(f"Failed to load YOLO model: {e}")
        return None


def detect_person_box(frame, model):
    """
    Detect the most prominent person in the frame using YOLO.
    Returns [x1, y1, x2, y2] or None.
    """
    if model is None:
        return None

    # Run inference
    # conf=0.4 is a reasonable threshold
    results = model(frame, classes=0, verbose=False, conf=0.4)

    if not results or len(results) == 0:
        return None

    boxes = results[0].boxes
    if not boxes or len(boxes) == 0:
        return None

    # Find the largest person (by area * conf) to likely be the main subject
    best_box = None
    best_score = -1

    for box in boxes:
        # box.xyxy is [x1, y1, x2, y2]
        coords = box.xyxy[0].cpu().numpy()
        conf = float(box.conf[0].cpu().numpy())

        x1, y1, x2, y2 = coords
        area = (x2 - x1) * (y2 - y1)
        score = area * conf

        if score > best_score:
            best_score = score
            best_box = coords

    return best_box


def get_mediapipe_model_path(complexity=1):
    """Download the correct MediaPipe Tasks model based on complexity (0=Lite, 1=Full, 2=Heavy)"""
    # Use vaila/models directory for storing models (relative to this script)
    models_dir = Path(__file__).parent / "models"
    models_dir.mkdir(exist_ok=True)

    models = {
        0: "pose_landmarker_lite.task",
        1: "pose_landmarker_full.task",
        2: "pose_landmarker_heavy.task",
    }
    model_name = models.get(complexity, "pose_landmarker_full.task")
    model_path = models_dir / model_name

    if not model_path.exists():
        print(f"Downloading MediaPipe Tasks model ({model_name})... please wait.")
        # Correct URLs for the models
        model_urls = {
            0: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
            1: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
            2: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
        }
        url = model_urls.get(complexity, model_urls[1])
        try:
            print(f"Downloading from {url}...")
            urllib.request.urlretrieve(url, str(model_path))
            print("Download completed!")
        except Exception as e:
            print(f"Error downloading model: {e}")
            return None
    return str(model_path.resolve())


def detect_pose_mediapipe(frame):
    """
    Detect Pose Landmarks using MediaPipe + YOLO Strategy.

    Strategy:
    1. Detect person with YOLO (if available).
    2. Crop and Upscale (2x) the person ROI.
    3. Run MediaPipe Tasks API on the crop.
    4. Map coordinates back to original frame.

    Falls back to simple full-frame MediaPipe if YOLO is missing or detection fails.
    """
    global POSE_LANDMARKER, YOLO_MODEL

    if not MEDIAPIPE_AVAILABLE:
        return []

    # --- Step 1: Initialize Models ---

    # Initialize MediaPipe Landmarker if needed
    if hasattr(mp, "tasks") and POSE_LANDMARKER is None:
        try:
            model_path = get_mediapipe_model_path(complexity=1)
            if model_path:
                BaseOptions = mp.tasks.BaseOptions
                PoseLandmarker = mp.tasks.vision.PoseLandmarker
                PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
                VisionRunningMode = mp.tasks.vision.RunningMode

                options = PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=model_path),
                    running_mode=VisionRunningMode.IMAGE,
                    min_pose_detection_confidence=0.5,
                    min_pose_presence_confidence=0.5,
                )
                POSE_LANDMARKER = PoseLandmarker.create_from_options(options)
        except Exception as e:
            print(f"Error initializing MediaPipe Landmarker: {e}")

    # Initialize YOLO Model if available and not loaded
    if YOLO_AVAILABLE and YOLO_MODEL is None:
        YOLO_MODEL = download_or_load_yolo_model()

    height, width = frame.shape[:2]

    # --- Step 2: YOLO Detection & Crop Prep ---

    person_box = None
    if YOLO_AVAILABLE and YOLO_MODEL is not None:
        person_box = detect_person_box(frame, YOLO_MODEL)

    run_on_crop = False
    crop_info = None  # (x1, y1, scale_w, scale_h)

    # Prepare input image for MediaPipe
    # If we have a person box, we crop and upscale
    if person_box is not None:
        x1, y1, x2, y2 = person_box

        # Add 20% margin
        w_box = x2 - x1
        h_box = y2 - y1
        margin_w = int(w_box * 0.2)
        margin_h = int(h_box * 0.2)

        crop_x1 = max(0, int(x1 - margin_w))
        crop_y1 = max(0, int(y1 - margin_h))
        crop_x2 = min(width, int(x2 + margin_w))
        crop_y2 = min(height, int(y2 + margin_h))

        crop_w = crop_x2 - crop_x1
        crop_h = crop_y2 - crop_y1

        if crop_w > 10 and crop_h > 10:
            # Crop
            crop_img = frame[crop_y1:crop_y2, crop_x1:crop_x2]

            # Upscale 2x
            upscale_factor = 2.0
            target_w = int(crop_w * upscale_factor)
            target_h = int(crop_h * upscale_factor)

            try:
                upscaled_crop = cv2.resize(
                    crop_img, (target_w, target_h), interpolation=cv2.INTER_CUBIC
                )
                rgb_frame = cv2.cvtColor(upscaled_crop, cv2.COLOR_BGR2RGB)
                run_on_crop = True
                crop_info = (crop_x1, crop_y1, crop_w, crop_h, target_w, target_h)
            except Exception as e:
                print(f"Resize failed: {e}, falling back to full frame.")
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        else:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    else:
        # Full frame fallback
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    landmarks = []

    # --- Step 3: Inference (Tasks API preferred) ---
    if hasattr(mp, "tasks") and POSE_LANDMARKER:
        try:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            detection_result = POSE_LANDMARKER.detect(mp_image)

            if detection_result.pose_landmarks:
                pose_landmarks = detection_result.pose_landmarks[0]

                for landmark in pose_landmarks:
                    if run_on_crop and crop_info:
                        # Map back to original frame
                        # 1. Un-normalize in Upscaled Crop
                        c_x1, c_y1, cw, ch, tw, th = crop_info

                        px_in_upscale_x = landmark.x * tw
                        px_in_upscale_y = landmark.y * th

                        # 2. Downscale to Original Crop
                        px_in_crop_x = px_in_upscale_x / (tw / cw)
                        px_in_crop_y = px_in_upscale_y / (th / ch)

                        # 3. Add Offset
                        px = int(px_in_crop_x + c_x1)
                        py = int(px_in_crop_y + c_y1)
                    else:
                        # Standard full frame normalization
                        px = min(int(landmark.x * width), width - 1)
                        py = min(int(landmark.y * height), height - 1)

                    landmarks.append((px, py))
                return landmarks
        except Exception as e:
            print(f"Tasks API inference failed: {e}")
            # Fallthrough to legacy

    # --- Step 4: Legacy Fallback (mp.solutions) ---
    # Only if Tasks API failed or not available, and we are NOT running on crop
    # (Legacy API might expect full frame or might handle crop, but let's keep it simple: fallback is full frame)
    if not run_on_crop and hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
        try:
            with mp.solutions.pose.Pose(
                static_image_mode=True,
                model_complexity=1,
                enable_segmentation=False,
                min_detection_confidence=0.5,
            ) as pose:
                # Need to re-convert if we were trying crop logic logic above and failed mid-way
                # But here we are assuming full-frame RGB is available or we convert
                if "rgb_frame" not in locals() or run_on_crop:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                results = pose.process(rgb_frame)

                if results.pose_landmarks:
                    for landmark in results.pose_landmarks.landmark:
                        px = min(int(landmark.x * width), width - 1)
                        py = min(int(landmark.y * height), height - 1)
                        landmarks.append((px, py))
                    return landmarks
        except Exception as e:
            print(f"Legacy API failed: {e}")

    return []


# Removed pygame_file_dialog - now using Tkinter directly for file dialogs
# Tkinter dialogs block Pygame events to avoid conflicts
def pygame_file_dialog(
    initial_dir=None, file_extensions=None, restore_screen=None, restore_size=None
):
    """
    Native pygame file dialog for selecting files.
    Works seamlessly within pygame without conflicts.

    Args:
        initial_dir: Starting directory (defaults to home or current directory)
        file_extensions: List of extensions to filter (e.g., ['.csv'])
        restore_screen: Screen surface to restore after dialog (optional)
        restore_size: Tuple (width, height) to restore window size (optional)

    Returns:
        Selected file path or None if cancelled
    """
    if file_extensions is None:
        file_extensions = [".csv"]

    # Normalize extensions (ensure they start with .)
    file_extensions = [ext if ext.startswith(".") else f".{ext}" for ext in file_extensions]
    file_extensions_lower = [ext.lower() for ext in file_extensions]

    # Determine initial directory
    if initial_dir is None:
        # Try common locations
        for test_dir in [os.path.expanduser("~"), os.getcwd(), "/media", "/home"]:
            if os.path.exists(test_dir) and os.path.isdir(test_dir):
                initial_dir = test_dir
                break
        if initial_dir is None:
            initial_dir = os.getcwd()

    current_dir = os.path.abspath(initial_dir)
    selected_file = None
    scroll_offset = 0
    selected_index = 0
    items = []

    # Function to reload directory contents
    def load_directory(directory):
        new_items = []
        # Add parent directory option
        if directory != os.path.dirname(directory):
            new_items.append(("..", True))  # True = is directory

        try:
            # Get files and directories
            dir_items = sorted(os.listdir(directory))
            for item in dir_items:
                item_path = os.path.join(directory, item)
                try:
                    is_dir = os.path.isdir(item_path)
                    # Show directories and files matching extensions
                    if is_dir or any(item.lower().endswith(ext) for ext in file_extensions_lower):
                        new_items.append((item, is_dir))
                except (OSError, PermissionError):
                    continue
        except (OSError, PermissionError):
            pass
        return new_items

    # Initial load
    items = load_directory(current_dir)

    # Save current display mode if provided
    old_size = restore_size or display_size()

    # Create dialog window
    dialog_width = 800
    dialog_height = 600
    dialog_screen = pygame.display.set_mode((dialog_width, dialog_height))
    pygame.display.set_caption("Select File")

    # Use Verdana for better legibility (l vs I)
    font = pygame.font.SysFont("verdana", 12)
    small_font = pygame.font.SysFont("verdana", 12)

    running = True
    text_input = ""
    input_active = False
    last_click_time = 0
    last_click_index = -1
    double_click_delay = 500  # milliseconds

    # Layout constants for file list vs buttons (computed once, used in draw + events)
    list_y = 110
    item_height = 25
    button_instruction_height = 85  # space for buttons + instructions below list
    list_height = dialog_height - list_y - button_instruction_height
    visible_count = max(1, (list_height - 10) // item_height)

    while running:
        # Draw dialog
        dialog_screen.fill((40, 40, 40))

        # Draw title
        title = font.render(f"Select File ({len(items)} items)", True, (255, 255, 255))
        dialog_screen.blit(title, (10, 10))

        # Draw current path (truncate if too long so it doesn't overflow into list area)
        _max_path_chars = 90  # ~dialog_width/9 for Verdana 12
        _path_display = (
            current_dir
            if len(current_dir) <= _max_path_chars
            else "..." + current_dir[-(_max_path_chars - 3) :]
        )
        path_text = small_font.render(f"Path: {_path_display}", True, (200, 200, 200))
        dialog_screen.blit(path_text, (10, 40))

        # Draw path input field
        input_rect = pygame.Rect(10, 70, dialog_width - 20, 30)
        pygame.draw.rect(dialog_screen, (60, 60, 60), input_rect)
        if input_active:
            pygame.draw.rect(dialog_screen, (100, 150, 255), input_rect, 2)
        else:
            pygame.draw.rect(dialog_screen, (100, 100, 100), input_rect, 1)

        _input_display = text_input or current_dir
        _input_display = (
            _input_display
            if len(_input_display) <= _max_path_chars
            else "..." + _input_display[-(_max_path_chars - 3) :]
        )
        input_surface = small_font.render(_input_display, True, (255, 255, 255))
        dialog_screen.blit(input_surface, (input_rect.x + 5, input_rect.y + 5))

        # Draw file list: reserve space so list never overlaps buttons/instructions
        list_rect = pygame.Rect(10, list_y, dialog_width - 20, list_height)
        pygame.draw.rect(dialog_screen, (30, 30, 30), list_rect)

        visible_items = items[scroll_offset : scroll_offset + visible_count]

        # Draw scrollbar if needed
        if len(items) > visible_count:
            scrollbar_height = max(20, int((visible_count / len(items)) * list_height))
            max_scroll = len(items) - visible_count
            if max_scroll > 0:
                scrollbar_y = list_y + int(
                    (scroll_offset / max_scroll) * (list_height - scrollbar_height)
                )
            else:
                scrollbar_y = list_y

            scrollbar_rect = pygame.Rect(dialog_width - 30, scrollbar_y, 20, scrollbar_height)
            pygame.draw.rect(dialog_screen, (100, 100, 100), scrollbar_rect)

        # Draw items (only visible_count rows; stays inside list_rect)
        for i, (item, is_dir) in enumerate(visible_items):
            y_pos = list_y + 5 + (i * item_height)

            # Draw background for item
            item_rect = pygame.Rect(12, y_pos - 2, dialog_width - 44, item_height)
            bg_color = (40, 60, 80) if is_dir else (30, 30, 30)

            # Highlight selected item with brighter color
            if i == selected_index - scroll_offset:
                bg_color = (80, 120, 200) if is_dir else (60, 60, 100)

            pygame.draw.rect(dialog_screen, bg_color, item_rect)

            # Draw icon (directory or file) - make directories more prominent
            if is_dir:
                icon_text = "[DIR]"
                color = (150, 220, 255)
            else:
                icon_text = "[FILE]"
                color = (200, 200, 200)

            # Try to render emoji, fallback to text if not supported
            try:
                icon = small_font.render(icon_text, True, color)
            except Exception:
                icon_text = "[DIR]" if is_dir else "[FILE]"
                icon = small_font.render(icon_text, True, color)
            dialog_screen.blit(icon, (15, y_pos))

            # Draw item name - directories in brighter color
            if is_dir:
                name_color = (150, 220, 255)  # Bright blue for directories
                # Add "/" suffix to make it clearer it's a directory
                display_name = item + "/" if item != ".." else item
            else:
                name_color = (255, 255, 255)  # White for files
                display_name = item

            name_surface = small_font.render(display_name, True, name_color)
            dialog_screen.blit(name_surface, (100, y_pos))

        # Draw buttons
        button_y = dialog_height - 60
        up_button = pygame.Rect(10, button_y, 60, 35)
        open_button = pygame.Rect(dialog_width - 200, button_y, 80, 35)
        cancel_button = pygame.Rect(dialog_width - 100, button_y, 80, 35)

        # Up button (only if not at root)
        parent_dir = os.path.dirname(current_dir)
        if parent_dir != current_dir:  # Not at filesystem root
            pygame.draw.rect(dialog_screen, (80, 80, 150), up_button)
            up_text = font.render("↑ Up", True, (255, 255, 255))
            dialog_screen.blit(up_text, (up_button.x + 8, up_button.y + 8))

        pygame.draw.rect(dialog_screen, (50, 150, 50), open_button)
        pygame.draw.rect(dialog_screen, (150, 50, 50), cancel_button)

        open_text = font.render("Open", True, (255, 255, 255))
        cancel_text = font.render("Cancel", True, (255, 255, 255))
        dialog_screen.blit(open_text, (open_button.x + 15, open_button.y + 8))
        dialog_screen.blit(cancel_text, (cancel_button.x + 10, cancel_button.y + 8))

        # Draw instructions
        instructions = small_font.render(
            "Click folders to navigate | ↑↓: Navigate | Enter: Open | ESC: Cancel",
            True,
            (150, 150, 150),
        )
        dialog_screen.blit(instructions, (10, dialog_height - 25))

        pygame.display.flip()

        # Handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                selected_file = None

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                    selected_file = None

                elif event.key == pygame.K_RETURN or event.key == pygame.K_KP_ENTER:
                    if visible_items and selected_index - scroll_offset < len(visible_items):
                        item, is_dir = visible_items[selected_index - scroll_offset]
                        if is_dir:
                            # Enter directory
                            if item == "..":
                                current_dir = os.path.dirname(current_dir)
                            else:
                                current_dir = os.path.join(current_dir, item)
                            items = load_directory(current_dir)
                            selected_index = 0
                            scroll_offset = 0
                            text_input = ""
                        else:
                            # Select file
                            selected_file = os.path.join(current_dir, item)
                            running = False
                    elif text_input and os.path.isfile(text_input):
                        selected_file = text_input
                        running = False

                elif event.key == pygame.K_UP:
                    if selected_index > 0:
                        selected_index -= 1
                        if selected_index < scroll_offset:
                            scroll_offset = max(0, selected_index)

                elif event.key == pygame.K_DOWN:
                    if selected_index < len(items) - 1:
                        selected_index += 1
                        if selected_index - scroll_offset >= visible_count:
                            scroll_offset = selected_index - visible_count + 1

                elif event.key == pygame.K_BACKSPACE:
                    if input_active:
                        text_input = text_input[:-1]

                elif event.key == pygame.K_TAB:
                    input_active = not input_active
                    if not input_active and text_input:
                        test_path = os.path.expanduser(text_input)
                        if os.path.isdir(test_path):
                            current_dir = test_path
                            items = load_directory(current_dir)
                            text_input = ""
                            selected_index = 0
                            scroll_offset = 0
                        elif os.path.isfile(test_path):
                            selected_file = test_path
                            running = False

                else:
                    if input_active:
                        text_input += event.unicode

            elif event.type == pygame.MOUSEBUTTONDOWN:
                x, y = event.pos
                if event.button == 1:  # Left click
                    # Check path input field
                    if input_rect.collidepoint(x, y):
                        input_active = True

                    # Check file list
                    elif list_rect.collidepoint(x, y):
                        rel_y = y - list_y - 5
                        clicked_index = rel_y // item_height
                        if 0 <= clicked_index < len(visible_items):
                            item, is_dir = visible_items[clicked_index]
                            clicked_absolute_index = scroll_offset + clicked_index

                            # Check for double-click
                            current_time = pygame.time.get_ticks()
                            is_double_click = (
                                clicked_absolute_index == last_click_index
                                and current_time - last_click_time < double_click_delay
                            )

                            if is_double_click:
                                # Double-click: open file or enter directory
                                if is_dir:
                                    # Enter directory
                                    if item == "..":
                                        current_dir = os.path.dirname(current_dir)
                                    else:
                                        current_dir = os.path.join(current_dir, item)
                                    items = load_directory(current_dir)
                                    selected_index = 0
                                    scroll_offset = 0
                                    text_input = ""
                                else:
                                    # Open file on double-click
                                    selected_file = os.path.join(current_dir, item)
                                    running = False
                            else:
                                # Single click: select item
                                selected_index = clicked_absolute_index
                                last_click_time = current_time
                                last_click_index = clicked_absolute_index

                                # For directories, enter on single click (user-friendly)
                                if is_dir:
                                    if item == "..":
                                        current_dir = os.path.dirname(current_dir)
                                    else:
                                        current_dir = os.path.join(current_dir, item)
                                    items = load_directory(current_dir)
                                    selected_index = 0
                                    scroll_offset = 0
                                    text_input = ""
                                    last_click_index = -1  # Reset for directory navigation

                    # Check buttons
                    elif up_button.collidepoint(x, y):
                        parent_dir = os.path.dirname(current_dir)
                        if parent_dir != current_dir:  # Not at filesystem root
                            # Go up one directory
                            current_dir = parent_dir
                            items = load_directory(current_dir)
                            selected_index = 0
                            scroll_offset = 0
                            text_input = ""

                    elif open_button.collidepoint(x, y):
                        if visible_items and selected_index - scroll_offset < len(visible_items):
                            item, is_dir = visible_items[selected_index - scroll_offset]
                            if not is_dir:
                                selected_file = os.path.join(current_dir, item)
                                running = False
                        elif text_input and os.path.isfile(text_input):
                            selected_file = text_input
                            running = False

                    elif cancel_button.collidepoint(x, y):
                        running = False
                        selected_file = None

            elif event.type == pygame.MOUSEWHEEL:
                # Scroll the list
                # event.y > 0 means scroll up (previous items) -> decrease offset
                # event.y < 0 means scroll down (next items) -> increase offset

                scroll_speed = 3  # Items per scroll click
                if event.y > 0:
                    scroll_offset = max(0, scroll_offset - scroll_speed)
                elif event.y < 0:
                    # Don't scroll past end
                    max_scroll = max(0, len(items) - visible_count)
                    scroll_offset = min(max_scroll, scroll_offset + scroll_speed)

        pygame.time.Clock().tick(60)

    # Restore original window size and product caption (dialog sets "Select File").
    if restore_size:
        pygame.display.set_mode(restore_size, pygame.RESIZABLE)
    elif old_size:
        pygame.display.set_mode(old_size, pygame.RESIZABLE)
    pygame.display.set_caption(_current_window_title)

    return selected_file


def load_pitch_guide_points(
    prefer_fifa_dataset: bool = False,
) -> tuple[list[dict], str, list[int]]:
    """Load soccerfield pitch-guide points from models/ directory.

    When ``prefer_fifa_dataset`` is False (Guide mode), prefer
    ``soccerfield_kiki.csv`` so users can walk/mark the kiki landmark set.
    When True (FIFA labeling/dataset path), prefer
    ``soccerfield_ref3d_fifa_dataset.csv``.

    Returns (points, source_path, flip_indices).
    """
    import pandas as _pd

    models_dir = Path(__file__).parent / "models"
    kiki_csv = models_dir / "soccerfield_kiki.csv"
    fifa_dataset_csv = models_dir / "soccerfield_ref3d_fifa_dataset.csv"
    legacy_candidates = [
        models_dir / "soccerfield_ref3d_fifa_center.csv",
        models_dir / "soccerfield_ref3d_fifa.csv",
        models_dir / "soccerfield_ref3d.csv",
    ]
    if prefer_fifa_dataset:
        candidates = [fifa_dataset_csv, kiki_csv, *legacy_candidates]
    else:
        candidates = [kiki_csv, *legacy_candidates, fifa_dataset_csv]

    for _p in candidates:
        if _p.exists():
            try:
                _df = _pd.read_csv(str(_p))
                required_cols = {"point_name", "point_number"}
                if required_cols.issubset(_df.columns):
                    points = []
                    flip_list: list[int] = []
                    has_flip = "flip_idx" in _df.columns
                    for _, row in _df.iterrows():
                        points.append(
                            {
                                "point_name": str(row["point_name"]),
                                "point_number": int(row["point_number"]),
                                "x": float(row["x"]) if "x" in _df.columns else None,
                                "y": float(row["y"]) if "y" in _df.columns else None,
                                "z": float(row["z"]) if "z" in _df.columns else None,
                            }
                        )
                        if has_flip:
                            with suppress(Exception):
                                flip_list.append(int(row["flip_idx"]))
                    flip_idx = flip_list if (has_flip and len(flip_list) == len(points)) else []
                    return points, str(_p), flip_idx
            except Exception:
                pass
    return [], "", []


# Tpl dialog answer "K": open a kick_analysis folder to measure on (see _kick_load).
KICK_LOAD_ID = "kick_load"
KICK_LOAD_LINE = "K = Kick Measure: open a kick_analysis folder (measure in metres)"

# Colours of the SAM people of a Kick Measure run (one per ID, repeated).
KICK_PERSON_COLORS: tuple[tuple[int, int, int], ...] = (
    (255, 200, 0),
    (0, 200, 255),
    (255, 90, 200),
    (120, 255, 120),
    (255, 140, 60),
    (170, 130, 255),
)


def _kick_freekiki():
    """The freekiki module (lazy: Kick Measure only needs its folder helpers)."""
    try:
        from . import freekiki as fk
    except ImportError:
        import freekiki as fk  # ty: ignore[unresolved-import]
    return fk


def kick_run_video(folder, camera: str = "reference") -> Path:
    """Video of one camera of a ``kick_analysis_*`` folder (``ValueError`` when it has none)."""
    return Path(_kick_freekiki().kick_run_camera(folder, camera)["video"])


def kick_run_pick_camera(folder, video_path) -> tuple[str, str]:
    """``(camera, note)``: the camera of the kick folder whose video is ``video_path``.

    ``camera`` is ``"reference"`` or ``"other"``. When the video is not a camera of the folder
    the reference camera is used and ``note`` says so (empty when it matched).
    """
    fk = _kick_freekiki()
    wanted = Path(video_path) if video_path else None
    for camera in ("reference", "other"):
        try:
            video = Path(fk.kick_run_camera(folder, camera)["video"])
        except (OSError, ValueError, KeyError):
            continue
        if wanted is not None and (
            video.resolve() == wanted.resolve() or video.name == wanted.name
        ):
            return camera, ""
    return "reference", "this video is not a camera of the run: reference camera used"


FRAMES_CALIB_SUFFIX = "_frames.dlt3d"


def _newest(paths) -> Path | None:
    """The most recent of ``paths`` (modification time, then name), ``None`` when empty."""
    found = []
    for item in paths:
        try:
            found.append((item.stat().st_mtime, str(item), item))
        except OSError:
            continue
    return max(found)[2] if found else None


def find_frames_calibration_near_files(path, video_stem: str | None = None) -> Path | None:
    """The per-frame ``*_frames.dlt3d`` that sits with the SAM 3 files that ``path`` belongs to.

    ``path`` is a file (or folder) of a SAM 3 output folder ``processed_sam3dinov3_*/<stem>/``
    (its ``sam3/sam_tracks.csv``, ``<stem>_id_NN_*.csv``...). The folder itself, then up to two
    parents are searched: ``<video_stem>_frames.dlt3d`` first, else the only ``*_frames.dlt3d``.
    """
    here = Path(path)
    if here.is_file() or here.suffix:
        here = here.parent
    for folder in (here, *list(here.parents)[:2]):
        try:
            if video_stem:
                exact = folder / f"{video_stem}{FRAMES_CALIB_SUFFIX}"
                if exact.is_file():
                    return exact
            files = sorted(folder.glob(f"*{FRAMES_CALIB_SUFFIX}"))
        except OSError:
            continue
        if len(files) == 1:
            return files[0]
        if files and not video_stem:
            return _newest(files)
    return None


def find_frames_calibration_for_video(video_path) -> Path | None:
    """Per-frame calibration of a video, found cheaply (fixed-depth globs, no tree walk).

    1. ``<video_dir>/<stem>_frames.dlt3d`` (copied next to the video);
    2. ``<video_dir>/kick_analysis_*/work/<stem>/sam3dinov3/processed_sam3dinov3_*/<stem>/
       <stem>_frames.dlt3d``, the newest kick run that has it first.
    """
    if not video_path:
        return None
    video = Path(video_path)
    if not video.is_file():
        return None
    stem, folder = video.stem, video.parent
    name = f"{stem}{FRAMES_CALIB_SUFFIX}"
    try:
        if (folder / name).is_file():
            return folder / name
        runs = sorted((r for r in folder.glob("kick_analysis_*") if r.is_dir()), reverse=True)
        for run in runs:  # names carry the timestamp: newest run first
            esc = glob.escape(stem)
            found = _newest(
                run.glob(f"work/{esc}/sam3dinov3/processed_sam3dinov3_*/{esc}/{glob.escape(name)}")
            )
            if found is not None:
                return found
    except OSError:
        return None
    return None


def parse_calib_frames_arg(argv) -> str | None:
    """``--calib-frames PATH`` from ``argv`` (``SystemExit`` when the path is missing/absent)."""
    if "--calib-frames" not in argv:
        return None
    pos = list(argv).index("--calib-frames")
    if pos + 1 >= len(argv) or str(argv[pos + 1]).startswith("-"):
        raise SystemExit("--calib-frames requires a *_frames.dlt3d or *_frames.dlt2d path")
    path = str(argv[pos + 1])
    if not os.path.isfile(path):
        raise SystemExit(f"--calib-frames file not found: {path}")
    if not path.lower().endswith((".dlt3d", ".dlt2d")):
        raise SystemExit(f"--calib-frames expects a .dlt3d or .dlt2d file: {path}")
    return path


def kick_person_caption(run, frame: int, person) -> str:
    """Legend of a person of a Kick Measure run: ``ID n · (x, y) m`` at the foot (grass)."""
    xy = person.foot_xy
    if xy is None:
        ground = run.cameras.ground_point(frame, person.foot_uv[0], person.foot_uv[1])
        xy = (float(ground[0]), float(ground[1]))
    if not (math.isfinite(xy[0]) and math.isfinite(xy[1])):
        return f"ID {person.id}"
    return f"ID {person.id} · ({xy[0]:.1f}, {xy[1]:.1f}) m"


def kick_ball_caption(xy, src: str = "", lang: str = "en") -> str:
    """Legend of the ball: ``BALL · (x, y) m``; a ``~`` before the numbers marks a position that
    is only the pixel track cut with the grass plane (``projected_uv``: approximate in flight)."""
    name = "BOLA" if lang == "pt" else "BALL"
    if xy is None or not (math.isfinite(xy[0]) and math.isfinite(xy[1])):
        return name
    mark = "~" if src == "projected_uv" else ""
    return f"{name} · {mark}({xy[0]:.1f}, {xy[1]:.1f}) m"


def draw_kick_ball(
    screen, centre, zoom_level, font, *, selected: bool, caption: str = "", active: bool = False
) -> None:
    """The ball on the video: a white ring; selected = thicker orange halo + ``caption``."""
    cx, cy = int(centre[0]), int(centre[1])
    if selected:
        pygame.draw.circle(screen, (255, 160, 0), (cx, cy), 17 if active else 15, 3)
    pygame.draw.circle(screen, (0, 0, 0), (cx, cy), 12, 4)
    pygame.draw.circle(screen, (255, 255, 255), (cx, cy), 11, 2)
    if selected and caption:
        label = font.render(caption, True, (255, 255, 255), (150, 90, 0))
        screen.blit(label, (cx + 20, max(0, cy - label.get_height() // 2)))


def draw_kick_people(
    screen,
    run,
    frame: int,
    zoom_level,
    crop_x,
    crop_y,
    font,
    pad_x=0,
    pad_y=0,
    *,
    visible=None,
    selected=(),
    labels: bool = True,
) -> int:
    """Draw the SAM people of ``frame``: box, foot point and ``ID n · (x, y) m``. Returns how many.

    ``visible`` (optional ``id -> bool``) leaves out the people it refuses, ``selected`` (ids)
    draws those thicker and ``labels=False`` drops the ``ID n · (x, y) m`` legend. The defaults
    draw everybody with their legend.
    """

    def _to_screen(x: float, y: float) -> tuple[int, int]:
        return int((x * zoom_level) - crop_x + pad_x), int((y * zoom_level) - crop_y + pad_y)

    drawn = 0
    for person in run.people_at(frame):
        if visible is not None and not visible(person.id):
            continue
        chosen = person.id in selected
        color = KICK_PERSON_COLORS[int(person.id) % len(KICK_PERSON_COLORS)]
        bx, by, bw, bh = person.bbox
        x0, y0 = _to_screen(bx, by)
        x1, y1 = _to_screen(bx + bw, by + bh)
        rect = pygame.Rect(x0, y0, max(1, x1 - x0), max(1, y1 - y0))
        if chosen:  # a white halo around the thick box: the selection reads at a glance
            pygame.draw.rect(screen, (255, 255, 255), rect.inflate(10, 10), 1)
        pygame.draw.rect(screen, color, rect, 4 if chosen else 2)
        foot = _to_screen(person.foot_uv[0], person.foot_uv[1])
        pygame.draw.circle(screen, color, foot, 7 if chosen else 5)
        pygame.draw.circle(screen, (0, 0, 0), foot, 7 if chosen else 5, 1)
        if labels:
            label = font.render(
                kick_person_caption(run, frame, person), True, (255, 255, 255), (0, 0, 0)
            )
            screen.blit(label, (x0, max(0, y0 - label.get_height() - 2)))
        drawn += 1
    return drawn


# Pitch-line colour by the source of the frame's camera (same colours as the Kick panel).
KICK_FIELD_COLOURS = {
    kick_measure.SOURCE_DLT3D: (84, 204, 104),
    kick_measure.SOURCE_SOLVED: (242, 212, 72),
    kick_measure.SOURCE_TRACKED: (110, 190, 240),
    kick_measure.SOURCE_APPROX: (248, 152, 52),
}


def draw_kick_field(
    screen, segments, colour, zoom_level, crop_x, crop_y, pad_x=0, pad_y=0, clip=None
) -> int:
    """Draw the pitch lines (``[((u0, v0), (u1, v1)), ...]`` in video px) re-projected by the
    camera of the frame: the calibration check. ``clip`` (a Rect) keeps them inside the video."""
    prev = screen.get_clip()
    if clip is not None:
        screen.set_clip(clip.clip(prev))
    try:
        for (u0, v0), (u1, v1) in segments:
            a = (int(u0 * zoom_level - crop_x + pad_x), int(v0 * zoom_level - crop_y + pad_y))
            b = (int(u1 * zoom_level - crop_x + pad_x), int(v1 * zoom_level - crop_y + pad_y))
            pygame.draw.line(screen, colour, a, b, 2)
    finally:
        screen.set_clip(prev)
    return len(segments)


def draw_kick_pose(
    screen, pose, connections, colour, zoom_level, crop_x, crop_y, pad_x=0, pad_y=0, width=2
) -> int:
    """Draw a 2D skeleton: ``pose`` ``(n, 2)`` video px (NaN = missing), ``connections`` index
    pairs. Returns the number of bones drawn."""
    pts: list[tuple[int, int] | None] = []
    for u, v in pose:
        if math.isfinite(u) and math.isfinite(v):
            pts.append((int(u * zoom_level - crop_x + pad_x), int(v * zoom_level - crop_y + pad_y)))
        else:
            pts.append(None)
    drawn = 0
    for a, b in connections:
        if a < len(pts) and b < len(pts) and pts[a] is not None and pts[b] is not None:
            pygame.draw.line(screen, colour, pts[a], pts[b], width)
            drawn += 1
    for pt in pts:
        if pt is not None:
            pygame.draw.circle(screen, colour, pt, width + 1)
    return drawn


def kick_person_hit(
    run,
    frame: int,
    vx: float,
    vy: float,
    *,
    visible=None,
    boxes=True,
    poses_at=None,
    ball_uv=None,
    ball_radius: float = 18.0,
) -> int | None:
    """Id of the person under the video point ``(vx, vy)``: inside its SAM box (``boxes``) or
    near its 2D pose (``poses_at`` = ``{id: (n, 2) array}`` of the frame). The smallest box wins
    when several overlap; None when nobody is there. ``ball_uv`` (the ball pixel ``(u, v)`` of the
    frame, None = ball not pickable) is tried first: within ``ball_radius`` video px of it the
    answer is ``kick_measure.BALL_ID`` (the ball is small: it beats the boxes around it)."""
    if ball_uv is not None and math.hypot(vx - ball_uv[0], vy - ball_uv[1]) <= ball_radius:
        return kick_measure.BALL_ID
    best: int | None = None
    best_area = math.inf

    def consider(pid: int, x0: float, y0: float, x1: float, y1: float) -> None:
        nonlocal best, best_area
        if visible is not None and not visible(pid):
            return
        area = max(1.0, (x1 - x0) * (y1 - y0))
        if x0 <= vx <= x1 and y0 <= vy <= y1 and area < best_area:
            best, best_area = pid, area

    if boxes:
        for person in run.people_at(frame):
            bx, by, bw, bh = person.bbox
            consider(person.id, bx, by, bx + bw, by + bh)
    for pid, pose in (poses_at or {}).items():
        ok = np.isfinite(pose).all(axis=1)
        if ok.any():
            xs, ys = pose[ok, 0], pose[ok, 1]
            m = 6.0  # a thin skeleton is hard to hit: a few pixels around it count
            consider(
                int(pid),
                float(xs.min()) - m,
                float(ys.min()) - m,
                float(xs.max()) + m,
                float(ys.max()) + m,
            )
    return best


# What the footer says for each state of the speed-unit button / Kick panel switch.
_SPEED_UNIT_WORDS = {"both": "m/s and km/h", "m/s": "m/s", "km/h": "km/h"}


def fit_text(font, text: str, max_width: int) -> str:
    """``text`` cut to the longest start that, with a closing ``…``, is at most ``max_width`` px.

    Text that already fits comes back unchanged. Used for the lines that may carry two speed units
    (``11.2 m/s (40.3 km/h)``) so they never run past the window.
    """
    max_width = max(1, int(max_width))
    if font.size(text)[0] <= max_width:
        return text
    lo, hi = 0, len(text)
    while lo < hi:  # longest piece that fits together with the ellipsis
        mid = (lo + hi + 1) // 2
        if font.size(text[:mid].rstrip() + "…")[0] <= max_width:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + "…" if lo else ""


def render_text_fit(font, text: str, max_width: int, color, background=None):
    """Render ``text`` with ``font`` (optional ``background``) no wider than ``max_width`` px."""
    shown = fit_text(font, text, max_width)
    if not shown:  # not even the ellipsis fits: a 1 px sliver keeps callers' blit maths valid
        shown = " "
    surf = (
        font.render(shown, True, color, background)
        if background
        else font.render(shown, True, color)
    )
    if surf.get_width() > max(1, int(max_width)):  # a single glyph wider than the room
        surf = surf.subsurface((0, 0, max(1, int(max_width)), surf.get_height())).copy()
    return surf


def draw_kick_metric_texts(
    screen, run, frame: int, items, zoom_level, crop_x, crop_y, font, pad_x=0, pad_y=0, *, labels
) -> int:
    """Write ``(person_id, text)`` above each person's box (several metrics stack upwards).

    A ball metric (``kick_measure.BALL_ID``) is written to the right of the ball instead.
    """
    stack: dict[int, int] = {}
    boxes = {p.id: p.bbox for p in run.people_at(frame)}
    drawn = 0
    room = screen.get_width()  # with both speed units a label is long: keep it in the window
    for pid, text in items:
        if pid == kick_measure.BALL_ID:
            ball = run.ball_uv.get(int(frame))
            if ball is None:
                continue
            surf = render_text_fit(font, text, room, (255, 255, 255), (150, 90, 0))
            level = stack.get(pid, 0)
            stack[pid] = level + 1
            bx = int(ball[0] * zoom_level - crop_x + pad_x) + 16
            bx = max(0, min(bx, room - surf.get_width()))
            by = int(ball[1] * zoom_level - crop_y + pad_y) - 8 + level * (surf.get_height() + 2)
            screen.blit(surf, (bx, max(0, by)))
            drawn += 1
            continue
        if pid not in boxes:
            continue
        bx, by, _bw, _bh = boxes[pid]
        x0 = int(bx * zoom_level - crop_x + pad_x)
        y0 = int(by * zoom_level - crop_y + pad_y)
        surf = render_text_fit(font, text, room, (255, 255, 255), (0, 90, 90))
        level = stack.get(pid, 0)
        stack[pid] = level + 1
        lift = (surf.get_height() + 2) * (level + 1 + (1 if labels else 0))
        screen.blit(surf, (max(0, min(x0, room - surf.get_width())), max(0, y0 - lift)))
        drawn += 1
    return drawn


def play_video_with_controls(
    video_path,
    coordinates=None,
    labels=None,
    initial_dataset_dir=None,
    initial_labeling_mode=None,
    frame_source=None,
    metadata=None,
    initial_fifa_mode=False,
    initial_frame: int = 0,
    freekiki_options: dict | None = None,
    initial_track_csv: str | None = None,
    initial_one_line: dict | None = None,
    initial_kick_run: str | None = None,
    initial_calib_frames: str | None = None,
    initial_speed_unit: str | None = None,
):
    if frame_source is not None:
        cap = frame_source
        if not cap.isOpened():
            print("Error opening media.")
            return
        if metadata is None:
            metadata = {}
        fps = metadata.get("fps") or 30.0
        original_width = metadata.get("width") or int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        original_height = metadata.get("height") or int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = metadata.get("nb_frames")
        if total_frames is None:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    else:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("Error opening video file.")
            return
        metadata = get_precise_video_metadata(video_path)
        fps = metadata["fps"]
        original_width = metadata["width"] or int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        original_height = metadata["height"] or int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = metadata.get("nb_frames")
        if total_frames is None:
            if metadata.get("duration") and fps > 0:
                total_frames = int(round(metadata["duration"] * fps))
            else:
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    is_image_source = metadata is not None and metadata.get("codec") == "png"

    # Default labels if not provided
    if labels is None:
        labels = []

    # Initialize coordinates and deleted_positions
    if coordinates is None:
        coordinates = {i: [] for i in range(total_frames)}

    deleted_positions = {i: set() for i in range(total_frames)}

    freekiki_session: Any = None
    freekiki_api: Any = None
    if freekiki_options is not None:
        if is_image_source:
            raise ValueError("FreeKiki review requires a video")
        try:
            from . import freekiki as freekiki_api
        except ImportError:
            import freekiki as freekiki_api  # ty: ignore[unresolved-import]
        session_file = freekiki_options.get("session") or freekiki_api.find_review_session(
            video_path, freekiki_options.get("predictions"), freekiki_options.get("workspace")
        )
        if session_file:
            freekiki_session = freekiki_api.load_review_session(
                session_file, video_path, original_width, original_height, fps
            )
        else:
            if freekiki_options.get("workspace"):
                freekiki_api.load_settings(Path(freekiki_options["workspace"]))
            freekiki_session = freekiki_api.new_review_session(
                video_path,
                original_width,
                original_height,
                fps,
                workspace=freekiki_options.get("workspace"),
            )
        for frame_str, review in freekiki_session["frames"].items():
            fi = int(frame_str)
            if 0 <= fi < total_frames:
                coordinates[fi] = [
                    tuple(p) if p is not None else (None, None) for p in review["points"]
                ]
                deleted_positions[fi] = set(review.get("hidden", []))

    freekiki_export_mode: str = "full"
    if freekiki_options is not None and freekiki_options.get("export_mode"):
        _m = str(freekiki_options["export_mode"]).strip().lower()
        freekiki_export_mode = (
            "only_correct" if _m in ("lite", "only", "only_correct", "correct") else "full"
        )
    elif freekiki_session is not None and freekiki_session.get("export_mode"):
        _m = str(freekiki_session["export_mode"]).strip().lower()
        freekiki_export_mode = (
            "only_correct" if _m in ("lite", "only", "only_correct", "correct") else "full"
        )

    assert coordinates is not None
    assert deleted_positions is not None

    # Initialize active swap rules list to track session state
    active_swap_rules = []

    # Check for basename_swap.toml and apply initial swaps
    if video_path and TOML_AVAILABLE:
        try:
            base_dir = os.path.dirname(video_path)
            base_filename = os.path.splitext(os.path.basename(video_path))[0]
            swap_file = os.path.join(base_dir, f"{base_filename}_swap.toml")
            if os.path.exists(swap_file):
                print(f"Loading swap config from {swap_file}")
                swap_conf = load_swap_toml(swap_file)
                if swap_conf:
                    # Update session state
                    active_swap_rules = swap_conf
                    coordinates = apply_swap_config(coordinates, swap_conf)
                    print("Initial swaps applied from TOML.")
        except Exception as e:
            print(f"Auto-loading swap config failed: {e}")

    # Initialize Pygame
    pygame.init()
    screen_width, screen_height = (
        pygame.display.Info().current_w,
        pygame.display.Info().current_h,
    )
    control_panel_height = 146
    min_initial_w = min(860, max(640, screen_width - 80))
    min_initial_h = control_panel_height + 200
    window_width = max(min_initial_w, min(original_width, screen_width - 100))
    window_height = max(
        min_initial_h - control_panel_height, min(original_height, screen_height - 170)
    )
    screen = pygame.display.set_mode(
        (window_width, window_height + control_panel_height), pygame.RESIZABLE
    )
    apply_window_title(video_path, fps)
    clock = pygame.time.Clock()

    # Ctrl+V paste: clipboard_text() reads the clipboard (pygame-ce needs no scrap.init()).
    # Control variables
    # Default: auto-fit media to viewport (useful for 4K on 1080p displays).
    # Only zoom out by default; avoid upscaling small media.
    fit_zoom_w = window_width / max(1, int(original_width))
    fit_zoom_h = window_height / max(1, int(original_height))
    zoom_level = min(1.0, fit_zoom_w, fit_zoom_h)
    offset_x, offset_y = 0, 0
    pad_x, pad_y = 0, 0  # letterbox; recomputed each frame from zoomed size
    # Honour selected PNG / CLI start index (not always frame 0).
    _init_f = max(0, int(initial_frame or 0))
    if total_frames:
        _init_f = min(_init_f, max(0, int(total_frames) - 1))
    frame_count = _init_f
    paused = True
    scrolling = False
    dragging_slider = False
    dragging_marker_timeline = False
    timeline_drag_mf_snapshot: list[int] | None = None
    # Scout clock mirror (~10 Hz + on play/pause / seek)
    _scout_sync_last_t = 0.0
    _scout_sync_last_frame = -1
    _scout_sync_last_paused: bool | None = None

    def _publish_scout_clock(*, force: bool = False) -> None:
        """Push current media time to Scout via ~/.vaila/scout_getpixel_sync.json."""
        nonlocal _scout_sync_last_t, _scout_sync_last_frame, _scout_sync_last_paused
        if _write_scout_sync is None:
            return
        now = time.time()
        same_pos = frame_count == _scout_sync_last_frame and paused == _scout_sync_last_paused
        # Idle pause: do not rewrite. Playing: throttle ~10 Hz. Seek/play toggle: force.
        if not force and same_pos and paused:
            return
        if not force and same_pos and (now - _scout_sync_last_t) < 0.1:
            return
        t_s = (frame_count / fps) if fps and fps > 0 else 0.0
        try:
            _write_scout_sync(
                time_s=float(t_s),
                frame=int(frame_count),
                fps=float(fps) if fps else 0.0,
                paused=bool(paused),
                video_path=str(video_path) if video_path else None,
            )
            _scout_sync_last_t = now
            _scout_sync_last_frame = int(frame_count)
            _scout_sync_last_paused = bool(paused)
        except Exception:
            pass

    # Output formatting for screen pixel coordinates (applied on Save/export).
    # - "int": store integer pixels (smaller files, default)
    # - "float": store floats with coord_decimals digits after decimal separator
    coord_format = "int"
    coord_decimals = 1

    # Add marker navigation variables
    selected_marker_idx = 0  # Começar sempre com o marker 1 selecionado
    marker_selection_locked = (
        False  # 'B' / Lock button: pin selected marker (TAB, deletes, AI Track target)
    )

    # Variables for the "1 line" mode (one-line marker mode)
    one_line_mode = False
    one_line_markers = []  # (frame, x, y), or (frame, x, y, source) from another video
    deleted_markers = set()  # Keep track of deleted marker indices
    # REF3D builder (button REF3D / Shift+R): the 3D points of the calibration object,
    # clicked as 1-line points in the same order (p0, p1, ...).
    ref3d_mode = False
    ref3d_template: Any = None  # ref3d_builder.Ref3dTemplate, or None for a loaded file
    ref3d_points: list[Any] = []  # ref3d_builder.Ref3dPoint
    ref3d_source = ""  # what the points came from, for the panel title
    ref3d_check: Any = None  # ref3d_builder.DltCheck, or a sentence why there is none
    ref3d_check_key: Any = None
    ref3d_row_rects: list[tuple[int, Any]] = []
    ref3d_panel_rect: Any = None
    ref3d_panel_open = True  # Hide / Show button on the panel
    ref3d_toggle_rect: Any = None
    ref3d_guide_rect: Any = None  # "Guide" button: the illustrated guide in the browser
    if initial_one_line and (initial_one_line.get("markers") or initial_one_line.get("ref3d")):
        # 1-line points that came with the user from another video (F8 / --one-line).
        one_line_mode = True
        one_line_markers = [tuple(m) for m in initial_one_line.get("markers", ())]
        deleted_markers = set(initial_one_line.get("deleted", ()))
        selected_marker_idx = -1
        if initial_one_line.get("ref3d"):
            ref3d_mode = True
            ref3d_template = initial_one_line["ref3d"]["template"]
            ref3d_points = list(initial_one_line["ref3d"]["points"])
            ref3d_source = initial_one_line["ref3d"]["source"]

    # If no coordinates were loaded, initialize a dictionary with an empty list per frame.
    if coordinates is None:
        coordinates = {i: [] for i in range(total_frames)}

    # For regular mode, we'll track deleted positions
    deleted_positions = {i: set() for i in range(total_frames)}
    if freekiki_session is not None:
        for frame_str, review in freekiki_session["frames"].items():
            fi = int(frame_str)
            if 0 <= fi < total_frames:
                deleted_positions[fi] = set(review.get("hidden", []))

    # VISUAL (safe browse, default) vs INSERT (edit markers). Ctrl+I / EditMode button.
    # Helpers + initial restore snapshot are wired after bboxes / HUD banners exist.
    editor_mode = "visual"  # "visual" | "insert"
    if initial_one_line and initial_one_line.get("editor_mode") == "insert":
        editor_mode = "insert"  # keep editing: the points are being appended across videos
    undo_stack: list[dict[str, Any]] = []
    restore_snapshot: dict[str, Any] | None = None

    # Add persistence variables
    persistence_enabled = False
    persistence_frames = 10  # Default: show points from 10 previous frames

    # Add sequential mode variable
    sequential_mode = False

    # Add auto-marking mode variable
    auto_marking_mode = False

    # AI tracking mode variables (interactive frame-by-frame live tracking)
    track_ai_active = False
    live_tracker: Any = None  # AITracker instance
    # The AI Track folder question is asked at most once per run (cancel = legacy folder).
    ai_home_declined = False
    live_track_target_marker: int = 0
    live_track_last_frame: int = -1
    track_ai_use_deep: bool = False
    track_ai_shape: str = "point"  # "point" (default), "circle", "box"
    track_ai_params: Any = None
    track_ai_lost_streak: int = 0
    # Frames already holding a manually-placed point for the live-tracked marker
    # at the moment AI Track was armed -- live tracking must never overwrite
    # these (mirrors run_ai_batch_tracking's known_points protection).
    live_track_protected_frames: set[int] = set()
    # Shape drag (circle/box): define block_window size with mouse drag
    track_shape_dragging: bool = False
    track_shape_drag_origin: tuple[float, float] | None = None
    track_shape_drag_current: tuple[float, float] | None = None
    # Keyboard hold navigation
    nav_jump_frames: int = 60
    _nav_hold_key: int | None = None
    _nav_hold_started_ms: int = 0
    _nav_hold_last_ms: int = 0
    _NAV_HOLD_DELAY_MS = 250
    _NAV_HOLD_REPEAT_LR_MS = 45
    _NAV_HOLD_REPEAT_UD_MS = 90

    # Bounding box labeling mode variables (preserved when switching video via F8)
    labeling_mode = False if initial_labeling_mode is None else initial_labeling_mode
    bboxes = {}  # Structure: {frame_index: [{'x': int, 'y': int, 'w': int, 'h': int, 'label': str}, ...]}
    drawing_box = False
    box_start_pos = None  # (x, y) in video coordinates
    current_box_rect = None  # pygame.Rect for preview
    current_label = "object"  # Default class label
    # Per-slot names for markers (p0, p1, … → COCO/custom). Used by Rename + Save ML.
    marker_slot_names: list[str] = []
    current_dataset_dir = (
        os.path.abspath(initial_dataset_dir)
        if initial_dataset_dir and os.path.isdir(initial_dataset_dir)
        else None
    )  # When set, Save (F5) appends to this dataset (multi-video)
    marker_history_dir_override = None  # Optional backup history root from TOML

    # When opening with a dataset (e.g. after F8 switch or --dataset), auto-load project for this video
    switch_to_video = None  # If set, exit and run_getpixelvideo will reopen with this path
    switch_freekiki_run = None  # FreeKiki Load: detect run to open in correction mode after switch
    switch_kick_run = None  # Kick Measure load: kick_analysis folder to open after the switch
    auto_load_project_done = False

    # Feature: Click & Pass
    click_pass_mode = False

    # CALIB + MEASURE (vaila/quickmeasure.py): separate modes, shared session.
    # CALIB builds default or per-frame calibrations; MEASURE is measure-only.
    # Session persists across toggling so results stay visible.
    measure_mode = False
    calib_mode = False
    # Checkbox beside MEASURE: draw completed measurement geometry + value badges.
    show_measure_overlay = True
    quickmeasure_session: quickmeasure.QuickMeasureSession | None = None
    # Kick Measure (--kick-run / Tpl -> K): the opened kick_analysis folder, None otherwise.
    kick_run_data: kick_measure.KickMeasureRun | None = None
    # Per-frame calibration installed from a ``*_frames.dlt3d`` / ``.dlt2d`` file (the SAM 3 folder,
    # --calib-frames, Calib L) or from the kick run: its file, kind and the camera source of
    # every frame (``approximate`` frames get a HUD warning).
    frames_calib: dict[str, Any] = {"path": None, "kind": "", "origin": "", "sources": {}}
    # Kick panel (right column): its state, the 2D poses by frame, caches of what it draws.
    kick_panel_obj: kick_panel.KickPanel | None = None
    kick_pose_by_frame: dict[int, dict[int, Any]] = {}
    kick_pose_conns: list[tuple[int, int]] = []
    kick_people_info: dict[int, kick_measure.PersonInfo] = {}
    kick_field_cache: dict[str, Any] = {"frame": None, "segments": []}
    kick_metric_cache: dict[str, tuple[kick_measure.MetricSeries, dict]] = {}
    # The run with the ball as the user left it (p0 markers over the run ball track) and its
    # field position per frame; keyed by a signature of the moved p0 markers.
    kick_eff_cache: dict[str, Any] = {"sig": None, "run": None, "metrics_sig": None, "ball": None}
    kick_panel_fonts: dict[str, Any] = {}
    # Display-only speed unit for Kick metrics, mode-8 HUD and Quick Measure badges (SI stored):
    # "both" (m/s and km/h together, the default), "m/s" or "km/h". One state for the toolbar
    # Spd button and the Kick panel; --speed-unit and the F8 video switch carry it.
    speed_display_unit: str = (
        initial_speed_unit
        if initial_speed_unit is not None and initial_speed_unit in quickmeasure.SPEED_UNIT_CYCLE
        else "both"
    )
    # While True, left-clicks feed the active CalibrationDraft / Ref3d draft.
    quick_measure_calibrating = False
    # Pending scope for the in-progress calib draft: None = default (all frames).
    quickmeasure_calib_scope_frame: int | None = None
    quickmeasure_draft: (
        quickmeasure.CalibrationDraft | quickmeasure.Ref3dCalibrationDraft | None
    ) = None

    # -----------------------------------------------------------------------
    # Pitch Guide (visual only): field overlay + reference image. Same clicks
    # and FIFA/TAB/Go KP logic as when the guide is off.
    # -----------------------------------------------------------------------
    pitch_guide_mode = False
    pitch_guide_points: list[dict] = []  # {point_name, point_number, x, y, z}
    pitch_guide_source = ""
    pitch_guide_show_reference = True
    # FIFA dataset mode (32 kp, 0-based, top_left_corner = idx 0).
    # Activated via --fifa-dataset CLI flag or "FIFA" GUI button.
    pitch_guide_fifa_mode = bool(initial_fifa_mode)
    pitch_guide_flip_idx: list[int] = []  # FIFA flip_idx (length matches points)
    fifa_fixed_keypoints = 32 if pitch_guide_fifa_mode else None
    fifa_start_keypoint = 0
    fifa_index_base = 0
    if pitch_guide_fifa_mode:
        current_label = "football_pitch"

    # Geo Homog live wireframe overlay (after planar_geometry_tracker run).
    # Toggle with Shift+G (plain G is Pitch Guide).
    geom_overlay_enabled = False
    geom_overlay_geometry = None  # TargetGeometry | None
    geom_overlay_H: dict[int, Any] = {}  # frame_idx -> 3x3 ndarray
    geom_overlay_debug_video = ""

    # Template Marker Mode
    # - "free": variable-length markers (no fixed slots)
    # - "fifa": Soccer-Kiki pitch guide (visual; UI label Soccer-Kiki)
    # - other ids: pose/hand presets from vaila/skeletons/ (see skeleton_catalog)
    template_mode = "fifa" if pitch_guide_fifa_mode else "free"
    if freekiki_session is not None:
        template_mode = "freekiki"
        pitch_guide_fifa_mode = True
        fifa_fixed_keypoints = 49
    template_keypoint_names: list[str] | None = None
    template_connections: frozenset[tuple[int, int]] | None = None

    _TEMPLATE_LABELS: dict[str, str] = skeleton_catalog.template_labels()

    # MediaPipe Pose Landmarker (33) names.
    # Ref: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
    _MEDIAPIPE_33 = [
        "nose",
        "left_eye_inner",
        "left_eye",
        "left_eye_outer",
        "right_eye_inner",
        "right_eye",
        "right_eye_outer",
        "left_ear",
        "right_ear",
        "mouth_left",
        "mouth_right",
        "left_shoulder",
        "right_shoulder",
        "left_elbow",
        "right_elbow",
        "left_wrist",
        "right_wrist",
        "left_pinky",
        "right_pinky",
        "left_index",
        "right_index",
        "left_thumb",
        "right_thumb",
        "left_hip",
        "right_hip",
        "left_knee",
        "right_knee",
        "left_ankle",
        "right_ankle",
        "left_heel",
        "right_heel",
        "left_foot_index",
        "right_foot_index",
    ]

    # YOLO Pose (COCO-17) names.
    # Ref: https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco-pose.yaml
    _YOLO_COCO_17 = [
        "nose",
        "left_eye",
        "right_eye",
        "left_ear",
        "right_ear",
        "left_shoulder",
        "right_shoulder",
        "left_elbow",
        "right_elbow",
        "left_wrist",
        "right_wrist",
        "left_hip",
        "right_hip",
        "left_knee",
        "right_knee",
        "left_ankle",
        "right_ankle",
    ]

    # Guide "map" canonical XY layouts (0..1) for upper-right reference.
    # Intent: quick index→body-part orientation for manual clicking, not metric.
    # Camera-view layout: subject's "left" appears on the RIGHT of the image.
    _POSE_GUIDE_MEDIAPIPE_33_XY: list[tuple[float, float]] = [
        (0.50, 0.12),  # 0 nose
        (0.53, 0.10),  # 1 left_eye_inner
        (0.54, 0.10),  # 2 left_eye
        (0.55, 0.10),  # 3 left_eye_outer
        (0.47, 0.10),  # 4 right_eye_inner
        (0.46, 0.10),  # 5 right_eye
        (0.45, 0.10),  # 6 right_eye_outer
        (0.58, 0.12),  # 7 left_ear
        (0.42, 0.12),  # 8 right_ear
        (0.52, 0.14),  # 9 mouth_left
        (0.48, 0.14),  # 10 mouth_right
        (0.58, 0.22),  # 11 left_shoulder
        (0.42, 0.22),  # 12 right_shoulder
        (0.64, 0.32),  # 13 left_elbow
        (0.36, 0.32),  # 14 right_elbow
        (0.68, 0.44),  # 15 left_wrist
        (0.32, 0.44),  # 16 right_wrist
        (0.70, 0.48),  # 17 left_pinky
        (0.30, 0.48),  # 18 right_pinky
        (0.70, 0.46),  # 19 left_index
        (0.30, 0.46),  # 20 right_index
        (0.70, 0.50),  # 21 left_thumb
        (0.30, 0.50),  # 22 right_thumb
        (0.54, 0.46),  # 23 left_hip
        (0.46, 0.46),  # 24 right_hip
        (0.56, 0.62),  # 25 left_knee
        (0.44, 0.62),  # 26 right_knee
        (0.58, 0.78),  # 27 left_ankle
        (0.42, 0.78),  # 28 right_ankle
        (0.59, 0.86),  # 29 left_heel
        (0.41, 0.86),  # 30 right_heel
        (0.60, 0.90),  # 31 left_foot_index
        (0.40, 0.90),  # 32 right_foot_index
    ]

    # Camera-view layout: subject's "left" appears on the RIGHT of the image.
    _POSE_GUIDE_COCO_17_XY: list[tuple[float, float]] = [
        (0.50, 0.14),  # 0 nose
        (0.54, 0.12),  # 1 left_eye
        (0.46, 0.12),  # 2 right_eye
        (0.58, 0.14),  # 3 left_ear
        (0.42, 0.14),  # 4 right_ear
        (0.58, 0.26),  # 5 left_shoulder
        (0.42, 0.26),  # 6 right_shoulder
        (0.64, 0.38),  # 7 left_elbow
        (0.36, 0.38),  # 8 right_elbow
        (0.68, 0.50),  # 9 left_wrist
        (0.32, 0.50),  # 10 right_wrist
        (0.54, 0.52),  # 11 left_hip
        (0.46, 0.52),  # 12 right_hip
        (0.56, 0.68),  # 13 left_knee
        (0.44, 0.68),  # 14 right_knee
        (0.58, 0.86),  # 15 left_ankle
        (0.42, 0.86),  # 16 right_ankle
    ]

    def _pose_guide_reference_surface(
        mode: str,
        current_idx: int | None = None,
    ) -> pygame.Surface | None:
        """Upper-right reference map for pose templates.

        MediaPipe / YOLO keep the stick-figure layout. Other catalog presets
        show a scrollable name list around the current keypoint (no fake XY).
        """
        mode = str(mode or "").strip().lower()
        if mode == "mediapipe":
            xy = _POSE_GUIDE_MEDIAPIPE_33_XY
            connections = POSE_CONNECTIONS
            title = "MediaPipe Pose Reference (33)"
        elif mode == "yolo":
            xy = _POSE_GUIDE_COCO_17_XY
            connections = COCO17_CONNECTIONS
            title = "YOLO Pose Reference (COCO-17)"
        else:
            return _pose_guide_name_list_surface(mode, current_idx)

        width, height = 340, 360
        margin_x, margin_y = 26, 42
        surface = pygame.Surface((width, height), pygame.SRCALPHA)
        surface.fill((18, 18, 26, 110))

        def map_xy(p: tuple[float, float]) -> tuple[int, int]:
            px = margin_x + int(p[0] * (width - 2 * margin_x))
            py = margin_y + int(p[1] * (height - 2 * margin_y))
            return px, py

        line_rgba = (245, 245, 245, 170)
        dot_rgba = (255, 255, 255, 210)
        ring_rgba = (30, 90, 170, 230)
        current_fill = (255, 225, 35, 245)

        for a, b in connections:
            if a >= len(xy) or b >= len(xy):
                continue
            pygame.draw.line(surface, line_rgba, map_xy(xy[a]), map_xy(xy[b]), 2)

        small_font = pygame.font.SysFont("verdana", 10, bold=True)
        title_font = pygame.font.SysFont("verdana", 12, bold=True)
        surface.blit(title_font.render(title, True, (255, 255, 255)), (10, 10))

        cur = int(current_idx) if current_idx is not None else -1
        for idx, p in enumerate(xy):
            px, py = map_xy(p)
            is_current = idx == cur
            radius = 7 if is_current else 4
            pygame.draw.circle(surface, ring_rgba, (px, py), radius + 1)
            pygame.draw.circle(surface, current_fill if is_current else dot_rgba, (px, py), radius)
            label = small_font.render(str(idx), True, (255, 235, 72))
            surface.blit(label, (px + 7, py - 8))

        pygame.draw.rect(surface, (230, 230, 230, 165), surface.get_rect(), 2)
        return surface

    def _pose_guide_name_list_surface(
        mode: str,
        current_idx: int | None = None,
    ) -> pygame.Surface | None:
        """Name-list reference panel for catalog presets without stick XY layout."""
        names = template_keypoint_names
        if not names:
            spec = skeleton_catalog.get_template(mode)
            names = list(spec.keypoints) if spec is not None else None
        if not names:
            return None

        n = len(names)
        cur = int(current_idx) if current_idx is not None else 0
        cur = max(0, min(cur, n - 1))
        short = _TEMPLATE_LABELS.get(mode, mode)
        title = f"{short} Reference ({n})"

        width, height = 340, 360
        surface = pygame.Surface((width, height), pygame.SRCALPHA)
        surface.fill((18, 18, 26, 110))
        title_font = pygame.font.SysFont("verdana", 12, bold=True)
        row_font = pygame.font.SysFont("verdana", 11)
        surface.blit(title_font.render(title, True, (255, 255, 255)), (10, 10))

        row_h = 18
        top = 36
        visible = max(1, (height - top - 12) // row_h)
        half = visible // 2
        start = max(0, min(cur - half, max(0, n - visible)))
        end = min(n, start + visible)

        for row_i, idx in enumerate(range(start, end)):
            y = top + row_i * row_h
            is_current = idx == cur
            bg = (50, 70, 120, 200) if is_current else (0, 0, 0, 0)
            if is_current:
                pygame.draw.rect(surface, bg, pygame.Rect(8, y - 2, width - 16, row_h))
            color = (255, 225, 35) if is_current else (230, 230, 230)
            name = names[idx]
            text = f"{idx:3d}  {name}"
            # Truncate long Sapiens names so they fit the panel.
            while len(text) > 4 and row_font.size(text)[0] > width - 24:
                text = text[:-2] + "…"
            surface.blit(row_font.render(text, True, color), (12, y))

        pygame.draw.rect(surface, (230, 230, 230, 165), surface.get_rect(), 2)
        return surface

    def _load_pitch_guide_points(prefer_fifa_dataset: bool = False) -> tuple[list[dict], str]:
        """Load pitch-guide points from models/ (kiki by default; FIFA dataset when asked).

        When ``prefer_fifa_dataset`` is False, prefer ``soccerfield_kiki.csv``.
        When True, prefer ``soccerfield_ref3d_fifa_dataset.csv`` for FIFA labeling.
        """
        nonlocal pitch_guide_flip_idx
        pts, src, flips = load_pitch_guide_points(prefer_fifa_dataset=prefer_fifa_dataset)
        pitch_guide_flip_idx = flips
        return pts, src

    def _ensure_quickmeasure_session() -> quickmeasure.QuickMeasureSession:
        nonlocal quickmeasure_session
        if quickmeasure_session is None:
            quickmeasure_session = quickmeasure.QuickMeasureSession(fps=fps)
        else:
            quickmeasure_session.fps = fps
        return quickmeasure_session

    def _media_frame_file(frame_idx: int | None = None) -> str | None:
        """Concrete PNG/JPG/video path used for save filenames (not the folder)."""
        idx = int(frame_count if frame_idx is None else frame_idx)
        if isinstance(cap, PngSequenceFrameSource):
            return cap.path_at(idx)
        if isinstance(cap, SinglePngFrameSource):
            return str(cap._path)
        if video_path and os.path.isfile(video_path):
            return str(video_path)
        return None

    def _media_out_dir_and_stem(frame_idx: int | None = None) -> tuple[str, str]:
        return resolve_media_output_dir_and_stem(
            video_path, frame_file=_media_frame_file(frame_idx)
        )

    def _ask_calib_scope() -> tuple[int | None, str] | None:
        """Ask Default (all frames) vs This frame. Returns (frame_or_None, label).

        ``None`` means the user cancelled.
        """
        answer = show_input_dialog(
            "CALIB scope — choose:\n"
            "1 = Default (whole video, all frames)\n"
            f"2 = This frame only ({frame_count})",
            "1",
        )
        if answer is None:
            return None
        choice = str(answer).strip().lower()
        if choice in ("2", "frame", "this", "f"):
            return int(frame_count), f"frame {frame_count}"
        return None, "default (all frames)"

    def _store_and_autosave_calib(
        calib: quickmeasure.QuickMeasureCalibration, scope_frame: int | None
    ) -> str:
        session = _ensure_quickmeasure_session()
        session.set_calibration(calib, frame=scope_frame)
        try:
            out_dir, stem = _media_out_dir_and_stem(
                scope_frame if scope_frame is not None else frame_count
            )
            paths = session.save_session(out_dir, stem=stem)
            print(f">> vaila/quickmeasure: calibration saved in {paths['dir']}")
        except quickmeasure.QuickMeasureError:
            pass
        scope = "default (all frames)" if scope_frame is None else f"frame {scope_frame}"
        return f"{calib.describe()} — stored as {scope}."

    def _start_quickmeasure_calibration() -> str:
        """Ask which calibration to build/load, then start collecting clicks."""
        nonlocal quick_measure_calibrating, quickmeasure_draft
        nonlocal quickmeasure_calib_scope_frame, quickmeasure_session
        answer = show_input_dialog(
            "CALIB — choose option:\n"
            "1 = Line (2 clicks + length)\n"
            "2 = Plane (4 clicks + width/height → DLT2D)\n"
            "3 = REF3D (drop axis → planar DLT2D)\n"
            "4 = REF3D builder -> DLT3D (same as the REF3D button)\n"
            "L = Load .dlt2d / per-frame *_frames.dlt3d / REF2D / REF3D file\n"
            "0 = Clear / stay in pixels",
            "1",
        )
        if answer is None:
            return "Calib: cancelled."
        choice = str(answer).strip().lower()
        session = _ensure_quickmeasure_session()

        if choice in ("0", "skip", "px", "pixel", "pixels", "clear"):
            session.calibration = None
            session.calibrations_by_frame.clear()
            session.calibration_skipped = True
            frames_calib.update(path=None, kind="", origin="", sources={})
            return "Calib: cleared — MEASURE stays in PIXELS until you calibrate."

        if choice in ("4", "dlt3d", "3d", "ref3d"):
            return "Calib: " + toggle_ref3d()

        if choice in ("l", "load", "file", "c"):
            calib, msg = quickmeasure._ask_calibration_via_dialog(
                video_path, total_frames=total_frames
            )
            if calib is None:
                return f"Calib: {msg}"
            if isinstance(calib, list):
                # The complete sequence has been validated before replacing state.
                session.calibration = None
                session.calibrations_by_frame.clear()
                for index, frame_calib in enumerate(calib):
                    session.set_calibration(frame_calib, frame=index)
                session.calibration_skipped = False
                frames_calib.update(
                    path=calib[0].source,
                    kind=calib[0].kind,
                    origin="Calib L",
                    sources=quickmeasure.read_frame_sources(calib[0].source),
                )
                try:
                    out_dir, stem = _media_out_dir_and_stem(frame_count)
                    paths = session.save_session(out_dir, stem=stem)
                    print(f">> vaila/quickmeasure: calibration saved in {paths['dir']}")
                except (quickmeasure.QuickMeasureError, OSError) as exc:
                    return f"Calib: {msg} Auto-save failed: {exc}"
                return f"Calib: {msg}"
            if calib.kind == "camera3d":
                # Per-frame DLT3D (``*_frames.dlt3d``): one camera per video frame, the default.
                text = _install_frames_calibration(calib.source, origin="Calib L", force=True)
                try:
                    out_dir, stem = _media_out_dir_and_stem(frame_count)
                    paths = session.save_session(out_dir, stem=stem)
                    print(f">> vaila/quickmeasure: calibration saved in {paths['dir']}")
                except (quickmeasure.QuickMeasureError, OSError) as exc:
                    return f"Calib: {text or msg} Auto-save failed: {exc}"
                return f"Calib: {text or msg}"
            scope = _ask_calib_scope()
            if scope is None:
                return "Calib: cancelled."
            scope_frame, _scope_label = scope
            return _store_and_autosave_calib(calib, scope_frame) + f" ({msg})"

        unit_answer = show_input_dialog("Real-world unit for the calibration (e.g. m, mm, cm)", "m")
        unit = (unit_answer or "m").strip() or "m"

        scope = _ask_calib_scope()
        if scope is None:
            return "Calib: cancelled."
        scope_frame, scope_label = scope
        quickmeasure_calib_scope_frame = scope_frame

        if choice in ("3", "ref3d", "ref", "r"):
            result, msg = quickmeasure.ask_ref3d_calibration_files(
                video_path=video_path, unit_label=unit
            )
            if isinstance(result, quickmeasure.QuickMeasureCalibration):
                return _store_and_autosave_calib(result, scope_frame)
            if isinstance(result, quickmeasure.Ref3dCalibrationDraft):
                quickmeasure_draft = result
                quick_measure_calibrating = True
                return f"{msg} — scope: {scope_label}"
            return f"Calib: {msg}"

        mode = "plane" if choice in ("2", "plane") else "line"
        quickmeasure_draft = quickmeasure.CalibrationDraft(mode=mode, unit_label=unit)
        quick_measure_calibrating = True
        return f"{quickmeasure_draft.instructions()} — scope: {scope_label}"

    def _finish_quickmeasure_calibration() -> str:
        """Prompt for the real measurement(s) and apply the calibration."""
        nonlocal quick_measure_calibrating, quickmeasure_draft
        nonlocal quickmeasure_calib_scope_frame
        if quickmeasure_draft is None:
            quick_measure_calibrating = False
            return "Calib: no calibration in progress."
        if isinstance(quickmeasure_draft, quickmeasure.Ref3dCalibrationDraft):
            calib, message = quickmeasure.finish_ref3d_calibration_draft(quickmeasure_draft)
        else:
            calib, message = quickmeasure.finish_calibration_draft(
                quickmeasure_draft, show_input_dialog
            )
        if calib is None:
            return message
        scope_frame = quickmeasure_calib_scope_frame
        quick_measure_calibrating = False
        quickmeasure_draft = None
        quickmeasure_calib_scope_frame = None
        return _store_and_autosave_calib(calib, scope_frame)

    def _disable_marker_modes_for_qm() -> None:
        nonlocal labeling_mode, one_line_mode, auto_marking_mode, sequential_mode, pitch_guide_mode
        labeling_mode = False
        one_line_mode = False
        auto_marking_mode = False
        sequential_mode = False
        pitch_guide_mode = False

    def _toggle_calib_mode() -> str:
        """Toggle CALIB mode (Shift+Q / CALIB button)."""
        nonlocal calib_mode, measure_mode, quick_measure_calibrating, quickmeasure_draft
        nonlocal quickmeasure_calib_scope_frame
        calib_mode = not calib_mode
        if calib_mode:
            measure_mode = False
            _disable_marker_modes_for_qm()
            _ensure_quickmeasure_session()
            return _start_quickmeasure_calibration()
        quick_measure_calibrating = False
        quickmeasure_draft = None
        quickmeasure_calib_scope_frame = None
        return "Calib mode OFF"

    def _toggle_measure_mode() -> str:
        """Toggle MEASURE mode (Q / MEASURE button). No calibration-first gate."""
        nonlocal measure_mode, calib_mode, quick_measure_calibrating, quickmeasure_draft
        nonlocal quickmeasure_calib_scope_frame
        measure_mode = not measure_mode
        if measure_mode:
            calib_mode = False
            quick_measure_calibrating = False
            quickmeasure_draft = None
            quickmeasure_calib_scope_frame = None
            _disable_marker_modes_for_qm()
            session = _ensure_quickmeasure_session()
            unit = session.unit_label
            hint = "" if session.has_any_calibration() else " — pixels (use CALIB for real units)"
            return (
                f"MEASURE ON ({unit}){hint} — 1=dist 2=area 3=angle 4=vel 5=accel "
                "6=level; Clear / Ctrl+Z/Y; Enter: area close / menu; S in menu: save"
            )
        return "Measure mode OFF"

    # Backward-compatible alias used by older help text / tests.
    def _toggle_quick_measure_mode() -> str:
        return _toggle_measure_mode()

    def _prompt_manual_fps() -> str:
        """Set video FPS in Hz from the I key or toolbar button."""
        nonlocal fps, screen, quickmeasure_session
        pygame.display.quit()
        from tkinter import Tk, messagebox, simpledialog

        root_fps = Tk()
        root_fps.withdraw()
        status = f"FPS unchanged: {fps:.6f} Hz"
        try:
            raw_value = simpledialog.askstring(
                "Set Video FPS (Hz)",
                (
                    f"Detected/current FPS: {fps:.6f} Hz\n"
                    "Enter a positive decimal or fraction (example: 60000/1001):"
                ),
                initialvalue=f"{fps:.6f}",
                parent=root_fps,
            )
            if raw_value is not None:
                try:
                    fps = _parse_fps_hz(raw_value)
                except ValueError as exc:
                    messagebox.showerror("Invalid FPS", str(exc), parent=root_fps)
                    status = f"Invalid FPS: {exc}"
                else:
                    if quickmeasure_session is not None:
                        quickmeasure_session.fps = fps
                    status = f"Video FPS set manually to {fps:.6f} Hz"
                    print(f">> vaila/getpixelvideo: {status}")
                    messagebox.showinfo("FPS Updated", status, parent=root_fps)
        finally:
            root_fps.destroy()
            screen = pygame.display.set_mode(
                (window_width, window_height + control_panel_height), pygame.RESIZABLE
            )
            apply_window_title(video_path, fps)  # the FPS may have just changed
            pygame.display.flip()
        return status

    def _pitch_guide_status_message(prefix: str = "") -> str:
        """Status line for Pitch Guide (visual only — follows selected marker)."""
        total = len(pitch_guide_points)
        if not total:
            return "Pitch Guide: no field reference CSV found in models/"
        idx = selected_marker_idx if 0 <= selected_marker_idx < total else 0
        point = pitch_guide_points[idx]
        if template_mode != "free":
            shown = int(fifa_start_keypoint) + idx + int(fifa_index_base)
        else:
            shown = idx
        return (
            f"{prefix}Field hint: p{shown} {point['point_name']} "
            f"(TAB / Ctrl+G; same clicks as guide off)"
        ).strip()

    # Pitch Guide corner map: keep turf/lines translucent so the video stays readable underneath.
    _pg_fill = (14, 74, 35, 96)
    _pg_line = (245, 245, 245, 150)
    _pg_border = (230, 230, 230, 165)
    _pg_spot = (245, 245, 245, 195)
    # Marker labels / rings: avoid black-on-black when blended over video + green turf
    _pg_marker_ring = (28, 92, 42, 240)
    _pg_label_text = (255, 235, 72)
    _pg_label_text_highlight = (18, 82, 32)  # on bright yellow current-marker dot

    def _pitch_guide_reference_surface(current_idx: int | None = None) -> pygame.Surface | None:
        """Build a FIFA pitch reference image for the Pygame guide overlay."""
        field_points = [p for p in pitch_guide_points if p["x"] is not None and p["y"] is not None]
        if not field_points:
            return None

        point_by_name = {p["point_name"]: p for p in field_points}
        width, height = 500, 330
        margin_x, margin_y = 22, 34
        surface = pygame.Surface((width, height), pygame.SRCALPHA)
        surface.fill(_pg_fill)

        min_x = min(p["x"] for p in field_points)
        max_x = max(p["x"] for p in field_points)
        min_y = min(p["y"] for p in field_points)
        max_y = max(p["y"] for p in field_points)
        span_x = max(max_x - min_x, 1.0)
        span_y = max(max_y - min_y, 1.0)

        def map_xy(point):
            px = margin_x + int(((point["x"] - min_x) / span_x) * (width - 2 * margin_x))
            py = height - margin_y - int(((point["y"] - min_y) / span_y) * (height - 2 * margin_y))
            return px, py

        def pxy(name):
            return map_xy(point_by_name[name])

        def draw_line(name_a, name_b, line_width=2):
            if name_a in point_by_name and name_b in point_by_name:
                pygame.draw.line(surface, _pg_line, pxy(name_a), pxy(name_b), line_width)

        def draw_rect(name_a, name_b, line_width=2):
            if name_a not in point_by_name or name_b not in point_by_name:
                return
            x1, y1 = pxy(name_a)
            x2, y2 = pxy(name_b)
            rect = pygame.Rect(min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))
            pygame.draw.rect(surface, _pg_line, rect, line_width)

        def draw_circle_at(name, radius_m, line_width=2, filled=False):
            if name not in point_by_name:
                return
            center = pxy(name)
            radius_px = max(2, int((radius_m / span_y) * (height - 2 * margin_y)))
            if filled:
                pygame.draw.circle(surface, _pg_spot, center, radius_px)
            else:
                pygame.draw.circle(surface, _pg_line, center, radius_px, line_width)

        def draw_arc_from_points(center_name, lower_name, upper_name, side):
            if not all(name in point_by_name for name in (center_name, lower_name, upper_name)):
                return
            center = point_by_name[center_name]
            lower = point_by_name[lower_name]
            upper = point_by_name[upper_name]
            radius = math.hypot(lower["x"] - center["x"], lower["y"] - center["y"])
            if radius <= 0:
                return
            if side == "left":
                start = math.atan2(lower["y"] - center["y"], lower["x"] - center["x"])
                end = math.atan2(upper["y"] - center["y"], upper["x"] - center["x"])
            else:
                start = math.atan2(upper["y"] - center["y"], upper["x"] - center["x"])
                end = math.atan2(lower["y"] - center["y"], lower["x"] - center["x"])
            if end < start:
                end += 2 * math.pi
            samples = []
            for step in range(32):
                t = start + (end - start) * (step / 31)
                point = {
                    "x": center["x"] + radius * math.cos(t),
                    "y": center["y"] + radius * math.sin(t),
                }
                samples.append(map_xy(point))
            if len(samples) > 1:
                pygame.draw.lines(surface, _pg_line, False, samples, 2)

        # Same semantic field structure used by drawsportsfields.plot_field().
        draw_rect("bottom_left_corner", "top_right_corner", 3)
        draw_line("midfield_left", "midfield_right", 2)
        draw_circle_at("center_field", 9.15, 2)
        draw_circle_at("center_field", 0.6, filled=True)
        draw_rect("left_penalty_area_bottom_left", "left_penalty_area_top_right", 2)
        draw_rect("left_goal_area_bottom_left", "left_goal_area_top_right", 2)
        draw_rect("right_penalty_area_top_left", "right_penalty_area_bottom_right", 2)
        draw_rect("right_goal_area_top_left", "right_goal_area_bottom_right", 2)
        draw_line("left_goal_bottom_post", "left_goal_top_post", 5)
        draw_line("right_goal_bottom_post", "right_goal_top_post", 5)
        draw_circle_at("left_penalty_spot", 0.45, filled=True)
        draw_circle_at("right_penalty_spot", 0.45, filled=True)
        draw_arc_from_points(
            "left_penalty_spot",
            "left_penalty_arc_left_intersection",
            "left_penalty_arc_right_intersection",
            "left",
        )
        draw_arc_from_points(
            "right_penalty_spot",
            "right_penalty_arc_left_intersection",
            "right_penalty_arc_right_intersection",
            "right",
        )

        small_font = pygame.font.SysFont("verdana", 10, bold=True)
        title_font = pygame.font.SysFont("verdana", 12, bold=True)
        title = title_font.render("FIFA Field Reference: point numbers", True, (255, 255, 255))
        surface.blit(title, (10, 8))

        for idx, point in enumerate(pitch_guide_points):
            if point["x"] is None or point["y"] is None:
                continue
            px, py = map_xy(point)
            is_current = idx == current_idx
            radius = 7 if is_current else 4
            fill = (255, 225, 35, 245) if is_current else (255, 255, 255, 235)
            pygame.draw.circle(surface, _pg_marker_ring, (px, py), radius + 1)
            pygame.draw.circle(surface, fill, (px, py), radius)
            _lbl_rgb = _pg_label_text_highlight if is_current else _pg_label_text
            label = small_font.render(str(point["point_number"]), True, _lbl_rgb)
            surface.blit(label, (px + 7, py - 8))

        if current_idx is not None and 0 <= current_idx < len(pitch_guide_points):
            current = pitch_guide_points[current_idx]
            caption = f"Current: p{current['point_number']} {current['point_name']}"
            caption_surface = title_font.render(caption, True, (255, 230, 60))
            surface.blit(caption_surface, (10, height - 24))

        pygame.draw.rect(surface, _pg_border, surface.get_rect(), 2)
        return surface

    def _pitch_guide_reference_surface_fifa(
        current_idx: int | None = None,
    ) -> pygame.Surface | None:
        """FIFA-dataset pitch reference (32 keypoints, idx 0..31, top_left_corner=0).

        Used when ``pitch_guide_fifa_mode`` is True. Field is drawn from the FIFA
        dataset point names (top_left_corner / midfield_top / center_circle_*,
        left_pen_box_*_outer / inner, etc.). Indexing matches the ``unified/``
        layout of ``<dataset_root>``.
        """
        if not pitch_guide_points:
            return None
        point_by_name = {
            p["point_name"]: p
            for p in pitch_guide_points
            if p.get("x") is not None and p.get("y") is not None
        }
        if not point_by_name:
            return None

        width, height = 560, 360
        margin_x, margin_y = 36, 38
        surface = pygame.Surface((width, height), pygame.SRCALPHA)
        surface.fill(_pg_fill)

        all_pts = list(point_by_name.values())
        min_x = min(p["x"] for p in all_pts)
        max_x = max(p["x"] for p in all_pts)
        min_y = min(p["y"] for p in all_pts)
        max_y = max(p["y"] for p in all_pts)
        span_x = max(max_x - min_x, 1.0)
        span_y = max(max_y - min_y, 1.0)

        def map_xy(point):
            px = margin_x + int(((point["x"] - min_x) / span_x) * (width - 2 * margin_x))
            py = height - margin_y - int(((point["y"] - min_y) / span_y) * (height - 2 * margin_y))
            return px, py

        def has(*names):
            return all(n in point_by_name for n in names)

        def line(name_a, name_b, w=2):
            if has(name_a, name_b):
                pygame.draw.line(
                    surface,
                    _pg_line,
                    map_xy(point_by_name[name_a]),
                    map_xy(point_by_name[name_b]),
                    w,
                )

        def rect_from_two(name_a, name_b, w=2):
            if not has(name_a, name_b):
                return
            x1, y1 = map_xy(point_by_name[name_a])
            x2, y2 = map_xy(point_by_name[name_b])
            r = pygame.Rect(min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))
            pygame.draw.rect(surface, _pg_line, r, w)

        # Outer pitch
        rect_from_two("bottom_left_corner", "top_right_corner", 3)
        # Midfield line (top->bottom across the field width)
        line("midfield_top", "midfield_bottom", 2)
        # Penalty boxes (outer corners <-> inner-side corners at penalty-area depth)
        rect_from_two("left_pen_box_top_outer", "left_pen_box_bottom_inner", 2)
        rect_from_two("right_pen_box_top_outer", "right_pen_box_bottom_inner", 2)
        # Goal areas (outer at goal line <-> inner at goal-area depth)
        rect_from_two("left_goal_area_top_outer", "left_goal_area_bottom_inner", 2)
        rect_from_two("right_goal_area_top_outer", "right_goal_area_bottom_inner", 2)
        # Center circle from 4 cardinal points
        if all(
            n in point_by_name
            for n in (
                "center_circle_top",
                "center_circle_bottom",
                "center_circle_left",
                "center_circle_right",
            )
        ):
            cx_real = (
                point_by_name["center_circle_left"]["x"] + point_by_name["center_circle_right"]["x"]
            ) / 2.0
            cy_real = (
                point_by_name["center_circle_top"]["y"] + point_by_name["center_circle_bottom"]["y"]
            ) / 2.0
            center_px = map_xy({"x": cx_real, "y": cy_real})
            radius_m = (
                point_by_name["center_circle_top"]["y"] - point_by_name["center_circle_bottom"]["y"]
            ) / 2.0
            radius_px = max(2, int((radius_m / span_y) * (height - 2 * margin_y)))
            pygame.draw.circle(surface, _pg_line, center_px, radius_px, 2)
            pygame.draw.circle(surface, _pg_spot, center_px, 3)
        # Penalty spots
        for name in ("left_penalty_spot", "right_penalty_spot"):
            if name in point_by_name:
                pygame.draw.circle(surface, _pg_spot, map_xy(point_by_name[name]), 3)

        # Goals and Nets
        if has("left_goal_bottom_post_base", "left_goal_top_post_base"):
            line("left_goal_bottom_post_base", "left_goal_top_post_base", 3)
        if has("left_goal_bottom_post_base", "left_goal_net_bottom_ground"):
            line("left_goal_bottom_post_base", "left_goal_net_bottom_ground", 1)
        if has("left_goal_top_post_base", "left_goal_net_top_ground"):
            line("left_goal_top_post_base", "left_goal_net_top_ground", 1)
        if has("left_goal_net_bottom_ground", "left_goal_net_top_ground"):
            line("left_goal_net_bottom_ground", "left_goal_net_top_ground", 1)

        if has("right_goal_bottom_post_base", "right_goal_top_post_base"):
            line("right_goal_bottom_post_base", "right_goal_top_post_base", 3)
        if has("right_goal_bottom_post_base", "right_goal_net_bottom_ground"):
            line("right_goal_bottom_post_base", "right_goal_net_bottom_ground", 1)
        if has("right_goal_top_post_base", "right_goal_net_top_ground"):
            line("right_goal_top_post_base", "right_goal_net_top_ground", 1)
        if has("right_goal_net_bottom_ground", "right_goal_net_top_ground"):
            line("right_goal_net_bottom_ground", "right_goal_net_top_ground", 1)

        # Title and points
        small_font = pygame.font.SysFont("verdana", 10, bold=True)
        title_font = pygame.font.SysFont("verdana", 12, bold=True)
        n_pts = len(pitch_guide_points)
        title = title_font.render(
            f"FIFA Dataset Reference ({n_pts} kp, 0..{max(0, n_pts - 1)}, idx 0 = top_left_corner)",
            True,
            (255, 255, 255),
        )
        surface.blit(title, (10, 8))

        for idx, point in enumerate(pitch_guide_points):
            if point["x"] is None or point["y"] is None:
                continue
            px, py = map_xy(point)
            is_current = idx == current_idx
            radius = 7 if is_current else 4
            fill = (255, 225, 35, 245) if is_current else (255, 255, 255, 235)
            pygame.draw.circle(surface, _pg_marker_ring, (px, py), radius + 1)
            pygame.draw.circle(surface, fill, (px, py), radius)
            _lbl_rgb = _pg_label_text_highlight if is_current else _pg_label_text
            label = small_font.render(str(point["point_number"]), True, _lbl_rgb)
            z_val = point.get("z", 0.0) or 0.0
            lbl_dy = -17 if z_val > 0.0 else -8
            surface.blit(label, (px + 7, py + lbl_dy))

        if current_idx is not None and 0 <= current_idx < len(pitch_guide_points):
            current = pitch_guide_points[current_idx]
            caption = f"Current: p{current['point_number']} {current['point_name']}"
            caption_surface = title_font.render(caption, True, (255, 230, 60))
            surface.blit(caption_surface, (10, height - 24))

        pygame.draw.rect(surface, _pg_border, surface.get_rect(), 2)
        return surface

    # Auto-enable Pitch Guide in FIFA mode (CLI --fifa-dataset / GUI button).
    if pitch_guide_fifa_mode:
        pitch_guide_points, pitch_guide_source = _load_pitch_guide_points(
            prefer_fifa_dataset=freekiki_session is None
        )
        if pitch_guide_points:
            pitch_guide_mode = True
            fifa_fixed_keypoints = len(pitch_guide_points)
        if freekiki_session is not None:
            names, flips = freekiki_api.load_schema()
            if (
                [p["point_number"] for p in pitch_guide_points] != list(range(49))
                or [p["point_name"] for p in pitch_guide_points] != names
                or flips != freekiki_session["flip_idx"]
            ):
                raise ValueError("Kiki49 guide/schema mismatch")
            template_keypoint_names = names
            template_connections = frozenset(freekiki_api.load_bones())
        n_fix = max(1, int(fifa_fixed_keypoints if fifa_fixed_keypoints else 48))
        for fi in range(total_frames):
            row = coordinates.get(fi, [])
            if len(row) < n_fix:
                coordinates[fi] = list(row) + [(None, None)] * (n_fix - len(row))
        cur_row = coordinates.get(frame_count, [])
        selected_marker_idx = next(
            (
                idx
                for idx, pt in enumerate(cur_row[:n_fix])
                if pt is None or (pt[0] is None and pt[1] is None)
            ),
            0,
        )

    # Feature: Playback Speed
    playback_speed = 1.0  # 1.0 = Normal, 0.5 = Half speed, 2.0 = Double speed

    # YOLO tracking visualization variables
    tracking_data = {}  # Structure: {frame_index: [{'x1': int, 'y1': int, 'x2': int, 'y2': int, 'label': str, 'conf': float, 'color': (r, g, b)}, ...]}
    show_tracking = True  # Toggle to show/hide tracking boxes
    tracking_display_mode = "id_conf"  # colors | id | id_conf
    csv_loaded = False  # Flag to indicate if tracking CSV was loaded
    # When True, the smart-loader bbox->marker anchor step succeeded, so Save
    # must write a regular vailá *_markers.csv (via ``save_coordinates``) and
    # NOT trigger ``export_labeling_dataset`` (which extracts every annotated
    # frame to disk and freezes the GUI on long videos).
    bbox_converted_to_markers = False

    def export_video_with_annotations():
        """Export video with all annotations (markers, tracking boxes, labeling boxes) preserving audio"""
        nonlocal save_message_text, showing_save_message, save_message_timer
        import tempfile

        # Determine output filename (video_path may be file or directory for PNG sequence)
        if os.path.isdir(video_path):
            video_dir = video_path
            base_name = os.path.basename(video_path.rstrip(os.sep))
        else:
            video_dir = os.path.dirname(video_path)
            base_name = os.path.splitext(os.path.basename(video_path))[0]
        output_path = os.path.join(video_dir, f"{base_name}_annotated.mp4")

        # Create temporary file for video without audio
        temp_video = None
        try:
            # Create temporary file
            temp_fd, temp_video = tempfile.mkstemp(suffix=".mp4", dir=video_dir)
            os.close(temp_fd)

            # Use existing cap (FrameSource) for image/sequence; else open video file
            if is_image_source:
                cap_export = cap
                release_cap_export = False
            else:
                cap_export = cv2.VideoCapture(video_path)
                release_cap_export = True
                if not cap_export.isOpened():
                    save_message_text = "Error: Could not open video"
                    showing_save_message = True
                    save_message_timer = 90
                    return

            # Get video properties (using the precise outer variables to ensure preservation)
            fps_write = fps
            width_write = original_width
            height_write = original_height
            total_frames_video = total_frames

            # Create video writer (temporary file without audio)
            # Use getattr for fourcc to satisfy strict type checkers
            fourcc_func = getattr(cv2, "VideoWriter_fourcc", None)
            fourcc = fourcc_func(*"mp4v") if fourcc_func else 0x7634706D
            out = cv2.VideoWriter(temp_video, fourcc, fps_write, (width_write, height_write))

            if not out.isOpened():
                save_message_text = "Error: Could not create output video"
                showing_save_message = True
                save_message_timer = 90
                if release_cap_export:
                    cap_export.release()
                return

            # Process each frame - use frame-by-frame reading to ensure all frames are processed
            progress_update_interval = max(1, total_frames_video // 20)  # Update every 5%
            frames_written = 0

            # Process all frames explicitly by index
            for frame_idx in range(total_frames_video):
                # Set frame position explicitly to ensure we read the correct frame
                cap_export.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap_export.read()

                if ret and frame is not None:
                    # Get precise metadata for rotation check
                    metadata_export = get_precise_video_metadata(video_path)
                    frame = check_and_rotate_frame(frame, metadata_export)

                if not ret:
                    print(f"Warning: Could not read frame {frame_idx}/{total_frames_video}")
                    # Try reading sequentially as fallback
                    ret, frame = cap_export.read()
                    if ret and frame is not None:
                        metadata_export = get_precise_video_metadata(video_path)
                        frame = check_and_rotate_frame(frame, metadata_export)
                    if not ret:
                        print(f"Error: Could not read frame {frame_idx} even with sequential read")
                        # Create a black frame as last resort to maintain frame count
                        frame = np.zeros((height_write, width_write, 3), dtype=np.uint8)

                # Verify frame dimensions
                if frame.shape[0] != height_write or frame.shape[1] != width_write:
                    print(f"Warning: Frame {frame_idx} has wrong dimensions, resizing...")
                    frame = cv2.resize(frame, (width_write, height_write))

                # OpenCV uses BGR natively, so we work directly with the frame

                # Draw markers (coordinates)
                if one_line_mode:
                    for idx in one_line_live_indices(one_line_markers, deleted_markers):
                        x, y = one_line_markers[idx][1], one_line_markers[idx][2]
                        if one_line_marker_in_frame(one_line_markers[idx], frame_idx):
                            # Draw marker circle (green in BGR)
                            cv2.circle(frame, (int(x), int(y)), 5, (0, 255, 0), -1)
                            if template_mode != "free":
                                display_idx = int(fifa_start_keypoint) + idx + int(fifa_index_base)
                            else:
                                display_idx = idx
                            cv2.putText(
                                frame,
                                str(display_idx),
                                (int(x) + 8, int(y) - 8),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (255, 255, 255),
                                1,
                            )
                else:
                    if coordinates is not None and frame_idx in coordinates:
                        for idx, (x, y) in enumerate(coordinates[frame_idx]):
                            if (
                                deleted_positions is not None
                                and idx not in deleted_positions.get(frame_idx, set())
                                and x is not None
                                and y is not None
                            ):
                                # Draw marker circle (green in BGR)
                                cv2.circle(frame, (int(x), int(y)), 5, (0, 255, 0), -1)
                                if template_mode != "free":
                                    display_idx = (
                                        int(fifa_start_keypoint) + idx + int(fifa_index_base)
                                    )
                                else:
                                    display_idx = idx
                                cv2.putText(
                                    frame,
                                    str(display_idx),
                                    (int(x) + 8, int(y) - 8),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5,
                                    (255, 255, 255),
                                    1,
                                )

                # Draw YOLO tracking boxes
                if csv_loaded and frame_idx in tracking_data:
                    for box in tracking_data[frame_idx]:
                        x1, y1 = int(box["x1"]), int(box["y1"])
                        x2, y2 = int(box["x2"]), int(box["y2"])
                        box_color = box.get("color", (0, 255, 0))
                        # Convert RGB to BGR for OpenCV (box_color is RGB tuple)
                        box_color_bgr = (box_color[2], box_color[1], box_color[0])

                        # Draw rectangle
                        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color_bgr, 2)

                        label_text = tracking_bbox_label_text(box, tracking_display_mode)

                        # Draw text above box
                        if label_text:
                            # Get text size
                            (text_width, text_height), baseline = cv2.getTextSize(
                                label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                            )
                            # Draw background rectangle
                            cv2.rectangle(
                                frame,
                                (x1, y1 - text_height - baseline - 4),
                                (x1 + text_width + 4, y1),
                                box_color_bgr,
                                -1,
                            )
                            # Draw text
                            cv2.putText(
                                frame,
                                label_text,
                                (x1 + 2, y1 - baseline - 2),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (255, 255, 255),
                                1,
                            )

                # Draw labeling bounding boxes
                if frame_idx in bboxes:
                    for bbox in bboxes[frame_idx]:
                        x = int(bbox["x"])
                        y = int(bbox["y"])
                        w = int(bbox["w"])
                        h = int(bbox["h"])
                        # Draw red rectangle (BGR: blue=0, green=0, red=255)
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                        # Draw label if available
                        label = bbox.get("label", "object")
                        cv2.putText(
                            frame, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1
                        )

                # Write frame directly (already in BGR format)
                out.write(frame)
                frames_written += 1

                # Update progress message
                if (frame_idx + 1) % progress_update_interval == 0:
                    progress = int(((frame_idx + 1) / total_frames_video) * 100)
                    save_message_text = f"Exporting video... {progress}% ({frame_idx + 1}/{total_frames_video} frames)"
                    showing_save_message = True
                    save_message_timer = 1  # Keep updating
                    pygame.event.pump()  # Keep UI responsive

            # Verify all frames were written
            print(f"[OK] Processed {frames_written} frames (expected {total_frames_video})")
            if frames_written != total_frames_video:
                print(
                    f"[WARNING] Warning: Frame count mismatch! Written: {frames_written}, Expected: {total_frames_video}"
                )

            # Clean up video writers (only release if we opened a separate cap for export)
            if release_cap_export:
                cap_export.release()
            out.release()

            # For image/PNG sequence there is no audio; for video use ffmpeg to add audio
            if is_image_source:
                import shutil

                shutil.move(temp_video, output_path)
                save_message_text = f"Video exported: {os.path.basename(output_path)}"
                showing_save_message = True
                save_message_timer = 120
                return

            # Now use ffmpeg to combine video with audio from original
            save_message_text = "Adding audio to video..."
            showing_save_message = True
            save_message_timer = 1
            pygame.event.pump()

            # Check if ffmpeg is available
            try:
                subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True, timeout=5)
            except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
                # ffmpeg not available, just copy the temp file
                import shutil

                shutil.move(temp_video, output_path)
                save_message_text = f"Video exported (no audio): {os.path.basename(output_path)}"
                showing_save_message = True
                save_message_timer = 120
                print(f"[WARNING] ffmpeg not found. Video exported without audio: {output_path}")
                return

            # Use ffmpeg to combine video with audio
            # Command: ffmpeg -i temp_video -i original_video -c:v copy -c:a copy -map 0:v:0 -map 1:a:0? output
            # Note: We use -map 1:a:0? to optionally use audio
            # We DON'T use -shortest to ensure all video frames are preserved
            # The video length will determine the output length, audio will be trimmed if longer
            ffmpeg_cmd = [
                "ffmpeg",
                "-y",  # Overwrite output file
                "-i",
                temp_video,  # Video input (annotated, no audio) - this has all frames
                "-i",
                video_path,  # Original video (for audio)
                "-c:v",
                "copy",  # Copy video codec (no re-encoding) - preserves all frames
                "-c:a",
                "aac",  # Use AAC for audio (better compatibility)
                "-map",
                "0:v:0",  # Use video from first input (all frames - this is the master)
                "-map",
                "1:a:0?",  # Use audio from second input (if available)
                # Don't use -shortest - let video determine length (preserves all video frames)
                # Audio will be trimmed to match video length if needed
                output_path,
            ]

            # First, verify the temp video has the correct number of frames
            # Check frame count of temp video
            try:
                check_cmd = [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-count_packets",
                    "-show_entries",
                    "stream=nb_read_packets",
                    "-of",
                    "csv=p=0",
                    temp_video,
                ]
                result = subprocess.run(check_cmd, capture_output=True, text=True, timeout=10)
                if result.returncode == 0:
                    temp_frame_count = int(result.stdout.strip())
                    print(
                        f"Temp video has {temp_frame_count} frames (expected {total_frames_video})"
                    )
                    if temp_frame_count != total_frames_video:
                        print("[WARNING] Warning: Temp video frame count mismatch!")
            except (ValueError, subprocess.SubprocessError):
                pass  # ffprobe not available or failed, continue anyway

            try:
                result = subprocess.run(
                    ffmpeg_cmd,
                    capture_output=True,
                    text=True,
                    timeout=300,  # 5 minute timeout
                )

                if result.returncode == 0:
                    # Success - remove temp file
                    with suppress(BaseException):
                        os.remove(temp_video)
                    save_message_text = f"Video exported: {os.path.basename(output_path)}"
                    showing_save_message = True
                    save_message_timer = 120
                    print(f"[OK] Video exported successfully with audio to: {output_path}")
                else:
                    # ffmpeg failed, but video was created - try without audio
                    import shutil

                    if os.path.exists(temp_video):
                        shutil.move(temp_video, output_path)
                    save_message_text = (
                        f"Video exported (audio copy failed): {os.path.basename(output_path)}"
                    )
                    showing_save_message = True
                    save_message_timer = 120
                    print(
                        f"[WARNING] ffmpeg audio copy failed. Video exported without audio: {output_path}"
                    )
                    print(f"ffmpeg error: {result.stderr}")
            except subprocess.TimeoutExpired:
                # Timeout - copy temp file
                import shutil

                if os.path.exists(temp_video):
                    shutil.move(temp_video, output_path)
                save_message_text = f"Video exported (timeout): {os.path.basename(output_path)}"
                showing_save_message = True
                save_message_timer = 120
                print(f"[WARNING] ffmpeg timeout. Video exported without audio: {output_path}")
            except Exception as e:
                # Error - copy temp file
                import shutil

                if os.path.exists(temp_video):
                    shutil.move(temp_video, output_path)
                save_message_text = f"Video exported (error): {os.path.basename(output_path)}"
                showing_save_message = True
                save_message_timer = 120
                print(
                    f"[WARNING] Error adding audio: {e}. Video exported without audio: {output_path}"
                )

        except Exception as e:
            save_message_text = f"Error exporting video: {str(e)}"
            showing_save_message = True
            save_message_timer = 120
            print(f"Error exporting video: {e}")
            import traceback

            traceback.print_exc()
        finally:
            # Clean up temp file if it still exists
            if temp_video and os.path.exists(temp_video):
                with suppress(BaseException):
                    os.remove(temp_video)

    def load_tracking_csv(preset_path=None):
        """Load any tracking CSV — auto-detects SAM3 / YOLO / generic formats.

        ``preset_path`` skips the file dialog (``--track-csv`` at start-up).

        Recognised formats:
          * SAM3 ``sam_tracks.csv``       (frame, obj_id, x_px, y_px, w_px, h_px)
          * SAM3 ``sam_frames_meta.csv``  (normalised box_x_<oid> / box_y_<oid> / ...)
          * SAM3 ``sam_points.csv``       (frame, p0_x, p0_y, p1_x, p1_y, ...; legacy files may start at p1_x)
          * Sapiens2 ``*_sapiens_vaila.csv`` (long pose: frame,person_id,kpt_idx,x,y,score)
          * Sapiens2 ``sapiens_bbox_tracks.csv`` (SAM-compatible bbox tracks)
          * vailá YOLO ``all_id_detection.csv``  (Frame, X_min_<label>, ...)
          * Per-id YOLO ``person_id_NN.csv``     (Frame, X_min, Y_min, X_max, Y_max)

        After bboxes load, a small in-app dialog asks the user whether to also
        convert each bbox to a single marker point (anchor:
        ``center | bottom | top | left | right | corners``). Choosing an anchor
        materialises the bboxes as keypoint **markers** that can be saved /
        exported / overlaid like manually-clicked markers.
        """
        nonlocal \
            tracking_data, \
            tracking_display_mode, \
            csv_loaded, \
            save_message_text, \
            showing_save_message, \
            save_message_timer, \
            coordinates, \
            labels, \
            deleted_positions, \
            selected_marker_idx, \
            one_line_mode, \
            bbox_converted_to_markers

        # Use platform-specific file dialog to avoid pygame/tkinter conflicts
        import platform

        initial_dir = os.path.dirname(video_path) if video_path else os.path.expanduser("~")

        if preset_path:
            csv_path = preset_path
        elif platform.system() == "Linux":
            # Use pygame native dialog on Linux to avoid conflicts
            csv_path = pygame_file_dialog(
                initial_dir=initial_dir,
                file_extensions=[".csv"],
                restore_size=(window_width, window_height + control_panel_height),
            )
        else:
            # Use Tkinter on Windows/Mac
            try:
                import tkinter as tk
                from tkinter import filedialog

                # Block Pygame events while dialog is open
                pygame.event.set_blocked(
                    [
                        pygame.MOUSEBUTTONDOWN,
                        pygame.MOUSEBUTTONUP,
                        pygame.MOUSEMOTION,
                        pygame.KEYDOWN,
                        pygame.KEYUP,
                    ]
                )
                pygame.event.clear()

                root = tk.Tk()
                root.withdraw()
                root.attributes("-topmost", True)
                root.update_idletasks()

                csv_path = filedialog.askopenfilename(
                    title="Select Tracking CSV File",
                    filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")],
                    initialdir=initial_dir,
                )

                root.destroy()

                # Re-enable Pygame events
                pygame.event.set_allowed(
                    [
                        pygame.MOUSEBUTTONDOWN,
                        pygame.MOUSEBUTTONUP,
                        pygame.MOUSEMOTION,
                        pygame.KEYDOWN,
                        pygame.KEYUP,
                    ]
                )
                pygame.event.clear()

            except Exception as e:
                print(f"Error opening file dialog: {e}")
                save_message_text = f"Error: {e}"
                showing_save_message = True
                save_message_timer = 60
                return

        if not csv_path:
            return

        try:
            print(f"Loading tracking CSV: {csv_path}")
            df = pd.read_csv(csv_path)
            # SAM 3 folder with a per-frame calibration: measure in metres right away (only
            # when the session has no calibration yet; Calib L / --calib-frames replace it).
            _auto_install_frames_calibration(
                find_frames_calibration_near_files(
                    csv_path, Path(video_path).stem if video_path else None
                ),
                "SAM 3 folder",
            )

            # Debug: Print CSV info
            print(f"CSV shape: {df.shape}")
            print(f"CSV columns: {list(df.columns)}")
            print(f"First few rows:\n{df.head()}")

            # Clear old tracking data
            tracking_data = {}
            bbox_converted_to_markers = False

            # --- Smart format detection (SAM3, YOLO single / multi, generic) ---
            detected_fmt = _detect_tracking_format(df)
            print(f"[Load Track CSV] detected format: {detected_fmt or 'unknown (legacy parser)'}")

            if detected_fmt == "sapiens_pose_long":
                person_ids = sorted(
                    {
                        int(float(v))
                        for v in pd.to_numeric(df.get("person_id"), errors="coerce").dropna()
                    }
                )
                print(
                    f">> vaila/getpixelvideo: Sapiens2 long pose — "
                    f"person_ids in file: {person_ids or 'none'}"
                )
                raw_pid = show_input_dialog(
                    "Sapiens2 person_id to load (e.g. 1):",
                    str(person_ids[0]) if person_ids else "1",
                )
                try:
                    person_id = int((raw_pid or "1").strip())
                except ValueError:
                    save_message_text = f"Invalid person_id: {raw_pid!r}"
                    showing_save_message = True
                    save_message_timer = 120
                    return
                try:
                    wide_df = _sapiens_long_to_marker_df(df, person_id, kpt_thr=0.3)
                    coords_new, labels_new, msg = load_marker_csv_df(
                        wide_df,
                        total_frames=total_frames,
                        input_file=csv_path,
                        video_width=original_width,
                        video_height=original_height,
                    )
                except Exception as exc:
                    save_message_text = f"Sapiens2 pose load failed: {exc}"
                    showing_save_message = True
                    save_message_timer = 120
                    print(f"ERROR: {exc}")
                    return
                coordinates = coords_new
                labels = labels_new
                deleted_positions = {i: set() for i in range(total_frames)}
                selected_marker_idx = 0
                one_line_mode = False
                bbox_converted_to_markers = True
                save_message_text = f"Loaded Sapiens2 pose (person_id={person_id}): {msg}"
                showing_save_message = True
                save_message_timer = 120
                csv_loaded = True
                print(
                    f"[OK] Loaded Sapiens2 long pose as markers "
                    f"(person_id={person_id}, {len(labels_new)} keypoints)."
                )
                return

            if detected_fmt == "sam_points":
                # Direct marker CSV - load as keypoints with no bbox / anchor step.
                coords_new, labels_new, msg = load_marker_csv_df(
                    df,
                    total_frames=total_frames,
                    input_file=csv_path,
                    video_width=original_width,
                    video_height=original_height,
                )
                coordinates = coords_new
                labels = labels_new
                deleted_positions = {i: set() for i in range(total_frames)}
                selected_marker_idx = 0
                one_line_mode = False
                # sam_points is already a marker file; Save must use the
                # marker writer, not export_labeling_dataset.
                bbox_converted_to_markers = True
                save_message_text = f"Loaded SAM points: {msg}"
                showing_save_message = True
                save_message_timer = 120
                csv_loaded = True
                print(f"[OK] Loaded sam_points.csv as markers ({len(labels_new)} obj IDs).")
                return

            if detected_fmt in {
                "sam_tracks",
                "sam_frames_meta",
                "yolo_single",
                "yolo_multi",
                "sapiens_tracks",
            }:
                bboxes = _iter_bboxes_from_df(
                    df,
                    detected_fmt,
                    video_width=original_width,
                    video_height=original_height,
                )
                if not bboxes:
                    save_message_text = f"Detected {detected_fmt} but no valid bbox rows."
                    showing_save_message = True
                    save_message_timer = 120
                    print(f"WARNING: {detected_fmt} detected but no rows parsed.")
                    return

                # Build tracking_data overlay structure.
                for b in bboxes:
                    fr = int(b["frame"])
                    tracking_data.setdefault(fr, []).append(
                        {
                            "x1": int(round(b["x1"])),
                            "y1": int(round(b["y1"])),
                            "x2": int(round(b["x2"])),
                            "y2": int(round(b["y2"])),
                            "conf": float(b.get("score", 1.0)),
                            "label": (
                                (current_label or "object")
                                if detected_fmt.startswith("sam_")
                                else str(b.get("label", "object"))
                            ),
                            "id": int(b["obj_id"]),
                            "color": get_color_for_id(int(b["obj_id"])),
                        }
                    )
                csv_loaded = True
                total_boxes = sum(len(v) for v in tracking_data.values())
                n_ids = len({b["obj_id"] for b in bboxes})

                # Prompt user for bbox overlay text mode, then optional anchor -> markers conversion.
                display_prompt = "BBox display: 1=colors only 2=ID 3=ID+conf"
                display_raw = show_input_dialog(display_prompt, "3")
                display_choice = (display_raw or "3").strip().lower()
                tracking_display_mode = {
                    "1": "colors",
                    "color": "colors",
                    "colors": "colors",
                    "2": "id",
                    "id": "id",
                    "3": "id_conf",
                    "id+conf": "id_conf",
                    "conf": "id_conf",
                }.get(display_choice, "id_conf")

                # For SAM/YOLO multi-object tracks the per-player boxes are the
                # whole point: keeping them (Enter = skip) lets Save export a
                # proper DETECTION dataset (one box per player). Converting to
                # markers turns each object into a keypoint, which F9 then
                # exports as a single-object POSE set — useless for tracking N
                # players. So default to skip and shout about it in the terminal.
                if (
                    detected_fmt.startswith(("sam_", "yolo_")) or detected_fmt == "sapiens_tracks"
                ) and n_ids > 1:
                    print(
                        highlight(
                            "\n>> vaila/getpixelvideo: STOP/READ — loaded "
                            f"{n_ids} tracked objects ({detected_fmt}).\n"
                            ">> For DETECTION/tracking of N players: press Enter "
                            "(skip anchor) to KEEP the boxes, then Save to export a "
                            "one-box-per-player YOLO DETECT dataset.\n"
                            ">> Converting boxes to markers makes a POSE dataset "
                            "(one object whose keypoints are the players) that "
                            "cannot detect players individually.\n"
                            ">> Equivalent CLI (does not need the GUI):\n"
                            ">>   uv run python -m vaila.sam_to_yolo build "
                            "--sam-tracks sam_tracks.csv --video VIDEO.mp4 "
                            "--class-name person\n"
                        )
                    )
                anchor_prompt = (
                    "Convert boxes to markers (POSE keypoints)? "
                    "Enter=SKIP -> keep boxes for DETECT dataset. "
                    "1=center 2=bottom 3=top 4=left 5=right"
                )
                anchor_raw = show_input_dialog(anchor_prompt, "")
                anchor_choice = (anchor_raw or "").strip().lower()
                if anchor_choice in _BBOX_ANCHOR_ALIASES:
                    anchor_name = _BBOX_ANCHOR_ALIASES[anchor_choice]
                    coords_new, labels_new = bboxes_to_marker_coordinates(
                        bboxes,
                        total_frames=total_frames,
                        anchor=anchor_name,
                    )
                    coordinates = coords_new
                    labels = labels_new
                    deleted_positions = {i: set() for i in range(total_frames)}
                    selected_marker_idx = 0
                    one_line_mode = False
                    # User explicitly converted bboxes to markers -> Save must
                    # write a regular *_markers.csv via save_coordinates and
                    # NOT trigger export_labeling_dataset (which would extract
                    # every annotated frame to disk and freeze the GUI for
                    # tens of minutes on long broadcast clips).
                    bbox_converted_to_markers = True
                    save_message_text = (
                        f"Loaded {detected_fmt}: {len(tracking_data)} frames, "
                        f"{total_boxes} bboxes, {n_ids} IDs -> markers ({anchor_name}); "
                        f"bbox display={tracking_display_mode}"
                    )
                    print(
                        f"[OK] Converted {total_boxes} bboxes to markers using "
                        f"anchor='{anchor_name}' across {n_ids} object IDs. "
                        f"Save will write *_markers.csv."
                    )
                    if (
                        detected_fmt.startswith(("sam_", "yolo_"))
                        or detected_fmt == "sapiens_tracks"
                    ) and n_ids > 1:
                        print(
                            highlight(
                                ">> vaila/getpixelvideo: STOP — you converted "
                                f"{n_ids} tracked objects into markers. F9 (pose) "
                                "will collapse them into the keypoints of ONE "
                                "object; the resulting dataset CANNOT detect "
                                "players individually.\n"
                                ">> For per-player tracking rebuild a DETECT "
                                "dataset instead:\n"
                                ">>   uv run python -m vaila.sam_to_yolo build "
                                "--sam-tracks sam_tracks.csv --video VIDEO.mp4 "
                                "--class-name person\n"
                            )
                        )
                else:
                    save_message_text = (
                        f"Loaded {detected_fmt}: {len(tracking_data)} frames, "
                        f"{total_boxes} bboxes (overlay only); "
                        f"bbox display={tracking_display_mode}"
                    )
                    print(
                        "[OK] Bboxes loaded for overlay only "
                        "(no anchor selected - markers unchanged). "
                        "Save (if clicked) will export a YOLO dataset."
                    )
                showing_save_message = True
                save_message_timer = 150
                return

            # --- Legacy YOLO parser (older formats not caught above) ---
            if "Frame" not in df.columns:
                save_message_text = "CSV missing 'Frame' column"
                showing_save_message = True
                save_message_timer = 90
                print(f"ERROR: Missing 'Frame' column. Available columns: {list(df.columns)}")
                return

            # Identify object IDs from column suffixes
            # Format options:
            # 1. Multi-object (all_id_detection.csv): X_min_{label}_id_{id}, Y_min_{label}_id_{id}, etc.
            # 2. Individual file (person_id_01.csv): X_min, Y_min, X_max, Y_max (no suffix)
            object_suffixes = set()

            # First, check for individual file format (person_id_01.csv)
            # This format has simple column names without suffixes
            # Check exact column names (case-sensitive)
            has_individual_format = (
                "X_min" in df.columns
                and "Y_min" in df.columns
                and "X_max" in df.columns
                and "Y_max" in df.columns
            )

            if has_individual_format:
                # Individual file format detected
                print("[OK] Detected individual tracking CSV format (person_id_01.csv style)")
                print(
                    f"  Columns found: X_min={'X_min' in df.columns}, Y_min={'Y_min' in df.columns}, X_max={'X_max' in df.columns}, Y_max={'Y_max' in df.columns}"
                )
                object_suffixes.add("")  # Empty suffix for single object
            else:
                # Try to detect multi-object format with suffixes
                print("Checking for multi-object format...")
                for col in df.columns:
                    # Pattern 1: X_min_{label}_id_{id}
                    match = re.search(r"X_min_(.+)$", col)
                    if match:
                        suffix = match.group(1)
                        object_suffixes.add(suffix)
                        print(f"  Found multi-object suffix: {suffix}")
                    # Pattern 2: X_min_person_id_01 (simpler)
                    elif col.startswith("X_min_") and col != "X_min":
                        suffix = col.replace("X_min_", "")
                        object_suffixes.add(suffix)
                        print(f"  Found multi-object suffix (pattern 2): {suffix}")

            if not object_suffixes:
                save_message_text = f"Could not detect tracking format. Columns: {list(df.columns)}"
                showing_save_message = True
                save_message_timer = 120
                print(f"ERROR: Could not detect format. Available columns: {list(df.columns)}")
                print("  Looking for: X_min, Y_min, X_max, Y_max")
                return

            print(f"[OK] Found {len(object_suffixes)} object(s) in CSV")

            # Process each row to build tracking_data dictionary
            rows_processed = 0
            boxes_loaded = 0
            skipped_frames = 0
            for row_idx, row in df.iterrows():
                try:
                    frame_idx = int(row["Frame"])
                    if frame_idx not in tracking_data:
                        tracking_data[frame_idx] = []

                    # Process each object suffix
                    for suffix in object_suffixes:
                        if suffix == "":
                            # Single object format (individual CSV file)
                            x_min_col = "X_min"
                            y_min_col = "Y_min"
                            x_max_col = "X_max"
                            y_max_col = "Y_max"
                            conf_col = "Confidence"
                            label_col = "Label"
                            id_col = "ID"  # Try common ID column names
                            if "ID" not in df.columns:
                                if "Tracker_ID" in df.columns:
                                    id_col = "Tracker_ID"
                                elif "id" in df.columns:
                                    id_col = "id"
                                elif "tracker_id" in df.columns:
                                    id_col = "tracker_id"
                                else:
                                    id_col = None
                            color_r_col = "Color_R"
                            color_g_col = "Color_G"
                            color_b_col = "Color_B"
                        else:
                            # Multi-object format with suffix
                            x_min_col = f"X_min_{suffix}"
                            y_min_col = f"Y_min_{suffix}"
                            x_max_col = f"X_max_{suffix}"
                            y_max_col = f"Y_max_{suffix}"
                            conf_col = f"Confidence_{suffix}"
                            label_col = f"Label_{suffix}"
                            # Try to find ID column with suffix
                            id_col = f"ID_{suffix}"
                            if id_col not in df.columns:
                                if f"Tracker_ID_{suffix}" in df.columns:
                                    id_col = f"Tracker_ID_{suffix}"
                                elif f"id_{suffix}" in df.columns:
                                    id_col = f"id_{suffix}"
                                else:
                                    # Try to extract ID from suffix itself (e.g., "person_id_01" -> "01")
                                    id_match = re.search(r"id[_\s]*(\d+)", suffix, re.IGNORECASE)
                                    id_col = f"ID_{id_match.group(1)}" if id_match else None
                            color_r_col = f"Color_R_{suffix}"
                            color_g_col = f"Color_G_{suffix}"
                            color_b_col = f"Color_B_{suffix}"

                        # Check if this object has valid data for this frame
                        # For individual format, check all required columns exist
                        if suffix == "":
                            # Individual format: require X_min, Y_min, X_max, Y_max
                            # Check if columns exist
                            cols_exist = (
                                x_min_col in df.columns
                                and y_min_col in df.columns
                                and x_max_col in df.columns
                                and y_max_col in df.columns
                            )

                            if cols_exist:
                                # Check if values are not NaN
                                x_min_val = row.get(x_min_col)
                                y_min_val = row.get(y_min_col)
                                x_max_val = row.get(x_max_col)
                                y_max_val = row.get(y_max_col)

                                has_valid_data = (
                                    pd.notna(x_min_val)
                                    and pd.notna(y_min_val)
                                    and pd.notna(x_max_val)
                                    and pd.notna(y_max_val)
                                )

                                if has_valid_data:
                                    try:
                                        # Extract ID from column or suffix
                                        tracker_id = None
                                        if (
                                            id_col
                                            and id_col in df.columns
                                            and pd.notna(row.get(id_col))
                                        ):
                                            with suppress(ValueError, TypeError):
                                                tracker_id = int(float(row[id_col]))

                                        # If ID not found in column, try to extract from suffix
                                        if tracker_id is None and suffix:
                                            id_match = re.search(
                                                r"id[_\s]*(\d+)", suffix, re.IGNORECASE
                                            )
                                            if id_match:
                                                with suppress(ValueError, TypeError):
                                                    tracker_id = int(id_match.group(1))

                                        box = {
                                            "x1": int(float(x_min_val)),
                                            "y1": int(float(y_min_val)),
                                            "x2": int(float(x_max_val)),
                                            "y2": int(float(y_max_val)),
                                            "conf": float(row[conf_col])
                                            if conf_col in df.columns
                                            and pd.notna(row.get(conf_col))
                                            else 0.0,
                                            "label": str(row[label_col])
                                            if label_col in df.columns
                                            and pd.notna(row.get(label_col))
                                            else "object",
                                            "id": tracker_id,  # Add tracker ID
                                            "color": (
                                                int(row[color_r_col])
                                                if color_r_col in df.columns
                                                and pd.notna(row.get(color_r_col))
                                                else 0,
                                                int(row[color_g_col])
                                                if color_g_col in df.columns
                                                and pd.notna(row.get(color_g_col))
                                                else 255,
                                                int(row[color_b_col])
                                                if color_b_col in df.columns
                                                and pd.notna(row.get(color_b_col))
                                                else 0,
                                            ),
                                        }

                                        # Validate box coordinates
                                        if box["x2"] > box["x1"] and box["y2"] > box["y1"]:
                                            tracking_data[frame_idx].append(box)
                                            boxes_loaded += 1
                                            if (
                                                boxes_loaded <= 3
                                            ):  # Print first 3 boxes for debugging
                                                print(
                                                    f"  Loaded box at frame {frame_idx}: x1={box['x1']}, y1={box['y1']}, x2={box['x2']}, y2={box['y2']}, label={box['label']}"
                                                )
                                        else:
                                            print(
                                                f"Warning: Invalid box coordinates at frame {frame_idx}: x1={box['x1']}, y1={box['y1']}, x2={box['x2']}, y2={box['y2']}"
                                            )
                                    except (ValueError, KeyError, TypeError) as e:
                                        # Skip invalid box data
                                        print(
                                            f"Warning: Skipping invalid box at frame {frame_idx}: {e}"
                                        )
                                        print(
                                            f"  Row data: x_min={x_min_val}, y_min={y_min_val}, x_max={x_max_val}, y_max={y_max_val}"
                                        )
                                else:
                                    # Frame has no detection data (NaN values) - this is normal
                                    skipped_frames += 1
                                    if skipped_frames <= 3:
                                        print(
                                            f"  Frame {frame_idx}: No detection data (NaN values)"
                                        )
                            else:
                                print(
                                    "ERROR: Required columns missing. Expected: X_min, Y_min, X_max, Y_max"
                                )
                                print(f"  Found columns: {list(df.columns)}")
                                return
                        else:
                            # Multi-object format: check if x_min_col exists and has data
                            if x_min_col in df.columns and pd.notna(row.get(x_min_col)):
                                try:
                                    # Extract ID from column or suffix
                                    tracker_id = None
                                    if (
                                        id_col
                                        and id_col in df.columns
                                        and pd.notna(row.get(id_col))
                                    ):
                                        with suppress(ValueError, TypeError):
                                            tracker_id = int(float(row[id_col]))

                                    # If ID not found in column, try to extract from suffix
                                    if tracker_id is None and suffix:
                                        id_match = re.search(
                                            r"id[_\s]*(\d+)", suffix, re.IGNORECASE
                                        )
                                        if id_match:
                                            with suppress(ValueError, TypeError):
                                                tracker_id = int(id_match.group(1))

                                    box = {
                                        "x1": int(float(row[x_min_col])),
                                        "y1": int(float(row[y_min_col]))
                                        if y_min_col in df.columns and pd.notna(row.get(y_min_col))
                                        else 0,
                                        "x2": int(float(row[x_max_col]))
                                        if x_max_col in df.columns and pd.notna(row.get(x_max_col))
                                        else int(float(row[x_min_col])),
                                        "y2": int(float(row[y_max_col]))
                                        if y_max_col in df.columns and pd.notna(row.get(y_max_col))
                                        else 0,
                                        "conf": float(row[conf_col])
                                        if conf_col in df.columns and pd.notna(row.get(conf_col))
                                        else 0.0,
                                        "label": str(row[label_col])
                                        if label_col in df.columns and pd.notna(row.get(label_col))
                                        else suffix,
                                        "id": tracker_id,  # Add tracker ID
                                        "color": (
                                            int(row[color_r_col])
                                            if color_r_col in df.columns
                                            and pd.notna(row.get(color_r_col))
                                            else 0,
                                            int(row[color_g_col])
                                            if color_g_col in df.columns
                                            and pd.notna(row.get(color_g_col))
                                            else 255,
                                            int(row[color_b_col])
                                            if color_b_col in df.columns
                                            and pd.notna(row.get(color_b_col))
                                            else 0,
                                        ),
                                    }

                                    # Validate box coordinates
                                    if box["x2"] > box["x1"] and box["y2"] > box["y1"]:
                                        tracking_data[frame_idx].append(box)
                                        boxes_loaded += 1
                                except (ValueError, KeyError, TypeError):
                                    # Skip invalid box data
                                    pass

                except (ValueError, KeyError) as e:
                    # Skip rows with invalid frame numbers or missing required columns
                    print(f"Warning: Skipping row {row_idx} due to error: {e}")

                rows_processed += 1

            csv_loaded = True
            total_boxes = sum(len(boxes) for boxes in tracking_data.values())
            frame_range = (
                f"{min(tracking_data.keys())}-{max(tracking_data.keys())}"
                if tracking_data
                else "none"
            )
            save_message_text = f"Tracking loaded: {len(tracking_data)} frames, {total_boxes} boxes"
            showing_save_message = True
            save_message_timer = 120
            print("[OK] Successfully loaded tracking data:")
            print(f"  - Frames with data: {len(tracking_data)}")
            print(f"  - Total boxes: {total_boxes}")
            print(f"  - Frame range: {frame_range}")
            print(f"  - Rows processed: {rows_processed}")
            if tracking_data:
                sample_frame = list(tracking_data.keys())[0]
                sample_box = tracking_data[sample_frame][0] if tracking_data[sample_frame] else None
                if sample_box:
                    print(
                        f"  - Sample box at frame {sample_frame}: x1={sample_box['x1']}, y1={sample_box['y1']}, x2={sample_box['x2']}, y2={sample_box['y2']}, label={sample_box['label']}, color={sample_box['color']}"
                    )
            else:
                print("  WARNING: No tracking data loaded! Check CSV format.")

        except Exception as e:
            save_message_text = f"Error loading CSV: {str(e)}"
            showing_save_message = True
            save_message_timer = 120
            print(f"Error loading tracking CSV: {e}")
            import traceback

            traceback.print_exc()

    def load_bbox_and_export_coords():
        """Prompts user to select a bbox tracking CSV or contours JSON, and exports 5 coordinate files."""
        nonlocal save_message_text, showing_save_message, save_message_timer

        import platform

        initial_dir = os.path.dirname(video_path) if video_path else os.path.expanduser("~")

        if platform.system() == "Linux":
            csv_path = pygame_file_dialog(
                initial_dir=initial_dir,
                file_extensions=[".csv", ".json", ".jsonl", ".gz"],
                restore_size=(window_width, window_height + control_panel_height),
            )
        else:
            try:
                import tkinter as tk
                from tkinter import filedialog

                pygame.event.set_blocked(
                    [
                        pygame.MOUSEBUTTONDOWN,
                        pygame.MOUSEBUTTONUP,
                        pygame.MOUSEMOTION,
                        pygame.KEYDOWN,
                        pygame.KEYUP,
                    ]
                )
                pygame.event.clear()

                root = tk.Tk()
                root.withdraw()
                root.attributes("-topmost", True)
                root.update_idletasks()

                csv_path = filedialog.askopenfilename(
                    title="Select BBox Tracking CSV or Contours JSON",
                    filetypes=[
                        ("Tracking/Contour Files", "*.csv;*.json;*.jsonl;*.gz"),
                        ("CSV Files", "*.csv"),
                        ("JSON Files", "*.json"),
                        ("All Files", "*.*"),
                    ],
                    initialdir=initial_dir,
                )

                root.destroy()

                pygame.event.set_allowed(
                    [
                        pygame.MOUSEBUTTONDOWN,
                        pygame.MOUSEBUTTONUP,
                        pygame.MOUSEMOTION,
                        pygame.KEYDOWN,
                        pygame.KEYUP,
                    ]
                )
                pygame.event.clear()
            except Exception as e:
                print(f"Error opening file dialog: {e}")
                save_message_text = f"Error: {e}"
                showing_save_message = True
                save_message_timer = 120
                return

        if not csv_path:
            return

        _flush_save_message(screen, "Converting BBoxes...")
        try:
            res = do_export_bbox_coords(csv_path, video_path)
            if res:
                save_message_text = f"Exported 5 CSV files to {os.path.basename(csv_path)[:20]}..."
                print(f"Successfully exported coordinates to: {res}")
            else:
                save_message_text = "Conversion failed (no valid data)"
        except Exception as e:
            save_message_text = f"Error converting: {e}"
            print(f"Error converting bboxes to coordinates: {e}")

        showing_save_message = True
        save_message_timer = 200

    def run_subspace_rts_tracking():
        """Run AI tracking (NCC + Spatial Prior + ResNet50) + RTS zero-phase smoother across video."""
        nonlocal \
            coordinates, \
            deleted_positions, \
            showing_save_message, \
            save_message_text, \
            save_message_timer, \
            frame_count

        # AI Tracker (NCC + Spatial Motion Prior + ResNet50) + RTS Smoother
        from vaila.tracking import AITrackerParameters, infill_and_smooth
        from vaila.tracking.subspace_tracker import (
            BidirectionalSubspaceTracker,  # noqa: F401 - backwards compatibility
        )

        if not video_path:
            save_message_text = "No video loaded for tracking"
            showing_save_message = True
            save_message_timer = 90
            return

        target_marker = selected_marker_idx if selected_marker_idx >= 0 else 0

        # Scan for existing manual annotations for target_marker
        known_points: dict[int, tuple[float, float]] = {}
        for f in range(total_frames):
            if coordinates is not None and f in coordinates and target_marker < len(coordinates[f]):
                pt = coordinates[f][target_marker]
                if (
                    pt is not None
                    and pt[0] is not None
                    and pt[1] is not None
                    and target_marker not in deleted_positions.get(f, set())
                ):
                    known_points[f] = (float(pt[0]), float(pt[1]))

        if not known_points:
            save_message_text = (
                f"Marker {target_marker}: please click/place at least 1 point before tracking."
            )
            showing_save_message = True
            save_message_timer = 150
            return

        print("=" * 80)
        print(
            f">> vaila/getpixelvideo: Running AI Tracking (Spatial Prior + ResNet50) for Marker {target_marker}"
        )
        print(f">> Found {len(known_points)} keyframe anchor(s) across {total_frames} frames.")
        print(f">>   Anchors at frames: {sorted(known_points.keys())}")
        print("=" * 80)

        cancelled = False

        def _on_progress(step: int, total_steps: int, msg: str) -> bool:
            nonlocal cancelled
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT or (
                    ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE
                ):
                    cancelled = True
                    return False

            pct = int(100.0 * step / max(1, total_steps))
            _flush_save_message(screen, f"Marker {target_marker}: {msg} ({pct}%) [ESC to Cancel]")
            pygame.event.pump()
            return True

        _flush_save_message(screen, f"Initializing AI Tracker for Marker {target_marker}...")

        try:
            if track_ai_params is not None:
                params = copy.deepcopy(track_ai_params)
            else:
                params = AITrackerParameters(
                    search_window=(140, 140),
                    block_window=(36, 36),
                    similarity_threshold=0.45,
                    template_update_threshold=0.70,
                    spatial_sigma=22.0,
                    template_learning_rate=0.12,
                    use_mask=True,
                )
            params.use_deep_features = track_ai_use_deep
            params.deep_weight = 0.25 if track_ai_use_deep else 0.0

            result = infill_and_smooth(
                cap=cap,
                total_frames=total_frames,
                known_points=known_points,
                fps=fps if fps and fps > 0 else 60.0,
                parameters=params,
                progress_callback=_on_progress,
            )

            if cancelled:
                save_message_text = f"Tracking Marker {target_marker} cancelled by user (ESC)."
                showing_save_message = True
                save_message_timer = 120
                return

            # Populate coordinates. Anchor frames (already-measured -- manual clicks or
            # prior-session corrections already present in `coordinates` before this run,
            # scanned into `known_points` above) are never overwritten by the smoothed/
            # tracked trajectory, even fractionally: RTS smoothing and re-tracking may
            # only fill and refine the gaps between them, per the "already-measured
            # manual segments must not change" requirement.
            if coordinates is not None:
                for f in range(total_frames):
                    if f in known_points:
                        x_sm, y_sm = known_points[f]
                    else:
                        x_sm, y_sm = float(result.trajectory[f, 0]), float(result.trajectory[f, 1])
                    while len(coordinates[f]) <= target_marker:
                        coordinates[f].append((None, None))
                    coordinates[f][target_marker] = (x_sm, y_sm)
                    if target_marker in deleted_positions.get(f, set()):
                        deleted_positions[f].remove(target_marker)

            # Restore video source position
            if hasattr(cap, "set"):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count)

            # Auto-export kinematics CSV
            try:
                base_dir = (
                    os.path.dirname(video_path) if os.path.isfile(video_path) else str(video_path)
                )
                stem = (
                    os.path.splitext(os.path.basename(video_path))[0]
                    if os.path.isfile(video_path)
                    else Path(video_path).name
                )
                csv_out = os.path.join(base_dir, f"{stem}_ai_track_m{target_marker}.csv")

                dt_val = 1.0 / (fps if fps and fps > 0 else 60.0)
                times = np.arange(total_frames) * dt_val
                df_out = pd.DataFrame(
                    {
                        "frame": np.arange(total_frames),
                        "time_s": times,
                        "x_px": result.trajectory[:, 0],
                        "y_px": result.trajectory[:, 1],
                        "vx_px_s": result.velocities[:, 0],
                        "vy_px_s": result.velocities[:, 1],
                        "ax_px_s2": result.accelerations[:, 0],
                        "ay_px_s2": result.accelerations[:, 1],
                        "confidence": result.confidence_scores,
                        "cov_x": result.covariances[:, 0, 0],
                        "cov_y": result.covariances[:, 1, 1],
                    }
                )
                df_out.to_csv(csv_out, index=False)
                print(f">> Exported kinematics CSV: {csv_out}")
            except Exception as e_csv:
                print(f"Warning: could not export kinematics CSV: {e_csv}")

            save_message_text = (
                f"✓ Track AI: Marker {target_marker} tracked & smoothed across "
                f"{total_frames} frames (zero-phase)!"
            )
            showing_save_message = True
            save_message_timer = 180

        except Exception as err:
            save_message_text = f"Tracking error: {err}"
            showing_save_message = True
            save_message_timer = 120
            print(f"AI tracking failed: {err}")

    # Alias for clarity
    run_ai_batch_tracking = run_subspace_rts_tracking

    def _ensure_track_ai_backbone_weights(
        variant: str = "resnet50",
        *,
        weights_path: str = "",
        interactive: bool = True,
    ) -> str | None:
        """Resolve backbone weights under vaila/models/ai_tracker/ (browse or download).

        Returns absolute path string, or None if cancelled / unavailable. Updates
        ``track_ai_params.deep_weights_path`` and ``resnet_variant`` when found.
        """
        nonlocal track_ai_params, save_message_text, showing_save_message, save_message_timer
        from vaila.tracking import AITrackerParameters, ensure_backbone_weights
        from vaila.tracking.ai_tracker import _default_checkpoint_dir

        if track_ai_params is None:
            track_ai_params = AITrackerParameters(
                use_deep_features=track_ai_use_deep,
                deep_weight=0.25 if track_ai_use_deep else 0.0,
                tracking_shape=track_ai_shape,
            )

        total_h = window_height + control_panel_height
        ai_dir = _default_checkpoint_dir()
        ai_dir.mkdir(parents=True, exist_ok=True)

        def _prompt_choice(v: str) -> str | None:
            if not interactive:
                return None
            choice = show_input_dialog(
                "AI Track backbone weights missing under\n"
                f"  {ai_dir}\n\n"
                f"Variant: {v}\n"
                "1 = Browse existing .pth/.pt\n"
                "2 = Download clean official ImageNet weights\n"
                "Enter / Esc = cancel",
                "2",
            )
            if choice is None:
                return None
            return str(choice).strip()

        def _browse() -> str | None:
            if not interactive:
                return None
            picked = pygame_file_dialog(
                initial_dir=str(ai_dir),
                file_extensions=[".pth", ".pt"],
                restore_size=(window_width, total_h),
            )
            return picked if (picked and os.path.isfile(picked)) else None

        resolved = ensure_backbone_weights(
            variant,
            weights_path=weights_path or None,
            prompt_fn=_prompt_choice if interactive else None,
            browse_fn=_browse if interactive else None,
        )
        if resolved is None:
            save_message_text = f"AI Track: no {variant} weights (cancelled)"
            showing_save_message = True
            save_message_timer = 100
            return None

        path_str = str(resolved)
        track_ai_params.deep_weights_path = path_str
        track_ai_params.resnet_variant = variant
        print(f">> AI Track: {variant} weights ready -> {path_str}")
        return path_str

    def choose_track_ai_weights() -> None:
        """Modal dialog to select AI Track model weights (.pth / .pt) from directory or disk."""
        nonlocal track_ai_params, track_ai_use_deep, live_tracker
        nonlocal save_message_text, showing_save_message, save_message_timer
        from vaila.tracking import (
            AITrackerParameters,
            DeepFeatureExtractor,
            download_backbone_weights,
            scan_all_ai_tracker_weights,
        )
        from vaila.tracking.ai_tracker import _default_checkpoint_dir

        if track_ai_params is None:
            track_ai_params = AITrackerParameters(
                use_deep_features=track_ai_use_deep,
                deep_weight=0.25 if track_ai_use_deep else 0.0,
                tracking_shape=track_ai_shape,
            )

        ai_dir = _default_checkpoint_dir()
        ai_dir.mkdir(parents=True, exist_ok=True)
        found_weights = scan_all_ai_tracker_weights(ai_dir)

        curr_w = getattr(track_ai_params, "deep_weights_path", "") or ""
        curr_v = getattr(track_ai_params, "resnet_variant", "resnet50") or "resnet50"
        active_tag = f"{os.path.basename(curr_w)} ({curr_v})" if curr_w else f"Default ({curr_v})"

        lines = [
            "==================================================",
            "        AI Track – Model Weights (.pt / .pth)     ",
            "==================================================",
            f"Active: {active_tag}",
            f"Directory: {ai_dir}",
            "",
            "Models found in directory:",
        ]

        if not found_weights:
            lines.append("  (No .pt/.pth files found in directory)")
        else:
            for idx, p in enumerate(found_weights, 1):
                marker = (
                    " [Active: ✓]"
                    if (curr_w and str(p.resolve()) == str(Path(curr_w).resolve()))
                    else ""
                )
                lines.append(f"  [{idx}] {p.name}{marker}")

        lines.extend(
            [
                "",
                "  [B] Browse for .pt / .pth in any folder...",
                "  [D] Download official ImageNet backbone weights...",
                "  [R] Reset to default (resnet50_imagenet.pth)",
                "",
                "Select option or Esc to cancel:",
            ]
        )

        prompt = "\n".join(lines)
        choice = show_input_dialog(prompt, "1" if found_weights else "B")
        if choice is None:
            return

        choice = choice.strip()
        chosen_path: str = ""
        inferred_variant: str = "resnet50"

        def _infer_variant_from_filename(path: str) -> str:
            name = os.path.basename(path).lower()
            if "resnet152" in name:
                return "resnet152"
            if "mobilenet_v3_small" in name or "mobilenet" in name:
                return "mobilenet_v3_small"
            if "efficientnet_b0" in name or "efficientnet" in name:
                return "efficientnet_b0"
            return "resnet50"

        if choice.isdigit() and 1 <= int(choice) <= len(found_weights):
            target_path = found_weights[int(choice) - 1]
            chosen_path = str(target_path)
            inferred_variant = _infer_variant_from_filename(chosen_path)
        elif choice.lower() in ("b", "browse"):
            total_h = window_height + control_panel_height
            custom = pygame_file_dialog(
                initial_dir=str(ai_dir),
                file_extensions=[".pth", ".pt"],
                restore_size=(window_width, total_h),
            )
            if not custom or not os.path.isfile(custom):
                save_message_text = "AI Track: Browse cancelled"
                showing_save_message = True
                save_message_timer = 60
                return
            chosen_path = custom
            inferred_variant = _infer_variant_from_filename(chosen_path)
        elif choice.lower() in ("d", "download"):
            dl_prompt = (
                "Download official clean ImageNet backbone:\n\n"
                "  [1] ResNet50 (Recommended, ~98 MB)\n"
                "  [2] ResNet152 (High capacity, ~230 MB)\n"
                "  [3] MobileNetV3-Small (Fast / CPU, ~10 MB)\n"
                "  [4] EfficientNet-B0 (Balanced / CPU, ~20 MB)\n\n"
                "Select [1-4] or Esc to cancel:"
            )
            dl_choice = show_input_dialog(dl_prompt, "1")
            if not dl_choice:
                return
            variant_map = {
                "1": "resnet50",
                "2": "resnet152",
                "3": "mobilenet_v3_small",
                "4": "efficientnet_b0",
            }
            dl_var = variant_map.get(dl_choice.strip(), "resnet50")
            try:
                dest = download_backbone_weights(dl_var)
                chosen_path = str(dest)
                inferred_variant = dl_var
            except Exception as dl_err:
                save_message_text = f"AI Track: download failed ({dl_err})"
                showing_save_message = True
                save_message_timer = 120
                return
        elif choice.lower() in ("r", "reset"):
            primary = ai_dir / "resnet50_imagenet.pth"
            if primary.is_file():
                chosen_path = str(primary)
            else:
                ensured = _ensure_track_ai_backbone_weights("resnet50", interactive=True)
                if not ensured:
                    return
                chosen_path = ensured
            inferred_variant = "resnet50"
        else:
            save_message_text = f"AI Track: invalid option '{choice}'"
            showing_save_message = True
            save_message_timer = 60
            return

        if not chosen_path or not os.path.isfile(chosen_path):
            return

        track_ai_params.deep_weights_path = chosen_path
        track_ai_params.use_deep_features = True
        track_ai_use_deep = True
        track_ai_params.deep_weight = 0.25
        track_ai_params.resnet_variant = inferred_variant

        if live_tracker is not None:
            live_tracker.params = track_ai_params
            _extractor, _ext_err = _run_blocking_with_loading_banner(
                screen,
                f"Loading {os.path.basename(chosen_path)}",
                lambda: DeepFeatureExtractor.get_shared(
                    weights_path=chosen_path, variant=inferred_variant
                ),
            )
            if _ext_err is not None:
                print(f">> Track AI weights update warning: {_ext_err}")
            else:
                live_tracker.extractor = _extractor

        tag = os.path.basename(chosen_path)
        save_message_text = f"AI Track: Model ready -> {tag} ({inferred_variant})"
        showing_save_message = True
        save_message_timer = 120
        print(f">> AI Track: {inferred_variant} weights loaded from {chosen_path}")

    select_track_ai_weights = choose_track_ai_weights

    def _handle_track_ai_toml_dialog() -> None:
        """Modal dialog rendered natively in Pygame to Save, Load, or Reset Track AI parameters."""
        nonlocal track_ai_params, track_ai_use_deep, track_ai_shape, live_tracker
        nonlocal save_message_text, showing_save_message, save_message_timer
        nonlocal nav_jump_frames
        try:
            from vaila.tracking import AITrackerParameters

            if track_ai_params is None:
                track_ai_params = AITrackerParameters(
                    use_deep_features=track_ai_use_deep,
                    deep_weight=0.25 if track_ai_use_deep else 0.0,
                    tracking_shape=track_ai_shape,
                )

            total_h = window_height + control_panel_height
            dialog_w = min(560, window_width - 40)
            dialog_h = 280
            dx = (window_width - dialog_w) // 2
            dy = (total_h - dialog_h) // 2

            dim_surf = pygame.Surface((window_width, total_h))
            dim_surf.set_alpha(175)
            dim_surf.fill((0, 0, 0))

            font_title = pygame.font.SysFont("verdana", 13, bold=True)
            font_sub = pygame.font.SysFont("verdana", 10)
            font_btn = pygame.font.SysFont("verdana", 11, bold=True)
            font_hint = pygame.font.SysFont("verdana", 9)

            btn_w = 110
            btn_h = 38
            btn_spacing = 10
            total_btn_w = 4 * btn_w + 3 * btn_spacing
            btn_start_x = dx + (dialog_w - total_btn_w) // 2
            btn_y = dy + 165

            rect_save = pygame.Rect(btn_start_x, btn_y, btn_w, btn_h)
            rect_load = pygame.Rect(btn_start_x + btn_w + btn_spacing, btn_y, btn_w, btn_h)
            rect_weights = pygame.Rect(btn_start_x + 2 * (btn_w + btn_spacing), btn_y, btn_w, btn_h)
            rect_reset = pygame.Rect(btn_start_x + 3 * (btn_w + btn_spacing), btn_y, btn_w, btn_h)
            rect_close = pygame.Rect(dx + dialog_w - 28, dy + 8, 20, 20)
            rect_jump_down = pygame.Rect(dx + 26, dy + 124, 36, 24)
            rect_jump_up = pygame.Rect(dx + 68, dy + 124, 36, 24)

            clock = pygame.time.Clock()
            dialog_open = True

            def _do_save_action() -> None:
                nonlocal save_message_text, showing_save_message, save_message_timer
                init_dir = os.path.dirname(video_path) if video_path else os.getcwd()
                base_v = (
                    os.path.splitext(os.path.basename(video_path))[0] if video_path else "track_ai"
                )
                out_file = os.path.join(init_dir, f"{base_v}_track_ai.toml")
                track_ai_params.use_deep_features = track_ai_use_deep
                track_ai_params.deep_weight = 0.25 if track_ai_use_deep else 0.0
                track_ai_params.tracking_shape = track_ai_shape
                track_ai_params.to_toml(out_file)
                # Append nav_jump so Cfg round-trips the arrow-up step
                try:
                    with open(out_file, "a", encoding="utf-8") as tf:
                        tf.write(f"\n[navigation]\nnav_jump_frames = {int(nav_jump_frames)}\n")
                except OSError:
                    pass
                print(f">> AI Track: Parameters saved to {out_file}")
                save_message_text = f"AI Track: Saved {os.path.basename(out_file)}"
                showing_save_message = True
                save_message_timer = 90

            def _do_load_action() -> None:
                nonlocal track_ai_params, track_ai_use_deep, track_ai_shape, live_tracker
                nonlocal save_message_text, showing_save_message, save_message_timer
                nonlocal nav_jump_frames
                init_dir = os.path.dirname(video_path) if video_path else os.getcwd()
                in_file = pygame_file_dialog(
                    initial_dir=init_dir,
                    file_extensions=[".toml"],
                    restore_size=(window_width, total_h),
                )
                if in_file and os.path.isfile(in_file):
                    track_ai_params = AITrackerParameters.from_toml(in_file)
                    track_ai_use_deep = track_ai_params.use_deep_features
                    track_ai_shape = getattr(track_ai_params, "tracking_shape", "point")
                    if live_tracker is not None:
                        live_tracker.params = track_ai_params
                    try:
                        import tomllib

                        with open(in_file, "rb") as tf:
                            raw = tomllib.load(tf)
                        nav_cfg = raw.get("navigation", {})
                        if "nav_jump_frames" in nav_cfg:
                            nav_jump_frames = max(1, int(nav_cfg["nav_jump_frames"]))
                    except Exception:
                        pass
                    print(f">> AI Track: Parameters loaded from {in_file}")
                    save_message_text = f"AI Track: Loaded {os.path.basename(in_file)}"
                    showing_save_message = True
                    save_message_timer = 90

            def _do_select_weights() -> None:
                select_track_ai_weights()

            def _do_reset_action() -> None:
                nonlocal track_ai_params, track_ai_use_deep, track_ai_shape, live_tracker
                nonlocal save_message_text, showing_save_message, save_message_timer
                nonlocal nav_jump_frames
                track_ai_params = AITrackerParameters(
                    search_window=(140, 140),
                    block_window=(36, 36),
                    similarity_threshold=0.45,
                    template_update_threshold=0.70,
                    spatial_sigma=22.0,
                    template_learning_rate=0.12,
                    use_mask=True,
                    use_deep_features=False,
                    deep_weight=0.0,
                    tracking_shape="point",
                    deep_weights_path="",
                )
                track_ai_use_deep = False
                track_ai_shape = "point"
                nav_jump_frames = 60
                if live_tracker is not None:
                    live_tracker.params = track_ai_params
                print(">> AI Track: Parameters reset to fast CPU defaults (NCC + Spatial Prior)")
                save_message_text = "AI Track: Reset to fast defaults (CPU)"
                showing_save_message = True
                save_message_timer = 90

            while dialog_open:
                mx, my = pygame.mouse.get_pos()

                screen.blit(dim_surf, (0, 0))

                card_rect = pygame.Rect(dx, dy, dialog_w, dialog_h)
                pygame.draw.rect(screen, (30, 32, 42), card_rect, border_radius=8)
                pygame.draw.rect(screen, (70, 85, 120), card_rect, width=2, border_radius=8)

                header_rect = pygame.Rect(dx, dy, dialog_w, 36)
                pygame.draw.rect(
                    screen,
                    (38, 42, 56),
                    header_rect,
                    border_top_left_radius=8,
                    border_top_right_radius=8,
                )
                pygame.draw.line(screen, (60, 72, 100), (dx, dy + 36), (dx + dialog_w, dy + 36), 1)

                t_title = font_title.render("AI Track – Parameters (.toml)", True, (255, 255, 255))
                screen.blit(t_title, (dx + 16, dy + 8))

                close_hover = rect_close.collidepoint((mx, my))
                close_bg = (180, 50, 50) if close_hover else (60, 65, 80)
                pygame.draw.rect(screen, close_bg, rect_close, border_radius=4)
                t_x = font_btn.render("X", True, (255, 255, 255))
                screen.blit(t_x, (rect_close.x + 5, rect_close.y + 2))

                t_sub = font_sub.render(
                    "Save active parameters to TOML, load a preset, or reset to CPU defaults:",
                    True,
                    (195, 205, 220),
                )
                screen.blit(t_sub, (dx + 16, dy + 48))

                pill_rect = pygame.Rect(dx + 16, dy + 74, dialog_w - 32, 44)
                pygame.draw.rect(screen, (22, 24, 32), pill_rect, border_radius=5)
                pygame.draw.rect(screen, (45, 52, 70), pill_rect, width=1, border_radius=5)

                w_name = (
                    os.path.basename(track_ai_params.deep_weights_path)
                    if getattr(track_ai_params, "deep_weights_path", "")
                    else "ImageNet/Hub"
                )
                deep_lbl = (
                    f"Deep ON (ResNet50 [{w_name}])"
                    if track_ai_use_deep
                    else "Deep OFF (Fast CPU NCC+Prior, ~500 FPS)"
                )
                deep_col = (60, 220, 130) if track_ai_use_deep else (150, 190, 240)
                sh_name = track_ai_shape.capitalize()
                t_mode = font_sub.render(
                    f"Features: {deep_lbl}  |  Shape: {sh_name} (1=Pt, 2=Cir, 3=Box)",
                    True,
                    deep_col,
                )
                screen.blit(t_mode, (dx + 26, dy + 81))
                t_sw = font_hint.render(
                    f"Search: {track_ai_params.search_window} | Block: {track_ai_params.block_window} | SimThr: {track_ai_params.similarity_threshold}",
                    True,
                    (140, 150, 170),
                )
                screen.blit(t_sw, (dx + 26, dy + 100))

                t_jump = font_hint.render(
                    f"Nav jump (Up/Down arrows): {nav_jump_frames} frames   [-] / [+] or buttons:",
                    True,
                    (180, 190, 210),
                )
                screen.blit(t_jump, (dx + 110, dy + 128))
                pygame.draw.rect(screen, (70, 75, 90), rect_jump_down, border_radius=4)
                pygame.draw.rect(screen, (70, 75, 90), rect_jump_up, border_radius=4)
                screen.blit(
                    font_btn.render("-", True, (255, 255, 255)),
                    (rect_jump_down.x + 12, rect_jump_down.y + 2),
                )
                screen.blit(
                    font_btn.render("+", True, (255, 255, 255)),
                    (rect_jump_up.x + 11, rect_jump_up.y + 2),
                )

                save_hover = rect_save.collidepoint((mx, my))
                s_bg = (55, 115, 180) if save_hover else (38, 75, 120)
                pygame.draw.rect(screen, s_bg, rect_save, border_radius=5)
                pygame.draw.rect(
                    screen,
                    (80, 145, 225) if save_hover else (50, 95, 150),
                    rect_save,
                    width=1,
                    border_radius=5,
                )
                t_s = font_btn.render("Save (S)", True, (255, 255, 255))
                screen.blit(
                    t_s,
                    (
                        rect_save.centerx - t_s.get_width() // 2,
                        rect_save.centery - t_s.get_height() // 2,
                    ),
                )

                load_hover = rect_load.collidepoint((mx, my))
                l_bg = (45, 145, 80) if load_hover else (32, 95, 55)
                pygame.draw.rect(screen, l_bg, rect_load, border_radius=5)
                pygame.draw.rect(
                    screen,
                    (70, 185, 110) if load_hover else (45, 125, 75),
                    rect_load,
                    width=1,
                    border_radius=5,
                )
                t_l = font_btn.render("Load (L)", True, (255, 255, 255))
                screen.blit(
                    t_l,
                    (
                        rect_load.centerx - t_l.get_width() // 2,
                        rect_load.centery - t_l.get_height() // 2,
                    ),
                )

                w_hover = rect_weights.collidepoint((mx, my))
                w_bg = (140, 90, 30) if w_hover else (95, 60, 20)
                pygame.draw.rect(screen, w_bg, rect_weights, border_radius=5)
                pygame.draw.rect(
                    screen,
                    (205, 135, 45) if w_hover else (140, 90, 30),
                    rect_weights,
                    width=1,
                    border_radius=5,
                )
                t_w = font_btn.render("Weights (W)", True, (255, 255, 255))
                screen.blit(
                    t_w,
                    (
                        rect_weights.centerx - t_w.get_width() // 2,
                        rect_weights.centery - t_w.get_height() // 2,
                    ),
                )

                reset_hover = rect_reset.collidepoint((mx, my))
                r_bg = (100, 100, 115) if reset_hover else (65, 65, 78)
                pygame.draw.rect(screen, r_bg, rect_reset, border_radius=5)
                pygame.draw.rect(
                    screen,
                    (135, 135, 155) if reset_hover else (90, 90, 105),
                    rect_reset,
                    width=1,
                    border_radius=5,
                )
                t_r = font_btn.render("Reset (R)", True, (255, 255, 255))
                screen.blit(
                    t_r,
                    (
                        rect_reset.centerx - t_r.get_width() // 2,
                        rect_reset.centery - t_r.get_height() // 2,
                    ),
                )

                t_hint = font_hint.render(
                    "Hotkeys: S=Save L=Load W=Weights R=Reset 1/2/3=Shape +/- =NavJump ESC=Close",
                    True,
                    (130, 140, 160),
                )
                screen.blit(t_hint, (dx + (dialog_w - t_hint.get_width()) // 2, dy + dialog_h - 18))

                pygame.display.flip()
                clock.tick(60)

                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        dialog_open = False
                        nonlocal running
                        running = False
                    elif event.type == pygame.KEYDOWN:
                        if event.key in (pygame.K_ESCAPE, pygame.K_c):
                            dialog_open = False
                        elif event.key == pygame.K_s:
                            _do_save_action()
                            dialog_open = False
                        elif event.key == pygame.K_l:
                            dialog_open = False
                            _do_load_action()
                        elif event.key == pygame.K_w:
                            dialog_open = False
                            _do_select_weights()
                        elif event.key == pygame.K_r:
                            _do_reset_action()
                            dialog_open = False
                        elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                            nav_jump_frames = max(1, nav_jump_frames - 10)
                        elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                            nav_jump_frames = min(600, nav_jump_frames + 10)
                        elif event.key == pygame.K_1:
                            track_ai_shape = "point"
                            track_ai_params.tracking_shape = "point"
                            if live_tracker is not None and hasattr(live_tracker, "params"):
                                live_tracker.params.tracking_shape = "point"
                        elif event.key == pygame.K_2:
                            track_ai_shape = "circle"
                            track_ai_params.tracking_shape = "circle"
                            if live_tracker is not None and hasattr(live_tracker, "params"):
                                live_tracker.params.tracking_shape = "circle"
                        elif event.key == pygame.K_3:
                            track_ai_shape = "box"
                            track_ai_params.tracking_shape = "box"
                            if live_tracker is not None and hasattr(live_tracker, "params"):
                                live_tracker.params.tracking_shape = "box"
                    elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                        if rect_close.collidepoint(event.pos):
                            dialog_open = False
                        elif rect_jump_down.collidepoint(event.pos):
                            nav_jump_frames = max(1, nav_jump_frames - 10)
                        elif rect_jump_up.collidepoint(event.pos):
                            nav_jump_frames = min(600, nav_jump_frames + 10)
                        elif pill_rect.collidepoint(event.pos):
                            if track_ai_shape == "point":
                                track_ai_shape = "circle"
                            elif track_ai_shape == "circle":
                                track_ai_shape = "box"
                            else:
                                track_ai_shape = "point"
                            track_ai_params.tracking_shape = track_ai_shape
                            if live_tracker is not None and hasattr(live_tracker, "params"):
                                live_tracker.params.tracking_shape = track_ai_shape
                        elif rect_save.collidepoint(event.pos):
                            _do_save_action()
                            dialog_open = False
                        elif rect_load.collidepoint(event.pos):
                            dialog_open = False
                            _do_load_action()
                        elif rect_weights.collidepoint(event.pos):
                            dialog_open = False
                            _do_select_weights()
                        elif rect_reset.collidepoint(event.pos):
                            _do_reset_action()
                            dialog_open = False
                        elif not card_rect.collidepoint(event.pos):
                            dialog_open = False
        except Exception as ex_dlg:
            print(f">> AI Track TOML dialog error: {ex_dlg}")

    def toggle_track_ai_deep(explicit_state: bool | None = None) -> None:
        """Toggle Deep NN features used by AI Track (checkbox beside AI Track, to its right)."""
        nonlocal track_ai_use_deep, live_tracker, track_ai_params
        nonlocal showing_save_message, save_message_text, save_message_timer

        new_state = (not track_ai_use_deep) if explicit_state is None else bool(explicit_state)
        track_ai_use_deep = new_state
        if live_tracker is not None and hasattr(live_tracker, "params"):
            live_tracker.params.use_deep_features = track_ai_use_deep
            live_tracker.params.deep_weight = 0.25 if track_ai_use_deep else 0.0
            if track_ai_use_deep and live_tracker.extractor is None:
                # Ensure weights under vaila/models/ai_tracker/ before warming the backbone.
                from vaila.tracking import DeepFeatureExtractor

                _deep_variant = getattr(live_tracker.params, "resnet_variant", "resnet50") or (
                    "resnet50"
                )
                _curr_w = getattr(live_tracker.params, "deep_weights_path", "") or ""
                _ensured = _ensure_track_ai_backbone_weights(
                    _deep_variant, weights_path=_curr_w, interactive=True
                )
                if _ensured is None:
                    track_ai_use_deep = False
                    live_tracker.params.use_deep_features = False
                    live_tracker.params.deep_weight = 0.0
                    save_message_text = "AI Track Deep checkbox: OFF (no weights)"
                    showing_save_message = True
                    save_message_timer = 100
                    print(">> AI Track Deep checkbox: OFF (no weights)")
                    return
                live_tracker.params.deep_weights_path = _ensured
                if track_ai_params is not None:
                    track_ai_params.deep_weights_path = _ensured
                live_tracker.extractor, _deep_err = _run_blocking_with_loading_banner(
                    screen,
                    f"Loading {_deep_variant} weights",
                    lambda wp=_ensured, v=_deep_variant: DeepFeatureExtractor.get_shared(
                        weights_path=wp, variant=v
                    ),
                )
                if _deep_err is not None:
                    print(f">> Track AI Deep NN warmup warning: {_deep_err}")
        elif track_ai_use_deep:
            # Deep ON before Track AI is active: resolve weights early so the first
            # anchor click does not surprise-download into ~/.cache.
            _deep_variant = "resnet50"
            _curr_w = ""
            if track_ai_params is not None:
                _deep_variant = getattr(track_ai_params, "resnet_variant", "resnet50") or "resnet50"
                _curr_w = getattr(track_ai_params, "deep_weights_path", "") or ""
            _ensured = _ensure_track_ai_backbone_weights(
                _deep_variant, weights_path=_curr_w, interactive=True
            )
            if _ensured is None:
                track_ai_use_deep = False
                save_message_text = "AI Track Deep checkbox: OFF (no weights)"
                showing_save_message = True
                save_message_timer = 100
                print(">> AI Track Deep checkbox: OFF (no weights)")
                return
        state_str = "ON" if track_ai_use_deep else "OFF"
        save_message_text = f"AI Track Deep checkbox: {state_str}"
        showing_save_message = True
        save_message_timer = 60
        print(f">> AI Track Deep checkbox: {state_str}")

    def _ai_net_hud(text: str, frames: int = 150) -> None:
        """One HUD line about the AI Track network (saved, folder, Net window)."""
        nonlocal save_message_text, showing_save_message, save_message_timer
        save_message_text = text
        showing_save_message = True
        save_message_timer = frames

    def _ai_tracker_prepare(tracker: Any, marker_idx: int) -> None:
        """New AITracker: say where its human samples come from, load its own checkpoint.

        The checkpoint is per feature space (classic, or <backbone>-<sha8> with Deep), so a
        Deep session never loads (or overwrites) the classic one. Failures stay silent, as
        before: the tracker then simply starts without the head start.
        """
        tracker.sample_context = {"video": Path(video_path).stem, "marker": int(marker_idx)}
        try:
            from vaila.tracking import default_checkpoint_path

            ckpt = default_checkpoint_path(feature_key=tracker.checkpoint_key())
            if tracker.load_checkpoint(ckpt):
                print(f">> Track AI: checkpoint loaded: {ckpt}")
            else:
                print(f">> Track AI: no checkpoint for this feature space ({ckpt.name}); fresh")
        except Exception:
            print(">> Track AI: checkpoint not loaded; starting fresh")

    def _ask_ai_models_home(suggested: Path) -> str | None:
        """First-time question (Tk): where the AI Track network is kept. None = cancelled."""
        try:
            import tkinter as tk
            from tkinter import filedialog, messagebox

            root = tk.Tk()
            root.withdraw()
            try:
                root.attributes("-topmost", True)
                messagebox.showinfo(
                    "AI Track network",
                    "Choose the folder where the AI Track network is kept "
                    "(outside vailá, survives reinstalls).\n\n"
                    f"Suggested: {suggested}",
                    parent=root,
                )
                start = suggested if suggested.exists() else suggested.parent
                chosen = filedialog.askdirectory(
                    parent=root,
                    title="AI Track network folder",
                    initialdir=str(start),
                    mustexist=False,
                )
            finally:
                root.destroy()
            return str(chosen) if chosen else None
        except Exception as exc:  # no display / no Tk: behave like a cancel
            print(f">> AI Track: could not ask for the network folder ({exc})")
            return None

    def _persist_ai_tracker(reason: str) -> str | None:
        """Retrain and save the AI Track network (checkpoint + human samples) to its folder.

        Called when AI Track goes OFF, on Save, before the Net window opens and when the main
        loop ends (quit, close, F8 / video switch), so no way out of the window loses what the
        tracker learned. Returns the checkpoint path (or None when nothing was written); never
        raises. A tracker without human samples learned nothing: nothing is written and the
        folder question is not asked.
        """
        nonlocal ai_home_declined
        import builtins

        tracker = live_tracker
        if tracker is None or not getattr(tracker, "sample_log", None):
            return None
        try:
            if not ai_tracker_store.is_configured() and not ai_home_declined:
                ai_tracker_store.ensure_home(prompt_fn=_ask_ai_models_home)
                if not ai_tracker_store.is_configured():
                    ai_home_declined = True
            result = tracker.persist()
            ckpt, samples = result.get("checkpoint"), result.get("samples")
            if ckpt is None and samples is None:
                return None
            line = f">> vaila/getpixelvideo: AI Track saved ({reason}): {ckpt}"
            if samples is not None:
                line += f" + samples {Path(samples).name}"
            builtins.print(line, flush=True)
            if ai_tracker_store.resolve_home().backed_up:
                _ai_net_hud(f"AI Track saved ({reason})", 90)
            else:
                _ai_net_hud("AI Track saved inside vailá (no backup folder: Net button)")
            return str(ckpt) if ckpt is not None else None
        except ValueError as err:  # a chosen folder that cannot be used (unplugged disk...)
            ai_home_declined = True  # do not ask again in this run
            builtins.print(f">> vaila/getpixelvideo: AI Track NOT saved ({reason}): {err}")
            _ai_net_hud(f"AI Track not saved: {err}")
        except Exception as err:
            builtins.print(f">> vaila/getpixelvideo: AI Track NOT saved ({reason}): {err!r}")
            _ai_net_hud(f"AI Track not saved: {err}")
        return None

    def _open_ai_net_window() -> None:
        """Net button: save, then open the AI Track network window in its own process."""
        import builtins

        _persist_ai_tracker("net")
        argv = [sys.executable, "-m", "vaila.ai_tracker_hub"]
        mirror = "uv run --no-sync python -m vaila.ai_tracker_hub"
        try:
            home = ai_tracker_store.resolve_home()
        except ValueError:
            home = None
        if home is not None and home.source == "cli":  # --ai-models: the window must agree
            argv += ["--ai-models", str(home.root.parent)]
            mirror += f" --ai-models {home.root.parent}"
        argv.append("gui")
        mirror += " gui"
        try:
            subprocess.Popen(argv, cwd=str(Path(__file__).resolve().parent.parent))
        except OSError as err:
            _ai_net_hud(f"AI Track network window did not open: {err}")
            return
        builtins.print(f">> vaila/ai_tracker_hub: {mirror}", flush=True)
        _ai_net_hud("AI Track network window opened", 120)

    def toggle_track_ai(explicit_state: bool | None = None) -> None:
        """Toggle live AI tracking mode ON/OFF with stateful UI feedback."""
        nonlocal track_ai_active, live_tracker, live_track_target_marker, live_track_last_frame
        nonlocal selected_marker_idx, marker_selection_locked, frame_count, last_valid_frame
        nonlocal showing_save_message, save_message_text, save_message_timer
        nonlocal live_track_protected_frames, track_ai_use_deep, track_ai_params

        new_state = (not track_ai_active) if explicit_state is None else bool(explicit_state)

        if not new_state:
            _persist_ai_tracker("ai_track_off")
            track_ai_active = False
            live_tracker = None
            # Keep marker_selection_locked as-is. Unlock only via B key or Lock
            # button — turning Track AI OFF must not clear a deliberate (or
            # auto-on) lock.
            save_message_text = "Track AI [OFF]"
            showing_save_message = True
            save_message_timer = 60
            print(">> Track AI [OFF]")
            return

        if not video_path:
            save_message_text = "No video loaded for tracking"
            showing_save_message = True
            save_message_timer = 90
            return

        if labeling_mode:
            save_message_text = "Track AI is for markers (exit Labeling mode first)"
            showing_save_message = True
            save_message_timer = 90
            return

        if one_line_mode:
            save_message_text = "Track AI is for markers (exit 1-line mode first)"
            showing_save_message = True
            save_message_timer = 90
            return

        target_marker = selected_marker_idx if selected_marker_idx >= 0 else 0
        selected_marker_idx = target_marker
        live_track_target_marker = target_marker
        # Pin the tracked marker so TAB / accidental selection changes cannot
        # retarget the live tracker mid-run (unlock with B or Lock button).
        if not marker_selection_locked:
            marker_selection_locked = True
            print(f">> AI Track: auto-locked marker {target_marker} (press B to unlock)")

        # Scan for anchor: check current frame first, then look backwards, then forwards
        anchor_pt: tuple[float, float] | None = None
        anchor_frame: int | None = None

        if (
            coordinates is not None
            and frame_count in coordinates
            and target_marker < len(coordinates[frame_count])
        ):
            pt = coordinates[frame_count][target_marker]
            if (
                pt is not None
                and pt[0] is not None
                and pt[1] is not None
                and target_marker not in deleted_positions.get(frame_count, set())
            ):
                anchor_pt = (float(pt[0]), float(pt[1]))
                anchor_frame = frame_count

        if anchor_pt is None and coordinates is not None:
            for f in range(frame_count - 1, -1, -1):
                if f in coordinates and target_marker < len(coordinates[f]):
                    pt = coordinates[f][target_marker]
                    if (
                        pt is not None
                        and pt[0] is not None
                        and pt[1] is not None
                        and target_marker not in deleted_positions.get(f, set())
                    ):
                        anchor_pt = (float(pt[0]), float(pt[1]))
                        anchor_frame = f
                        break

        if anchor_pt is None and coordinates is not None:
            for f in range(frame_count + 1, total_frames):
                if f in coordinates and target_marker < len(coordinates[f]):
                    pt = coordinates[f][target_marker]
                    if (
                        pt is not None
                        and pt[0] is not None
                        and pt[1] is not None
                        and target_marker not in deleted_positions.get(f, set())
                    ):
                        anchor_pt = (float(pt[0]), float(pt[1]))
                        anchor_frame = f
                        break

        if anchor_pt is None or anchor_frame is None:
            track_ai_active = True
            live_tracker = None
            live_track_target_marker = target_marker
            save_message_text = "Track AI [ON]: click video to anchor. (Ctrl+W: backbone weights)"
            showing_save_message = True
            save_message_timer = 200
            print(
                f">> Track AI [ON]: waiting for click to set anchor, marker {target_marker}. Press Ctrl+W to cycle backbone weights."
            )
            return

        # Snapshot frames already manually measured for this marker -- live
        # tracking must skip these instead of overwriting them (mirrors
        # run_ai_batch_tracking's known_points protection for the batch path).
        live_track_protected_frames = set()
        if coordinates is not None:
            for f_idx, pts in coordinates.items():
                if target_marker < len(pts):
                    pt_p = pts[target_marker]
                    if (
                        pt_p is not None
                        and pt_p[0] is not None
                        and pt_p[1] is not None
                        and target_marker not in deleted_positions.get(f_idx, set())
                    ):
                        live_track_protected_frames.add(f_idx)

        try:
            from vaila.tracking import AITracker, AITrackerParameters

            if track_ai_use_deep:
                _var = "resnet50"
                _wp = ""
                if track_ai_params is not None:
                    _var = getattr(track_ai_params, "resnet_variant", "resnet50") or "resnet50"
                    _wp = getattr(track_ai_params, "deep_weights_path", "") or ""
                _ensured = _ensure_track_ai_backbone_weights(
                    _var, weights_path=_wp, interactive=True
                )
                if _ensured is None:
                    track_ai_use_deep = False
                    print(">> Track AI: Deep NN disabled (no local backbone weights).")

            if track_ai_params is not None:
                params = copy.deepcopy(track_ai_params)
            else:
                params = AITrackerParameters(
                    search_window=(140, 140),
                    block_window=(36, 36),
                    similarity_threshold=0.45,
                    template_update_threshold=0.70,
                    spatial_sigma=22.0,
                    template_learning_rate=0.12,
                    use_mask=True,
                    deep_weights_path="",
                )
            params.use_deep_features = track_ai_use_deep
            params.deep_weight = 0.25 if track_ai_use_deep else 0.0
            params.tracking_shape = track_ai_shape
            if track_ai_params is not None and getattr(track_ai_params, "deep_weights_path", ""):
                params.deep_weights_path = track_ai_params.deep_weights_path
            tracker = AITracker(parameters=params)
            _ai_tracker_prepare(tracker, target_marker)

            # Read anchor frame image
            if anchor_frame == frame_count and last_valid_frame is not None:
                anchor_img = last_valid_frame
            else:
                if hasattr(cap, "set"):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, anchor_frame)
                    _ret_a, anchor_img = cap.read()
                    if not _ret_a or anchor_img is None:
                        raise RuntimeError(f"Could not read anchor frame {anchor_frame}")
                    frame_count = anchor_frame
                    last_valid_frame = anchor_img.copy()
                else:
                    anchor_img = last_valid_frame

            if anchor_img is None:
                raise RuntimeError("No frame available to initialize tracker reference.")

            # Backbone build/download + up-to-hundreds-of-frames anchor seeding can take
            # seconds to over a minute. Run it off the main thread so this thread keeps
            # pumping pygame events and repainting a loading banner -- otherwise the OS
            # flags the window as "Not Responding" even though nothing is actually hung.
            def _init_reference_and_seed_anchors() -> int:
                nonlocal frame_count, last_valid_frame
                # Existing coordinates (maybe written by the tracker or loaded from a CSV):
                # train the in-memory model but never log them as human samples.
                tracker.set_reference(anchor_img, anchor_pt, record_sample=False)

                # Also seed any other known anchor points across the video into the online model!
                extra_count = 0
                if coordinates is not None:
                    for f_idx in sorted(coordinates.keys()):
                        if f_idx != anchor_frame and target_marker < len(coordinates[f_idx]):
                            pt_k = coordinates[f_idx][target_marker]
                            if (
                                pt_k is not None
                                and pt_k[0] is not None
                                and pt_k[1] is not None
                                and target_marker not in deleted_positions.get(f_idx, set())
                            ):
                                if f_idx == frame_count and last_valid_frame is not None:
                                    f_img = last_valid_frame
                                else:
                                    if hasattr(cap, "set"):
                                        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                                        _ret_k, f_img = cap.read()
                                    else:
                                        f_img = None
                                if f_img is not None:
                                    tracker.add_anchor(
                                        f_img,
                                        (float(pt_k[0]), float(pt_k[1])),
                                        f_idx,
                                        record_sample=False,
                                    )
                                    extra_count += 1

                if extra_count > 0:
                    tracker.retrain_online_model()
                    # Restore cap position to anchor_frame
                    if hasattr(cap, "set"):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, anchor_frame)
                        _ret_res, anchor_img_res = cap.read()
                        if _ret_res and anchor_img_res is not None:
                            last_valid_frame = anchor_img_res.copy()
                return extra_count

            extra_anchors_count, _init_err = _run_blocking_with_loading_banner(
                screen, "Initializing Track AI (backbone/anchors)", _init_reference_and_seed_anchors
            )
            if _init_err is not None:
                raise _init_err

            live_tracker = tracker
            live_track_last_frame = anchor_frame
            track_ai_active = True

            deep_tag = "Deep: ON" if track_ai_use_deep else "Deep: OFF"
            anchors_info = (
                f" ({extra_anchors_count + 1} anchors)" if extra_anchors_count > 0 else ""
            )
            save_message_text = (
                f"Track AI [ON]: marker {target_marker}, anchored @ f{anchor_frame + 1}"
                f"{anchors_info} [{deep_tag}]. Space plays & tracks live!"
            )
            showing_save_message = True
            save_message_timer = 180
            print(
                f">> Track AI [ON]: Target marker {target_marker}, "
                f"anchored at frame {anchor_frame + 1} ({anchor_pt[0]:.1f}, {anchor_pt[1]:.1f}) "
                f"[{deep_tag}]{anchors_info}"
            )

        except Exception as e:
            track_ai_active = False
            live_tracker = None
            save_message_text = f"Track AI init error: {e}"
            showing_save_message = True
            save_message_timer = 150
            print(f"Error initializing Track AI: {e}")

    def _perform_live_ai_tracking(curr_frame_idx: int, curr_frame_img: np.ndarray) -> None:
        """Track target marker during live video playback or frame advance."""
        nonlocal \
            coordinates, \
            deleted_positions, \
            live_tracker, \
            live_track_target_marker, \
            live_track_last_frame
        nonlocal \
            selected_marker_idx, \
            track_ai_use_deep, \
            track_ai_lost_streak, \
            marker_selection_locked
        nonlocal showing_save_message, save_message_text, save_message_timer
        nonlocal live_track_protected_frames
        if not _can_edit_markers():
            return
        if (
            not track_ai_active
            or live_tracker is None
            or curr_frame_img is None
            or coordinates is None
        ):
            return

        # Dynamically sync deep features toggle without destroying tracker state
        if hasattr(live_tracker, "params"):
            live_tracker.params.use_deep_features = track_ai_use_deep
            live_tracker.params.deep_weight = 0.25 if track_ai_use_deep else 0.0

        target_m = live_track_target_marker

        # Selection lock pins AI Track to the original target marker. Without this,
        # TAB / accidental selection changes retarget the live tracker mid-run.
        if marker_selection_locked:
            if selected_marker_idx != target_m:
                selected_marker_idx = target_m
        # If user explicitly switched to another marker that has a point on current frame
        elif (
            selected_marker_idx >= 0
            and selected_marker_idx != target_m
            and curr_frame_idx in coordinates
            and selected_marker_idx < len(coordinates[curr_frame_idx])
        ):
            pt_sw = coordinates[curr_frame_idx][selected_marker_idx]
            if (
                pt_sw is not None
                and pt_sw[0] is not None
                and pt_sw[1] is not None
                and selected_marker_idx not in deleted_positions.get(curr_frame_idx, set())
            ):
                live_track_target_marker = selected_marker_idx
                target_m = selected_marker_idx
                try:
                    if hasattr(live_tracker, "update_from_correction"):
                        live_tracker.update_from_correction(
                            curr_frame_img,
                            (float(pt_sw[0]), float(pt_sw[1])),
                            curr_frame_idx,
                            record_sample=False,
                        )
                    else:
                        live_tracker.add_anchor(
                            curr_frame_img,
                            (float(pt_sw[0]), float(pt_sw[1])),
                            curr_frame_idx,
                            record_sample=False,
                        )
                        live_tracker.retrain_online_model()
                        live_tracker.set_reference(
                            curr_frame_img,
                            (float(pt_sw[0]), float(pt_sw[1])),
                            reset_online=False,
                            record_sample=False,
                        )
                    live_track_last_frame = curr_frame_idx
                    track_ai_lost_streak = 0
                    return
                except Exception:
                    pass

        # Ground truth preservation: if this frame already has a coordinate, re-anchor without wiping
        if curr_frame_idx in coordinates and target_m < len(coordinates[curr_frame_idx]):
            pt = coordinates[curr_frame_idx][target_m]
            if (
                pt is not None
                and pt[0] is not None
                and pt[1] is not None
                and target_m not in deleted_positions.get(curr_frame_idx, set())
            ):
                if curr_frame_idx != live_track_last_frame:
                    try:
                        if hasattr(live_tracker, "update_from_correction"):
                            live_tracker.update_from_correction(
                                curr_frame_img,
                                (float(pt[0]), float(pt[1])),
                                curr_frame_idx,
                                record_sample=False,
                            )
                        else:
                            live_tracker.add_anchor(
                                curr_frame_img,
                                (float(pt[0]), float(pt[1])),
                                curr_frame_idx,
                                record_sample=False,
                            )
                            live_tracker.retrain_online_model()
                            live_tracker.set_reference(
                                curr_frame_img,
                                (float(pt[0]), float(pt[1])),
                                reset_online=False,
                                record_sample=False,
                            )
                        live_track_last_frame = curr_frame_idx
                        track_ai_lost_streak = 0
                    except Exception:
                        pass
                return

        # Advance forward from previous tracked position (dynamic gap based on playback speed)
        max_allowed_gap = max(15, int(playback_speed) * 2 + 2)
        if (
            0 < (curr_frame_idx - live_track_last_frame) <= max_allowed_gap
            and live_track_last_frame >= 0
        ):
            prev_pt = None
            if live_track_last_frame in coordinates and target_m < len(
                coordinates[live_track_last_frame]
            ):
                coord = coordinates[live_track_last_frame][target_m]
                if coord is not None and coord[0] is not None and coord[1] is not None:
                    prev_pt = (float(coord[0]), float(coord[1]))

            if prev_pt is not None:
                try:
                    res = live_tracker.track_frame(curr_frame_img, prev_pt)
                    accepted = getattr(res, "accepted", True)
                    if accepted and live_track_protected_frames:
                        # Trajectory plausibility vs. a manually-measured frame
                        # ahead: reject a candidate that strays far off the
                        # straight-line path toward known ground truth instead
                        # of letting it run to a lateral false match through
                        # the unmeasured gap leading up to it.
                        lookahead_limit = curr_frame_idx + 60
                        anchor_ahead = min(
                            (
                                f
                                for f in live_track_protected_frames
                                if curr_frame_idx < f <= lookahead_limit
                            ),
                            default=None,
                        )
                        if anchor_ahead is not None:
                            pts_ahead = coordinates.get(anchor_ahead, [])
                            if (
                                target_m < len(pts_ahead)
                                and pts_ahead[target_m][0] is not None
                                and pts_ahead[target_m][1] is not None
                                and target_m not in deleted_positions.get(anchor_ahead, set())
                            ):
                                ax, ay = (
                                    float(pts_ahead[target_m][0]),
                                    float(pts_ahead[target_m][1]),
                                )
                                span = anchor_ahead - live_track_last_frame
                                frac = (
                                    (curr_frame_idx - live_track_last_frame) / span
                                    if span > 0
                                    else 1.0
                                )
                                exp_x = prev_pt[0] + (ax - prev_pt[0]) * frac
                                exp_y = prev_pt[1] + (ay - prev_pt[1]) * frac
                                dev = (
                                    (res.location[0] - exp_x) ** 2 + (res.location[1] - exp_y) ** 2
                                ) ** 0.5
                                search_w = getattr(
                                    getattr(live_tracker, "params", None),
                                    "search_window",
                                    (140, 140),
                                )
                                max_dev = max(search_w) * 0.9
                                if dev > max_dev:
                                    accepted = False
                    if not accepted:
                        track_ai_lost_streak += 1
                        if track_ai_lost_streak == 8:
                            save_message_text = "AI Track lost — click marker to re-anchor"
                            showing_save_message = True
                            save_message_timer = 120
                        # Brief-occlusion ride-through: ai_tracker.py flags a rejected
                        # candidate as kf_fallback only when a short, low-uncertainty
                        # Kalman prediction is trustworthy (see _occlusion_fallback_location).
                        # Write that predicted point so the marker keeps moving plausibly
                        # through the occlusion instead of leaving a gap -- template
                        # blending stays untouched since template_updated is always False
                        # on this path.
                        if not getattr(res, "kf_fallback", False):
                            return
                        if curr_frame_idx not in coordinates:
                            coordinates[curr_frame_idx] = []
                        while len(coordinates[curr_frame_idx]) <= target_m:
                            coordinates[curr_frame_idx].append((None, None))
                        coordinates[curr_frame_idx][target_m] = (
                            float(res.location[0]),
                            float(res.location[1]),
                        )
                        if (
                            curr_frame_idx in deleted_positions
                            and target_m in deleted_positions[curr_frame_idx]
                        ):
                            deleted_positions[curr_frame_idx].remove(target_m)
                        live_track_last_frame = curr_frame_idx
                        return
                    track_ai_lost_streak = 0
                    if curr_frame_idx not in coordinates:
                        coordinates[curr_frame_idx] = []
                    while len(coordinates[curr_frame_idx]) <= target_m:
                        coordinates[curr_frame_idx].append((None, None))
                    coordinates[curr_frame_idx][target_m] = (
                        float(res.location[0]),
                        float(res.location[1]),
                    )
                    if (
                        curr_frame_idx in deleted_positions
                        and target_m in deleted_positions[curr_frame_idx]
                    ):
                        deleted_positions[curr_frame_idx].remove(target_m)
                    live_track_last_frame = curr_frame_idx
                    live_tracker._error_reported = False
                except Exception as ex_tr:
                    if not getattr(live_tracker, "_error_reported", False):
                        print(
                            f">> AI Track live tracking notice at frame {curr_frame_idx + 1}: {ex_tr}"
                        )
                        live_tracker._error_reported = True

    def _apply_template_mode(mode: str) -> None:
        """Apply Template Marker Mode. May reshape slot count; clears pitch guide unless FIFA."""
        nonlocal template_mode, template_keypoint_names, template_connections
        nonlocal pitch_guide_fifa_mode, fifa_fixed_keypoints, fifa_start_keypoint, fifa_index_base
        nonlocal current_label, coordinates, deleted_positions, selected_marker_idx
        nonlocal pitch_guide_points, pitch_guide_source, pitch_guide_mode
        nonlocal one_line_mode
        nonlocal _TEMPLATE_LABELS
        nonlocal freekiki_session, freekiki_api

        if not isinstance(coordinates, dict):
            coordinates = {i: [] for i in range(total_frames)}

        mode = mode.strip().lower()
        if freekiki_session is not None and mode != "freekiki":
            raise ValueError("Save and close the FreeKiki session before changing template")
        _TEMPLATE_LABELS = skeleton_catalog.template_labels()
        known = set(_TEMPLATE_LABELS) | set(skeleton_catalog.SPECIAL_TEMPLATE_IDS) | {"freekiki"}
        if mode not in known:
            mode = "free"
        if mode not in ("free", "fifa", "freekiki"):
            candidate = skeleton_catalog.get_template(mode)
            target_n = (
                int(candidate.num_keypoints)
                if candidate is not None
                else 33
                if mode == "mediapipe"
                else 17
                if mode == "yolo"
                else None
            )
            if target_n is not None and any(
                any(p is not None and p != (None, None) for p in row[target_n:])
                for row in coordinates.values()
            ):
                raise ValueError(f"Template has {target_n} slots; existing markers would be lost")

        # Back up before destructive reshape.
        make_backup()

        if mode == "freekiki":
            if any(
                any(p is not None and p != (None, None) for p in row[49:])
                for row in coordinates.values()
            ):
                raise ValueError("Existing markers beyond slot 48; save or clear them first")
            if freekiki_api is None:
                try:
                    from . import freekiki as freekiki_api
                except ImportError:
                    import freekiki as freekiki_api  # ty: ignore[unresolved-import]
            names, flips = freekiki_api.load_schema()
            pts, src = _load_pitch_guide_points(prefer_fifa_dataset=False)
            if (
                [p["point_number"] for p in pts] != list(range(49))
                or [p["point_name"] for p in pts] != names
                or (freekiki_session is not None and freekiki_session["flip_idx"] != flips)
            ):
                raise ValueError("Kiki49 guide/schema mismatch")
            if freekiki_session is None:
                freekiki_session = freekiki_api.new_review_session(
                    video_path, original_width, original_height, fps
                )
            template_mode = "freekiki"
            template_keypoint_names = names
            template_connections = frozenset(freekiki_api.load_bones())
            pitch_guide_points, pitch_guide_source = pts, src
            pitch_guide_fifa_mode = pitch_guide_mode = True
            fifa_fixed_keypoints = 49
            fifa_start_keypoint = fifa_index_base = 0
            current_label = "football_pitch"
            one_line_mode = False
            for fi, row in coordinates.items():
                coordinates[fi] = list(row[:49]) + [(None, None)] * max(0, 49 - len(row))
            selected_marker_idx = 0
            return

        if mode == "free":
            template_mode = "free"
            template_keypoint_names = None
            template_connections = None
            _quick_fifa_preset_disable()
            return

        if mode == "fifa":
            template_mode = "fifa"
            template_keypoint_names = None  # names come from pitch guide dataset CSV
            template_connections = None
            _quick_fifa_preset_enable()
            return

        # Fixed slots without pitch guide — catalog pose/hand preset.
        one_line_mode = False
        pitch_guide_fifa_mode = False
        pitch_guide_mode = False
        pitch_guide_points = []
        pitch_guide_source = ""
        fifa_start_keypoint = 0
        fifa_index_base = 0
        current_label = "person"

        spec = skeleton_catalog.get_template(mode)
        if spec is None:
            # Fallback for mediapipe/yolo if JSON missing on disk.
            if mode == "mediapipe":
                names = list(_MEDIAPIPE_33)
                conns: frozenset[tuple[int, int]] = POSE_CONNECTIONS
            elif mode == "yolo":
                names = list(_YOLO_COCO_17)
                conns = COCO17_CONNECTIONS
            else:
                template_mode = "free"
                template_keypoint_names = None
                template_connections = None
                return
            template_mode = mode
            template_keypoint_names = names
            template_connections = conns
            fifa_fixed_keypoints = len(names)
        else:
            template_mode = spec.id
            template_keypoint_names = list(spec.keypoints)
            template_connections = frozenset(spec.connections)
            fifa_fixed_keypoints = int(spec.num_keypoints)

        n = max(1, int(fifa_fixed_keypoints))
        if any(
            any(p is not None and p != (None, None) for p in row[n:])
            for row in coordinates.values()
        ):
            raise ValueError(f"Template has {n} slots; existing markers would be lost")
        new_coords: dict[int, list[tuple[Any, Any]]] = {}
        for i in range(total_frames):
            old = list(coordinates.get(i, []))
            if len(old) < n:
                old.extend([(None, None)] * (n - len(old)))
            else:
                old = old[:n]
            new_coords[i] = old
        coordinates = new_coords
        deleted_positions = {
            fi: {idx for idx in deleted_positions.get(fi, set()) if idx < n}
            for fi in range(total_frames)
        }
        selected_marker_idx = 0

    def _ask_template_mode() -> str | None:
        """Open column dialog to pick Free / Soccer-Kiki / FreeKiki / pose presets (K = Kick)."""
        answer = show_input_dialog(
            skeleton_catalog.format_template_dialog_prompt() + "\n" + KICK_LOAD_LINE, "0"
        )
        if answer is not None and str(answer).strip().lower() in ("k", "kick"):
            return KICK_LOAD_ID
        return skeleton_catalog.resolve_dialog_choice(answer)

    def _cycle_template_mode() -> str | None:
        """Open the Tpl picker dialog and apply. Returns chosen id, or None if cancelled."""
        nonlocal save_message_text, showing_save_message, save_message_timer
        chosen = _ask_template_mode()
        if chosen is None:
            return None
        if chosen == skeleton_catalog.FREEKIKI_LOAD_ID:
            save_message_text = _freekiki_load()
            showing_save_message = True
            save_message_timer = 240
            return "error"  # message already set; callers keep it
        if chosen == KICK_LOAD_ID:
            save_message_text = _kick_load()
            showing_save_message = True
            save_message_timer = 240
            return "error"  # message already set; callers keep it
        try:
            _apply_template_mode(chosen)
        except ValueError as exc:
            save_message_text = str(exc)
            showing_save_message = True
            save_message_timer = 180
            return "error"
        return chosen

    def draw_controls():
        """
        Draw the control area on a separate surface.
        The frame slider is drawn across the bottom; above it a thin **marker timeline**,
        colored per the currently SELECTED marker slot: green = frames where the selected
        marker has a coordinate, blue = frames where a DIFFERENT marker slot has one (so a
        second/third tracked marker never stays invisible behind the first slot's green
        fill), gold line = current frame. Switching marker (TAB) recolors the strip for the
        newly selected slot. The strip is clickable / draggable to jump frames (snaps to
        markers inside the column when possible). Green ``M<n>:X · other:Y · click strip``
        count sits in the **top-right** of the control panel (not on the bottom info row).
        Top button row includes **Template** (``Tpl:`` opens skeleton picker dialog;
        press ``K`` for Soccer-Kiki TOML when that mode is active, else same picker),
        **Mode** (Mark / Sequential / 1-line), **Persist**, **Auto**, **ClickPass**,
        **Labeling**, **Guide** (field or skeleton overlay).
        """

        def _template_button_caption() -> str:
            return template_button_caption(template_mode, _TEMPLATE_LABELS)

        def _marker_mode_button_caption() -> str:
            if one_line_mode:
                return "Mode: 1-line"
            if sequential_mode:
                return "Mode: Seq"
            return "Mode: Mark"

        def _modes_summary_text() -> str:
            core = "Label" if labeling_mode else ("1-line" if one_line_mode else "Markers")
            parts: list[str] = [
                "INSERT" if editor_mode == "insert" else "VISUAL",
                core,
            ]
            if sequential_mode:
                parts.append("Seq")
            if track_ai_active:
                parts.append(f"TrackAI[{track_ai_shape[:3].capitalize()}]")
            if pitch_guide_mode:
                parts.append("Guide")
                parts.append("map" if pitch_guide_show_reference else "map-off")
            if pitch_guide_fifa_mode:
                parts.append("FIFA-slots")
            elif template_mode != "free" and fifa_fixed_keypoints:
                parts.append(f"Tpl:{template_mode}:{int(fifa_fixed_keypoints)}")
            if persistence_enabled:
                parts.append(f"Persist×{persistence_frames}")
            if auto_marking_mode:
                parts.append("MousePlay")
            if click_pass_mode:
                parts.append("ClickPass")
            return " · ".join(parts)

        control_surface_height = control_panel_height
        control_surface = pygame.Surface((window_width, control_surface_height))
        control_surface.fill((30, 30, 30))
        # Use Verdana for better legibility (l vs I)
        font = pygame.font.SysFont("verdana", 12)

        # Draw slider for frames along the bottom.
        slider_margin_left = 10
        slider_margin_right = 10
        slider_width = window_width - slider_margin_left - slider_margin_right
        slider_height = 10
        scrub_bottom_pad = 5
        slider_y = control_surface_height - slider_height - scrub_bottom_pad
        # Guard against zero total_frames to avoid division by zero for short/merged videos
        denom_frames = total_frames if total_frames and total_frames > 0 else 1

        # Marker timeline geometry (drawn after text bands so labels never overlap strip)
        heat_h = 8
        heat_gap_above_slider = 6
        heat_y = slider_y - heat_h - heat_gap_above_slider
        mf_timeline = sorted_frames_with_visible_markers(
            coordinates=coordinates,
            deleted_positions=deleted_positions,
            one_line_mode=one_line_mode,
            one_line_markers=one_line_markers,
            deleted_markers=deleted_markers,
            total_frames=total_frames,
        )
        # Per-marker view: isolate the SELECTED marker slot's own coverage so a second
        # (or third, ...) marker slot doesn't stay invisible behind the first slot's
        # green fill. `mf_other` (any marker minus selected) gets its own dimmer color
        # below so other markers' progress is still visible, just visually secondary.
        if not one_line_mode and selected_marker_idx >= 0:
            mf_selected = frames_with_marker_index(
                coordinates=coordinates,
                deleted_positions=deleted_positions,
                marker_idx=selected_marker_idx,
                total_frames=total_frames,
            )
        else:
            mf_selected = mf_timeline
        mf_selected_set = set(mf_selected)
        mf_other = [f for f in mf_timeline if f not in mf_selected_set]

        # --- Status surfaces (layout stacked upward from heat strip) ---
        display_total = (
            total_frames if total_frames and total_frames > 0 else max(1, frame_count + 1)
        )
        time_seconds = (frame_count / fps) if fps and fps > 0 else 0.0
        time_total = (display_total / fps) if fps and fps > 0 else 0.0
        _publish_scout_clock()
        frame_info = font.render(
            f"Frame: {frame_count + 1}/{display_total} ({time_seconds:.6f}s/{time_total:.6f}s)",
            True,
            (255, 255, 255),
        )

        if one_line_mode:
            total_markers = 0
        else:
            if template_mode != "free" and fifa_fixed_keypoints:
                total_markers = max(1, int(fifa_fixed_keypoints))
            else:
                total_markers = 0 if coordinates is None else len(coordinates[frame_count])

        marker_info = None
        if ref3d_mode:
            _r3_next = _ref3d_next_index()
            _r3_n = len(_ref3d_pixels())
            if _r3_next < len(ref3d_points):
                _r3_p = ref3d_points[_r3_next]
                _r3_txt = (
                    f"click = p{_r3_next} {_r3_p.label} ({_r3_p.x:g}, {_r3_p.y:g}, {_r3_p.z:g})"
                )
            else:
                _r3_txt = "all points clicked - Save writes .ref3d + .dlt3d"
            marker_info = font.render(
                f"REF3D {_r3_n}/{len(ref3d_points)} · {_r3_txt}", True, (255, 200, 60)
            )
        elif one_line_mode:
            # 1-line: how many points the row has and what the next clicks do.
            _ol_n = len(one_line_live_indices(one_line_markers, deleted_markers))
            if selected_marker_idx in one_line_live_indices(one_line_markers, deleted_markers):
                _ol_next = f"p{selected_marker_idx} selected: click re-places, right-click removes"
            elif 0 <= selected_marker_idx < len(one_line_markers):
                _ol_next = f"p{selected_marker_idx} is empty: click places it"
            else:
                _ol_next = f"click = p{len(one_line_markers)}"
                if _ol_n:
                    _ol_next += ", right-click removes last"
            marker_info = font.render(
                f"1-line: {_ol_n} pts · {_ol_next}",
                True,
                (255, 200, 60) if selected_marker_idx >= 0 else (255, 255, 255),
            )
        elif total_markers > 0:
            if template_mode != "free" and selected_marker_idx >= 0:
                marker_idx = int(fifa_start_keypoint) + selected_marker_idx + int(fifa_index_base)
                marker_total_display = (
                    int(fifa_start_keypoint) + max(0, int(total_markers) - 1) + int(fifa_index_base)
                )
            else:
                marker_idx = selected_marker_idx if selected_marker_idx >= 0 else 0
                marker_total_display = max(0, total_markers - 1)
            marker_info = font.render(
                f"Marker: {marker_idx}/{marker_total_display}"
                + (" [LOCKED]" if marker_selection_locked else ""),
                True,
                (255, 200, 60) if marker_selection_locked else (255, 255, 255),
            )

        if not one_line_mode and selected_marker_idx >= 0 and len(mf_other) > 0:
            marked_cnt_label = (
                f"M{selected_marker_idx}:{len(mf_selected)} · other:{len(mf_other)}"
                " · click strip · Shift+Left/Right"
            )
        else:
            marked_cnt_label = f"Marked:{len(mf_timeline)} · click strip · Shift+Left/Right"
        marked_cnt_txt = font.render(
            marked_cnt_label,
            True,
            (150, 210, 165),
        )
        speed_text = font.render(f"Speed: {playback_speed}X", True, (255, 255, 255))

        tracking_info = None
        if csv_loaded:
            tracking_info = font.render(
                f"Tracking: {len(tracking_data)} frames", True, (150, 255, 150)
            )

        template_cfg_surface = None
        if template_mode != "free" and fifa_fixed_keypoints is not None:
            _nkp = fifa_fixed_keypoints
            _tpl = _TEMPLATE_LABELS.get(template_mode, template_mode)
            template_cfg_surface = font.render(
                f"Tpl: {_tpl} N={_nkp} start={fifa_start_keypoint} base={fifa_index_base}",
                True,
                (120, 220, 255),
            )

        button_height = 20
        cluster_y_top = 4
        cluster_row_gap = 6
        cluster_y_bottom = cluster_y_top + button_height + cluster_row_gap
        buttons_band_bottom_y = cluster_y_bottom + button_height

        pad_heat_primary = 14
        meta_gap = 7
        go_kp_h = 18
        primary_row_h = max(frame_info.get_height(), go_kp_h)
        meta_heights = [speed_text.get_height()]
        if tracking_info is not None:
            meta_heights.append(tracking_info.get_height())
        if template_cfg_surface is not None:
            meta_heights.append(template_cfg_surface.get_height())
        meta_row_h = max(meta_heights)

        info_row_y = heat_y - pad_heat_primary - primary_row_h
        meta_row_y = info_row_y - meta_gap - meta_row_h
        min_meta_y = buttons_band_bottom_y + 6
        if meta_row_y < min_meta_y:
            delta = min_meta_y - meta_row_y
            meta_row_y = min_meta_y
            info_row_y += delta

        info_x = slider_margin_left
        control_surface.blit(frame_info, (info_x, info_row_y))
        info_x += frame_info.get_width() + 25
        if hover_pixel_xy is not None:
            _px, _py = hover_pixel_xy
            if (
                measure_mode or calib_mode or kick_run_data is not None
            ) and quickmeasure_session is not None:
                _hover_label = quickmeasure.format_hover_coords(
                    quickmeasure_session, _px, _py, frame=frame_count
                )
            else:
                _hover_label = f"Pix: ({int(round(_px))}, {int(round(_py))})"
            mouse_pix_txt = font.render(_hover_label, True, (165, 215, 255))
        else:
            mouse_pix_txt = font.render("Pix: —", True, (110, 110, 110))
        control_surface.blit(mouse_pix_txt, (info_x, info_row_y))
        info_x += mouse_pix_txt.get_width() + 25
        if marker_info is not None:
            control_surface.blit(marker_info, (info_x, info_row_y))
            info_x += marker_info.get_width() + 25

        goto_marker_button_rect = pygame.Rect(
            info_x,
            info_row_y + (primary_row_h - go_kp_h) // 2,
            64,
            go_kp_h,
        )
        pygame.draw.rect(control_surface, (90, 90, 120), goto_marker_button_rect)
        goto_text = font.render("Go KP", True, (255, 255, 255))
        control_surface.blit(goto_text, goto_text.get_rect(center=goto_marker_button_rect.center))
        info_x += goto_marker_button_rect.width + 10

        # Lock / pin selected marker (B key) — HIGH VISIBILITY control
        lock_btn_h = max(go_kp_h + 4, 22)
        if marker_selection_locked:
            lock_label = f"LOCKED M{selected_marker_idx} (B)"
            lock_btn_w = max(118, font.size(lock_label)[0] + 16)
            lock_bg = (255, 150, 0)
            lock_border = (255, 255, 255)
        else:
            lock_label = "Lock (B)"
            lock_btn_w = max(78, font.size(lock_label)[0] + 16)
            lock_bg = (30, 120, 210)
            lock_border = (120, 200, 255)
        lock_marker_button_rect = pygame.Rect(
            info_x,
            info_row_y + (primary_row_h - lock_btn_h) // 2,
            lock_btn_w,
            lock_btn_h,
        )
        pygame.draw.rect(control_surface, lock_bg, lock_marker_button_rect, border_radius=3)
        pygame.draw.rect(control_surface, lock_border, lock_marker_button_rect, 2, border_radius=3)
        lock_text = font.render(lock_label, True, (255, 255, 255))
        control_surface.blit(lock_text, lock_text.get_rect(center=lock_marker_button_rect.center))
        info_x += lock_marker_button_rect.width + 10

        delete_range_button_rect = pygame.Rect(
            info_x,
            info_row_y + (primary_row_h - go_kp_h) // 2,
            82,
            go_kp_h,
        )
        pygame.draw.rect(control_surface, (145, 65, 65), delete_range_button_rect)
        delete_range_text = font.render("Del Range", True, (255, 255, 255))
        control_surface.blit(
            delete_range_text, delete_range_text.get_rect(center=delete_range_button_rect.center)
        )
        info_x += delete_range_button_rect.width + 10

        # Gap Fill — Kalman/RTS or linear fill of interior marker gaps
        gap_fill_button_rect = pygame.Rect(
            info_x,
            info_row_y + (primary_row_h - go_kp_h) // 2,
            78,
            go_kp_h,
        )
        pygame.draw.rect(control_surface, (50, 130, 90), gap_fill_button_rect)
        gap_fill_text = font.render("Gap Fill", True, (255, 255, 255))
        control_surface.blit(
            gap_fill_text, gap_fill_text.get_rect(center=gap_fill_button_rect.center)
        )
        info_x += gap_fill_button_rect.width + 10

        swap_range_button_rect = pygame.Rect(
            info_x,
            info_row_y + (primary_row_h - go_kp_h) // 2,
            92,
            go_kp_h,
        )
        pygame.draw.rect(control_surface, (70, 105, 155), swap_range_button_rect)
        swap_range_text = font.render("Swap Range", True, (255, 255, 255))
        control_surface.blit(
            swap_range_text, swap_range_text.get_rect(center=swap_range_button_rect.center)
        )
        info_x += swap_range_button_rect.width + 10

        # Geo Homog — standalone planar homography tracker (vaila/planar_geometry_tracker.py)
        geom_tracker_button_rect = pygame.Rect(
            info_x,
            info_row_y + (primary_row_h - go_kp_h) // 2,
            88,
            go_kp_h,
        )
        pygame.draw.rect(control_surface, (35, 125, 160), geom_tracker_button_rect)
        geom_tracker_text = font.render("Geo Homog", True, (255, 255, 255))
        control_surface.blit(
            geom_tracker_text, geom_tracker_text.get_rect(center=geom_tracker_button_rect.center)
        )
        info_x += geom_tracker_button_rect.width + 10

        if auto_marking_mode:
            mouse_play_indicator = font.render("MOUSE-PLAY ON", True, (255, 255, 0))
            control_surface.blit(mouse_play_indicator, (info_x, info_row_y))
            info_x += mouse_play_indicator.get_width() + 25

        _global_info_x = info_x

        mx_meta = slider_margin_left
        if template_cfg_surface is not None:
            dy_f = meta_row_y + (meta_row_h - template_cfg_surface.get_height()) // 2
            control_surface.blit(template_cfg_surface, (mx_meta, dy_f))
            mx_meta += template_cfg_surface.get_width() + 14
        if tracking_info is not None:
            dy_t = meta_row_y + (meta_row_h - tracking_info.get_height()) // 2
            control_surface.blit(tracking_info, (mx_meta, dy_t))
            mx_meta += tracking_info.get_width() + 14
        modes_font = pygame.font.SysFont("verdana", 11)
        speed_right_x = window_width - speed_text.get_width() - slider_margin_right
        max_modes_w = max(72, speed_right_x - mx_meta - 20)
        modes_line = "Mode: " + _modes_summary_text()
        while len(modes_line) > 14 and modes_font.size(modes_line)[0] > max_modes_w:
            modes_line = modes_line[:-4].rstrip(" ·") + "…"
        modes_surface = modes_font.render(modes_line, True, (228, 218, 130))
        dy_m = meta_row_y + (meta_row_h - modes_surface.get_height()) // 2
        control_surface.blit(modes_surface, (mx_meta, dy_m))
        dy_s = meta_row_y + (meta_row_h - speed_text.get_height()) // 2
        control_surface.blit(
            speed_text,
            (window_width - speed_text.get_width() - slider_margin_right, dy_s),
        )

        # Timeline strip + scrub slider (after labels so geometry stays clear)
        pygame.draw.rect(
            control_surface,
            (38, 38, 38),
            (slider_margin_left, heat_y, slider_width, heat_h),
        )
        if mf_timeline and slider_width > 0:
            for px in range(slider_width):
                f0, f1 = scrub_column_frame_range(px, slider_width, denom_frames)
                lo_sel = bisect.bisect_left(mf_selected, f0)
                selected_here = lo_sel < len(mf_selected) and mf_selected[lo_sel] < f1
                if selected_here:
                    # Selected marker slot present at this frame column.
                    col = (35, 175, 115)
                else:
                    lo_oth = bisect.bisect_left(mf_other, f0)
                    other_here = lo_oth < len(mf_other) and mf_other[lo_oth] < f1
                    # A different marker slot is present here -- still visible, but
                    # visually secondary so it never masquerades as the selected one.
                    col = (70, 110, 165) if other_here else (58, 58, 58)
                pygame.draw.line(
                    control_surface,
                    col,
                    (slider_margin_left + px, heat_y),
                    (slider_margin_left + px, heat_y + heat_h - 1),
                )
        cur_strip_x = slider_margin_left + scrub_x_from_frame(
            frame_count, slider_width, denom_frames
        )
        pygame.draw.line(
            control_surface,
            (255, 220, 70),
            (cur_strip_x, heat_y),
            (cur_strip_x, heat_y + heat_h - 1),
            2,
        )

        pygame.draw.rect(
            control_surface,
            (60, 60, 60),
            (slider_margin_left, slider_y, slider_width, slider_height),
        )
        slider_pos = slider_margin_left + scrub_x_from_frame(
            frame_count, slider_width, denom_frames
        )
        pygame.draw.circle(
            control_surface,
            (255, 255, 255),
            (slider_pos, slider_y + slider_height // 2),
            8,
        )

        # Draw button cluster in the control panel with responsive sizing and balanced rows.
        is_compact = window_width < 960
        button_gap = 4 if is_compact else 6
        button_height = 20
        cluster_y_top = 4
        cluster_row_gap = 6
        cluster_y_bottom = cluster_y_top + button_height + cluster_row_gap
        buttons_band_bottom_y = cluster_y_bottom + button_height

        button_width = 44 if is_compact else 50
        template_button_width = 135 if is_compact else 155  # Tpl: catalog short labels
        marker_mode_button_width = 95 if is_compact else 108  # Mode: Mark / Seq / 1-line
        persist_button_width = 54 if is_compact else 62
        mouse_play_button_width = 50 if is_compact else 70
        click_pass_button_width = 58 if is_compact else 66
        labeling_button_width = 58 if is_compact else 66
        calib_button_width = 48 if is_compact else 54  # CALIB — Shift+Q
        ref3d_button_width = 46 if is_compact else 54  # REF3D builder — Shift+R
        measure_button_width = 50 if is_compact else 58  # MEASURE — hotkey Q
        measure_overlay_toggle_size = 10 if is_compact else 12
        measure_clear_button_width = 36 if is_compact else 44  # Clear measure feedback
        fps_button_width = 72 if is_compact else 80  # Manual video frequency (same as hotkey I)
        guide_button_width = 56 if is_compact else 66  # Guide button (field / skeleton overlay)
        guide_toggle_size = 10 if is_compact else 12
        help_button_width = 44 if is_compact else 48
        help_web_button_width = 22 if is_compact else 26  # Width for '?' button

        tracking_csv_button_width = 92 if is_compact else 108
        show_tracking_indicator_size = 10 if is_compact else 12
        bbox_coords_button_width = 88 if is_compact else 100
        track_rts_button_width = 96 if is_compact else 112
        # Deep option: checkbox + label glued to the right of AI Track (not a standalone button).
        track_deep_check_size = 12 if is_compact else 14
        track_deep_label_w = 30 if is_compact else 36
        track_deep_group_width = track_deep_check_size + 4 + track_deep_label_w
        track_net_button_width = 30 if is_compact else 34  # Net: AI Track network window
        track_shape_button_width = 44 if is_compact else 52
        track_cfg_button_width = 30 if is_compact else 36
        track_weights_button_width = 44 if is_compact else 52  # Model (.pt/.pth selector)
        editor_mode_button_width = 58 if is_compact else 70  # VISUAL / INSERT
        restore_button_width = 54 if is_compact else 62
        dataset_button_width = 52 if is_compact else 58
        rename_markers_button_width = 58 if is_compact else 66
        # Open another video (F8). With 1-line points to carry it reads "Add video".
        open_media_carries = one_line_mode and bool(
            one_line_live_indices(one_line_markers, deleted_markers)
        )
        if open_media_carries:
            open_media_label = "Add" if is_compact else "Add video"
            open_media_button_width = 40 if is_compact else 78
        else:
            open_media_label = "Open"
            open_media_button_width = 40 if is_compact else 50
        kick_button_width = 58 if is_compact else 66  # Kick SAM: open a kick_analysis folder
        _top_btn_font = pygame.font.SysFont("verdana", 10 if is_compact else 11)
        # Spd (speed unit): as wide as the longest of its 3 labels, so a click never moves the row.
        speed_unit_button_width = (
            max(
                _top_btn_font.size(quickmeasure.speed_unit_button_label(u, compact=is_compact))[0]
                for u in quickmeasure.SPEED_UNIT_CYCLE
            )
            + 14
        )

        # Top row: VISUAL/INSERT + Template + annotation modes + Help
        total_top_width = (
            editor_mode_button_width
            + template_button_width
            + marker_mode_button_width
            + persist_button_width
            + mouse_play_button_width
            + click_pass_button_width
            + labeling_button_width
            + calib_button_width
            + ref3d_button_width
            + measure_button_width
            + 4
            + measure_overlay_toggle_size
            + measure_clear_button_width
            + fps_button_width
            + speed_unit_button_width
            + guide_button_width
            + 4
            + guide_toggle_size
            + help_button_width
            + help_web_button_width
            + (button_gap * 15)
        )

        # Bottom row: Tracking, Model Weights, File I/O (Load/Save/Restore/Dataset)
        total_bottom_width = (
            tracking_csv_button_width
            + 4
            + show_tracking_indicator_size
            + button_gap
            + bbox_coords_button_width
            + button_gap
            + track_rts_button_width
            + 4
            + track_deep_group_width
            + 4
            + track_net_button_width
            + button_gap
            + track_shape_button_width
            + button_gap
            + track_cfg_button_width
            + button_gap
            + track_weights_button_width
            + button_gap
            + open_media_button_width  # Open / Add video (F8)
            + button_gap
            + kick_button_width  # Kick SAM (kick_analysis folder)
            + button_gap
            + button_width  # Load
            + button_gap
            + button_width  # Save (Unified Save & Export Hub)
            + button_gap
            + restore_button_width
            + button_gap
            + dataset_button_width
            + button_gap
            + rename_markers_button_width
        )

        # Center both command rows horizontally (clamp to left margin if row is wider than window).
        row_start_top = max(10, (window_width - total_top_width) // 2)
        row_start_bottom = max(10, (window_width - total_bottom_width) // 2)

        # Helper to advance x position
        current_x = row_start_top

        # 1. Editor mode: VISUAL (safe) ↔ INSERT (edit) — Ctrl+I; left of Tpl.
        editor_mode_button_rect = pygame.Rect(
            current_x,
            cluster_y_top,
            editor_mode_button_width,
            button_height,
        )
        current_x += editor_mode_button_width + button_gap
        if editor_mode == "insert":
            _edit_color = (35, 145, 75)
            _edit_cap = "INSERT"
        else:
            _edit_color = (180, 120, 40)
            _edit_cap = "VISUAL"
        pygame.draw.rect(control_surface, _edit_color, editor_mode_button_rect)
        _edit_txt = _top_btn_font.render(_edit_cap, True, (255, 255, 255))
        control_surface.blit(_edit_txt, _edit_txt.get_rect(center=editor_mode_button_rect.center))

        # 2. Template Marker Mode: left-click cycles templates; press K for TOML when FIFA.
        template_button_rect = pygame.Rect(
            current_x,
            cluster_y_top,
            template_button_width,
            button_height,
        )
        current_x += template_button_width + button_gap

        _tpl_color = (45, 95, 195) if template_mode != "free" else (95, 95, 115)
        pygame.draw.rect(control_surface, _tpl_color, template_button_rect)
        _tpl_cap = _template_button_caption()
        while len(_tpl_cap) > 4 and _top_btn_font.size(_tpl_cap)[0] > template_button_width - 8:
            _tpl_cap = _tpl_cap[:-2].rstrip("·") + "…"
        _tpl_txt = _top_btn_font.render(_tpl_cap, True, (255, 255, 255))
        control_surface.blit(_tpl_txt, _tpl_txt.get_rect(center=template_button_rect.center))

        # 3. Marker mode: Markers → Sequential → 1-line.
        marker_mode_button_rect = pygame.Rect(
            current_x,
            cluster_y_top,
            marker_mode_button_width,
            button_height,
        )
        current_x += marker_mode_button_width + button_gap

        if one_line_mode:
            _place_color = (150, 50, 50)
        elif sequential_mode:
            _place_color = (50, 130, 50)
        else:
            _place_color = (95, 95, 115)
        pygame.draw.rect(control_surface, _place_color, marker_mode_button_rect)
        _place_cap = _marker_mode_button_caption()
        while (
            len(_place_cap) > 4 and _top_btn_font.size(_place_cap)[0] > marker_mode_button_width - 8
        ):
            _place_cap = _place_cap[:-2].rstrip("·") + "…"
        _place_txt = _top_btn_font.render(_place_cap, True, (255, 255, 255))
        control_surface.blit(_place_txt, _place_txt.get_rect(center=marker_mode_button_rect.center))

        # 3. "Persist" mode toggle button.
        persist_button_rect = pygame.Rect(
            current_x,
            cluster_y_top,
            persist_button_width,
            button_height,
        )
        current_x += persist_button_width + button_gap

        persist_color = (50, 150, 50) if persistence_enabled else (100, 100, 100)
        pygame.draw.rect(control_surface, persist_color, persist_button_rect)
        persist_label = (
            "Persist" if is_compact else ("Persist ON" if persistence_enabled else "Persist")
        )
        persist_text = _top_btn_font.render(persist_label, True, (255, 255, 255))
        control_surface.blit(persist_text, persist_text.get_rect(center=persist_button_rect.center))

        # 4. Mouse-Play tracking mode button (marks at mouse cursor during video playback)
        mouse_play_button_rect = pygame.Rect(
            current_x,
            cluster_y_top,
            mouse_play_button_width,
            button_height,
        )
        current_x += mouse_play_button_width + button_gap

        mouse_play_color = (150, 50, 150) if auto_marking_mode else (100, 100, 100)
        pygame.draw.rect(control_surface, mouse_play_color, mouse_play_button_rect)
        mouse_play_label = "MPlay" if is_compact else "MousePlay"
        mouse_play_text = _top_btn_font.render(mouse_play_label, True, (255, 255, 255))
        control_surface.blit(
            mouse_play_text, mouse_play_text.get_rect(center=mouse_play_button_rect.center)
        )

        # 5. ClickPass mode button
        click_pass_button_rect = pygame.Rect(
            current_x,
            cluster_y_top,
            click_pass_button_width,
            button_height,
        )
        current_x += click_pass_button_width + button_gap

        click_pass_color = (40, 110, 210) if click_pass_mode else (100, 100, 100)
        pygame.draw.rect(control_surface, click_pass_color, click_pass_button_rect)
        click_pass_label = "CPass" if is_compact else "ClickPass"
        click_pass_text = _top_btn_font.render(click_pass_label, True, (255, 255, 255))
        control_surface.blit(
            click_pass_text, click_pass_text.get_rect(center=click_pass_button_rect.center)
        )

        # 7. Labeling mode button
        labeling_button_rect = pygame.Rect(
            current_x,
            cluster_y_top,
            labeling_button_width,
            button_height,
        )
        current_x += labeling_button_width + button_gap

        labeling_color = (150, 50, 50) if labeling_mode else (100, 100, 100)
        pygame.draw.rect(control_surface, labeling_color, labeling_button_rect)
        labeling_label = "Label" if is_compact else "Labeling"
        labeling_text = _top_btn_font.render(labeling_label, True, (255, 255, 255))
        control_surface.blit(
            labeling_text, labeling_text.get_rect(center=labeling_button_rect.center)
        )

        # 7b. CALIB button (Shift+Q) then MEASURE button (Q)
        calib_button_rect = pygame.Rect(
            current_x,
            cluster_y_top,
            calib_button_width,
            button_height,
        )
        current_x += calib_button_width + button_gap
        calib_color = (40, 140, 160) if calib_mode else (100, 100, 100)
        pygame.draw.rect(control_surface, calib_color, calib_button_rect)
        calib_label = "Calib" if is_compact else "CALIB"
        calib_text = _top_btn_font.render(calib_label, True, (255, 255, 255))
        control_surface.blit(calib_text, calib_text.get_rect(center=calib_button_rect.center))

        ref3d_button_rect = pygame.Rect(current_x, cluster_y_top, ref3d_button_width, button_height)
        current_x += ref3d_button_width + button_gap
        pygame.draw.rect(
            control_surface, (190, 120, 30) if ref3d_mode else (100, 100, 100), ref3d_button_rect
        )
        ref3d_text = _top_btn_font.render("REF3D", True, (255, 255, 255))
        control_surface.blit(ref3d_text, ref3d_text.get_rect(center=ref3d_button_rect.center))

        measure_button_rect = pygame.Rect(
            current_x,
            cluster_y_top,
            measure_button_width,
            button_height,
        )
        measure_overlay_toggle_rect = pygame.Rect(
            measure_button_rect.right + 4,
            measure_button_rect.centery - measure_overlay_toggle_size // 2,
            measure_overlay_toggle_size,
            measure_overlay_toggle_size,
        )
        current_x += measure_button_width + 4 + measure_overlay_toggle_size + button_gap
        measure_color = (200, 90, 40) if measure_mode else (100, 100, 100)
        pygame.draw.rect(control_surface, measure_color, measure_button_rect)
        measure_label = "Meas" if is_compact else "MEASURE"
        measure_text = _top_btn_font.render(measure_label, True, (255, 255, 255))
        control_surface.blit(measure_text, measure_text.get_rect(center=measure_button_rect.center))
        if show_measure_overlay:
            pygame.draw.rect(control_surface, (0, 255, 0), measure_overlay_toggle_rect)
            pygame.draw.rect(control_surface, (255, 255, 255), measure_overlay_toggle_rect, 1)
        else:
            pygame.draw.rect(control_surface, (60, 60, 60), measure_overlay_toggle_rect)
            pygame.draw.rect(control_surface, (150, 150, 150), measure_overlay_toggle_rect, 1)

        measure_clear_button_rect = pygame.Rect(
            current_x,
            cluster_y_top,
            measure_clear_button_width,
            button_height,
        )
        current_x += measure_clear_button_width + button_gap
        _has_measure_feedback = (
            measure_mode
            and quickmeasure_session is not None
            and quickmeasure_session.has_measure_feedback()
        )
        clear_color = (160, 60, 60) if _has_measure_feedback else (80, 80, 80)
        pygame.draw.rect(control_surface, clear_color, measure_clear_button_rect)
        clear_label = "Clr" if is_compact else "Clear"
        clear_text = _top_btn_font.render(clear_label, True, (255, 255, 255))
        control_surface.blit(
            clear_text, clear_text.get_rect(center=measure_clear_button_rect.center)
        )

        # 7c. Manual FPS button (same dialog as hotkey I); caption shows current Hz.
        fps_button_rect = pygame.Rect(
            current_x,
            cluster_y_top,
            fps_button_width,
            button_height,
        )
        current_x += fps_button_width + button_gap
        pygame.draw.rect(control_surface, (45, 110, 155), fps_button_rect)
        fps_label = f"{fps:.3g}Hz" if is_compact else f"FPS {fps:.4g} Hz"
        fps_text = _top_btn_font.render(fps_label, True, (255, 255, 255))
        control_surface.blit(fps_text, fps_text.get_rect(center=fps_button_rect.center))

        # 7d. Speed unit button (Spd): m/s and km/h together -> m/s -> km/h; the Kick panel shares it.
        speed_unit_button_rect = pygame.Rect(
            current_x,
            cluster_y_top,
            speed_unit_button_width,
            button_height,
        )
        current_x += speed_unit_button_width + button_gap
        pygame.draw.rect(control_surface, (78, 84, 100), speed_unit_button_rect)
        speed_unit_text = _top_btn_font.render(
            quickmeasure.speed_unit_button_label(speed_display_unit, compact=is_compact),
            True,
            (235, 235, 240),
        )
        control_surface.blit(
            speed_unit_text, speed_unit_text.get_rect(center=speed_unit_button_rect.center)
        )

        # 8. Guide button + on/off toggle (tiny square).
        guide_button_rect = pygame.Rect(
            current_x,
            cluster_y_top,
            guide_button_width,
            button_height,
        )
        guide_toggle_rect = pygame.Rect(
            guide_button_rect.right + 4,
            guide_button_rect.centery - guide_toggle_size // 2,
            guide_toggle_size,
            guide_toggle_size,
        )
        current_x += guide_button_width + 4 + guide_toggle_size + button_gap

        _g_color = (180, 100, 20) if pitch_guide_mode else (100, 100, 100)
        pygame.draw.rect(control_surface, _g_color, guide_button_rect)
        _g_text = _top_btn_font.render("Guide", True, (255, 255, 255))
        control_surface.blit(_g_text, _g_text.get_rect(center=guide_button_rect.center))
        if pitch_guide_mode:
            pygame.draw.rect(control_surface, (0, 255, 0), guide_toggle_rect)
            pygame.draw.rect(control_surface, (255, 255, 255), guide_toggle_rect, 1)
        else:
            pygame.draw.rect(control_surface, (60, 60, 60), guide_toggle_rect)
            pygame.draw.rect(control_surface, (150, 150, 150), guide_toggle_rect, 1)

        # 8d. Help button (Moved to top row next to '?')
        help_button_rect = pygame.Rect(
            current_x,
            cluster_y_top,
            help_button_width,
            button_height,
        )
        current_x += help_button_width + button_gap
        pygame.draw.rect(control_surface, (90, 90, 105), help_button_rect)
        help_text = _top_btn_font.render("Help", True, (255, 255, 255))
        control_surface.blit(help_text, help_text.get_rect(center=help_button_rect.center))

        # 8e. Help Web button ('?')
        help_web_button_rect = pygame.Rect(
            current_x,
            cluster_y_top,
            help_web_button_width,
            button_height,
        )
        current_x += help_web_button_width + button_gap
        pygame.draw.rect(control_surface, (100, 100, 150), help_web_button_rect)
        help_web_text = _top_btn_font.render("?", True, (255, 255, 255))
        control_surface.blit(
            help_web_text, help_web_text.get_rect(center=help_web_button_rect.center)
        )

        current_x = row_start_bottom
        btn_font = pygame.font.SysFont("verdana", 10 if is_compact else 11)

        # 1. Tracking CSV button + indicator
        tracking_csv_button_rect = pygame.Rect(
            current_x,
            cluster_y_bottom,
            tracking_csv_button_width,
            button_height,
        )
        current_x += tracking_csv_button_width

        tracking_csv_color = (100, 150, 200) if csv_loaded else (100, 100, 100)
        pygame.draw.rect(control_surface, tracking_csv_color, tracking_csv_button_rect)
        tracking_csv_label = "Track CSV" if is_compact else "Load Track CSV"
        tracking_csv_text = btn_font.render(tracking_csv_label, True, (255, 255, 255))
        control_surface.blit(
            tracking_csv_text, tracking_csv_text.get_rect(center=tracking_csv_button_rect.center)
        )

        # Show Tracking checkbox indicator (small square next to button)
        show_tracking_indicator_rect = pygame.Rect(
            tracking_csv_button_rect.right + 4,
            tracking_csv_button_rect.centery - show_tracking_indicator_size // 2,
            show_tracking_indicator_size,
            show_tracking_indicator_size,
        )
        current_x += 4 + show_tracking_indicator_size + button_gap

        if show_tracking and csv_loaded:
            pygame.draw.rect(control_surface, (0, 255, 0), show_tracking_indicator_rect)
            pygame.draw.rect(control_surface, (255, 255, 255), show_tracking_indicator_rect, 1)
        else:
            pygame.draw.rect(control_surface, (60, 60, 60), show_tracking_indicator_rect)
            pygame.draw.rect(control_surface, (150, 150, 150), show_tracking_indicator_rect, 1)

        # 2. BBox to Coords button
        bbox_coords_button_rect = pygame.Rect(
            current_x,
            cluster_y_bottom,
            bbox_coords_button_width,
            button_height,
        )
        current_x += bbox_coords_button_width + button_gap

        pygame.draw.rect(control_surface, (120, 80, 160), bbox_coords_button_rect)
        bbox_coords_text = btn_font.render("BBox>Coords", True, (255, 255, 255))
        control_surface.blit(
            bbox_coords_text, bbox_coords_text.get_rect(center=bbox_coords_button_rect.center)
        )

        # 3. AI Track button, then Deep checkbox to its right — didactic grouping.
        track_rts_button_rect = pygame.Rect(
            current_x,
            cluster_y_bottom,
            track_rts_button_width,
            button_height,
        )
        current_x += track_rts_button_width + 4
        track_ai_label = "AI" if is_compact else "AI Track"
        # Bright green immediately when armed or tracking, red when off
        btn_color = (30, 175, 75) if track_ai_active else (175, 45, 45)
        pygame.draw.rect(control_surface, btn_color, track_rts_button_rect)
        track_rts_text = btn_font.render(track_ai_label, True, (255, 255, 255))
        control_surface.blit(
            track_rts_text, track_rts_text.get_rect(center=track_rts_button_rect.center)
        )

        # Hit target covers checkbox + "Deep" label (option for AI Track).
        track_deep_button_rect = pygame.Rect(
            current_x,
            cluster_y_bottom,
            track_deep_group_width,
            button_height,
        )
        _deep_box = pygame.Rect(
            current_x,
            cluster_y_bottom + (button_height - track_deep_check_size) // 2,
            track_deep_check_size,
            track_deep_check_size,
        )
        _deep_fill = (30, 150, 80) if track_ai_use_deep else (40, 40, 48)
        _deep_border = (220, 220, 230) if track_ai_use_deep else (140, 140, 150)
        pygame.draw.rect(control_surface, _deep_fill, _deep_box, border_radius=2)
        pygame.draw.rect(control_surface, _deep_border, _deep_box, 1, border_radius=2)
        if track_ai_use_deep:
            # Simple check mark inside the box
            _cx, _cy = _deep_box.center
            pygame.draw.lines(
                control_surface,
                (255, 255, 255),
                False,
                [
                    (_cx - 3, _cy),
                    (_cx - 1, _cy + 3),
                    (_cx + 4, _cy - 3),
                ],
                2,
            )
        _deep_lbl = btn_font.render(
            "Deep", True, (230, 230, 235) if track_ai_use_deep else (170, 170, 180)
        )
        control_surface.blit(
            _deep_lbl,
            (
                _deep_box.right + 4,
                cluster_y_bottom + (button_height - _deep_lbl.get_height()) // 2,
            ),
        )
        current_x += track_deep_group_width + 4

        # Net: opens the AI Track network window (folder, Hugging Face, retrain, versions).
        track_net_button_rect = pygame.Rect(
            current_x,
            cluster_y_bottom,
            track_net_button_width,
            button_height,
        )
        current_x += track_net_button_width + button_gap
        pygame.draw.rect(control_surface, (70, 74, 90), track_net_button_rect)
        track_net_text = btn_font.render("Net", True, (235, 235, 240))
        control_surface.blit(
            track_net_text, track_net_text.get_rect(center=track_net_button_rect.center)
        )

        # 4b. Track AI Shape selector button (Point, Circle, Box)
        track_shape_button_rect = pygame.Rect(
            current_x,
            cluster_y_bottom,
            track_shape_button_width,
            button_height,
        )
        current_x += track_shape_button_width + button_gap
        shape_cap = (
            "Pt" if track_ai_shape == "point" else ("Cir" if track_ai_shape == "circle" else "Box")
        )
        shape_label = shape_cap if is_compact else f"Shp:{shape_cap}"
        pygame.draw.rect(control_surface, (55, 65, 80), track_shape_button_rect)
        shape_text = btn_font.render(shape_label, True, (255, 255, 255))
        control_surface.blit(shape_text, shape_text.get_rect(center=track_shape_button_rect.center))

        # 5. Track AI Configuration button (TOML save/load)
        track_cfg_button_rect = pygame.Rect(
            current_x,
            cluster_y_bottom,
            track_cfg_button_width,
            button_height,
        )
        current_x += track_cfg_button_width + button_gap
        pygame.draw.rect(control_surface, (75, 80, 95), track_cfg_button_rect)
        cfg_text = btn_font.render("Cfg", True, (255, 255, 255))
        control_surface.blit(cfg_text, cfg_text.get_rect(center=track_cfg_button_rect.center))

        # 5b. Track AI Model Weights button (.pt / .pth weights selector)
        track_weights_button_rect = pygame.Rect(
            current_x,
            cluster_y_bottom,
            track_weights_button_width,
            button_height,
        )
        current_x += track_weights_button_width + button_gap
        pygame.draw.rect(control_surface, (65, 55, 90), track_weights_button_rect)
        weights_text = btn_font.render("Model", True, (255, 255, 255))
        control_surface.blit(
            weights_text, weights_text.get_rect(center=track_weights_button_rect.center)
        )

        # 5b. Open another video or image (F8); amber when 1-line points go with it
        open_media_button_rect = pygame.Rect(
            current_x, cluster_y_bottom, open_media_button_width, button_height
        )
        current_x += open_media_button_width + button_gap
        pygame.draw.rect(
            control_surface,
            (190, 120, 30) if open_media_carries else (60, 95, 130),
            open_media_button_rect,
        )
        open_media_text = btn_font.render(open_media_label, True, (255, 255, 255))
        control_surface.blit(
            open_media_text, open_media_text.get_rect(center=open_media_button_rect.center)
        )

        # 5c. Kick SAM: pick a kick_analysis folder and measure on the open video
        kick_button_rect = pygame.Rect(
            current_x, cluster_y_bottom, kick_button_width, button_height
        )
        current_x += kick_button_width + button_gap
        pygame.draw.rect(control_surface, (40, 120, 120), kick_button_rect)
        kick_text = btn_font.render("Kick SAM", True, (255, 255, 255))
        control_surface.blit(kick_text, kick_text.get_rect(center=kick_button_rect.center))

        # 6. Load button (Steel blue)
        load_button_rect = pygame.Rect(current_x, cluster_y_bottom, button_width, button_height)
        current_x += button_width + button_gap
        pygame.draw.rect(control_surface, (60, 95, 130), load_button_rect)
        load_text = btn_font.render("Load", True, (255, 255, 255))
        control_surface.blit(load_text, load_text.get_rect(center=load_button_rect.center))

        # 7. Save button (Prominent emerald green - opens Save & Export Hub)
        save_button_rect = pygame.Rect(
            current_x,
            cluster_y_bottom,
            button_width,
            button_height,
        )
        current_x += button_width + button_gap
        pygame.draw.rect(control_surface, (35, 135, 65), save_button_rect)
        save_text = btn_font.render("Save", True, (255, 255, 255))
        control_surface.blit(save_text, save_text.get_rect(center=save_button_rect.center))

        # 7b. Restore — revert to session open / last successful Save
        restore_button_rect = pygame.Rect(
            current_x,
            cluster_y_bottom,
            restore_button_width,
            button_height,
        )
        current_x += restore_button_width + button_gap
        pygame.draw.rect(control_surface, (120, 70, 70), restore_button_rect)
        restore_text = btn_font.render("Restore", True, (255, 255, 255))
        control_surface.blit(restore_text, restore_text.get_rect(center=restore_button_rect.center))

        # 8. Dataset button (Load dataset folder; next Save appends - multi-video)
        dataset_button_rect = pygame.Rect(
            current_x,
            cluster_y_bottom,
            dataset_button_width,
            button_height,
        )
        current_x += dataset_button_width + button_gap
        pygame.draw.rect(control_surface, (80, 120, 80), dataset_button_rect)
        dataset_text = btn_font.render("Dataset", True, (255, 255, 255))
        control_surface.blit(dataset_text, dataset_text.get_rect(center=dataset_button_rect.center))

        # 9. Rename markers (COCO/custom class or keypoint names)
        rename_markers_button_rect = pygame.Rect(
            current_x,
            cluster_y_bottom,
            rename_markers_button_width,
            button_height,
        )
        current_x += rename_markers_button_width + button_gap
        pygame.draw.rect(control_surface, (90, 110, 140), rename_markers_button_rect)
        rename_markers_text = btn_font.render("Rename", True, (255, 255, 255))
        control_surface.blit(
            rename_markers_text,
            rename_markers_text.get_rect(center=rename_markers_button_rect.center),
        )

        # Display current class label when in labeling mode (same band as frame / Go KP)
        if labeling_mode:
            class_info = font.render(f"Class: {current_label}", True, (255, 255, 0))
            control_surface.blit(class_info, (_global_info_x, info_row_y))
            _global_info_x += class_info.get_width() + 25

        # Green M0/other strip hint: top-right margin of the control panel (not info row).
        _toolbar_right = max(
            row_start_top + total_top_width,
            row_start_bottom + total_bottom_width,
        )
        marked_hint_x, marked_hint_y = marked_count_hud_pos(
            window_width,
            marked_cnt_txt.get_width(),
            marked_cnt_txt.get_height(),
            margin_right=slider_margin_right,
            cluster_y_top=cluster_y_top,
            button_height=button_height,
            clear_left_of=_toolbar_right,
        )
        control_surface.blit(marked_cnt_txt, (marked_hint_x, marked_hint_y))

        marker_timeline_rect = pygame.Rect(slider_margin_left, heat_y, slider_width, heat_h)
        screen.blit(control_surface, (0, window_height))
        # Where each button is, for the hint under the mouse (ids = TOOLBAR_HINTS keys).
        TOOLBAR_HIT_RECTS.clear()
        TOOLBAR_HIT_RECTS.update(
            {
                button_id: rect.move(0, window_height)
                for button_id, rect in (
                    ("editor_mode", editor_mode_button_rect),
                    ("template", template_button_rect),
                    ("marker_mode", marker_mode_button_rect),
                    ("persist", persist_button_rect),
                    ("mouse_play", mouse_play_button_rect),
                    ("click_pass", click_pass_button_rect),
                    ("labeling", labeling_button_rect),
                    ("calib", calib_button_rect),
                    ("ref3d", ref3d_button_rect),
                    ("measure", measure_button_rect),
                    ("measure_overlay", measure_overlay_toggle_rect),
                    ("measure_clear", measure_clear_button_rect),
                    ("fps", fps_button_rect),
                    ("speed_unit", speed_unit_button_rect),
                    ("guide", guide_button_rect),
                    ("guide_toggle", guide_toggle_rect),
                    ("help", help_button_rect),
                    ("help_web", help_web_button_rect),
                    ("tracking_csv", tracking_csv_button_rect),
                    ("tracking_show", show_tracking_indicator_rect),
                    ("bbox_coords", bbox_coords_button_rect),
                    ("ai_track", track_rts_button_rect),
                    ("ai_deep", track_deep_button_rect),
                    ("ai_net", track_net_button_rect),
                    ("ai_shape", track_shape_button_rect),
                    ("ai_cfg", track_cfg_button_rect),
                    ("ai_model", track_weights_button_rect),
                    ("open_next" if open_media_carries else "open", open_media_button_rect),
                    ("kick_sam", kick_button_rect),
                    ("load", load_button_rect),
                    ("save", save_button_rect),
                    ("restore", restore_button_rect),
                    ("dataset", dataset_button_rect),
                    ("rename", rename_markers_button_rect),
                    ("goto_marker", goto_marker_button_rect),
                    ("lock_marker", lock_marker_button_rect),
                    ("delete_range", delete_range_button_rect),
                    ("gap_fill", gap_fill_button_rect),
                    ("swap_range", swap_range_button_rect),
                    ("geo_homog", geom_tracker_button_rect),
                )
            }
        )
        return (
            template_button_rect,
            marker_mode_button_rect,
            save_button_rect,
            help_button_rect,
            persist_button_rect,
            load_button_rect,
            mouse_play_button_rect,  # MousePlay tracking button (M key)
            click_pass_button_rect,  # Add ClickPass button to return
            labeling_button_rect,  # Add labeling button to return
            calib_button_rect,  # CALIB (Shift+Q)
            measure_button_rect,  # MEASURE (Q)
            measure_overlay_toggle_rect,  # Show/hide measure value overlays
            measure_clear_button_rect,  # Clear MEASURE feedback
            fps_button_rect,  # Manual video FPS in Hz (same as I)
            guide_button_rect,  # Guide button (field/skeleton)
            guide_toggle_rect,  # Guide on/off indicator
            tracking_csv_button_rect,  # Add tracking CSV button to return
            show_tracking_indicator_rect,  # Add tracking indicator to return
            bbox_coords_button_rect,  # Add BBox to Coords button to return
            track_rts_button_rect,  # AI Track on/off
            track_deep_button_rect,  # Deep checkbox (option for AI Track)
            track_net_button_rect,  # Net: AI Track network window
            track_shape_button_rect,  # Track AI Shape selector (Point/Circle/Box)
            track_cfg_button_rect,  # Track AI TOML configuration dialog
            track_weights_button_rect,  # Track AI Model weights (.pt/.pth) selector
            editor_mode_button_rect,  # VISUAL / INSERT (Ctrl+I)
            restore_button_rect,  # Restore to last Save / open
            rename_markers_button_rect,  # Rename p0/p1… → COCO/custom
            help_web_button_rect,  # Add help web button to return
            dataset_button_rect,  # Load dataset folder (multi-video)
            goto_marker_button_rect,  # Jump to marker index
            lock_marker_button_rect,  # Lock/pin selected marker (B key)
            delete_range_button_rect,  # Delete one marker/keypoint across a frame range
            gap_fill_button_rect,  # Kalman/RTS or linear gap fill for marker
            swap_range_button_rect,  # Swap marker/keypoint pairs across a frame range
            geom_tracker_button_rect,  # Geo Homog: standalone planar homography tracker
            open_media_button_rect,  # Open another video / Add video (F8)
            ref3d_button_rect,  # REF3D builder (Shift+R)
            kick_button_rect,  # Kick SAM: open a kick_analysis folder
            speed_unit_button_rect,  # Spd: speed unit (m/s + km/h, m/s, km/h)
            marker_timeline_rect,
            slider_margin_left,
            slider_y,
            slider_width,
            slider_height,
        )

    def _write_fifa_csv_template(
        csv_path: str,
        *,
        n_keypoints: int,
        start_idx: int,
        base_idx: int,
    ) -> None:
        """Create an empty fixed FIFA keypoint CSV template."""
        n_keypoints = max(1, int(n_keypoints))
        start_idx = max(0, int(start_idx))
        base_idx = 0 if int(base_idx) == 0 else 1
        cols = ["frame"]
        for i in range(n_keypoints):
            kp_idx = start_idx + i + base_idx
            cols.extend([f"p{kp_idx}_x", f"p{kp_idx}_y"])
        df = pd.DataFrame(np.nan, index=range(total_frames), columns=pd.Index(cols))
        df["frame"] = df.index
        df.to_csv(csv_path, index=False, na_rep="")

    def _write_fifa_dataset_template(
        dataset_dir: str,
        *,
        n_keypoints: int,
    ) -> None:
        """Create FIFA dataset directory scaffold for future labeling."""
        dataset_dir = os.path.abspath(dataset_dir)
        for split in ("train", "val", "test"):
            os.makedirs(os.path.join(dataset_dir, "images", split), exist_ok=True)
            os.makedirs(os.path.join(dataset_dir, "labels", split), exist_ok=True)
        yaml_path = os.path.join(dataset_dir, "data.yaml")
        if not os.path.exists(yaml_path):
            yaml_content = (
                f"# YOLO pose dataset - generated by {VAILA_MARK} getpixelvideo (FIFA template)\n"
                f"path: {dataset_dir.replace(os.sep, '/')}\n"
                "train: images/train\n"
                "val: images/val\n"
                "test: images/test\n"
                f"kpt_shape: [{max(1, int(n_keypoints))}, 3]\n"
                "names: {0: football_pitch}\n"
            )
            with open(yaml_path, "w", encoding="utf-8") as f:
                f.write(yaml_content)

    def _export_all_labels_view(dataset_dir: str) -> tuple[bool, str]:
        """Create a didactic all_labels view from train/val/test labels."""
        layout = _detect_dataset_layout(dataset_dir)
        out_dir = os.path.join(dataset_dir, "all_labels")
        os.makedirs(out_dir, exist_ok=True)
        _save_banner(
            f"Building all_labels view -> {out_dir}",
            "copying *.txt from train/val/test for didactic review",
        )
        tqdm_cls = _try_import_tqdm()
        copied = 0
        for split in ("train", "val", "test"):
            _, labels_dir = _split_paths(dataset_dir, split, layout)
            if not os.path.isdir(labels_dir):
                continue
            names = [n for n in os.listdir(labels_dir) if n.lower().endswith(".txt")]
            iterator = (
                tqdm_cls(
                    names,
                    desc=f"[all_labels] {split:5s}",
                    unit="file",
                    dynamic_ncols=True,
                    leave=False,
                )
                if tqdm_cls is not None
                else names
            )
            for name in iterator:
                src = os.path.join(labels_dir, name)
                dst = os.path.join(out_dir, f"{split}_{name}")
                try:
                    shutil.copy2(src, dst)
                    copied += 1
                except Exception:
                    continue
        if copied == 0:
            _save_done("all_labels not built (no .txt files found)")
            return False, "No label files found to build all_labels."
        _save_done(f"all_labels ready: {out_dir} ({copied} files)")
        return True, f"all_labels ready: {out_dir} ({copied} files)"

    def _save_fifa_template_toml(path: str) -> str:
        """Write a starter TOML config for FIFA template generation."""
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        csv_default = os.path.join(os.path.dirname(video_path), f"{base_name}_fifa_template.csv")
        dataset_default = (
            current_dataset_dir
            if current_dataset_dir
            else os.path.join(os.path.dirname(video_path), "fifa_dataset_template")
        )
        history_default = os.path.join(os.path.dirname(video_path), ".vaila_markers_history")
        # Stable defaults for newly created FIFA TOML templates:
        # - start_keypoint/base_index control the displayed header numbering (pX)
        # - n_keypoints is the SLOT COUNT (not "last index")
        toml_default_start_keypoint = 0
        toml_default_base_index = 0
        text = (
            "# FIFA template config for getpixelvideo.py\n"
            "# Load this file with key K (when Template:FIFA) or via the FIFA TOML flow.\n\n"
            "[fifa_template]\n"
            f"n_keypoints = {int(fifa_fixed_keypoints if fifa_fixed_keypoints else 32)}\n"
            f"start_keypoint = {int(toml_default_start_keypoint)}\n"
            f"base_index = {int(toml_default_base_index)}  # 0 or 1\n"
            "# Optional inclusive end (use this if you think in 0..31 inclusive):\n"
            "# end_keypoint = 30  # inclusive; when set, slot count = end_keypoint-start_keypoint+1\n"
            "# Output formatting for pixel coordinates:\n"
            'coord_format = "int"  # "int" or "float"\n'
            'coord_decimals = 1    # only used when coord_format = "float"\n'
            f'csv_output = "{csv_default}"\n'
            "create_dataset_scaffold = true\n"
            f'dataset_dir = "{dataset_default}"\n'
            "activate_fifa_mode = true\n"
            "reset_session_markers = true\n"
            f'marker_history_dir = "{history_default}"\n'
            "# Optional restore note: use marker_history_dir/<video_stem>/ backups\n"
        )
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def _seed_fifa_template_from_tests(path: str) -> bool:
        """Seed per-video TOML from tests/sport_fields example if available."""
        seed_path = (
            Path(__file__).resolve().parents[1] / "tests" / "sport_fields" / "fifa_template.toml"
        )
        if not seed_path.exists():
            return False
        try:
            base_name = os.path.splitext(os.path.basename(video_path))[0]
            video_dir = os.path.dirname(video_path)
            text = seed_path.read_text(encoding="utf-8")
            text = text.replace("__VIDEO_DIR__", video_dir.replace(os.sep, "/"))
            text = text.replace("__VIDEO_STEM__", base_name)
            Path(path).write_text(text, encoding="utf-8")
            return True
        except Exception:
            return False

    def _apply_fifa_toml_config(path: str, *, marker_load_only: bool = False) -> tuple[bool, str]:
        """Load TOML config, generate template CSV, and optionally dataset scaffold.

        When ``marker_load_only`` is True (Load CSV auto-sync): apply only in-memory FIFA
        settings (base_index, start_keypoint, slot count, coord format). No disk writes,
        no session reset — keeps coordinates about to be loaded intact.
        """
        nonlocal fifa_fixed_keypoints, fifa_start_keypoint, fifa_index_base
        nonlocal pitch_guide_fifa_mode, current_label
        nonlocal coordinates, deleted_positions, selected_marker_idx, marker_history_dir_override
        nonlocal coord_format, coord_decimals
        if not TOML_AVAILABLE:
            return False, "TOML not available (tomllib missing)."
        try:
            with open(path, "rb") as f:
                data = tomllib.load(f)
            cfg = data.get("fifa_template", {})
            s_val = int(cfg.get("start_keypoint", 0))
            b_val = int(cfg.get("base_index", 0))
            end_val_raw = cfg.get("end_keypoint", None)
            n_val = int(cfg.get("n_keypoints", 31))
            csv_out = str(cfg.get("csv_output", "")).strip()
            mk_ds = bool(cfg.get("create_dataset_scaffold", True))
            ds = str(cfg.get("dataset_dir", "")).strip()
            activate_fifa = bool(cfg.get("activate_fifa_mode", True))
            reset_session = bool(cfg.get("reset_session_markers", True))
            history_dir_cfg = str(cfg.get("marker_history_dir", "")).strip()
            coord_format_raw = str(cfg.get("coord_format", coord_format)).strip().lower()
            coord_decimals_raw = cfg.get("coord_decimals", coord_decimals)
            if s_val < 0:
                return False, "Invalid start_keypoint in TOML (must be >= 0)."
            if b_val not in (0, 1):
                return False, "Invalid base_index in TOML (must be 0 or 1)."
            if coord_format_raw not in ("int", "float"):
                return False, 'Invalid coord_format (must be "int" or "float").'
            try:
                coord_decimals_val = max(0, int(coord_decimals_raw))
            except (TypeError, ValueError):
                return False, "Invalid coord_decimals (must be an integer >= 0)."
            # Interpret keypoint count:
            # - If end_keypoint is provided: inclusive range [start_keypoint..end_keypoint]
            # - Else: n_keypoints is the slot count
            if end_val_raw is not None and str(end_val_raw).strip() != "":
                end_val = int(end_val_raw)
                if end_val < s_val:
                    return False, "Invalid end_keypoint (must be >= start_keypoint)."
                slot_count = (end_val - s_val) + 1
            else:
                if n_val <= 0:
                    return False, "Invalid n_keypoints in TOML (must be > 0)."
                # Back-compat for the most common FIFA convention:
                # users often think in "0..31 inclusive" and write `n_keypoints = 31`.
                # When that exact pattern is detected, treat `n_keypoints` as the inclusive
                # end index (i.e., 32 slots).
                slot_count = 32 if s_val == 0 and b_val == 0 and n_val == 31 else n_val
            if marker_load_only:
                reset_session = False
            else:
                if not csv_out:
                    return False, "Missing csv_output in TOML."
                os.makedirs(os.path.dirname(csv_out) or ".", exist_ok=True)
                _write_fifa_csv_template(
                    csv_out, n_keypoints=slot_count, start_idx=s_val, base_idx=b_val
                )
                if mk_ds and ds:
                    _write_fifa_dataset_template(ds, n_keypoints=slot_count)
            fifa_fixed_keypoints = slot_count
            fifa_start_keypoint = s_val
            fifa_index_base = b_val
            coord_format = coord_format_raw
            coord_decimals = coord_decimals_val
            if activate_fifa:
                pitch_guide_fifa_mode = True
                current_label = "football_pitch"
            if history_dir_cfg:
                marker_history_dir_override = os.path.abspath(history_dir_cfg)
            if reset_session:
                # Start from a clean in-memory matrix so labeling always begins from zero state.
                blank_row = [(None, None)] * slot_count
                coordinates = {i: list(blank_row) for i in range(total_frames)}
                deleted_positions = {i: set() for i in range(total_frames)}
                selected_marker_idx = max(0, min(s_val, slot_count - 1))
            if marker_load_only:
                msg = f"FIFA settings from TOML applied for marker load: {os.path.basename(path)}"
            else:
                msg = f"Template CSV created: {csv_out}"
                if mk_ds and ds:
                    msg += f"\nDataset scaffold created/updated: {ds}"
                if marker_history_dir_override:
                    msg += f"\nMarker history dir: {marker_history_dir_override}"
                if reset_session:
                    msg += "\nSession markers reset from TOML (clean start)."
            return True, msg
        except Exception as e:
            return False, f"Failed to apply FIFA TOML config: {e}"

    def _quick_fifa_preset_enable() -> None:
        """Enable Soccer-Kiki slots without opening dialogs (32 kp, 0-based, start at idx 0)."""
        nonlocal pitch_guide_fifa_mode, fifa_fixed_keypoints, fifa_start_keypoint, fifa_index_base
        nonlocal current_label, coordinates, deleted_positions, selected_marker_idx
        nonlocal pitch_guide_points, pitch_guide_source, pitch_guide_mode
        nonlocal one_line_mode
        if not isinstance(coordinates, dict):
            coordinates = {i: [] for i in range(total_frames)}
        next_points, next_source = _load_pitch_guide_points(prefer_fifa_dataset=True)
        n = max(1, len(next_points) if next_points else 48)
        if any(
            any(p is not None and p != (None, None) for p in row[n:])
            for row in coordinates.values()
        ):
            raise ValueError(f"Soccer-Kiki template has {n} slots; existing markers would be lost")
        one_line_mode = False
        pitch_guide_fifa_mode = True
        pitch_guide_points, pitch_guide_source = next_points, next_source
        fifa_fixed_keypoints = n
        fifa_start_keypoint = 0
        fifa_index_base = 0
        current_label = "football_pitch"
        new_coords: dict[int, list[tuple[Any, Any]]] = {}
        for i in range(total_frames):
            old = list(coordinates.get(i, []))
            if len(old) < n:
                old.extend([(None, None)] * (n - len(old)))
            else:
                old = old[:n]
            new_coords[i] = old
        coordinates = new_coords
        deleted_positions = {
            fi: {idx for idx in deleted_positions.get(fi, set()) if idx < n}
            for fi in range(total_frames)
        }
        cur_row = coordinates.get(frame_count, [])
        selected_marker_idx = next(
            (
                idx
                for idx, pt in enumerate(cur_row[:n])
                if pt is None or (pt[0] is None and pt[1] is None)
            ),
            0,
        )
        if pitch_guide_points:
            pitch_guide_mode = True

    def _quick_fifa_preset_disable() -> None:
        """Turn off FIFA slot mode and compact sparse rows to variable-length marker lists."""
        nonlocal pitch_guide_fifa_mode, fifa_fixed_keypoints, fifa_start_keypoint, fifa_index_base
        nonlocal current_label, coordinates, deleted_positions, selected_marker_idx
        nonlocal pitch_guide_points, pitch_guide_source
        if not isinstance(coordinates, dict):
            coordinates = {i: [] for i in range(total_frames)}
        pitch_guide_fifa_mode = False
        fifa_fixed_keypoints = None
        fifa_start_keypoint = 0
        fifa_index_base = 0
        current_label = "object"
        new_coords: dict[int, list[tuple[Any, Any]]] = {}
        for i in range(total_frames):
            row = list(coordinates.get(i, []))
            compact = [p for p in row if p is not None and not (p[0] is None and p[1] is None)]
            new_coords[i] = compact
        coordinates = new_coords
        deleted_positions = {i: set() for i in range(total_frames)}
        selected_marker_idx = -1
        if pitch_guide_mode:
            pitch_guide_points, pitch_guide_source = _load_pitch_guide_points(
                prefer_fifa_dataset=False
            )

    def configure_fifa_from_toml() -> tuple[bool, str]:
        """Create/load FIFA TOML config without opening Tk windows."""
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        default_toml = os.path.join(os.path.dirname(video_path), f"{base_name}_fifa_template.toml")
        if not os.path.exists(default_toml):
            seeded = _seed_fifa_template_from_tests(default_toml)
            if not seeded:
                _save_fifa_template_toml(default_toml)
            return (
                False,
                f"FIFA TOML template created. Edit it and click FIFA again:\n{default_toml}",
            )
        path = pygame_file_dialog(
            initial_dir=os.path.dirname(video_path),
            file_extensions=[".toml"],
            restore_size=(window_width, window_height + control_panel_height),
        )
        if not path:
            return False, "FIFA config cancelled."
        return _apply_fifa_toml_config(path)

    def _goto_marker_dialog() -> tuple[bool, str]:
        """Prompt marker number/index and jump selection."""
        nonlocal selected_marker_idx
        if marker_selection_locked:
            return False, f"Marker {selected_marker_idx} is LOCKED — press B or Lock to unlock"
        if one_line_mode:
            return False, "Go marker is available in normal keypoint mode."
        frame_coords: list[object] = (
            coordinates.get(frame_count, []) if isinstance(coordinates, dict) else []
        )
        total = len(frame_coords)
        if template_mode != "free" and fifa_fixed_keypoints:
            total = max(1, int(fifa_fixed_keypoints))
        if total <= 0:
            return False, "No markers available in current frame."
        if template_mode != "free":
            # Internal slots are 0..(N-1); display numbers can be offset by start_keypoint/base_index.
            low = 0
            high = total - 1
            display_low = int(fifa_start_keypoint) + low + int(fifa_index_base)
            display_high = int(fifa_start_keypoint) + high + int(fifa_index_base)
            _tpl = _TEMPLATE_LABELS.get(template_mode, template_mode)
            prompt = f"Go to {_tpl} keypoint ({display_low}..{display_high})"
            seed_idx = selected_marker_idx if low <= selected_marker_idx <= high else low
            seed = str(int(fifa_start_keypoint) + seed_idx + int(fifa_index_base))
        else:
            low = 0
            high = total - 1
            prompt = f"Go to marker (0..{total - 1})"
            seed_idx = selected_marker_idx if 0 <= selected_marker_idx <= high else 0
            seed = str(seed_idx)
        raw = show_input_dialog(prompt, seed)
        if raw is None:
            return False, "Marker jump cancelled."
        raw = raw.strip()
        if raw == "":
            return False, "Marker jump cancelled."
        try:
            entered = int(raw)
        except ValueError:
            return False, "Invalid marker number."
        if template_mode != "free":
            target_idx = entered - int(fifa_start_keypoint) - int(fifa_index_base)
        else:
            target_idx = entered
        if not (low <= target_idx <= high):
            return False, f"Marker out of range ({entered})."
        selected_marker_idx = target_idx
        if template_mode != "free":
            shown = int(fifa_start_keypoint) + selected_marker_idx + int(fifa_index_base)
        else:
            shown = selected_marker_idx
        return True, f"Marker selected: {shown}"

    def _help_context():
        """Where the user is, for the "what to do now" steps of the help."""
        if calib_mode:
            mode = "calib"
        elif measure_mode:
            mode = "measure"
        elif labeling_mode:
            mode = "labeling"
        elif freekiki_session is not None:
            mode = "freekiki"
        elif ref3d_mode:
            mode = "ref3d"
        elif one_line_mode:
            mode = "1-line"
        elif sequential_mode:
            mode = "seq"
        else:
            mode = "mark"
        return gpv_help.HelpContext(
            mode=mode,
            insert=editor_mode == "insert",
            ai_track=bool(track_ai_active),
            n_points=len(one_line_live_indices(one_line_markers, deleted_markers)),
            next_point=len(one_line_markers),
            selected=(
                selected_marker_idx
                if one_line_mode and 0 <= selected_marker_idx < len(one_line_markers)
                else -1
            ),
            ref3d_total=len(ref3d_points) if ref3d_mode else 0,
            ref3d_next=_ref3d_next_text() if ref3d_mode else "",
        )

    def show_help_dialog():
        """Help screen (H): what to do now, then every key and button, in EN or PT.

        Content comes from ``getpixelvideo_help``: key / mouse action, toolbar button
        and description are separate columns. L changes the language, the digit keys
        jump to a section.
        """
        nonlocal running
        context = _help_context()
        total_screen_h = window_height + control_panel_height

        font_title = pygame.font.SysFont("verdana,arial,helvetica", 14, bold=True)
        font_head = pygame.font.SysFont("verdana,arial,helvetica", 13, bold=True)
        font_key = pygame.font.SysFont("verdana,arial,helvetica", 11, bold=True)
        font_text = pygame.font.SysFont("verdana,arial,helvetica", 13)
        font_small = pygame.font.SysFont("verdana,arial,helvetica", 11)

        content_w = max(420, min(1040, window_width - 36))
        col_x = max(12, (window_width - content_w) // 2)
        wide = content_w >= 820
        num_w = 26  # step number of the "now" block
        key_w = 236 if wide else 170
        btn_w = 150 if wide else 104
        text_x = col_x + num_w + key_w + btn_w
        text_w = max(120, content_w - num_w - key_w - btn_w - 8)
        line_h = 20
        footer_h = 32

        def _key_lines(entry, lang):
            """Keys and mouse action of an entry, split into lines that fit the column."""
            parts = []  # (kind, payload, width)
            if entry.keys:
                parts.append(("keys", entry.keys, keycaps_width(font_key, entry.keys)))
            if entry.mouse:
                label = entry.mouse_label(lang)
                parts.append(("mouse", label, font_key.size(label)[0] + 14))
            lines, line, used = [], [], 0
            for part in parts:
                if line and used + part[2] + 6 > key_w - 8:
                    lines.append(line)
                    line, used = [], 0
                line.append(part)
                used += part[2] + 6
            if line:
                lines.append(line)
            return lines

        def _build_rows(lang):
            """Rows with their height and y, plus the y of each section title."""
            rows, section_y, y = [], {}, 8

            def _add(kind, **kw):
                nonlocal y
                rows.append({"kind": kind, "y": y, **kw})
                y += kw["h"]

            steps = gpv_help.now_steps(context)
            _add("now_title", text=gpv_help.now_title(context, lang), h=30)
            for n, entry in enumerate(steps, start=1):
                text_lines = gpv_help.wrap_text(
                    entry.text(lang), text_w, lambda t: font_text.size(t)[0]
                )
                key_lines = _key_lines(entry, lang)
                _add(
                    "step",
                    entry=entry,
                    num=n,
                    text_lines=text_lines,
                    key_lines=key_lines,
                    h=max(len(text_lines), len(key_lines), 1) * line_h + 6,
                )
            now_bottom = y
            y += 10
            for section in gpv_help.SECTIONS:
                section_y[section.id] = y
                _add("section", text=section.title(lang), h=32)
                for entry in gpv_help.help_entries(section.id):
                    text_lines = gpv_help.wrap_text(
                        entry.text(lang), text_w, lambda t: font_text.size(t)[0]
                    )
                    key_lines = _key_lines(entry, lang)
                    _add(
                        "item",
                        entry=entry,
                        text_lines=text_lines,
                        key_lines=key_lines,
                        h=max(len(text_lines), len(key_lines), 1) * line_h + 6,
                    )
                y += 8
            return rows, section_y, now_bottom, y + 12

        def _layout_tabs(lang):
            """Section tabs "1 Video" ... wrapped to the window width."""
            tabs, x, line = [], col_x, 0
            for n, section in enumerate(gpv_help.SECTIONS):
                digit = str((n + 1) % 10)
                label = section.tab(lang)
                w = font_small.size(label)[0] + font_key.size(digit)[0] + 26
                if x + w > col_x + content_w and x > col_x:
                    x, line = col_x, line + 1
                tabs.append((section.id, digit, label, pygame.Rect(x, 30 + line * 24, w, 20)))
                x += w + 6
            return tabs, line + 1

        lang = HELP_STATE["lang"]
        rows, section_y, now_bottom, content_h = _build_rows(lang)
        tabs, tab_lines = _layout_tabs(lang)
        header_h = 30 + tab_lines * 24 + 22  # title, tabs, column captions
        viewport_h = total_screen_h - header_h - footer_h
        max_scroll = max(0, content_h - viewport_h)
        scroll_offset = 0
        clock = pygame.time.Clock()
        overlay = pygame.Surface((window_width, total_screen_h))
        digit_keys = {
            pygame.K_1: 0, pygame.K_2: 1, pygame.K_3: 2, pygame.K_4: 3, pygame.K_5: 4,
            pygame.K_6: 5, pygame.K_7: 6, pygame.K_8: 7, pygame.K_9: 8, pygame.K_0: 9,
            pygame.K_KP1: 0, pygame.K_KP2: 1, pygame.K_KP3: 2, pygame.K_KP4: 3, pygame.K_KP5: 4,
            pygame.K_KP6: 5, pygame.K_KP7: 6, pygame.K_KP8: 7, pygame.K_KP9: 8, pygame.K_KP0: 9,
        }  # fmt: skip

        def _open_html_help_doc() -> None:
            if ref3d_mode:
                open_help_page(ref3d_guide_page(lang))
            else:
                open_help_page("getpixelvideo_pt.html" if lang == "pt" else "getpixelvideo.html")

        def _draw_entry(row, y0):
            x0 = col_x + num_w
            for n, parts in enumerate(row["key_lines"]):
                x, y = x0, y0 + 3 + n * line_h
                for kind, payload, _w in parts:
                    if kind == "keys":
                        x = draw_keycaps(overlay, font_key, payload, x, y) + 6
                    else:
                        x = draw_help_chip(overlay, font_key, payload, x, y, mouse=True) + 6
            if row["entry"].button:
                draw_help_chip(overlay, font_key, row["entry"].button, x0 + key_w, y0 + 3)
            for n, text_line in enumerate(row["text_lines"]):
                txt = font_text.render(text_line, True, (232, 234, 240))
                overlay.blit(txt, (text_x, y0 + 3 + n * line_h))

        waiting_for_input = True
        while waiting_for_input:
            overlay.fill((16, 16, 22))
            top = header_h - scroll_offset

            # The "now" block: one panel behind its title and steps.
            now_rect = pygame.Rect(col_x - 8, top + 4, content_w + 16, now_bottom - 2)
            pygame.draw.rect(overlay, (22, 40, 32), now_rect, border_radius=6)
            pygame.draw.rect(overlay, (70, 150, 110), now_rect, width=1, border_radius=6)

            for row in rows:
                y0 = top + row["y"]
                if y0 + row["h"] < header_h or y0 > total_screen_h - footer_h:
                    continue
                if row["kind"] == "now_title":
                    txt = font_title.render(row["text"], True, (255, 220, 90))
                    overlay.blit(txt, (col_x, y0 + 6))
                elif row["kind"] == "section":
                    ribbon = pygame.Rect(col_x - 8, y0 + 3, content_w + 16, 26)
                    pygame.draw.rect(overlay, (32, 38, 52), ribbon, border_radius=4)
                    pygame.draw.rect(overlay, (55, 70, 95), ribbon, width=1, border_radius=4)
                    txt = font_head.render(row["text"], True, (255, 215, 80))
                    overlay.blit(txt, (col_x, y0 + 7))
                else:
                    if row["kind"] == "step":
                        badge = font_key.render(str(row["num"]), True, (16, 30, 24))
                        center = (col_x + 9, y0 + 3 + _KEYCAP_H // 2)
                        pygame.draw.circle(overlay, (120, 215, 160), center, 9)
                        overlay.blit(badge, badge.get_rect(center=center))
                    _draw_entry(row, y0)

            # Fixed header: title, language, section tabs, column captions.
            pygame.draw.rect(overlay, (24, 26, 36), pygame.Rect(0, 0, window_width, header_h))
            pygame.draw.line(
                overlay, (50, 55, 75), (0, header_h - 1), (window_width, header_h - 1), 1
            )
            title = (
                "vailá - Pixel Coordinate Tool: teclas e botões"
                if lang == "pt"
                else "vailá - Pixel Coordinate Tool: keys and buttons"
            )
            overlay.blit(font_title.render(title, True, (255, 255, 255)), (col_x, 7))
            lang_label = font_small.render("English  |  Português", True, (200, 210, 230))
            lang_rect = pygame.Rect(0, 5, lang_label.get_width() + 46, 20)
            lang_rect.right = col_x + content_w
            pygame.draw.rect(overlay, (40, 48, 68), lang_rect, border_radius=4)
            draw_keycaps(overlay, font_key, ("L",), lang_rect.x + 4, lang_rect.y + 1)
            overlay.blit(lang_label, (lang_rect.x + 34, lang_rect.y + 3))
            # Underline the language in use.
            en_w = font_small.size("English")[0]
            pt_w = font_small.size("Português")[0]
            mark_x = lang_rect.x + 34 + (0 if lang == "en" else lang_label.get_width() - pt_w)
            pygame.draw.line(
                overlay,
                (255, 215, 80),
                (mark_x, lang_rect.bottom - 2),
                (mark_x + (en_w if lang == "en" else pt_w), lang_rect.bottom - 2),
                2,
            )
            for _sid, digit, label, rect in tabs:
                pygame.draw.rect(overlay, (36, 42, 58), rect, border_radius=4)
                draw_keycaps(overlay, font_key, (digit,), rect.x + 3, rect.y + 1)
                overlay.blit(
                    font_small.render(label, True, (215, 222, 238)),
                    (rect.x + font_key.size(digit)[0] + 20, rect.y + 3),
                )
            cap_y = header_h - 18
            for cap_x, cap in (
                (col_x + num_w, "TECLA / MOUSE" if lang == "pt" else "KEY / MOUSE"),
                (col_x + num_w + key_w, "BOTÃO" if lang == "pt" else "BUTTON"),
                (text_x, "O QUE FAZ" if lang == "pt" else "WHAT IT DOES"),
            ):
                overlay.blit(font_small.render(cap, True, (140, 155, 185)), (cap_x, cap_y))

            # Fixed footer.
            foot_y = total_screen_h - footer_h
            pygame.draw.rect(overlay, (24, 26, 36), pygame.Rect(0, foot_y, window_width, footer_h))
            pygame.draw.line(overlay, (50, 55, 75), (0, foot_y), (window_width, foot_y), 1)
            foot = (
                "ESC ou H: fechar  |  L: English  |  roda do mouse, Up, Down: rolar  |  1…0: seção"
                if lang == "pt"
                else "ESC or H: close  |  L: Português  |  wheel, Up, Down: scroll  |  1…0: section"
            )
            overlay.blit(font_small.render(foot, True, (130, 220, 170)), (col_x, foot_y + 9))
            html_label = "Manual completo (F1)" if lang == "pt" else "Complete manual (F1)"
            btn_open_html_rect = pygame.Rect(window_width - 190, foot_y + 4, 176, footer_h - 8)
            btn_hover = btn_open_html_rect.collidepoint(pygame.mouse.get_pos())
            pygame.draw.rect(
                overlay,
                (45, 115, 180) if btn_hover else (32, 75, 120),
                btn_open_html_rect,
                border_radius=4,
            )
            html_txt = font_small.render(html_label, True, (255, 255, 255))
            overlay.blit(html_txt, html_txt.get_rect(center=btn_open_html_rect.center))

            if max_scroll > 0:
                sb_x = window_width - 12
                pygame.draw.rect(
                    overlay, (25, 25, 32), (sb_x, header_h, 8, viewport_h), border_radius=3
                )
                thumb_h = max(28, int(viewport_h * viewport_h / content_h))
                thumb_y = header_h + int((scroll_offset / max_scroll) * (viewport_h - thumb_h))
                pygame.draw.rect(
                    overlay, (85, 95, 120), (sb_x, thumb_y, 8, thumb_h), border_radius=3
                )

            screen.blit(overlay, (0, 0))
            pygame.display.flip()
            clock.tick(60)

            switch_lang = False
            for event in pygame.event.get():
                if event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_h):
                        waiting_for_input = False
                    elif event.key == pygame.K_l:
                        switch_lang = True
                    elif event.key in (pygame.K_F1, pygame.K_QUESTION) or (
                        event.key == pygame.K_SLASH and (pygame.key.get_mods() & pygame.KMOD_SHIFT)
                    ):
                        _open_html_help_doc()
                    elif event.key in digit_keys:
                        section = gpv_help.SECTIONS[digit_keys[event.key]]
                        scroll_offset = min(max_scroll, section_y[section.id])
                    elif event.key == pygame.K_DOWN:
                        scroll_offset = min(max_scroll, scroll_offset + 36)
                    elif event.key == pygame.K_UP:
                        scroll_offset = max(0, scroll_offset - 36)
                    elif event.key in (pygame.K_PAGEDOWN, pygame.K_SPACE):
                        scroll_offset = min(max_scroll, scroll_offset + viewport_h - 50)
                    elif event.key == pygame.K_PAGEUP:
                        scroll_offset = max(0, scroll_offset - viewport_h + 50)
                    elif event.key == pygame.K_HOME:
                        scroll_offset = 0
                    elif event.key == pygame.K_END:
                        scroll_offset = max_scroll
                elif event.type == pygame.MOUSEWHEEL:
                    scroll_offset = max(0, min(max_scroll, scroll_offset - event.y * 48))
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:
                        tab_hit = next((t for t in tabs if t[3].collidepoint(event.pos)), None)
                        if btn_open_html_rect.collidepoint(event.pos):
                            _open_html_help_doc()
                        elif lang_rect.collidepoint(event.pos):
                            switch_lang = True
                        elif tab_hit is not None:
                            scroll_offset = min(max_scroll, section_y[tab_hit[0]])
                        else:
                            waiting_for_input = False
                    elif event.button == 4:
                        scroll_offset = max(0, scroll_offset - 36)
                    elif event.button == 5:
                        scroll_offset = min(max_scroll, scroll_offset + 36)
                elif event.type == pygame.QUIT:
                    waiting_for_input = False
                    running = False

            if switch_lang:
                lang = "pt" if lang == "en" else "en"
                HELP_STATE["lang"] = lang
                rows, section_y, now_bottom, content_h = _build_rows(lang)
                tabs, tab_lines = _layout_tabs(lang)
                header_h = 30 + tab_lines * 24 + 22
                viewport_h = total_screen_h - header_h - footer_h
                max_scroll = max(0, content_h - viewport_h)
                scroll_offset = min(scroll_offset, max_scroll)

    def show_persistence_settings():
        """Show a dialog to adjust persistence frames"""
        nonlocal persistence_frames

        # Create semi-transparent overlay
        overlay = pygame.Surface((window_width, window_height + control_panel_height))
        overlay.set_alpha(200)
        overlay.fill((0, 0, 0))

        # Create UI elements
        if persistence_enabled and frame_count in bboxes:
            # Use a larger font for persistent boxes? Or same
            font = pygame.font.SysFont("verdana", 16)
        title = font.render("Persistence Settings", True, (255, 255, 255))

        instruction = font.render(
            "Use + and - keys to adjust frames, Enter to confirm", True, (255, 255, 255)
        )

        value_text = font.render(f"Frames: {persistence_frames}", True, (255, 255, 255))

        # Display overlay and UI
        screen.blit(overlay, (0, 0))
        screen.blit(
            title,
            (window_width // 2 - title.get_width() // 2, window_height // 2 - 100),
        )
        screen.blit(
            instruction,
            (window_width // 2 - instruction.get_width() // 2, window_height // 2 - 40),
        )
        screen.blit(
            value_text,
            (window_width // 2 - value_text.get_width() // 2, window_height // 2 + 20),
        )

        pygame.display.flip()

        # Handle input
        waiting_for_input = True
        while waiting_for_input:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    waiting_for_input = False
                    nonlocal running
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_RETURN or event.key == pygame.K_ESCAPE:
                        waiting_for_input = False
                    elif event.key in (
                        pygame.K_PLUS,
                        pygame.K_EQUALS,
                        pygame.K_KP_PLUS,
                    ):
                        persistence_frames += 1  # Sem limite máximo
                        value_text = font.render(
                            f"Frames: {persistence_frames}", True, (255, 255, 255)
                        )
                        # Redraw
                        screen.blit(overlay, (0, 0))
                        screen.blit(
                            title,
                            (
                                window_width // 2 - title.get_width() // 2,
                                window_height // 2 - 100,
                            ),
                        )
                        screen.blit(
                            instruction,
                            (
                                window_width // 2 - instruction.get_width() // 2,
                                window_height // 2 - 40,
                            ),
                        )
                        screen.blit(
                            value_text,
                            (
                                window_width // 2 - value_text.get_width() // 2,
                                window_height // 2 + 20,
                            ),
                        )
                        pygame.display.flip()
                    elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        persistence_frames = max(1, persistence_frames - 1)
                        value_text = font.render(
                            f"Frames: {persistence_frames}", True, (255, 255, 255)
                        )
                        # Redraw
                        screen.blit(overlay, (0, 0))
                        screen.blit(
                            title,
                            (
                                window_width // 2 - title.get_width() // 2,
                                window_height // 2 - 100,
                            ),
                        )
                        screen.blit(
                            instruction,
                            (
                                window_width // 2 - instruction.get_width() // 2,
                                window_height // 2 - 40,
                            ),
                        )
                        screen.blit(
                            value_text,
                            (
                                window_width // 2 - value_text.get_width() // 2,
                                window_height // 2 + 20,
                            ),
                        )
                        pygame.display.flip()

    def show_input_dialog(prompt, initial_text=""):
        """Show a dialog to input text.

        ``prompt`` may contain newlines: each line is drawn in a single left-aligned
        column so long option lists (e.g. CALIB) fit the window.
        """
        # Get current display size dynamically to support both Main Window and Dialog calls
        current_w, current_h = display_size()

        # Create semi-transparent overlay
        overlay = pygame.Surface((current_w, current_h))
        overlay.set_alpha(200)
        overlay.fill((0, 0, 0))

        font = pygame.font.SysFont("verdana", 14)
        lines = str(prompt).splitlines() or [""]
        line_surfaces = [
            font.render(line if line else " ", True, (255, 255, 255)) for line in lines
        ]
        line_h = font.get_linesize()
        prompt_h = line_h * len(line_surfaces)
        block_w = max((surf.get_width() for surf in line_surfaces), default=0)
        margin = 20
        x0 = max(margin, (current_w - min(block_w, current_w - 2 * margin)) // 2)
        # Keep prompt + input centred as a block; clamp so tall lists stay on-screen.
        input_gap = 24
        block_h = prompt_h + input_gap + line_h
        prompt_top = max(margin, (current_h - block_h) // 2)
        input_y = prompt_top + prompt_h + input_gap

        input_text = initial_text

        waiting_for_input = True
        while waiting_for_input:
            overlay.fill((0, 0, 0))

            screen.blit(overlay, (0, 0))
            for i, surf in enumerate(line_surfaces):
                screen.blit(surf, (x0, prompt_top + i * line_h))

            # Draw input box
            input_surface = font.render(input_text + "_", True, (255, 255, 0))
            screen.blit(
                input_surface,
                (current_w // 2 - input_surface.get_width() // 2, input_y),
            )

            pygame.display.flip()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    waiting_for_input = False
                    nonlocal running
                    running = False
                    return None
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_RETURN:
                        waiting_for_input = False
                        return input_text
                    elif event.key == pygame.K_ESCAPE:
                        waiting_for_input = False
                        return None
                    elif event.key == pygame.K_BACKSPACE:
                        input_text = input_text[:-1]
                    elif pygame.K_0 <= event.key <= pygame.K_9:
                        input_text += chr(event.key)
                    elif event.key in _PYGAME_KP_DIGIT:
                        input_text += _PYGAME_KP_DIGIT[event.key]
                    elif event.unicode and event.unicode.isprintable():
                        input_text += event.unicode
        return None

    def _max_marker_index_for_delete() -> int:
        """Return the highest internal marker slot that can be targeted for range delete."""
        if one_line_mode:
            return len(one_line_markers) - 1
        if template_mode != "free" and fifa_fixed_keypoints:
            return max(0, int(fifa_fixed_keypoints) - 1)
        if not isinstance(coordinates, dict) or not coordinates:
            return -1
        return max((len(row) for row in coordinates.values()), default=0) - 1

    def _marker_display_range_for_delete() -> tuple[int, int] | None:
        """Return displayed marker/keypoint range accepted by the delete dialog."""
        max_idx = _max_marker_index_for_delete()
        if max_idx < 0:
            return None
        if template_mode != "free" and not one_line_mode:
            low = int(fifa_start_keypoint) + int(fifa_index_base)
            high = int(fifa_start_keypoint) + max_idx + int(fifa_index_base)
            return low, high
        return 0, max_idx

    def _marker_display_to_internal_for_delete(display_number: int) -> int:
        """Convert user-visible marker/keypoint number to internal zero-based slot."""
        if template_mode != "free" and not one_line_mode:
            return int(display_number) - int(fifa_start_keypoint) - int(fifa_index_base)
        return int(display_number)

    def _parse_marker_display_spec(
        raw: str,
        *,
        marker_low: int,
        marker_high: int,
    ) -> tuple[list[int], str | None]:
        """Expand marker spec strings like ``1,3,7`` or ``1:10`` into display IDs."""
        marker_displays: list[int] = []
        seen_displays: set[int] = set()
        for part in str(raw).replace(";", ",").split(","):
            token = part.strip()
            if not token:
                continue
            try:
                if ":" in token:
                    start_s, end_s = [piece.strip() for piece in token.split(":", 1)]
                    range_start = int(start_s)
                    range_end = int(end_s)
                    step = 1 if range_start <= range_end else -1
                    expanded = range(range_start, range_end + step, step)
                else:
                    expanded = [int(token)]
            except ValueError:
                return [], f"Invalid marker number/range: {token}"
            for display_number in expanded:
                if not (marker_low <= display_number <= marker_high):
                    return [], (
                        f"Marker out of range ({marker_low}..{marker_high}): {display_number}"
                    )
                if display_number not in seen_displays:
                    marker_displays.append(display_number)
                    seen_displays.add(display_number)
        if not marker_displays:
            return [], "Enter at least one marker number."
        return marker_displays, None

    def _show_delete_marker_range_form() -> dict[str, str] | None:
        """Pygame form for deleting marker/keypoint IDs over an inclusive frame range."""
        marker_range = _marker_display_range_for_delete()
        if marker_range is None:
            return None

        current_w, current_h = display_size()
        font = pygame.font.SysFont("verdana", 14)
        title_font = pygame.font.SysFont("verdana", 16, bold=True)
        small_font = pygame.font.SysFont("verdana", 12)

        marker_low, marker_high = marker_range
        if selected_marker_idx >= 0:
            if template_mode != "free" and not one_line_mode:
                default_marker = (
                    int(fifa_start_keypoint) + selected_marker_idx + int(fifa_index_base)
                )
            else:
                default_marker = selected_marker_idx
        else:
            default_marker = marker_low
        default_marker = max(marker_low, min(default_marker, marker_high))

        inputs = {
            "Start Frame": str(frame_count + 1),
            "End Frame": str(frame_count + 1),
            "Marker Numbers": str(default_marker),
        }
        order = ["Start Frame", "End Frame", "Marker Numbers"]
        active_idx = 0

        dialog_w = 520
        dialog_h = 300
        dx = max(10, (current_w - dialog_w) // 2)
        dy = max(10, (current_h - dialog_h) // 2)
        field_x = dx + 210
        field_w = 160
        field_h = 30
        row_gap = 44
        first_y = dy + 92
        submit_rect = pygame.Rect(dx + 150, dy + dialog_h - 58, 95, 34)
        cancel_rect = pygame.Rect(dx + 275, dy + dialog_h - 58, 95, 34)

        def _draw() -> None:
            overlay = pygame.Surface((current_w, current_h))
            overlay.set_alpha(215)
            overlay.fill((0, 0, 0))
            screen.blit(overlay, (0, 0))

            dialog_rect = pygame.Rect(dx, dy, dialog_w, dialog_h)
            pygame.draw.rect(screen, (38, 38, 42), dialog_rect)
            pygame.draw.rect(screen, (135, 135, 145), dialog_rect, 2)

            title = title_font.render("Delete Marker Range", True, (255, 255, 255))
            screen.blit(title, (dx + 20, dy + 18))
            hint = small_font.render(
                "Frames 1-based/inclusive. Markers: 0,3,7 or 1:10 ranges.",
                True,
                (210, 210, 210),
            )
            screen.blit(hint, (dx + 20, dy + 48))
            range_hint = small_font.render(
                f"Marker range: {marker_low}..{marker_high} | Frame range: 1..{max(1, total_frames)}",
                True,
                (245, 210, 110),
            )
            screen.blit(range_hint, (dx + 20, dy + 66))

            for i, key in enumerate(order):
                y_row = first_y + i * row_gap
                label = font.render(f"{key}:", True, (225, 225, 225))
                screen.blit(label, (dx + 42, y_row + 6))
                rect = pygame.Rect(field_x, y_row, field_w, field_h)
                border = (255, 235, 120) if i == active_idx else (145, 145, 145)
                pygame.draw.rect(screen, (18, 18, 20), rect)
                pygame.draw.rect(screen, border, rect, 1)
                val = font.render(
                    inputs[key] + ("_" if i == active_idx else ""), True, (255, 255, 255)
                )
                screen.blit(val, (rect.x + 8, rect.y + 5))

            pygame.draw.rect(screen, (55, 145, 70), submit_rect)
            pygame.draw.rect(screen, (150, 55, 55), cancel_rect)
            screen.blit(
                font.render("Apply", True, (255, 255, 255)),
                (submit_rect.x + 24, submit_rect.y + 7),
            )
            screen.blit(
                font.render("Cancel", True, (255, 255, 255)),
                (cancel_rect.x + 20, cancel_rect.y + 7),
            )
            pygame.display.flip()

        while True:
            _draw()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    nonlocal running
                    running = False
                    return None
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return None
                    if event.key == pygame.K_TAB:
                        active_idx = (active_idx + 1) % len(order)
                    elif event.key == pygame.K_RETURN:
                        try:
                            return dict(inputs)
                        except ValueError:
                            return None
                    elif event.key == pygame.K_BACKSPACE:
                        key = order[active_idx]
                        inputs[key] = inputs[key][:-1]
                    elif pygame.K_0 <= event.key <= pygame.K_9:
                        key = order[active_idx]
                        inputs[key] += chr(event.key)
                    elif event.key in _PYGAME_KP_DIGIT:
                        key = order[active_idx]
                        inputs[key] += _PYGAME_KP_DIGIT[event.key]
                    elif order[active_idx] == "Marker Numbers" and event.unicode in {",", ":", " "}:
                        key = order[active_idx]
                        inputs[key] += event.unicode
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    mx, my = event.pos
                    for i, _key in enumerate(order):
                        y_row = first_y + i * row_gap
                        rect = pygame.Rect(field_x, y_row, field_w, field_h)
                        if rect.collidepoint(mx, my):
                            active_idx = i
                            break
                    if submit_rect.collidepoint(mx, my):
                        try:
                            return dict(inputs)
                        except ValueError:
                            return None
                    if cancel_rect.collidepoint(mx, my):
                        return None
            pygame.time.Clock().tick(30)

    def _delete_marker_range_dialog() -> tuple[bool, str]:
        """Delete one marker/keypoint slot over an inclusive user-selected frame range."""
        if not _can_edit_markers():
            return False, "VISUAL — Ctrl+I to edit"
        if labeling_mode:
            return False, "Exit Labeling mode first; Del Range edits keypoint markers."
        if total_frames <= 0:
            return False, "No frames available."
        if _max_marker_index_for_delete() < 0:
            return False, "No markers available to delete."

        values = _show_delete_marker_range_form()
        if values is None:
            return False, "Delete range cancelled."

        try:
            start_frame = int(values["Start Frame"]) - 1
            end_frame = int(values["End Frame"]) - 1
            markers_raw = str(values["Marker Numbers"])
        except (KeyError, TypeError, ValueError):
            return False, "Invalid delete range input."

        if start_frame > end_frame:
            start_frame, end_frame = end_frame, start_frame
        start_frame = max(0, min(start_frame, total_frames - 1))
        end_frame = max(0, min(end_frame, total_frames - 1))

        marker_range = _marker_display_range_for_delete()
        if marker_range is None:
            return False, "No marker range available."
        marker_low, marker_high = marker_range

        marker_displays, parse_error = _parse_marker_display_spec(
            markers_raw, marker_low=marker_low, marker_high=marker_high
        )
        if parse_error:
            return False, parse_error

        max_idx = _max_marker_index_for_delete()
        marker_indices: list[int] = []
        for display_number in marker_displays:
            marker_idx = _marker_display_to_internal_for_delete(display_number)
            if marker_idx < 0 or marker_idx > max_idx:
                return False, f"Marker {display_number} does not exist."
            marker_indices.append(marker_idx)

        make_backup()
        _push_undo()
        changed = 0
        had_coordinates = 0
        marker_index_set = set(marker_indices)

        if one_line_mode:
            for idx, marker in enumerate(one_line_markers):
                if idx not in marker_index_set or idx in deleted_markers:
                    continue
                if one_line_marker_source(marker) is not None:
                    continue  # clicked in another video: not in this frame range
                try:
                    f_num, x_val, y_val = int(marker[0]), marker[1], marker[2]
                except (TypeError, ValueError, IndexError):
                    continue
                if start_frame <= f_num <= end_frame:
                    deleted_markers.add(idx)
                    changed += 1
                    if x_val is not None and y_val is not None:
                        had_coordinates += 1
        else:
            if not isinstance(coordinates, dict):
                return False, "Marker data is not available."
            for f_num in range(start_frame, end_frame + 1):
                row = coordinates.get(f_num, [])
                deleted_here = deleted_positions.setdefault(f_num, set())
                for marker_idx in marker_indices:
                    if marker_idx >= len(row):
                        continue
                    if marker_idx not in deleted_here:
                        changed += 1
                        point = row[marker_idx]
                        if point is not None:
                            try:
                                if point[0] is not None and point[1] is not None:
                                    had_coordinates += 1
                            except (TypeError, IndexError):
                                pass
                    deleted_here.add(marker_idx)

        marker_label = ",".join(str(m) for m in marker_displays)
        if changed == 0:
            return False, (
                f"Markers {marker_label} not found in frames {start_frame + 1}-{end_frame + 1}."
            )
        return True, (
            f"Deleted markers {marker_label} in frames {start_frame + 1}-{end_frame + 1} "
            f"({had_coordinates} coordinate rows hidden)."
        )

    def _show_gap_fill_form() -> dict[str, str] | None:
        """Pygame form for Kalman/RTS or linear Gap Fill on one marker."""
        marker_range = _marker_display_range_for_delete()
        if marker_range is None:
            return None

        current_w, current_h = display_size()
        font = pygame.font.SysFont("verdana", 14)
        title_font = pygame.font.SysFont("verdana", 16, bold=True)
        small_font = pygame.font.SysFont("verdana", 12)

        marker_low, marker_high = marker_range
        if selected_marker_idx >= 0:
            if template_mode != "free" and not one_line_mode:
                default_marker = (
                    int(fifa_start_keypoint) + selected_marker_idx + int(fifa_index_base)
                )
            else:
                default_marker = selected_marker_idx
        else:
            default_marker = marker_low
        default_marker = max(marker_low, min(default_marker, marker_high))

        inputs = {
            "Start Frame": "1",
            "End Frame": str(total_frames),
            "Marker Number": str(default_marker),
            "Method (kalman/linear)": "kalman",
            "Max Gap Frames": "60",
        }
        order = [
            "Start Frame",
            "End Frame",
            "Marker Number",
            "Method (kalman/linear)",
            "Max Gap Frames",
        ]
        active_idx = 0

        dialog_w = 540
        dialog_h = 370
        dx = max(10, (current_w - dialog_w) // 2)
        dy = max(10, (current_h - dialog_h) // 2)
        field_x = dx + 230
        field_w = 170
        field_h = 28
        row_gap = 40
        first_y = dy + 78
        submit_rect = pygame.Rect(dx + 150, dy + dialog_h - 54, 100, 34)
        cancel_rect = pygame.Rect(dx + 270, dy + dialog_h - 54, 100, 34)

        clock = pygame.time.Clock()
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return None
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return None
                    if event.key == pygame.K_RETURN:
                        return dict(inputs)
                    if event.key == pygame.K_TAB:
                        step = -1 if (pygame.key.get_mods() & pygame.KMOD_SHIFT) else 1
                        active_idx = (active_idx + step) % len(order)
                    elif event.key == pygame.K_BACKSPACE:
                        key = order[active_idx]
                        inputs[key] = inputs[key][:-1]
                    elif event.unicode and event.unicode.isprintable():
                        key = order[active_idx]
                        inputs[key] += event.unicode
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    mx, my = event.pos
                    if submit_rect.collidepoint(mx, my):
                        return dict(inputs)
                    if cancel_rect.collidepoint(mx, my):
                        return None
                    for i, _name in enumerate(order):
                        rect = pygame.Rect(field_x, first_y + i * row_gap, field_w, field_h)
                        if rect.collidepoint(mx, my):
                            active_idx = i

            overlay = pygame.Surface((current_w, current_h), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 160))
            screen.blit(overlay, (0, 0))
            card = pygame.Rect(dx, dy, dialog_w, dialog_h)
            pygame.draw.rect(screen, (36, 42, 52), card, border_radius=8)
            pygame.draw.rect(screen, (80, 180, 120), card, 2, border_radius=8)
            screen.blit(
                title_font.render("Gap Fill — interpolate marker gaps", True, (255, 255, 255)),
                (dx + 18, dy + 14),
            )
            screen.blit(
                small_font.render(
                    "Fills interior gaps only (between anchors). Kalman/RTS = prediction.",
                    True,
                    (180, 200, 180),
                ),
                (dx + 18, dy + 42),
            )
            for i, name in enumerate(order):
                y = first_y + i * row_gap
                screen.blit(font.render(name, True, (220, 220, 220)), (dx + 18, y + 4))
                rect = pygame.Rect(field_x, y, field_w, field_h)
                pygame.draw.rect(screen, (55, 60, 70), rect, border_radius=3)
                border = (120, 220, 160) if i == active_idx else (90, 95, 105)
                pygame.draw.rect(screen, border, rect, 2, border_radius=3)
                screen.blit(
                    font.render(inputs[name], True, (255, 255, 255)), (rect.x + 8, rect.y + 4)
                )
            pygame.draw.rect(screen, (50, 140, 90), submit_rect, border_radius=4)
            pygame.draw.rect(screen, (120, 60, 60), cancel_rect, border_radius=4)
            screen.blit(
                font.render("Fill", True, (255, 255, 255)),
                font.render("Fill", True, (255, 255, 255)).get_rect(center=submit_rect.center),
            )
            screen.blit(
                font.render("Cancel", True, (255, 255, 255)),
                font.render("Cancel", True, (255, 255, 255)).get_rect(center=cancel_rect.center),
            )
            pygame.display.flip()
            clock.tick(30)

    def _gap_fill_marker_dialog() -> tuple[bool, str]:
        """Run Gap Fill (Kalman/RTS or linear) on a marker over a frame range."""
        if not _can_edit_markers():
            return False, "VISUAL — Ctrl+I to edit"
        if labeling_mode:
            return False, "Exit Labeling mode first; Gap Fill edits keypoint markers."
        if one_line_mode:
            return False, "Gap Fill is for normal marker slots (exit 1-line mode)."
        if not isinstance(coordinates, dict):
            return False, "Marker data is not available."
        if total_frames <= 0:
            return False, "No frames available."
        if _max_marker_index_for_delete() < 0:
            return False, "No markers available for Gap Fill."

        values = _show_gap_fill_form()
        if values is None:
            return False, "Gap Fill cancelled."

        try:
            start_frame = int(values["Start Frame"]) - 1
            end_frame = int(values["End Frame"]) - 1
            marker_display = int(str(values["Marker Number"]).strip())
            method_raw = str(values["Method (kalman/linear)"]).strip().lower() or "kalman"
            max_gap = int(str(values["Max Gap Frames"]).strip() or "60")
        except (KeyError, TypeError, ValueError):
            return False, "Invalid Gap Fill input."

        if start_frame > end_frame:
            start_frame, end_frame = end_frame, start_frame
        start_frame = max(0, min(start_frame, total_frames - 1))
        end_frame = max(0, min(end_frame, total_frames - 1))

        marker_range = _marker_display_range_for_delete()
        if marker_range is None:
            return False, "No marker range available."
        marker_low, marker_high = marker_range
        if not (marker_low <= marker_display <= marker_high):
            return False, f"Marker out of range ({marker_low}..{marker_high})."
        marker_idx = _marker_display_to_internal_for_delete(marker_display)

        method = "linear" if method_raw.startswith("lin") else "kalman_rts"

        make_backup()
        _push_undo()
        n_filled, msg = gap_fill_marker_coordinates(
            coordinates,
            deleted_positions,
            marker_idx=marker_idx,
            total_frames=total_frames,
            fps=float(fps) if fps else 60.0,
            method=method,
            max_gap=max(0, max_gap),
            start_frame=start_frame,
            end_frame=end_frame,
        )
        return n_filled > 0, msg

    def _show_swap_marker_range_form() -> dict[str, str] | None:
        """Pygame form for swapping paired marker/keypoint IDs over frame range."""
        marker_range = _marker_display_range_for_delete()
        if marker_range is None:
            return None

        current_w, current_h = display_size()
        font = pygame.font.SysFont("verdana", 14)
        title_font = pygame.font.SysFont("verdana", 16, bold=True)
        small_font = pygame.font.SysFont("verdana", 12)

        marker_low, marker_high = marker_range
        default_a = marker_low
        default_b = min(marker_high, marker_low + 1)
        if selected_marker_idx >= 0:
            if template_mode != "free" and not one_line_mode:
                default_a = int(fifa_start_keypoint) + selected_marker_idx + int(fifa_index_base)
            else:
                default_a = selected_marker_idx
            default_a = max(marker_low, min(default_a, marker_high))
            default_b = (
                min(marker_high, default_a + 1)
                if default_a < marker_high
                else max(marker_low, default_a - 1)
            )

        inputs = {
            "Start Frame": str(frame_count + 1),
            "End Frame": str(frame_count + 1),
            "Markers A": str(default_a),
            "Markers B": str(default_b),
        }
        order = ["Start Frame", "End Frame", "Markers A", "Markers B"]
        active_idx = 0

        dialog_w = 580
        dialog_h = 350
        dx = max(10, (current_w - dialog_w) // 2)
        dy = max(10, (current_h - dialog_h) // 2)
        field_x = dx + 210
        field_w = 220
        field_h = 30
        row_gap = 44
        first_y = dy + 98
        submit_rect = pygame.Rect(dx + 172, dy + dialog_h - 58, 95, 34)
        cancel_rect = pygame.Rect(dx + 302, dy + dialog_h - 58, 95, 34)

        def _draw() -> None:
            overlay = pygame.Surface((current_w, current_h))
            overlay.set_alpha(215)
            overlay.fill((0, 0, 0))
            screen.blit(overlay, (0, 0))

            dialog_rect = pygame.Rect(dx, dy, dialog_w, dialog_h)
            pygame.draw.rect(screen, (34, 38, 48), dialog_rect)
            pygame.draw.rect(screen, (135, 145, 165), dialog_rect, 2)

            title = title_font.render("Swap Marker Range", True, (255, 255, 255))
            screen.blit(title, (dx + 20, dy + 18))
            hint1 = small_font.render(
                "Pairs by position: A[0]<->B[0], A[1]<->B[1]. Use 26,28 and 27,29.",
                True,
                (215, 220, 230),
            )
            hint2 = small_font.render(
                "Ranges expand as vectors: A=1:10 with B=11:20 swaps 1<->11 ... 10<->20.",
                True,
                (215, 220, 230),
            )
            screen.blit(hint1, (dx + 20, dy + 48))
            screen.blit(hint2, (dx + 20, dy + 66))
            range_hint = small_font.render(
                f"Marker range: {marker_low}..{marker_high} | Frame range: 1..{max(1, total_frames)}",
                True,
                (245, 210, 110),
            )
            screen.blit(range_hint, (dx + 20, dy + 82))

            for i, key in enumerate(order):
                y_row = first_y + i * row_gap
                label = font.render(f"{key}:", True, (225, 225, 225))
                screen.blit(label, (dx + 42, y_row + 6))
                rect = pygame.Rect(field_x, y_row, field_w, field_h)
                border = (255, 235, 120) if i == active_idx else (145, 145, 145)
                pygame.draw.rect(screen, (18, 20, 26), rect)
                pygame.draw.rect(screen, border, rect, 1)
                val = font.render(
                    inputs[key] + ("_" if i == active_idx else ""), True, (255, 255, 255)
                )
                screen.blit(val, (rect.x + 8, rect.y + 5))

            pygame.draw.rect(screen, (55, 145, 70), submit_rect)
            pygame.draw.rect(screen, (150, 55, 55), cancel_rect)
            screen.blit(
                font.render("Apply", True, (255, 255, 255)),
                (submit_rect.x + 24, submit_rect.y + 7),
            )
            screen.blit(
                font.render("Cancel", True, (255, 255, 255)),
                (cancel_rect.x + 20, cancel_rect.y + 7),
            )
            pygame.display.flip()

        while True:
            _draw()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    nonlocal running
                    running = False
                    return None
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return None
                    if event.key == pygame.K_TAB:
                        active_idx = (active_idx + 1) % len(order)
                    elif event.key == pygame.K_RETURN:
                        return dict(inputs)
                    elif event.key == pygame.K_BACKSPACE:
                        key = order[active_idx]
                        inputs[key] = inputs[key][:-1]
                    elif pygame.K_0 <= event.key <= pygame.K_9:
                        key = order[active_idx]
                        inputs[key] += chr(event.key)
                    elif event.key in _PYGAME_KP_DIGIT:
                        key = order[active_idx]
                        inputs[key] += _PYGAME_KP_DIGIT[event.key]
                    elif order[active_idx] in {"Markers A", "Markers B"} and event.unicode in {
                        ",",
                        ":",
                        " ",
                    }:
                        key = order[active_idx]
                        inputs[key] += event.unicode
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    mx, my = event.pos
                    for i, _key in enumerate(order):
                        y_row = first_y + i * row_gap
                        rect = pygame.Rect(field_x, y_row, field_w, field_h)
                        if rect.collidepoint(mx, my):
                            active_idx = i
                            break
                    if submit_rect.collidepoint(mx, my):
                        return dict(inputs)
                    if cancel_rect.collidepoint(mx, my):
                        return None
            pygame.time.Clock().tick(30)

    def _swap_marker_range_dialog() -> tuple[bool, str]:
        """Swap paired marker/keypoint slots over an inclusive frame range."""
        if not _can_edit_markers():
            return False, "VISUAL — Ctrl+I to edit"
        if labeling_mode:
            return False, "Exit Labeling mode first; Swap Range edits keypoint markers."
        if one_line_mode:
            return False, "Swap Range is available in normal/template marker mode, not 1-line mode."
        if total_frames <= 0:
            return False, "No frames available."
        if _max_marker_index_for_delete() < 1:
            return False, "Need at least two marker slots to swap."
        if not isinstance(coordinates, dict):
            return False, "Marker data is not available."

        values = _show_swap_marker_range_form()
        if values is None:
            return False, "Swap range cancelled."

        try:
            start_frame = int(values["Start Frame"]) - 1
            end_frame = int(values["End Frame"]) - 1
            markers_a_raw = str(values["Markers A"])
            markers_b_raw = str(values["Markers B"])
        except (KeyError, TypeError, ValueError):
            return False, "Invalid swap range input."

        if start_frame > end_frame:
            start_frame, end_frame = end_frame, start_frame
        start_frame = max(0, min(start_frame, total_frames - 1))
        end_frame = max(0, min(end_frame, total_frames - 1))

        marker_range = _marker_display_range_for_delete()
        if marker_range is None:
            return False, "No marker range available."
        marker_low, marker_high = marker_range
        markers_a, err_a = _parse_marker_display_spec(
            markers_a_raw, marker_low=marker_low, marker_high=marker_high
        )
        if err_a:
            return False, f"Markers A: {err_a}"
        markers_b, err_b = _parse_marker_display_spec(
            markers_b_raw, marker_low=marker_low, marker_high=marker_high
        )
        if err_b:
            return False, f"Markers B: {err_b}"
        if len(markers_a) != len(markers_b):
            return False, (
                f"Markers A and B must have same length ({len(markers_a)} != {len(markers_b)})."
            )

        pairs_display = list(zip(markers_a, markers_b, strict=True))
        flat_displays = [m for pair in pairs_display for m in pair]
        if len(set(flat_displays)) != len(flat_displays):
            return False, "Each marker can appear only once across all swap pairs."
        if any(a == b for a, b in pairs_display):
            return False, "Cannot swap a marker with itself."

        max_idx = _max_marker_index_for_delete()
        pairs_idx: list[tuple[int, int]] = []
        for a_display, b_display in pairs_display:
            a_idx = _marker_display_to_internal_for_delete(a_display)
            b_idx = _marker_display_to_internal_for_delete(b_display)
            if a_idx < 0 or b_idx < 0 or a_idx > max_idx or b_idx > max_idx:
                return False, f"Invalid swap pair: {a_display}<->{b_display}"
            pairs_idx.append((a_idx, b_idx))

        make_backup()
        _push_undo()
        swap_count = 0
        for f_num in range(start_frame, end_frame + 1):
            row = coordinates.get(f_num, [])
            deleted_here = deleted_positions.setdefault(f_num, set())
            for a_idx, b_idx in pairs_idx:
                if max(a_idx, b_idx) >= len(row):
                    continue
                row[a_idx], row[b_idx] = row[b_idx], row[a_idx]
                a_deleted = a_idx in deleted_here
                b_deleted = b_idx in deleted_here
                if b_deleted:
                    deleted_here.add(a_idx)
                else:
                    deleted_here.discard(a_idx)
                if a_deleted:
                    deleted_here.add(b_idx)
                else:
                    deleted_here.discard(b_idx)
                swap_count += 1

        if swap_count == 0:
            return (
                False,
                f"No matching marker pairs found in frames {start_frame + 1}-{end_frame + 1}.",
            )
        pairs_label = ", ".join(f"{a}<->{b}" for a, b in pairs_display)
        return True, (
            f"Swapped {pairs_label} in frames {start_frame + 1}-{end_frame + 1} "
            f"({swap_count} frame-pair swaps)."
        )

    def _run_geometric_tracker_action() -> tuple[bool, str]:
        """Wizard: ask TOML|rectangle + mapping/dims, run planar tracker with
        ``--debug-viz``, reload imputed markers, enable live wireframe overlay."""
        nonlocal coordinates, labels
        nonlocal geom_overlay_enabled, geom_overlay_geometry, geom_overlay_H
        nonlocal geom_overlay_debug_video

        if total_frames <= 0:
            return False, "No frames available."
        if not isinstance(coordinates, dict):
            return False, "Marker data is not available."

        try:
            from vaila.planar_geometry_tracker import (
                default_identity_mapping,
                geometry_bounding_box,
                load_homographies_npz,
                load_target_geometry,
                parse_marker_geom_mapping,
                remap_measurements_csv,
                scale_target_geometry,
                write_rectangle_toml,
                write_target_geometry_toml,
            )
        except ImportError:
            from planar_geometry_tracker import (  # type: ignore[no-redef]
                default_identity_mapping,
                geometry_bounding_box,
                load_homographies_npz,
                load_target_geometry,
                parse_marker_geom_mapping,
                remap_measurements_csv,
                scale_target_geometry,
                write_rectangle_toml,
                write_target_geometry_toml,
            )

        mode_raw = show_input_dialog(
            "Geo Homog: 1=TOML profile  2=Rectangle (4 corners + W/H)",
            "1",
        )
        if mode_raw is None:
            return False, "Geo Homog cancelled."
        mode = (mode_raw.strip() or "1")[0]

        _flush_save_message(screen, "Saving markers for Geo Homog...")
        output_file = save_coordinates(
            video_path,
            coordinates,
            total_frames,
            deleted_positions,
            is_sequential=sequential_mode,
            fixed_keypoints_count=(fifa_fixed_keypoints if template_mode != "free" else None),
            keypoint_start_idx=(fifa_start_keypoint if template_mode != "free" else 0),
            keypoint_index_base=(fifa_index_base if template_mode != "free" else 0),
            coord_format=coord_format,
            coord_decimals=coord_decimals,
        )

        base_dir = os.path.dirname(video_path)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(base_dir, f"processed_geom_{stamp}")
        os.makedirs(output_dir, exist_ok=True)
        session_toml = os.path.join(output_dir, "session_geometry.toml")
        session_csv = os.path.join(output_dir, "session_measurements.csv")
        targets_dir = os.path.join(os.path.dirname(__file__), "models", "planar_targets")

        try:
            src_df = pd.read_csv(output_file)
            marker_ids = set(_vaila_pitch_p_indices_from_columns(src_df.columns))
        except Exception as exc:
            return False, f"Could not read saved markers CSV: {exc}"
        if len(marker_ids) < 4:
            return False, "Need at least 4 markers with coordinates for Geo Homog."

        mapping: dict[int, int] = {}
        geometry = None

        if mode == "2":
            ids_raw = show_input_dialog(
                "4 marker IDs SW,SE,NE,NW (CSV pN indices)",
                "0,1,2,3",
            )
            if ids_raw is None:
                return False, "Geo Homog cancelled."
            try:
                parts = [int(p.strip()) for p in ids_raw.replace(";", ",").split(",") if p.strip()]
                if len(parts) != 4:
                    raise ValueError("need exactly 4 IDs")
                for mid in parts:
                    if mid not in marker_ids:
                        raise ValueError(f"marker {mid} not in saved CSV columns")
            except ValueError as exc:
                return False, f"Invalid marker IDs: {exc}"

            wh_raw = show_input_dialog("Rectangle width,height (meters)", "1.0,1.0")
            if wh_raw is None:
                return False, "Geo Homog cancelled."
            try:
                wh_parts = [
                    float(p.strip()) for p in wh_raw.replace(";", ",").split(",") if p.strip()
                ]
                if len(wh_parts) != 2:
                    raise ValueError("need width,height")
                width_m, height_m = wh_parts
                if width_m <= 0 or height_m <= 0:
                    raise ValueError("width/height must be positive")
            except ValueError as exc:
                return False, f"Invalid dimensions: {exc}"

            geometry = write_rectangle_toml(session_toml, width_m, height_m)
            mapping = {parts[i]: i for i in range(4)}
        else:
            profile_raw = show_input_dialog(
                "Profile: 1=tatame_1x1m  2=soccerfield_broadcast  3=browse",
                "1",
            )
            if profile_raw is None:
                return False, "Geo Homog cancelled."
            profile_choice = (profile_raw.strip() or "1")[0]
            if profile_choice == "2":
                toml_path = os.path.join(targets_dir, "soccerfield_broadcast.toml")
            elif profile_choice == "3":
                toml_path = pygame_file_dialog(
                    initial_dir=targets_dir,
                    file_extensions=[".toml"],
                    restore_screen=screen,
                )
                if not toml_path:
                    try:
                        from tkinter import Tk, filedialog

                        root = Tk()
                        root.withdraw()
                        toml_path = filedialog.askopenfilename(
                            title="Select target-geometry TOML",
                            initialdir=targets_dir,
                            filetypes=[("TOML", "*.toml"), ("All", "*.*")],
                        )
                        root.destroy()
                    except Exception:
                        toml_path = ""
                if not toml_path:
                    return False, "Geo Homog cancelled (no TOML)."
            else:
                toml_path = os.path.join(targets_dir, "tatame_1x1m.toml")

            try:
                geometry = load_target_geometry(toml_path)
            except Exception as exc:
                return False, f"Failed to load TOML: {exc}"

            print(">> vaila/getpixelvideo: Geo Homog geometry points:")
            for pid in geometry.sorted_ids:
                pt = geometry.points[pid]
                print(f">>   geom {pid}: {pt.name}  ({pt.x:g}, {pt.y:g})")

            default_map = default_identity_mapping(geometry, marker_ids)
            if len(default_map) >= 4:
                default_str = ",".join(f"{m}:{g}" for m, g in sorted(default_map.items()))
            else:
                m_sorted = sorted(marker_ids)[:4]
                g_sorted = geometry.sorted_ids[:4]
                default_str = ",".join(f"{m}:{g}" for m, g in zip(m_sorted, g_sorted, strict=True))

            map_raw = show_input_dialog(
                "Map marker:geom pairs (>=4), e.g. 0:0,1:1,2:2,3:3",
                default_str,
            )
            if map_raw is None:
                return False, "Geo Homog cancelled."
            try:
                mapping = parse_marker_geom_mapping(map_raw if map_raw.strip() else default_str)
                if len(mapping) < 4:
                    raise ValueError("need at least 4 pairs")
                for mid, gid in mapping.items():
                    if mid not in marker_ids:
                        raise ValueError(f"marker {mid} missing in CSV")
                    if gid not in geometry.points:
                        raise ValueError(f"geom id {gid} not in profile")
            except ValueError as exc:
                return False, f"Invalid mapping: {exc}"

            min_x, min_y, max_x, max_y = geometry_bounding_box(geometry)
            old_w = max_x - min_x
            old_h = max_y - min_y
            scale_raw = show_input_dialog(
                f"Optional resize W,H meters (Enter keeps {old_w:g}x{old_h:g})",
                "",
            )
            if scale_raw is None:
                return False, "Geo Homog cancelled."
            if scale_raw.strip():
                try:
                    wh_parts = [
                        float(p.strip())
                        for p in scale_raw.replace(";", ",").split(",")
                        if p.strip()
                    ]
                    if len(wh_parts) != 2:
                        raise ValueError("need width,height")
                    new_w, new_h = wh_parts
                    geometry = scale_target_geometry(geometry, new_w, new_h)
                except ValueError as exc:
                    return False, f"Invalid resize: {exc}"
            write_target_geometry_toml(geometry, session_toml)

        try:
            remap_measurements_csv(output_file, mapping, session_csv)
        except Exception as exc:
            return False, f"Remap failed: {exc}"

        print(">> vaila/getpixelvideo: Geo Homog session files written:")
        print(f">>   TOML: {session_toml}")
        print(f">>   CSV:  {session_csv}")
        print(">>   Edit them in a terminal (imagination! / uv venv), then continue.")
        edit_ok = show_input_dialog(
            "Edit session TOML/CSV in terminal, then Enter to run (Esc=cancel)",
            "",
        )
        if edit_ok is None:
            return False, "Geo Homog cancelled at edit step."

        # Re-read — user may have edited metric coords or the measurements CSV.
        try:
            geometry = load_target_geometry(session_toml)
        except Exception as exc:
            return False, f"Re-read session TOML failed: {exc}"
        if not os.path.isfile(session_csv):
            return False, f"Session measurements CSV missing: {session_csv}"

        cmd = [
            sys.executable,
            "-m",
            "vaila.planar_geometry_tracker",
            "--config",
            session_toml,
            "--measurements-csv",
            session_csv,
            "--video-path",
            video_path,
            "--output-dir",
            output_dir,
            "--debug-viz",
        ]
        print(">> vaila/getpixelvideo: Geo Homog -- equivalent CLI:")
        print(f">>   {' '.join(cmd)}")
        _flush_save_message(screen, "Calculating Planar Geometry & Homography...")
        try:
            subprocess.run(cmd, check=True)
        except Exception as exc:
            print(f">> vaila/getpixelvideo: Geo Homog error: {exc}")
            return False, f"Geometry Tracker error: {exc}"

        imputed_path = os.path.join(output_dir, "session_measurements_imputed.csv")
        npz_path = os.path.join(output_dir, "homographies.npz")
        debug_video = os.path.join(output_dir, "debug_projected_wireframe.mp4")
        if not os.path.isfile(imputed_path) or not os.path.isfile(npz_path):
            return (
                False,
                f"Geo Homog finished but outputs missing in {os.path.basename(output_dir)}",
            )

        try:
            imputed_df = pd.read_csv(imputed_path)
            coordinates, labels = load_vaila_p_xy_markers_df(imputed_df, total_frames=total_frames)
            geom_overlay_H = load_homographies_npz(npz_path)
            geom_overlay_geometry = geometry
            geom_overlay_enabled = True
            geom_overlay_debug_video = debug_video if os.path.isfile(debug_video) else ""
        except Exception as exc:
            print(f">> vaila/getpixelvideo: Geo Homog reload/overlay error: {exc}")
            return False, f"Tracker OK but reload failed: {exc}"

        print(f">> vaila/getpixelvideo: Geo Homog DONE. Results in: {output_dir}")
        if geom_overlay_debug_video:
            print(f">>   debug video: {geom_overlay_debug_video}")

        stem = os.path.splitext(os.path.basename(video_path))[0]
        geom_markers_name = f"{stem}_geom_dlt_markers.csv"
        save_prompt = show_input_dialog(
            f"Save DLT geometry markers to {geom_markers_name}? (Enter=yes, Esc=memory only)",
            "yes",
        )
        if save_prompt is not None:
            saved = save_coordinates(
                video_path,
                coordinates,
                total_frames,
                deleted_positions,
                is_sequential=sequential_mode,
                fixed_keypoints_count=(fifa_fixed_keypoints if template_mode != "free" else None),
                keypoint_start_idx=(fifa_start_keypoint if template_mode != "free" else 0),
                keypoint_index_base=(fifa_index_base if template_mode != "free" else 0),
                coord_format=coord_format,
                output_file=os.path.join(output_dir, geom_markers_name),
            )
            try:
                import shutil

                vid_copy = os.path.join(os.path.dirname(video_path), geom_markers_name)
                shutil.copyfile(saved, vid_copy)
            except Exception:
                pass
            print(f">> vaila/getpixelvideo: Geo Homog saved markers → {saved}")
            return True, (
                f"Geo Homog OK → {os.path.basename(output_dir)}; "
                f"saved {os.path.basename(saved)} (Shift+G toggles overlay)"
            )

        return True, (
            f"Geo Homog OK → {os.path.basename(output_dir)} "
            f"(in memory only; Shift+G toggles overlay)"
        )

    def _deprecated_show_swap_dialog(current_frame, total_fr):
        """
        Show dialog to swap two markers over a frame range.
        Returns: dict with start_frame, end_frame, marker_1, marker_2, or None.
        """
        font = pygame.font.SysFont("verdana", 14)

        # Default values (1-based for user display)
        inputs = {
            "Start Frame": str(current_frame + 1),
            "End Frame": str(min(current_frame + 21, total_fr)),
            "Marker 1 ID": "1",
            "Marker 2 ID": "2",
        }
        order = ["Start Frame", "End Frame", "Marker 1 ID", "Marker 2 ID"]
        active_idx = 0

        box_width = 200
        box_height = 30
        margin = 10
        dialog_width = 400
        dialog_height = 300

        waiting = True
        while waiting:
            # Draw Overlay
            overlay = pygame.Surface((window_width, window_height + control_panel_height))
            overlay.set_alpha(200)
            overlay.fill((0, 0, 0))
            screen.blit(overlay, (0, 0))

            # Dialog Box Background
            dx = (window_width - dialog_width) // 2
            dy = (window_height - dialog_height) // 2
            pygame.draw.rect(screen, (40, 40, 40), (dx, dy, dialog_width, dialog_height))
            pygame.draw.rect(screen, (100, 100, 100), (dx, dy, dialog_width, dialog_height), 2)

            # Title
            title = font.render("Swap Markers", True, (255, 255, 255))
            screen.blit(title, (dx + 20, dy + 20))

            # Draw Fields
            start_y = dy + 60
            for i, key in enumerate(order):
                # Label
                label = font.render(key + ":", True, (200, 200, 200))
                screen.blit(label, (dx + 30, start_y + i * (box_height + margin) + 5))

                # Input Box
                bx = dx + 180
                by = start_y + i * (box_height + margin)
                color = (255, 255, 255) if i == active_idx else (150, 150, 150)
                pygame.draw.rect(screen, (20, 20, 20), (bx, by, box_width - 40, box_height))
                pygame.draw.rect(screen, color, (bx, by, box_width - 40, box_height), 1)

                val_surf = font.render(inputs[key], True, (255, 255, 255))
                screen.blit(val_surf, (bx + 5, by + 5))

            # Submit Button
            submit_rect = pygame.Rect(dx + 100, dy + dialog_height - 50, 80, 30)
            cancel_rect = pygame.Rect(dx + 220, dy + dialog_height - 50, 80, 30)

            pygame.draw.rect(screen, (50, 150, 50), submit_rect)
            pygame.draw.rect(screen, (150, 50, 50), cancel_rect)

            submit_txt = font.render("Apply", True, (255, 255, 255))
            cancel_txt = font.render("Cancel", True, (255, 255, 255))

            screen.blit(submit_txt, (submit_rect.x + 20, submit_rect.y + 5))
            screen.blit(cancel_txt, (cancel_rect.x + 15, cancel_rect.y + 5))

            pygame.display.flip()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    waiting = False
                    return None

                if event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button != 1:
                        continue
                    mx, my = event.pos
                    # Check fields
                    for i, _ in enumerate(order):
                        by = start_y + i * (box_height + margin)
                        bx = dx + 180
                        rect = pygame.Rect(bx, by, box_width - 40, box_height)
                        if rect.collidepoint(mx, my):
                            active_idx = i

                    if submit_rect.collidepoint(mx, my):
                        waiting = False
                        try:
                            return {
                                "start_frame": int(inputs["Start Frame"]) - 1,
                                "end_frame": int(inputs["End Frame"]) - 1,
                                "marker_1": int(inputs["Marker 1 ID"])
                                - 1,  # Convert 1-based to 0-based
                                "marker_2": int(inputs["Marker 2 ID"]) - 1,
                            }
                        except ValueError:
                            print("Invalid input")
                            return None

                    if cancel_rect.collidepoint(mx, my):
                        waiting = False
                        return None

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        waiting = False
                        return None
                    elif event.key == pygame.K_TAB:
                        active_idx = (active_idx + 1) % 4
                    elif event.key == pygame.K_RETURN:
                        # Try submit
                        waiting = False
                        try:
                            return {
                                "start_frame": int(inputs["Start Frame"]),
                                "end_frame": int(inputs["End Frame"]),
                                "marker_1": int(inputs["Marker 1 ID"]) - 1,
                                "marker_2": int(inputs["Marker 2 ID"]) - 1,
                            }
                        except ValueError:
                            return None
                    elif event.key == pygame.K_BACKSPACE:
                        key = order[active_idx]
                        inputs[key] = inputs[key][:-1]
                    else:
                        key = order[active_idx]
                        if event.unicode.isnumeric():
                            inputs[key] += event.unicode
        return None

    def show_multi_swap_dialog(current_frame, total_fr, active_rules, markers_labels):
        """
        Show advanced Multi-Swap Manager Dialog.
        Allows selecting multiple pairs from a list and managing rules.
        """
        dialog_w, dialog_h = 900, 600
        d_surf = pygame.display.set_mode((dialog_w, dialog_h), pygame.RESIZABLE)
        pygame.display.set_caption("Multi-Swap Manager")

        font = pygame.font.SysFont("verdana", 14)
        title_font = pygame.font.SysFont("verdana", 16, bold=True)

        # Colors
        BG = (30, 30, 30)
        PANEL = (50, 50, 50)
        TEXT = (220, 220, 220)
        BTN_GREEN = (50, 150, 50)
        BTN_RED = (150, 50, 50)
        BTN_BLUE = (50, 80, 150)

        # Internal State
        temp_rules = active_rules.copy()  # List of dicts

        # Selection State
        selected_m1 = None  # Index
        selected_m2 = None  # Index

        # Frame Inputs
        input_start = str(current_frame + 1)
        input_end = str(min(current_frame + 21, total_fr))
        active_input = None  # 'start' or 'end'

        # Helper to draw text input
        def draw_input(surface, rect, text, active):
            color = (100, 150, 255) if active else (100, 100, 100)
            pygame.draw.rect(surface, color, rect, 1)
            txt_surf = font.render(text, True, TEXT)
            surface.blit(txt_surf, (rect.x + 5, rect.y + 5))

        # Helper to draw button
        def draw_button(surface, rect, text, color, hover=False):
            c = (
                (min(color[0] + 30, 255), min(color[1] + 30, 255), min(color[2] + 30, 255))
                if hover
                else color
            )
            pygame.draw.rect(surface, c, rect)
            txt = font.render(text, True, (255, 255, 255))
            surface.blit(
                txt,
                (
                    rect.x + (rect.w - txt.get_width()) // 2,
                    rect.y + (rect.h - txt.get_height()) // 2,
                ),
            )

        # Scroll state
        scroll_markers = 0
        scroll_rules = 0

        # Ensure labels are sufficient
        max_idx = 0
        if coordinates:
            for f_pts in coordinates.values():
                max_idx = max(max_idx, len(f_pts))

        display_labels = markers_labels.copy()
        if len(display_labels) < max_idx:
            for i in range(len(display_labels), max_idx):
                display_labels.append(f"Pixel {i}")

        running = True
        while running:
            mx, my = pygame.mouse.get_pos()
            d_surf.fill(BG)

            # --- Left Panel: Markers List ---
            left_panel = pygame.Rect(10, 40, 300, dialog_h - 50)
            pygame.draw.rect(d_surf, PANEL, left_panel)
            d_surf.blit(title_font.render("Select Pair (Click 2)", True, TEXT), (10, 10))

            # Draw markers
            item_h = 30
            visible_count = left_panel.h // item_h

            for i in range(len(display_labels)):
                idx = i  # 0-based index
                if i < scroll_markers or i >= scroll_markers + visible_count:
                    continue

                y = left_panel.y + (i - scroll_markers) * item_h
                r = pygame.Rect(left_panel.x, y, left_panel.w, item_h - 1)

                # Determine color based on selection
                color = PANEL
                if idx == selected_m1:
                    color = (50, 100, 50)  # Greenish for first
                elif idx == selected_m2:
                    color = (100, 50, 50)  # Reddish for second
                elif r.collidepoint(mx, my):
                    color = (70, 70, 70)

                pygame.draw.rect(d_surf, color, r)

                # Text: "1: Left Hip"
                lbl = display_labels[i]
                d_surf.blit(font.render(f"{i}: {lbl}", True, TEXT), (r.x + 10, r.y + 5))

            # --- Right Panel: Controls & Rules ---

            # Frame Range
            start_icon = font.render("Start Frame:", True, TEXT)
            d_surf.blit(start_icon, (330, 40))
            rect_start = pygame.Rect(430, 35, 100, 30)
            draw_input(d_surf, rect_start, input_start, active_input == "start")

            end_icon = font.render("End Frame:", True, TEXT)
            d_surf.blit(end_icon, (550, 40))
            rect_end = pygame.Rect(650, 35, 100, 30)
            draw_input(d_surf, rect_end, input_end, active_input == "end")

            # Selection Info
            sel_txt = "Selection: None"
            if selected_m1 is not None:
                l1 = display_labels[selected_m1]
                sel_txt = f"1: {l1}"
            if selected_m2 is not None:
                l2 = display_labels[selected_m2]
                sel_txt += f"  <-->  2: {l2}"
            d_surf.blit(font.render(sel_txt, True, (255, 200, 100)), (330, 80))

            # Add Swap Button
            btn_add = pygame.Rect(330, 110, 120, 35)
            draw_button(d_surf, btn_add, "Add Swap", BTN_BLUE, btn_add.collidepoint(mx, my))

            # Rules List
            d_surf.blit(
                title_font.render(f"Planned Swaps ({len(temp_rules)})", True, TEXT), (330, 160)
            )
            rule_panel = pygame.Rect(330, 190, 550, dialog_h - 260)
            pygame.draw.rect(d_surf, PANEL, rule_panel)

            rule_vis_count = rule_panel.h // 25
            for i, rule in enumerate(temp_rules):
                if i < scroll_rules or i >= scroll_rules + rule_vis_count:
                    continue
                y = rule_panel.y + (i - scroll_rules) * 25
                # Label indices: rule indices are 0-based, display as 1-based or Label name
                m1_idx = rule["marker_1"]
                m2_idx = rule["marker_2"]
                m1_name = (
                    display_labels[m1_idx] if m1_idx < len(display_labels) else f"Pixel {m1_idx}"
                )
                m2_name = (
                    display_labels[m2_idx] if m2_idx < len(display_labels) else f"Pixel {m2_idx}"
                )

                txt = f"[{rule['start_frame'] + 1}-{rule['end_frame'] + 1}] {m1_name} <-> {m2_name}"
                d_surf.blit(font.render(txt, True, TEXT), (rule_panel.x + 5, y + 2))

                # Delete X
                del_rect = pygame.Rect(rule_panel.right - 30, y, 25, 25)
                d_surf.blit(font.render("X", True, (255, 100, 100)), (del_rect.x + 5, del_rect.y))

            # Bottom Controls
            btn_apply = pygame.Rect(dialog_w - 150, dialog_h - 50, 130, 40)
            draw_button(d_surf, btn_apply, "Apply All", BTN_GREEN, btn_apply.collidepoint(mx, my))

            btn_cancel = pygame.Rect(dialog_w - 290, dialog_h - 50, 130, 40)
            draw_button(d_surf, btn_cancel, "Cancel", BTN_RED, btn_cancel.collidepoint(mx, my))

            btn_save = pygame.Rect(330, dialog_h - 50, 100, 40)
            draw_button(d_surf, btn_save, "Save TOML", BTN_BLUE, btn_save.collidepoint(mx, my))

            btn_load = pygame.Rect(440, dialog_h - 50, 100, 40)
            draw_button(d_surf, btn_load, "Load TOML", BTN_BLUE, btn_load.collidepoint(mx, my))

            pygame.display.flip()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return None

                elif event.type == pygame.VIDEORESIZE:
                    dialog_w, dialog_h = event.w, event.h
                    d_surf = pygame.display.set_mode((dialog_w, dialog_h), pygame.RESIZABLE)

                if event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:  # Left Click
                        # Handle Inputs
                        if rect_start.collidepoint(mx, my):
                            active_input = "start"
                        elif rect_end.collidepoint(mx, my):
                            active_input = "end"
                        else:
                            active_input = None

                        # Handle Marker List
                        if left_panel.collidepoint(mx, my):
                            idx = (my - left_panel.y) // item_h + scroll_markers
                            if 0 <= idx < len(display_labels):
                                if selected_m1 is None:
                                    selected_m1 = idx
                                elif selected_m2 is None and idx != selected_m1:
                                    selected_m2 = idx
                                else:
                                    # Reset if both selected or clicking same
                                    selected_m1 = idx
                                    selected_m2 = None

                        # Handle Add
                        if (
                            btn_add.collidepoint(mx, my)
                            and selected_m1 is not None
                            and selected_m2 is not None
                        ):
                            try:
                                s = int(input_start) - 1
                                e = int(input_end) - 1
                                temp_rules.append(
                                    {
                                        "start_frame": s,
                                        "end_frame": e,
                                        "marker_1": selected_m1,
                                        "marker_2": selected_m2,
                                    }
                                )
                                # Reset selection
                                selected_m1 = None
                                selected_m2 = None
                            except ValueError:
                                print("Invalid frame range")

                        # Handle Delete Rule
                        if rule_panel.collidepoint(mx, my):
                            ridx = (my - rule_panel.y) // 25 + scroll_rules
                            if 0 <= ridx < len(temp_rules) and mx > rule_panel.right - 30:
                                temp_rules.pop(ridx)

                        # Handle Footer
                        if btn_apply.collidepoint(mx, my):
                            return temp_rules
                        if btn_cancel.collidepoint(mx, my):
                            return None

                        # Save/Load
                        if btn_save.collidepoint(mx, my):
                            return ("SAVE", temp_rules)

                        if btn_load.collidepoint(mx, my):
                            return ("LOAD", temp_rules)

                    elif event.button == 4:  # Scroll Up
                        if left_panel.collidepoint(mx, my):
                            scroll_markers = max(0, scroll_markers - 1)
                        if rule_panel.collidepoint(mx, my):
                            scroll_rules = max(0, scroll_rules - 1)
                    elif event.button == 5:  # Scroll Down
                        if left_panel.collidepoint(mx, my):
                            scroll_markers = min(
                                max(0, len(display_labels) - visible_count), scroll_markers + 1
                            )
                        if rule_panel.collidepoint(mx, my):
                            scroll_rules = min(
                                max(0, len(temp_rules) - rule_vis_count), scroll_rules + 1
                            )

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return None

                    if active_input:
                        if event.key == pygame.K_BACKSPACE:
                            if active_input == "start":
                                input_start = input_start[:-1]
                            else:
                                input_end = input_end[:-1]
                        elif event.unicode.isnumeric():
                            if active_input == "start":
                                input_start += event.unicode
                            else:
                                input_end += event.unicode
        return None

    def save_labeling_project():
        """
        Save the current labeling state to a JSON file INSIDE the dataset directory.
        If current_dataset_dir is set (e.g. after Load dataset folder), appends to that dataset.
        """
        nonlocal save_message_text, showing_save_message, save_message_timer

        # Export (new dataset next to video, or append to current_dataset_dir)
        dataset_dir, msg = export_labeling_dataset(
            video_path,
            bboxes,
            total_frames,
            original_width,
            original_height,
            output_dataset_dir=current_dataset_dir,
        )

        if not dataset_dir:
            save_message_text = f"Export failed: {msg}"
            showing_save_message = True
            save_message_timer = 120
            return

        # Prepare project metadata
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        project_file = os.path.join(dataset_dir, f"{base_name}_labeling_project.json")

        project_data = {
            "version": "0.3.0",
            "video_source": os.path.abspath(video_path),
            "dataset_root": os.path.abspath(dataset_dir),
            "current_label": current_label,
            "total_frames": total_frames,
            "bboxes": bboxes,
            "splits": {"train": "train", "val": "val", "test": "test"},
        }

        try:
            with open(project_file, "w") as f:
                json.dump(project_data, f, indent=4)

            save_message_text = "Project & Dataset Saved!" + (
                " (appended to dataset)" if current_dataset_dir else ""
            )
            showing_save_message = True
            save_message_timer = 90
            print(f"Project JSON saved to: {project_file}")
        except Exception as e:
            save_message_text = f"Error saving JSON: {e}"
            showing_save_message = True
            save_message_timer = 120

    def save_pose_dataset(split_ratios=(0.7, 0.2, 0.1), image_format="jpg"):
        """Export a YOLO-pose dataset from the markers clicked in ``coordinates``.

        Uses ``current_dataset_dir`` (multi-video append) when set; otherwise creates
        a fresh ``vaila_dataset_YYYYMMDD_HHMMSS/`` next to the video. Also writes a
        sibling JSON project file with the raw markers (for later re-editing).
        """
        nonlocal save_message_text, showing_save_message, save_message_timer, current_dataset_dir
        if freekiki_session is not None:
            try:
                save_message_text = _review_action("export")
            except (OSError, ValueError, RuntimeError) as exc:
                save_message_text = f"FreeKiki: {exc}"
            showing_save_message = True
            save_message_timer = 180
            return True

        # Guard against the most common mistake: exporting a POSE dataset after
        # loading SAM3 bbox tracks and converting them to markers. Pose makes a
        # SINGLE object per frame whose keypoints are the markers, so a model
        # trained on it never learns N separate detections. For tracking N
        # people use a DETECTION dataset (vaila.sam_to_yolo) instead.
        if bbox_converted_to_markers:
            print(
                highlight(
                    ">> vaila/getpixelvideo: STOP — F9 exports a POSE dataset "
                    "(ONE object/frame; your markers become its keypoints).\n"
                    ">> vaila/getpixelvideo: If these markers came from SAM/YOLO "
                    "per-player boxes, this dataset CANNOT detect players "
                    "individually (yolotrain will block it as a mis-export).\n"
                    ">> vaila/getpixelvideo: For DETECTION/tracking of N people use "
                    "the boxes instead:\n"
                    ">> vaila/getpixelvideo:   uv run python -m vaila.sam_to_yolo "
                    "build --sam-tracks sam_tracks.csv --video VIDEO.mp4 "
                    "--class-name person"
                )
            )

        class_for_pose = current_label if current_label else "object"
        pitch_keypoint_names = [p["point_name"] for p in pitch_guide_points] or None
        # Prefer user-renamed slots; then pitch guide; then template names.
        _ensure_marker_slot_names_list(
            marker_slot_names, coordinates, deleted_positions, template_keypoint_names
        )
        export_kpt_names = None
        if any(n and not str(n).startswith("p") for n in marker_slot_names):
            export_kpt_names = list(marker_slot_names)
        elif pitch_keypoint_names:
            export_kpt_names = pitch_keypoint_names
        elif template_keypoint_names:
            export_kpt_names = list(template_keypoint_names)
        elif marker_slot_names:
            export_kpt_names = list(marker_slot_names)
        was_appending = current_dataset_dir is not None

        # If in FIFA mode, prefer the FIFA layout for fresh exports and the
        # FIFA flip_idx loaded from the reference CSV.
        export_layout = "fifa" if pitch_guide_fifa_mode else None
        export_flip_idx = (
            list(pitch_guide_flip_idx) if pitch_guide_fifa_mode and pitch_guide_flip_idx else None
        )

        dataset_dir, msg = export_pose_dataset(
            video_path,
            coordinates,
            total_frames,
            original_width,
            original_height,
            bboxes=bboxes,
            deleted_positions=deleted_positions,
            class_name=class_for_pose,
            output_dataset_dir=current_dataset_dir,
            keypoint_names=export_kpt_names,
            flip_idx=export_flip_idx,
            keypoint_start_idx=(fifa_start_keypoint if template_mode != "free" else 0),
            keypoint_index_base=(fifa_index_base if template_mode != "free" else 0),
            coord_format=coord_format,
            coord_decimals=coord_decimals,
            layout=export_layout,
            split_ratios=split_ratios,
            image_format=image_format,
        )

        if not dataset_dir:
            save_message_text = f"Pose export failed: {msg}"
            showing_save_message = True
            save_message_timer = 150
            return False

        if not current_dataset_dir:
            current_dataset_dir = dataset_dir

        base_name = os.path.splitext(os.path.basename(video_path))[0]
        project_file = os.path.join(dataset_dir, f"{base_name}_pose_project.json")
        if coordinates is None:
            return False
        serializable_coords = {}
        for f_idx, pts in coordinates.items():
            if not pts:
                continue
            serializable_coords[int(f_idx)] = [
                None
                if (p is None or p[0] is None or p[1] is None)
                else [int(round(p[0])), int(round(p[1]))]
                for p in pts
            ]
        deleted_serial = {}
        if deleted_positions:
            for f_idx, dset in deleted_positions.items():
                if dset:
                    deleted_serial[int(f_idx)] = sorted(int(i) for i in dset)

        project_data = {
            "version": "0.5.0",
            "kind": "pose",
            "video_source": os.path.abspath(video_path),
            "dataset_root": os.path.abspath(dataset_dir),
            "class_name": class_for_pose,
            "total_frames": total_frames,
            "video_width": original_width,
            "video_height": original_height,
            "coordinates": serializable_coords,
            "deleted_positions": deleted_serial,
            "bboxes": bboxes,
            "keypoint_names": export_kpt_names or pitch_keypoint_names,
            "marker_slot_names": list(marker_slot_names),
            "pitch_guide_reference": pitch_guide_source,
        }
        try:
            with open(project_file, "w", encoding="utf-8") as f:
                json.dump(project_data, f, indent=2)
        except Exception as e:
            print(f"Warning: could not save pose project JSON: {e}")

        save_message_text = msg + (" (appended)" if was_appending else "")
        showing_save_message = True
        save_message_timer = 180
        print(f"[pose-dataset] {msg}\n  dir: {dataset_dir}\n  project: {project_file}")
        return True

    def _parse_ml_split_choice(raw: str) -> tuple[tuple[float, float, float] | None, str]:
        """Parse ML split preset/custom input into normalized ratios."""
        text = raw.strip().lower()
        presets = {
            "1": ((0.70, 0.15, 0.15), "Classic 70/15/15"),
            "classic": ((0.70, 0.15, 0.15), "Classic 70/15/15"),
            "classica": ((0.70, 0.15, 0.15), "Classic 70/15/15"),
            "clássica": ((0.70, 0.15, 0.15), "Classic 70/15/15"),
            "2": ((0.80, 0.10, 0.10), "Training focus 80/10/10"),
            "train": ((0.80, 0.10, 0.10), "Training focus 80/10/10"),
            "treino": ((0.80, 0.10, 0.10), "Training focus 80/10/10"),
            "3": ((0.98, 0.01, 0.01), "Big Data 98/1/1"),
            "big": ((0.98, 0.01, 0.01), "Big Data 98/1/1"),
            "bigdata": ((0.98, 0.01, 0.01), "Big Data 98/1/1"),
            "big data": ((0.98, 0.01, 0.01), "Big Data 98/1/1"),
        }
        if text in presets:
            return presets[text]

        parts = [
            p for p in text.replace(";", ",").replace("/", ",").replace(" ", ",").split(",") if p
        ]
        if len(parts) != 3:
            return None, "Use 1, 2, 3 or custom train,val,test (example: 70,15,15)."
        try:
            values = [float(p.replace("%", "")) for p in parts]
        except ValueError:
            return None, "Invalid split percentages."
        if any(v < 0 for v in values) or sum(values) <= 0:
            return None, "Split percentages must be positive."
        if max(values) > 1.0:
            values = [v / 100.0 for v in values]
        total = sum(values)
        ratios = (values[0] / total, values[1] / total, values[2] / total)
        label = f"Custom {ratios[0] * 100:.1f}/{ratios[1] * 100:.1f}/{ratios[2] * 100:.1f}"
        return ratios, label

    def _choose_ml_split_ratios() -> tuple[tuple[float, float, float] | None, str]:
        prompt = "Save ML split: 1=70/15/15 2=80/10/10 3=98/1/1 or train,val,test"
        raw = show_input_dialog(prompt, "1")
        if raw is None or raw.strip() == "":
            return None, "Save ML dataset cancelled."
        return _parse_ml_split_choice(raw)

    def _choose_ml_export_task() -> tuple[str | None, str]:
        """Return ('pose'|'detect', label) or (None, cancel_msg)."""
        prompt = (
            "Save ML task:\n"
            "1 = pose (markers = keypoints, one object class)\n"
            "2 = detect (each marker = class box; Rename sets COCO/custom)"
        )
        raw = show_input_dialog(prompt, "1")
        if raw is None or raw.strip() == "":
            return None, "Save ML dataset cancelled."
        choice = raw.strip().lower()
        if choice in {"1", "pose", "p"}:
            return "pose", "pose"
        if choice in {"2", "detect", "det", "d"}:
            return "detect", "detect"
        return None, f"Unknown Save ML task: {raw!r} (use 1=pose or 2=detect)."

    def _active_marker_slot_count() -> int:
        n = 0
        for f_idx, pts in coordinates.items():
            if not pts:
                continue
            deleted = deleted_positions.get(f_idx, set()) if deleted_positions else set()
            for i, p in enumerate(pts):
                if i in deleted or p is None:
                    continue
                if p[0] is None or p[1] is None:
                    continue
                n = max(n, i + 1)
        if template_keypoint_names:
            n = max(n, len(template_keypoint_names))
        if fifa_fixed_keypoints:
            n = max(n, int(fifa_fixed_keypoints))
        return max(n, 1)

    def _ensure_marker_slot_names_exists() -> None:
        nonlocal marker_slot_names
        _ensure_marker_slot_names_list(
            marker_slot_names, coordinates, deleted_positions, template_keypoint_names
        )

    def rename_marker_slots_dialog() -> tuple[bool, str]:
        """Rename p0/p1… slots to COCO-80 or custom names (pose kpts or detect classes)."""
        nonlocal marker_slot_names, current_label, save_message_text
        _ensure_marker_slot_names_exists()
        n_slots = max(len(marker_slot_names), _active_marker_slot_count())
        while len(marker_slot_names) < n_slots:
            marker_slot_names.append(f"p{len(marker_slot_names)}")

        summary = " ".join(f"p{i}={marker_slot_names[i]}" for i in range(n_slots))
        print(f">> vaila/getpixelvideo: marker slots: {summary}")
        mode = show_input_dialog(
            "Rename markers:\n"
            "1 = rename all slots\n"
            "2 = rename one slot\n"
            "3 = reset to p0,p1,…\n"
            "4 = print COCO-80 names\n"
            "5 = set pose object class (current_label)",
            "1",
        )
        if mode is None or mode.strip() == "":
            return False, "Rename cancelled."
        mode = mode.strip().lower()

        if mode in {"4", "coco", "list"}:
            print(">> vaila/getpixelvideo: COCO-80 classes:")
            for i, name in enumerate(COCO80_CLASS_NAMES):
                print(f"  {i:2d}: {name}")
            return True, "COCO-80 list printed in terminal."

        if mode in {"3", "reset"}:
            marker_slot_names = [f"p{i}" for i in range(n_slots)]
            return True, f"Reset {n_slots} slots to p0…p{n_slots - 1}."

        if mode in {"5", "class", "object"}:
            new_cls = show_input_dialog(
                "Pose object class (COCO or custom):",
                current_label or "object",
            )
            if not new_cls or not new_cls.strip():
                return False, "Object class unchanged."
            current_label = new_cls.strip()
            return True, f"Pose object class -> {current_label}"

        def _resolve_name(prompt: str, default: str) -> str | None:
            raw = show_input_dialog(
                f"{prompt}\n"
                f"(type COCO name, custom text, or coco:N for index 0-79)\n"
                f"Enter keeps '{default}'",
                default,
            )
            if raw is None:
                return None
            text = raw.strip()
            if text == "":
                return default
            low = text.lower()
            if low.startswith("coco:"):
                try:
                    idx = int(low.split(":", 1)[1])
                    if 0 <= idx < len(COCO80_CLASS_NAMES):
                        return COCO80_CLASS_NAMES[idx]
                except ValueError:
                    pass
                return default
            # Exact COCO match (case-insensitive)
            for coco_name in COCO80_CLASS_NAMES:
                if coco_name.lower() == low:
                    return coco_name
            return text

        if mode in {"2", "one", "slot"}:
            slot_raw = show_input_dialog(f"Slot index 0..{n_slots - 1}:", str(selected_marker_idx))
            if slot_raw is None or slot_raw.strip() == "":
                return False, "Rename cancelled."
            try:
                slot_i = int(slot_raw.strip())
            except ValueError:
                return False, f"Invalid slot: {slot_raw!r}"
            if slot_i < 0 or slot_i >= n_slots:
                return False, f"Slot out of range 0..{n_slots - 1}."
            new_name = _resolve_name(f"Name for p{slot_i}", marker_slot_names[slot_i])
            if new_name is None:
                return False, "Rename cancelled."
            marker_slot_names[slot_i] = new_name
            return True, f"p{slot_i} -> {new_name}"

        # Default: rename all
        for i in range(n_slots):
            new_name = _resolve_name(f"Name for p{i}", marker_slot_names[i])
            if new_name is None:
                return False, f"Rename cancelled at p{i}."
            marker_slot_names[i] = new_name
        summary2 = " ".join(f"p{i}={marker_slot_names[i]}" for i in range(n_slots))
        print(f">> vaila/getpixelvideo: renamed slots: {summary2}")
        return True, f"Renamed {n_slots} slots."

    def save_detect_dataset_from_markers(
        split_ratios=(0.7, 0.2, 0.1),
        image_format="png",
    ) -> bool:
        """Build per-marker detection boxes and export YOLO detect dataset."""
        nonlocal save_message_text, showing_save_message, save_message_timer, current_dataset_dir
        _ensure_marker_slot_names_exists()
        box_wh: tuple[int, int] | None = None
        try:
            if track_ai_params is not None:
                bw, bh = track_ai_params.block_window
                box_wh = (int(bw), int(bh))
        except Exception:
            box_wh = None

        detect_bboxes = markers_to_detection_bboxes(
            coordinates,
            deleted_positions,
            original_width,
            original_height,
            marker_slot_names,
            box_wh_px=box_wh,
        )
        if not detect_bboxes:
            save_message_text = "No markers to export as detection boxes."
            showing_save_message = True
            save_message_timer = 90
            return False

        # Temporarily reuse export_labeling_dataset (uses fixed 70/20/10 internally
        # unless we pass through — extend via split after write). We call it then
        # the caller rebuilds all_labels; ratios are applied by rewriting is hard,
        # so we use export with temporal default and note ratios in manifest.
        _ = split_ratios  # reserved: export_labeling_dataset uses 0.7/0.2/0.1
        _ = image_format
        dataset_dir, msg = export_labeling_dataset(
            video_path,
            detect_bboxes,
            total_frames,
            original_width,
            original_height,
            output_dataset_dir=current_dataset_dir,
            split_mode="temporal",
        )
        if not dataset_dir:
            save_message_text = f"Detect export failed: {msg}"
            showing_save_message = True
            save_message_timer = 120
            return False
        current_dataset_dir = os.path.abspath(dataset_dir)
        classes = sorted(
            {
                b.get("label", "object")
                for fr in detect_bboxes.values()
                for b in fr
                if b.get("label")
            }
        )
        write_ai_tracker_train_manifest(
            dataset_dir,
            task="detect",
            classes=classes,
            source_video=video_path,
            marker_slot_names=list(marker_slot_names),
        )
        save_message_text = f"Detect dataset: {msg}"
        showing_save_message = True
        save_message_timer = 120
        print(f">> vaila/getpixelvideo: detect dataset -> {dataset_dir}")
        return True

    def save_split_dataset_with_all_labels():
        """Export split PNG dataset (pose or detect) and build all_labels view."""
        nonlocal save_message_text, showing_save_message, save_message_timer, current_dataset_dir
        if freekiki_session is not None:
            save_message_text = "FreeKiki exports only human reviewed frames (F9)"
            showing_save_message = True
            save_message_timer = 120
            return
        task, task_label = _choose_ml_export_task()
        if task is None:
            save_message_text = task_label
            showing_save_message = True
            save_message_timer = 90
            return
        split_ratios, split_label = _choose_ml_split_ratios()
        if split_ratios is None:
            save_message_text = split_label
            showing_save_message = True
            save_message_timer = 90
            return
        if task == "detect":
            if not save_detect_dataset_from_markers(split_ratios=split_ratios, image_format="png"):
                return
        else:
            if not save_pose_dataset(split_ratios=split_ratios, image_format="png"):
                return
            if current_dataset_dir:
                _ensure_marker_slot_names_exists()
                write_ai_tracker_train_manifest(
                    current_dataset_dir,
                    task="pose",
                    classes=[current_label or "object"],
                    source_video=video_path,
                    marker_slot_names=list(marker_slot_names),
                )
        if not current_dataset_dir:
            return
        ok_all, msg_all = _export_all_labels_view(current_dataset_dir)
        save_message_text = f"{save_message_text} | {task_label} | PNG | {split_label} | {msg_all}"
        showing_save_message = True
        save_message_timer = 180 if ok_all else 120

    def _count_marked_frames() -> int:
        if one_line_mode and one_line_markers:
            return len(one_line_live_indices(one_line_markers, deleted_markers))
        if not isinstance(coordinates, dict):
            return 0
        return sum(
            1
            for pts in coordinates.values()
            if any(p is not None and p != (None, None) for p in pts)
        )

    def _coordinates_from_quickmeasure(
        session: quickmeasure.QuickMeasureSession,
    ) -> dict[int, list[tuple[float, float]]]:
        """Map Quick Measure clicks into the marker CSV layout (by frame)."""
        by_frame: dict[int, list[tuple[float, float]]] = {}
        for point in session.points:
            by_frame.setdefault(int(point.frame), []).append((float(point.x), float(point.y)))
        return by_frame

    def _autosave_quickmeasure_session() -> str | None:
        """Refresh processed_quickmeasure_* when the session has anything to write."""
        if quickmeasure_session is None:
            return None
        if (
            not quickmeasure_session.points
            and not quickmeasure_session.results
            and not quickmeasure_session.has_any_calibration()
        ):
            return None
        out_dir, stem = _media_out_dir_and_stem()
        try:
            paths = quickmeasure_session.save_session(out_dir, stem=stem)
        except quickmeasure.QuickMeasureError:
            return None
        print(f">> vaila/quickmeasure: saved CSVs in {paths['dir']}")
        import builtins

        for _kind, _file in paths.items():  # every file written, by path (no soft wrapping)
            if _kind != "dir":
                builtins.print(f"   {_kind}: {_file}")
        return paths["dir"]

    def _save_markers_csv_smart() -> tuple[str | None, str]:
        """Save markers; if empty but Quick Measure has points, export those clicks.

        Also refreshes the Quick Measure export folder when present so Save hub
        does not leave an empty markers CSV while measures live only in QM.
        """
        coords_to_save = coordinates
        deleted_to_save = deleted_positions
        source_note = "markers"
        n_marked = _count_marked_frames()
        if (
            n_marked == 0
            and quickmeasure_session is not None
            and quickmeasure_session.points
            and not one_line_mode
        ):
            coords_to_save = _coordinates_from_quickmeasure(quickmeasure_session)
            deleted_to_save = {frame: set() for frame in coords_to_save}
            source_note = "Quick Measure points"
            n_marked = len(coords_to_save)

        frame_file = _media_frame_file()
        output_file = None
        if n_marked > 0 or (
            isinstance(coords_to_save, dict)
            and any(
                p is not None and p != (None, None) for pts in coords_to_save.values() for p in pts
            )
        ):
            output_file = save_coordinates(
                video_path,
                coords_to_save,
                total_frames,
                deleted_to_save,
                is_sequential=sequential_mode,
                fixed_keypoints_count=(fifa_fixed_keypoints if template_mode != "free" else None),
                keypoint_start_idx=(fifa_start_keypoint if template_mode != "free" else 0),
                keypoint_index_base=(fifa_index_base if template_mode != "free" else 0),
                coord_format=coord_format,
                coord_decimals=coord_decimals,
                frame_file=frame_file,
            )

        qm_dir = _autosave_quickmeasure_session()
        bits: list[str] = []
        if output_file:
            bits.append(f"{source_note} → {os.path.basename(output_file)}")
        if qm_dir:
            bits.append(f"Quick Measure → {os.path.basename(qm_dir)}")
        if not bits:
            return None, "Nothing to save — place markers or finish a MEASURE."
        return output_file, "; ".join(bits)

    def show_save_menu_dialog() -> None:
        """Modal dialog displaying all save and export options in a unified Save & Export Hub."""
        nonlocal save_message_text, showing_save_message, save_message_timer
        nonlocal saved, current_dataset_dir
        nonlocal \
            coordinates, \
            deleted_positions, \
            sequential_mode, \
            one_line_mode, \
            one_line_markers, \
            deleted_markers
        nonlocal \
            template_mode, \
            fifa_fixed_keypoints, \
            fifa_start_keypoint, \
            fifa_index_base, \
            coord_format, \
            coord_decimals
        nonlocal \
            labeling_mode, \
            bboxes, \
            csv_loaded, \
            tracking_data, \
            bbox_converted_to_markers, \
            freekiki_session

        n_marked_frames = _count_marked_frames()
        qm_points = len(quickmeasure_session.points) if quickmeasure_session is not None else 0
        qm_results = len(quickmeasure_session.results) if quickmeasure_session is not None else 0

        in_freekiki = freekiki_session is not None

        _media_dir, base_v = _media_out_dir_and_stem()
        if one_line_mode:
            csv_target = f"{base_v}{ONE_LINE_CSV_SUFFIX}.csv"
        elif template_mode != "free" and fifa_fixed_keypoints == 49:
            csv_target = f"{base_v}_kiki49.csv"  # the 49 points; <base>_markers.csv is the ball
        else:
            csv_target = f"{base_v}_markers.csv"

        if in_freekiki:
            default_desc = "Save FreeKiki session & export reviewed frames (F9)"
        elif labeling_mode and bboxes:
            default_desc = f"Save BBox labeling project ({len(bboxes)} annotated frames)"
        elif csv_loaded and tracking_data and not bbox_converted_to_markers:
            default_desc = f"Export YOLO BBox dataset ({len(tracking_data)} frames)"
        elif one_line_mode and ref3d_mode:
            default_desc = (
                f"Save REF3D: {csv_target} + .ref3d + .dlt3d "
                f"({n_marked_frames} of {len(ref3d_points)} points)"
            )
        elif one_line_mode:
            default_desc = f"Save 1-line coordinates CSV -> {csv_target} ({n_marked_frames} points)"
        elif n_marked_frames > 0:
            default_desc = f"Save Markers CSV -> {csv_target} ({n_marked_frames} frames marked)"
        elif qm_points > 0:
            default_desc = (
                f"Export Quick Measure clicks -> {csv_target} "
                f"({qm_points} pts, {qm_results} results) + report"
            )
        else:
            default_desc = f"Save Markers CSV -> {csv_target} ({n_marked_frames} frames marked)"

        if n_marked_frames > 0:
            csv_status = f"Ready ({n_marked_frames} frames)"
        elif qm_points > 0:
            csv_status = f"Empty markers — will export {qm_points} Quick Measure clicks"
        else:
            csv_status = "Empty (0 markers)"
        pose_status = (
            f"Ready ({n_marked_frames} frames)" if n_marked_frames > 0 else "Needs markers"
        )
        detect_status = (
            f"Ready ({len(bboxes)} frames)"
            if (labeling_mode and bboxes)
            else (
                f"Ready from markers ({n_marked_frames} frames)" if n_marked_frames > 0 else "Empty"
            )
        )
        freekiki_status = "Active Session" if in_freekiki else "Not active"
        qm_status = (
            f"Ready ({qm_results} results, {qm_points} points)"
            if (qm_points or qm_results)
            else "No Quick Measure data"
        )

        prompt = (
            "==================================================\n"
            "             vailá – Save & Export Hub\n"
            "==================================================\n"
            f"[1] Quick Save (Default Context Action)\n"
            f"    -> {default_desc}\n"
            f"    Quick Measure: {qm_status}\n\n"
            f"[2] Markers Coordinates CSV\n"
            f"    -> Save (x, y) coordinates to {csv_target}\n"
            f"    Status: {csv_status}\n\n"
            f"[3] YOLO Pose Dataset (Train / Val / Test)\n"
            f"    -> Frame images + normalized keypoints .txt + data.yaml\n"
            f"    Status: {pose_status}\n\n"
            f"[4] YOLO Detection Dataset (Bounding Boxes)\n"
            f"    -> Frame images + normalized bboxes .txt + data.yaml\n"
            f"    Status: {detect_status}\n\n"
            f"[5] Export Video with Annotations (.mp4)\n"
            f"    -> Render video with marked markers, skeletons & labels\n"
            f"    Status: Ready\n\n"
            f"[6] FreeKiki Human-Reviewed Session & Dataset (F9)\n"
            f"    -> Save session.json & export verified keypoint dataset\n"
            f"    Status: {freekiki_status}\n\n"
            f"[7] Multi-Video Dataset Folder (Attach/Change, F7)\n"
            f"    -> Current: {os.path.basename(current_dataset_dir) if current_dataset_dir else 'None (new folder per export)'}\n\n"
            "Select option [1-7] (Enter = 1, Esc = cancel):"
        )

        choice = show_input_dialog(prompt, "1")
        if choice is None:
            return

        _persist_ai_tracker("save")  # the network is saved with the markers (Ctrl+S / Save)
        choice = choice.strip()
        if choice in ("", "1"):
            if in_freekiki:
                try:
                    save_message_text = _review_action("save")
                except (OSError, ValueError, RuntimeError) as exc:
                    save_message_text = f"FreeKiki: {exc}"
                showing_save_message = True
                save_message_timer = 90
            elif labeling_mode and bboxes:
                save_labeling_project()
                _refresh_restore_snapshot()
                undo_stack.clear()
                showing_save_message = True
                save_message_timer = 60
            elif csv_loaded and tracking_data and not bbox_converted_to_markers:
                save_message_text = (
                    f"Saving YOLO dataset from {len(tracking_data)} annotated frames..."
                )
                showing_save_message = True
                save_message_timer = 240
                _flush_save_message(screen, save_message_text)
                export_boxes = normalize_bboxes_for_labeling(
                    tracking_data, label_fallback=current_label or "object"
                )
                dataset_dir, message = export_labeling_dataset(
                    video_path,
                    export_boxes,
                    total_frames,
                    original_width,
                    original_height,
                    output_dataset_dir=current_dataset_dir,
                )
                if dataset_dir:
                    saved = True
                    _refresh_restore_snapshot()
                    undo_stack.clear()
                    save_message_text = f"BBox dataset saved: {os.path.basename(dataset_dir)}" + (
                        " (appended)" if current_dataset_dir else ""
                    )
                else:
                    save_message_text = f"BBox export failed: {message}"
                showing_save_message = True
                save_message_timer = 120
            elif one_line_mode:
                save_message_text = _save_one_line()
                showing_save_message = True
                save_message_timer = 90
            else:
                save_message_text = "Saving markers / Quick Measure..."
                showing_save_message = True
                save_message_timer = 240
                _flush_save_message(screen, save_message_text)
                _out, detail = _save_markers_csv_smart()
                saved = _out is not None or "Quick Measure" in detail
                _refresh_restore_snapshot()
                undo_stack.clear()
                save_message_text = f"Saved: {detail}"
                showing_save_message = True
                save_message_timer = 120

        elif choice == "2":
            if one_line_mode:
                save_message_text = _save_one_line()
            else:
                save_message_text = "Saving markers / Quick Measure..."
                showing_save_message = True
                save_message_timer = 240
                _flush_save_message(screen, save_message_text)
                _out, detail = _save_markers_csv_smart()
                saved = _out is not None or "Quick Measure" in detail
                _refresh_restore_snapshot()
                undo_stack.clear()
                save_message_text = f"Saved: {detail}"
            showing_save_message = True
            save_message_timer = 120

        elif choice == "3":
            save_split_dataset_with_all_labels()

        elif choice == "4":
            if labeling_mode and bboxes:
                save_labeling_project()
                _refresh_restore_snapshot()
                undo_stack.clear()
                showing_save_message = True
                save_message_timer = 90
            else:
                split_ratios, split_label = _choose_ml_split_ratios()
                if split_ratios is not None:
                    save_detect_dataset_from_markers(split_ratios=split_ratios, image_format="png")

        elif choice == "5":
            export_video_with_annotations()

        elif choice == "6":
            if in_freekiki:
                try:
                    save_message_text = _review_action("save")
                except (OSError, ValueError, RuntimeError) as exc:
                    save_message_text = f"FreeKiki: {exc}"
                showing_save_message = True
                save_message_timer = 120
            else:
                save_message_text = "FreeKiki session is not active for this video"
                showing_save_message = True
                save_message_timer = 90

        elif choice == "7":
            load_dataset_folder()

        else:
            save_message_text = f"Invalid option '{choice}' (choose 1-7 or Esc)"
            showing_save_message = True
            save_message_timer = 60

    def show_file_browser(start_dir, title="Select a file", extensions=None, select_dir=False):
        """Pygame-based file browser with mouse navigation, Ctrl+V paste, and scroll.
        Returns selected file path or None on cancel (Escape).
        *extensions*: list of lowercase extensions to highlight, e.g. ['.yaml']
        """
        current_w, current_h = display_size()
        font = pygame.font.SysFont("verdana", 14)
        small_font = pygame.font.SysFont("verdana", 12)
        title_font = pygame.font.SysFont("verdana", 15, bold=True)

        if extensions is None:
            extensions = []
        extensions = [e.lower() for e in extensions]

        # --- state ---
        cur_dir = (
            os.path.abspath(start_dir) if os.path.isdir(start_dir) else os.path.expanduser("~")
        )
        scroll_offset = 0
        selected_idx = -1  # hovered / clicked index
        input_text = cur_dir  # editable path bar
        input_active = False  # whether the path bar is focused
        entries = []  # list of (display_name, full_path, is_dir)
        filter_yaml_only = bool(extensions)  # toggle

        # Geometry constants
        margin = 12
        top_area = 90  # title + path bar
        bottom_area = 40  # status bar
        row_h = 24
        path_bar_h = 28
        scrollbar_w = 14

        def list_dir(d):
            """Return sorted entries: dirs first (alpha), then files (alpha)."""
            nonlocal entries, scroll_offset, selected_idx
            scroll_offset = 0
            selected_idx = -1
            dirs = []
            files = []
            try:
                for name in os.listdir(d):
                    full = os.path.join(d, name)
                    if os.path.isdir(full):
                        dirs.append((name + "/", full, True))
                    else:
                        if (
                            filter_yaml_only
                            and extensions
                            and not any(name.lower().endswith(ext) for ext in extensions)
                        ):
                            continue
                        files.append((name, full, False))
            except PermissionError:
                pass
            dirs.sort(key=lambda x: x[0].lower())
            files.sort(key=lambda x: x[0].lower())
            # ".." entry to go up
            parent = os.path.dirname(d)
            entries = [("..", parent, True)] + dirs + files if parent != d else dirs + files

        list_dir(cur_dir)

        # Colors
        BG = (30, 30, 30)
        DIR_CLR = (100, 180, 255)
        FILE_CLR = (210, 210, 210)
        YAML_CLR = (120, 255, 120)
        HOVER_BG = (60, 60, 80)
        SEL_BG = (50, 80, 120)
        BAR_BG = (45, 45, 45)
        BAR_ACTIVE = (55, 55, 70)
        BORDER = (80, 80, 80)
        TITLE_CLR = (255, 255, 255)
        HINT_CLR = (160, 160, 160)

        clock = pygame.time.Clock()
        browsing = True
        result_path = None

        while browsing:
            clock.tick(30)
            current_w, current_h = display_size()
            visible_rows = max(1, (current_h - top_area - bottom_area) // row_h)
            max_scroll = max(0, len(entries) - visible_rows)
            scroll_offset = max(0, min(scroll_offset, max_scroll))

            # ---- DRAW ----
            screen.fill(BG)

            # Title
            t_surf = title_font.render(title, True, TITLE_CLR)
            screen.blit(t_surf, (margin, margin))

            # Filter toggle hint
            filt_text = "[F] Filter: .yaml only" if filter_yaml_only else "[F] Filter: show all"
            filt_surf = small_font.render(filt_text, True, HINT_CLR)
            screen.blit(filt_surf, (current_w - filt_surf.get_width() - margin, margin + 4))

            # Path bar
            bar_y = margin + 30
            bar_rect = pygame.Rect(margin, bar_y, current_w - 2 * margin, path_bar_h)
            pygame.draw.rect(screen, BAR_ACTIVE if input_active else BAR_BG, bar_rect)
            pygame.draw.rect(screen, BORDER, bar_rect, 1)
            # Render path text (clip to bar)
            clip_w = bar_rect.width - 8
            display_path = input_text
            path_surf = font.render(
                display_path + ("_" if input_active else ""),
                True,
                (255, 255, 0) if input_active else (200, 200, 200),
            )
            # If text wider than bar, show end
            offset_x = path_surf.get_width() - clip_w if path_surf.get_width() > clip_w else 0
            screen.blit(
                path_surf,
                (bar_rect.x + 4 - offset_x, bar_rect.y + 5),
                area=pygame.Rect(offset_x, 0, clip_w, path_bar_h),
            )

            # File list area
            list_y = top_area
            list_h = current_h - top_area - bottom_area
            list_rect = pygame.Rect(0, list_y, current_w - scrollbar_w, list_h)

            mouse_pos = pygame.mouse.get_pos()

            for i in range(visible_rows):
                idx = i + scroll_offset
                if idx >= len(entries):
                    break
                name, full, is_dir = entries[idx]
                row_rect = pygame.Rect(0, list_y + i * row_h, current_w - scrollbar_w, row_h)

                # Hover highlight
                if row_rect.collidepoint(mouse_pos) and not input_active:
                    pygame.draw.rect(screen, HOVER_BG, row_rect)
                if idx == selected_idx:
                    pygame.draw.rect(screen, SEL_BG, row_rect)

                # Choose color
                if is_dir:
                    clr = DIR_CLR
                elif extensions and any(name.lower().endswith(ext) for ext in extensions):
                    clr = YAML_CLR
                else:
                    clr = FILE_CLR

                name_surf = font.render(name, True, clr)
                screen.blit(name_surf, (margin + 8, list_y + i * row_h + 3))

            # Scrollbar
            if len(entries) > visible_rows:
                sb_x = current_w - scrollbar_w
                sb_total_h = list_h
                sb_thumb_h = max(20, int(sb_total_h * visible_rows / len(entries)))
                sb_thumb_y = (
                    list_y + int((sb_total_h - sb_thumb_h) * scroll_offset / max_scroll)
                    if max_scroll
                    else list_y
                )
                pygame.draw.rect(screen, (50, 50, 50), (sb_x, list_y, scrollbar_w, sb_total_h))
                pygame.draw.rect(
                    screen, (120, 120, 120), (sb_x + 2, sb_thumb_y, scrollbar_w - 4, sb_thumb_h)
                )

            # Bottom status bar
            status_y = current_h - bottom_area
            pygame.draw.line(screen, BORDER, (0, status_y), (current_w, status_y))
            hint = "Click file to select | Enter=confirm path bar | Esc=cancel | Ctrl+V=paste | Scroll=mouse wheel"
            hint_surf = small_font.render(hint, True, HINT_CLR)
            screen.blit(hint_surf, (margin, status_y + 10))

            pygame.display.flip()

            # ---- EVENTS ----
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    browsing = False
                    nonlocal running
                    running = False
                    return None

                elif event.type == pygame.MOUSEBUTTONDOWN:
                    # Scroll wheel buttons (legacy pygame 1.x style)
                    if event.button == 4:  # scroll up
                        scroll_offset = max(0, scroll_offset - 3)
                        continue
                    if event.button == 5:  # scroll down
                        scroll_offset = min(max_scroll, scroll_offset + 3)
                        continue
                    # Path bar / file list: left-click only
                    if event.button != 1:
                        continue
                    # Click on path bar?
                    if bar_rect.collidepoint(event.pos):
                        input_active = True
                        selected_idx = -1
                        continue
                    else:
                        if input_active:
                            input_active = False

                    # Click on file list?
                    if list_rect.collidepoint(event.pos):
                        row_i = (event.pos[1] - list_y) // row_h
                        idx = row_i + scroll_offset
                        if 0 <= idx < len(entries):
                            name, full, is_dir = entries[idx]
                            if is_dir:
                                # Navigate into directory
                                cur_dir = os.path.abspath(full)
                                input_text = cur_dir
                                list_dir(cur_dir)
                            else:
                                # Select file → return it
                                result_path = full
                                browsing = False

                elif event.type == pygame.MOUSEWHEEL:
                    scroll_offset = max(0, min(max_scroll, scroll_offset - event.y * 3))

                elif event.type == pygame.KEYDOWN:
                    mods = pygame.key.get_mods()

                    # Ctrl+V paste (works whether path bar is active or not)
                    if event.key == pygame.K_v and (mods & pygame.KMOD_CTRL):
                        pasted = clipboard_text()
                        if pasted:
                            input_text = pasted
                            input_active = True
                        continue

                    if event.key == pygame.K_ESCAPE:
                        browsing = False
                        result_path = None

                    elif event.key == pygame.K_F5 or (
                        event.key == pygame.K_r and (mods & pygame.KMOD_CTRL)
                    ):
                        # Refresh
                        list_dir(cur_dir)

                    elif event.key == pygame.K_f and not input_active:
                        # Toggle filter
                        filter_yaml_only = not filter_yaml_only
                        list_dir(cur_dir)

                    elif select_dir and event.key == pygame.K_RETURN and not input_active:
                        # Folder mode: Enter uses the folder being shown
                        result_path = cur_dir
                        browsing = False

                    elif input_active:
                        if event.key == pygame.K_RETURN:
                            # Confirm typed path
                            typed = input_text.strip()
                            if select_dir and os.path.isdir(typed):
                                result_path = os.path.abspath(typed)
                                browsing = False
                            elif os.path.isfile(typed):
                                result_path = typed
                                browsing = False
                            elif os.path.isdir(typed):
                                cur_dir = os.path.abspath(typed)
                                input_text = cur_dir
                                list_dir(cur_dir)
                                input_active = False
                            else:
                                # Try parent dir if partial
                                parent = os.path.dirname(typed)
                                if os.path.isdir(parent):
                                    cur_dir = os.path.abspath(parent)
                                    input_text = cur_dir
                                    list_dir(cur_dir)
                                    input_active = False
                        elif event.key == pygame.K_TAB:
                            # Tab autocomplete
                            typed = input_text.strip()
                            if os.path.isdir(typed):
                                base_dir = typed
                                prefix = ""
                            else:
                                base_dir = os.path.dirname(typed)
                                prefix = os.path.basename(typed).lower()
                            if os.path.isdir(base_dir):
                                try:
                                    matches = [
                                        n
                                        for n in os.listdir(base_dir)
                                        if n.lower().startswith(prefix)
                                    ]
                                except PermissionError:
                                    matches = []
                                if len(matches) == 1:
                                    completed = os.path.join(base_dir, matches[0])
                                    if os.path.isdir(completed):
                                        completed += os.sep
                                    input_text = completed
                                elif len(matches) > 1:
                                    # Find common prefix
                                    common = os.path.commonprefix(matches)
                                    if common and len(common) > len(prefix):
                                        input_text = os.path.join(base_dir, common)
                        elif event.key == pygame.K_BACKSPACE:
                            if mods & pygame.KMOD_CTRL:
                                # Delete last path component
                                input_text = os.path.dirname(input_text.rstrip(os.sep))
                            else:
                                input_text = input_text[:-1]
                        elif event.key == pygame.K_a and (mods & pygame.KMOD_CTRL):
                            pass  # select all – no-op for now
                        elif event.unicode and event.unicode.isprintable():
                            input_text += event.unicode

        return result_path

    def load_dataset_folder():
        """Select dataset by choosing its data.yaml file; future Saves (F5) will append (multi-video).
        On Linux uses the pygame file browser to avoid tk/zenity freezing."""
        nonlocal \
            current_dataset_dir, \
            current_label, \
            save_message_text, \
            showing_save_message, \
            save_message_timer

        initial_dir = os.path.dirname(video_path) if video_path else os.path.expanduser("~")
        start_browse = current_dataset_dir or initial_dir
        folder = ""
        yaml_path = None
        if sys.platform == "linux":
            # On Linux use the pygame file browser (tk/zenity freeze the app)
            yaml_path = show_file_browser(
                start_browse,
                title="Select data.yaml of the dataset",
                extensions=[".yaml"],
            )
        else:
            # On Windows/macOS use tkinter file dialog
            try:
                from tkinter import Tk, filedialog

                root = Tk()
                root.withdraw()
                root.attributes("-topmost", True)
                root.update_idletasks()
                yaml_path = filedialog.askopenfilename(
                    title="Select data.yaml of the dataset (folder will be used)",
                    initialdir=initial_dir,
                    filetypes=[
                        ("YAML files", "*.yaml"),
                        ("data.yaml", "data.yaml"),
                        ("All files", "*.*"),
                    ],
                )
                root.destroy()
            except Exception:
                pass
        if yaml_path and os.path.isfile(yaml_path):
            folder = os.path.dirname(yaml_path)
        elif yaml_path and os.path.isdir(yaml_path):
            folder = yaml_path
        if not folder or not os.path.isdir(folder):
            if folder:
                save_message_text = "Invalid or missing path."
            showing_save_message = True
            save_message_timer = 60
            return
        # Accept both layouts: vaila ``<dir>/train/images`` and FIFA ``<dir>/images/train``.
        train_img_vaila = os.path.join(folder, "train", "images")
        train_img_fifa = os.path.join(folder, "images", "train")
        classes_file = os.path.join(folder, "classes.txt")
        if not (os.path.isdir(train_img_vaila) or os.path.isdir(train_img_fifa)):
            save_message_text = "Folder must contain train/images/ or images/train/ (YOLO dataset)."
            showing_save_message = True
            save_message_timer = 90
            return
        current_dataset_dir = os.path.abspath(folder)
        if os.path.exists(classes_file):
            try:
                with open(classes_file, encoding="utf-8") as f:
                    lines = [line.strip() for line in f if line.strip()]
                if lines:
                    current_label = lines[0]
            except Exception:
                pass
        else:
            # FIFA layout: pull names from data.yaml's `names: { 0: football_pitch }`
            yaml_p = os.path.join(folder, "data.yaml")
            if os.path.exists(yaml_p):
                try:
                    in_names = False
                    with open(yaml_p, encoding="utf-8") as f:
                        for ln in f:
                            s = ln.rstrip()
                            if s.startswith("names:"):
                                rest = s.split(":", 1)[1].strip()
                                if rest.startswith("[") and rest.endswith("]"):
                                    inside = rest.strip("[]")
                                    nm = next(
                                        (
                                            n.strip().strip("'\"")
                                            for n in inside.split(",")
                                            if n.strip()
                                        ),
                                        None,
                                    )
                                    if nm:
                                        current_label = nm
                                    break
                                in_names = True
                                continue
                            if in_names:
                                if not s or not s.startswith((" ", "\t")):
                                    break
                                kv = s.strip()
                                if ":" in kv:
                                    nm = kv.split(":", 1)[1].strip().strip("'\"")
                                    if nm:
                                        current_label = nm
                                        break
                except Exception:
                    pass

        # Auto-load the project JSON for the current video (if it exists in this dataset)
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        labeling_project = os.path.join(current_dataset_dir, f"{base_name}_labeling_project.json")
        pose_project = os.path.join(current_dataset_dir, f"{base_name}_pose_project.json")
        if os.path.exists(labeling_project):
            load_labeling_project()  # will use current_dataset_dir we just set
        elif os.path.exists(pose_project):
            yaml_hint = os.path.join(current_dataset_dir, "data.yaml")
            save_message_text = (
                f"Dataset set: {os.path.basename(folder)}. "
                f"Pose project found (train via yolotrain + data.yaml)."
            )
            showing_save_message = True
            save_message_timer = 150
            print(f"[getpixelvideo] Pose project: {pose_project}")
            if os.path.exists(yaml_hint):
                print(f"[getpixelvideo] YOLO training config: {yaml_hint}")
                print(
                    ">> validate: uv run python -m vaila.yolotrain "
                    f"--data {yaml_hint} --task auto --model auto --dry-run"
                )
        else:
            save_message_text = (
                f"Dataset set: {os.path.basename(folder)}. No previous labels for this video."
            )
            showing_save_message = True
            save_message_timer = 120

    def load_labeling_project():
        """Load labeling state from a JSON file inside the dataset directory.
        Uses current_dataset_dir when set (multi-video workflow); otherwise
        falls back to the default <videoname>_dataset/ beside the video."""
        nonlocal \
            bboxes, \
            current_label, \
            current_dataset_dir, \
            save_message_text, \
            showing_save_message, \
            save_message_timer

        base_name = os.path.splitext(os.path.basename(video_path))[0]
        video_dir = os.path.dirname(video_path)

        # Determine dataset directory: prefer current_dataset_dir if already set
        if current_dataset_dir and os.path.isdir(current_dataset_dir):
            dataset_dir = current_dataset_dir
        else:
            dataset_dir = os.path.join(video_dir, f"{base_name}_dataset")

        # Project file: <dataset_dir>/<video_base_name>_labeling_project.json
        project_file = os.path.join(dataset_dir, f"{base_name}_labeling_project.json")

        if not os.path.exists(project_file):
            # Also try without video prefix (legacy: frame_XXXXXX naming)
            alt_project = os.path.join(dataset_dir, "labeling_project.json")
            if os.path.exists(alt_project):
                project_file = alt_project
            else:
                pose_project = os.path.join(dataset_dir, f"{base_name}_pose_project.json")
                yaml_hint = os.path.join(dataset_dir, "data.yaml")
                save_message_text = "No labeling project for this video in dataset."
                showing_save_message = True
                save_message_timer = 60
                print(f"Tried loading: {project_file}")
                if os.path.exists(pose_project):
                    print(f"[getpixelvideo] Found pose project instead: {pose_project}")
                    if os.path.exists(yaml_hint):
                        print(f"[getpixelvideo] For YOLO training use data.yaml: {yaml_hint}")
                        print(
                            ">> validate: uv run python -m vaila.yolotrain "
                            f"--data {yaml_hint} --task auto --model auto --dry-run"
                        )
                return

        try:
            with open(project_file) as f:
                project_data = json.load(f)

            # Restore data
            loaded_bboxes = project_data.get("bboxes", {})
            bboxes.clear()
            for k, v in loaded_bboxes.items():
                bboxes[int(k)] = v

            current_label = project_data.get("current_label", "object")
            # So next Save appends to same dataset when continuing from another video
            if "dataset_root" in project_data and os.path.isdir(project_data["dataset_root"]):
                current_dataset_dir = project_data["dataset_root"]

            save_message_text = (
                f"Project Loaded: {len(bboxes)} frames from {os.path.basename(dataset_dir)}"
            )
            showing_save_message = True
            save_message_timer = 90
        except Exception as e:
            save_message_text = f"Error loading project: {e}"
            showing_save_message = True
            save_message_timer = 120

    def _save_one_line() -> str:
        """Save the 1-line points (CSV + .toml); returns the line for the banner."""
        nonlocal saved
        output_file = write_one_line_files(video_path, one_line_markers, deleted_markers)
        if output_file is None:
            return "1-line: no points to save"
        saved = True
        _refresh_restore_snapshot()
        undo_stack.clear()
        n_pts = len(one_line_live_indices(one_line_markers, deleted_markers))
        if ref3d_mode and ref3d_points:
            return _save_ref3d_files(output_file)
        return f"Saved {n_pts} points: {os.path.basename(output_file)} (+ .toml)"

    def _save_ref3d_files(pixel_csv: str) -> str:
        """Next to the pixel CSV: the .ref3d, its template and the checked .dlt3d."""
        stem = os.path.splitext(pixel_csv)[0]
        targets = [f"{stem}.ref3d", f"{stem}.template.toml", f"{stem}.dlt3d"]
        _backup_before_overwrite(targets)
        ref3d_builder.write_ref3d(ref3d_points, targets[0])
        if ref3d_template is not None:
            ref3d_builder.write_template(ref3d_template, targets[1])
        check = ref3d_builder.fit_and_check(ref3d_points, _ref3d_pixels())
        extra = len(one_line_markers) - len(ref3d_points)
        print(">> vaila/getpixelvideo REF3D:")
        print(f"   {len(ref3d_points)} 3D points ({ref3d_source}) -> {targets[0]}")
        if extra > 0:
            print(f"   warning: {extra} clicks after p{len(ref3d_points) - 1} have no 3D point")
        if isinstance(check, str):
            print(f"   no .dlt3d: {check}")
            return f"Saved .ref3d + pixels; no DLT3D yet: {check}"
        ref3d_builder.write_dlt3d(check.L, targets[2])
        print(f"   {check.summary()}")
        for i in check.used:
            print(f"     p{i}: {check.error_px[i]:.2f} px")
        for warning in check.warnings:
            print(f"   warning: {warning}")
        print(f"   DLT3D -> {targets[2]}")
        if note := check.terminal_note():
            print(f"   {note}")
        return check.banner()  # says "ready for Rec3D" only for a real camera

    def _backup_before_overwrite(paths: list[str]) -> None:
        """Copy files that are about to be replaced into .vaila_markers_history/."""
        existing = [path for path in paths if os.path.isfile(path)]
        if not existing:
            return
        video_dir, base_name = _media_out_dir_and_stem()
        history_dir = os.path.join(
            marker_history_dir_override or os.path.join(video_dir, ".vaila_markers_history"),
            base_name,
        )
        os.makedirs(history_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        for path in existing:
            root, ext = os.path.splitext(os.path.basename(path))
            shutil.copy2(path, os.path.join(history_dir, f"{root}_bk_{stamp}{ext}"))

    def _ref3d_pixels() -> dict[int, tuple[float, float]]:
        """Clicked pixel of each REF3D point (empty and removed points left out)."""
        return {
            idx: (float(one_line_markers[idx][1]), float(one_line_markers[idx][2]))
            for idx in one_line_live_indices(one_line_markers, deleted_markers)
            if idx < len(ref3d_points)
        }

    def _ref3d_video_target() -> int:
        """First empty point of the floor position this video stood at ([videos] of the
        template); -1 when the template does not name this video or it is complete."""
        if not isinstance(ref3d_template, ref3d_builder.Ref3dTemplate):
            return -1
        name = os.path.basename(str(video_path or ""))
        spot = dict(ref3d_template.video_positions).get(name)
        if spot is None:
            return -1
        live = set(one_line_live_indices(one_line_markers, deleted_markers))
        for idx, p in enumerate(ref3d_points):
            if (p.x, p.y) == tuple(spot) and idx not in live:
                return idx
        return -1

    def _ref3d_next_index() -> int:
        """The point the next left click writes."""
        if 0 <= selected_marker_idx < len(one_line_markers):
            return selected_marker_idx
        if ref3d_mode and _ref3d_video_target() >= 0:
            return _ref3d_video_target()
        return len(one_line_markers)

    def _ref3d_next_text() -> str:
        idx = _ref3d_next_index()
        if idx >= len(ref3d_points):
            return ""
        p = ref3d_points[idx]
        return f"p{idx} = {p.label} ({p.x:g}, {p.y:g}, {p.z:g})"

    def _ref3d_update_check() -> None:
        """Solve the DLT3D again when the clicked points changed."""
        nonlocal ref3d_check, ref3d_check_key
        pixels = _ref3d_pixels()
        key = (id(ref3d_points), tuple(sorted(pixels.items())))
        if key != ref3d_check_key:
            ref3d_check_key = key
            ref3d_check = ref3d_builder.fit_and_check(ref3d_points, pixels)

    def _ref3d_pick_file(
        start: str, title: str, extensions: list[str], kind: str, pattern: str
    ) -> str:
        """File browser of the window on Linux, Tk dialog elsewhere; "" when cancelled."""
        if sys.platform == "linux":
            return show_file_browser(start, title=title, extensions=extensions) or ""
        from tkinter import Tk, filedialog

        root = Tk()
        root.withdraw()
        path = filedialog.askopenfilename(
            title=title, initialdir=start, filetypes=[(kind, pattern), ("All files", "*.*")]
        )
        root.destroy()
        return path or ""

    def _ref3d_ask_template() -> tuple[Any, list[Any], str] | str:
        """Dialogs: which object and its measures. Returns (template, points, source)."""
        stem = os.path.join(*_media_out_dir_and_stem())
        # Defaults: the template saved next to this video, else the one in use.
        last = ref3d_builder.Ref3dTemplate("none")
        if isinstance(ref3d_template, ref3d_builder.Ref3dTemplate):
            last = ref3d_template
        saved_template = f"{stem}{ONE_LINE_CSV_SUFFIX}.template.toml"
        folder_template = os.path.join(
            os.path.dirname(stem) or os.getcwd(), ref3d_builder.TEMPLATE_FILE_NAME
        )
        if os.path.isfile(saved_template):
            with contextlib.suppress(OSError, ValueError, KeyError):
                last = ref3d_builder.read_template(saved_template)
        # T loads the template the user fills in (one per folder), else the saved one.
        found = next((f for f in (folder_template, saved_template) if os.path.isfile(f)), None)
        found_text = ""
        if found:
            try:
                found_text = ref3d_builder.read_template(found).describe()
            except (ref3d_builder.Ref3dError, OSError) as exc:
                found_text = f"cannot read it: {exc}"
        kind_default = {"box": "1", "pole": "2", "triad": "3"}.get(last.kind, "2")
        answer = show_input_dialog(
            "REF3D - what is the calibration object?\n"
            + (
                f"T = Template {os.path.basename(found)}: {found_text}\n"
                if found
                else "T = Load a template .toml with the measures\n"
            )
            + f"N = New template: write {ref3d_builder.TEMPLATE_FILE_NAME} here to fill in\n"
            "1 = Box: a volume X x Y x Z (+ marks on its edges)\n"
            "2 = Pole: a rod with marks at known heights, moved over floor positions\n"
            "3 = Triad: arms X (side), Y (forward), Z (up) with marks, moved like the pole\n"
            "L = Load an existing .ref3d file\n"
            "Points are numbered p0, p1, ... in this order: click them in the same order.",
            "T" if found else kind_default,
        )
        if answer is None:
            return "REF3D: cancelled"
        choice = str(answer).strip().lower()
        if choice in ("n", "new"):
            current = last if last.kind in ref3d_builder.TEMPLATES else None
            if os.path.isfile(folder_template):
                note = "exists - opened it"
            else:
                try:
                    ref3d_builder.write_blank_template(folder_template, current)
                except (ref3d_builder.Ref3dError, OSError) as exc:
                    return f"REF3D: {exc}"
                note = "written"
                print(
                    ">> uv run --no-sync python -m vaila.ref3d_builder --new-template "
                    + shlex.quote(folder_template)
                )
            try:
                open_in_editor(folder_template)
            except OSError as exc:
                note += f" (open it yourself: {exc})"
            return (
                f"REF3D template {note}: {folder_template} - fill in the measures, save, "
                "then REF3D + Enter"
            )
        template_path = None
        if choice in ("t", "template"):
            template_path = found
            if template_path is None:
                start = os.path.dirname(stem) or os.getcwd()
                template_path = _ref3d_pick_file(
                    start, "Select the REF3D template", [".toml"], "TOML template", "*.toml"
                )
                if not template_path:
                    return "REF3D: cancelled"
        elif choice.endswith(".toml"):
            template_path = os.path.expanduser(str(answer).strip().strip("'\""))
        if template_path is not None:
            try:
                template = ref3d_builder.read_template(template_path)
                points = template.points()
            except (ref3d_builder.Ref3dError, OSError) as exc:
                return f"REF3D: {os.path.basename(template_path)}: {exc}"
            print(
                ">> uv run --no-sync python -m vaila.ref3d_builder --template-file "
                + shlex.quote(template_path)
                + " -o "
                + shlex.quote(f"{stem}{ONE_LINE_CSV_SUFFIX}.ref3d")
            )
            return template, points, f"{os.path.basename(template_path)}: {template.describe()}"

        def ask(prompt: str, default: str) -> str | None:
            value = show_input_dialog(prompt, default)
            return None if value is None else str(value)

        def same(kind: str) -> bool:
            return last.kind == kind

        def lengths(values) -> str:
            return ", ".join(f"{v:g}" for v in values)

        def positions_text(template) -> str:
            return "; ".join(f"{x:g},{y:g}" for x, y in template.positions)

        try:
            if choice in ("l", "load"):
                start = os.path.dirname(stem) or os.getcwd()
                path = _ref3d_pick_file(
                    start,
                    "Select the .ref3d file",
                    [".ref3d", ".txt", ".csv"],
                    "REF3D",
                    "*.ref3d *.txt *.csv",
                )
                if not path:
                    return "REF3D: cancelled"
                points = ref3d_builder.read_ref3d_points(path)
                if [p.index for p in points] != list(range(len(points))):
                    return "REF3D: the file skips point numbers; number them p0, p1, ... in order"
                return None, points, os.path.basename(path)
            if choice == "1":
                size = ask(
                    "Box size X x Y x Z in metres (X side, Y forward, Z up), e.g. 0.55 x 5 x 1:",
                    " x ".join(f"{v:g}" for v in last.size) if same("box") else "",
                )
                if size is None:
                    return "REF3D: cancelled"
                divs = []
                for axis in ("x", "y", "z"):
                    prev = getattr(last, f"div_{axis}") if same("box") else ()
                    value = ask(
                        f"Marks along {axis.upper()} between 0 and the size (m), "
                        "e.g. 1, 2, 3 - Enter = none:",
                        lengths(prev),
                    )
                    if value is None:
                        return "REF3D: cancelled"
                    divs.append(ref3d_builder.parse_lengths(value))
                template = ref3d_builder.Ref3dTemplate(
                    "box",
                    size=ref3d_builder.parse_size(size),
                    div_x=divs[0],
                    div_y=divs[1],
                    div_z=divs[2],
                )
            elif choice == "2":
                marks = ask(
                    "Pole: heights of the marks from the floor (m), bottom to top, e.g. 0, 0.5, 1:",
                    lengths(last.marks) if same("pole") else "0, 1",
                )
                if marks is None:
                    return "REF3D: cancelled"
                pos = ask(
                    "Where the pole stands: 'rect X x Y' = the 4 corners of a rectangle\n"
                    "(order: 0,0 / X,0 / 0,Y / X,Y), or a list 'x,y; x,y; ...' (m):",
                    positions_text(last) if same("pole") else "rect 1 x 5",
                )
                if pos is None:
                    return "REF3D: cancelled"
                template = ref3d_builder.Ref3dTemplate(
                    "pole",
                    marks=ref3d_builder.parse_lengths(marks),
                    positions=ref3d_builder.parse_positions(pos),
                )
            elif choice == "3":
                arms = []
                for axis, side in (("X", "side"), ("Y", "forward"), ("Z", "up")):
                    prev = getattr(last, f"arms_{axis.lower()}") if same("triad") else ()
                    value = ask(
                        f"Triad arm {axis} ({side}): distances of its marks from the origin (m), "
                        "e.g. 0.25, 0.5:",
                        lengths(prev),
                    )
                    if value is None:
                        return "REF3D: cancelled"
                    arms.append(ref3d_builder.parse_lengths(value))
                pos = ask(
                    "Where the triad origin stands: 'rect X x Y' (4 corners), a list "
                    "'x,y; x,y', or Enter = only at 0,0:",
                    positions_text(last) if same("triad") else "",
                )
                if pos is None:
                    return "REF3D: cancelled"
                template = ref3d_builder.Ref3dTemplate(
                    "triad",
                    arms_x=arms[0],
                    arms_y=arms[1],
                    arms_z=arms[2],
                    positions=ref3d_builder.parse_positions(pos),
                )
            else:
                return f"REF3D: unknown option {answer!r} (1, 2, 3 or L)"
            points = template.points()
        except (ref3d_builder.Ref3dError, OSError) as exc:
            return f"REF3D: {exc}"
        return template, points, template.describe()

    def toggle_ref3d() -> str:
        """REF3D on (ask the object, click its points in order) or off."""
        nonlocal ref3d_mode, ref3d_template, ref3d_points, ref3d_source, ref3d_check_key
        nonlocal one_line_mode, sequential_mode, pitch_guide_mode, selected_marker_idx
        if ref3d_mode:
            ref3d_mode = False
            return "REF3D off - the clicks stay as 1-line points (C leaves 1-line)"
        if labeling_mode or freekiki_session is not None:
            return "REF3D: leave Labeling / FreeKiki first"
        result = _ref3d_ask_template()
        if isinstance(result, str):
            return result
        ref3d_template, ref3d_points, ref3d_source = result
        ref3d_check_key = None
        if template_mode != "free":
            _apply_template_mode("free")
        one_line_mode = True
        sequential_mode = False
        pitch_guide_mode = False
        ref3d_mode = True
        selected_marker_idx = -1
        flat = (
            " - WARNING: all points on one plane, no DLT3D"
            if ref3d_builder.points_are_coplanar(ref3d_points)
            else ""
        )
        n_done = len(_ref3d_pixels())
        return (
            f"REF3D: {len(ref3d_points)} points ({ref3d_source}); "
            + (f"{n_done} already clicked; " if n_done else "")
            + f"click {_ref3d_next_text() or 'Save'}"
            + ("" if editor_mode == "insert" else " - Ctrl+I to edit")
            + flat
        )

    def _draw_ref3d_overlay() -> None:
        """REF3D: projections of the DLT3D, the panel with the points and a 3D sketch."""
        nonlocal ref3d_row_rects, ref3d_panel_rect, ref3d_toggle_rect, ref3d_guide_rect
        ref3d_row_rects = []
        ref3d_panel_rect = None
        ref3d_toggle_rect = None
        ref3d_guide_rect = None
        TOOLBAR_HIT_RECTS.pop("ref3d_guide", None)
        if not ref3d_mode or not ref3d_points:
            return
        _ref3d_update_check()
        check = ref3d_check if isinstance(ref3d_check, ref3d_builder.DltCheck) else None
        small = pygame.font.SysFont("verdana,arial,helvetica", 11)
        bold = pygame.font.SysFont("verdana,arial,helvetica", 12, bold=True)
        pixels = _ref3d_pixels()
        next_idx = _ref3d_next_index()

        def to_screen(u: float, v: float) -> tuple[int, int]:
            return video_to_screen_coords(
                u, v, zoom_level=zoom_level, crop_x=crop_x, crop_y=crop_y, pad_x=pad_x, pad_y=pad_y
            )

        # Where the DLT3D puts every 3D point; a click far from it is suspect.
        if check is not None:
            for idx, (u, v) in check.projected.items():
                sx, sy = to_screen(u, v)
                if idx in pixels:
                    err = check.error_px.get(idx, 0.0)
                    colour = (
                        (60, 220, 90) if err < 2 else (240, 200, 40) if err < 5 else (240, 60, 60)
                    )
                    cx, cy = to_screen(*pixels[idx])
                    pygame.draw.line(screen, colour, (cx, cy), (sx, sy), 1)
                    pygame.draw.circle(screen, colour, (sx, sy), 6, 1)
                else:
                    colour = (255, 220, 60) if idx == next_idx else (220, 120, 255)
                    pygame.draw.circle(screen, colour, (sx, sy), 7 if idx == next_idx else 5, 1)
                    label = small.render(f"p{idx}?", True, colour)
                    screen.blit(label, (sx + 6, sy + 2))

        if not ref3d_panel_open:
            # Collapsed: a small tab with the count and the camera verdict.
            if check is not None:
                verdict, tab_colour = (
                    ("OK", (60, 150, 80)) if check.ok else ("NOT REAL", (170, 50, 50))
                )
            else:
                verdict, tab_colour = "no DLT yet", (70, 80, 100)
            caption = bold.render(
                f"REF3D {len(pixels)}/{len(ref3d_points)} · {verdict} · Show panel",
                True,
                (255, 255, 255),
            )
            tab = pygame.Rect(0, 8, caption.get_width() + 16, 24)
            tab.right = window_width - 8
            blit_translucent(screen, tab, tab_colour, 225)
            pygame.draw.rect(screen, (200, 210, 230), tab, width=1)
            screen.blit(caption, caption.get_rect(center=tab.center))
            ref3d_panel_rect = ref3d_toggle_rect = tab
            TOOLBAR_HIT_RECTS["ref3d_panel"] = tab
            return

        # Side panel.
        panel_w = min(330, max(240, window_width // 4))
        panel = pygame.Rect(window_width - panel_w - 8, 8, panel_w, max(200, window_height - 16))
        ref3d_panel_rect = panel
        blit_translucent(screen, panel, (14, 18, 28), 215)
        pygame.draw.rect(screen, (90, 110, 150), panel, width=1)
        x0, y = panel.x + 8, panel.y + 6
        hide_caption = small.render("Hide panel", True, (255, 255, 255))
        hide = pygame.Rect(0, panel.y + 4, hide_caption.get_width() + 12, 18)
        hide.right = panel.right - 6
        pygame.draw.rect(screen, (70, 82, 112), hide)
        pygame.draw.rect(screen, (140, 155, 190), hide, width=1)
        screen.blit(hide_caption, hide_caption.get_rect(center=hide.center))
        ref3d_toggle_rect = hide
        TOOLBAR_HIT_RECTS["ref3d_panel"] = hide
        guide_caption = small.render("Guide", True, (255, 255, 255))
        guide = pygame.Rect(0, hide.y, guide_caption.get_width() + 12, hide.height)
        guide.right = hide.x - 4
        pygame.draw.rect(screen, (40, 96, 150), guide)
        pygame.draw.rect(screen, (140, 175, 215), guide, width=1)
        screen.blit(guide_caption, guide_caption.get_rect(center=guide.center))
        ref3d_guide_rect = guide
        TOOLBAR_HIT_RECTS["ref3d_guide"] = guide
        title_w = guide.x - x0 - 6
        title = f"REF3D · {ref3d_source}"
        while len(title) > 6 and bold.size(title)[0] > title_w:
            title = title[:-2]
        screen.blit(bold.render(title, True, (255, 220, 90)), (x0, y))
        y += 18
        screen.blit(
            small.render(
                f"clicked {len(pixels)} of {len(ref3d_points)} points", True, (220, 225, 235)
            ),
            (x0, y),
        )
        y += 16
        if check is not None:
            colour = (90, 230, 120) if check.ok else (255, 90, 90)
            lines = [
                f"error {check.mean_px:.1f} px (max {check.max_px:.1f})",
                f"fx {check.fx:.0f} px  fy {check.fy:.0f} px  (fy/fx {check.fy / check.fx:.2f})",
                "camera OK" if check.ok else "NOT A REAL CAMERA: check the measures",
            ]
        else:
            colour = (190, 195, 210)
            lines = gpv_help.wrap_text(
                str(ref3d_check or ""), panel_w - 16, lambda t: small.size(t)[0]
            )
        for line in lines:
            screen.blit(small.render(line, True, colour), (x0, y))
            y += 15
        y += 4

        # 3D sketch, right-handed (X x Y = Z): X red to the right, Y green going away,
        # Z blue up; next point blinking.
        sketch = pygame.Rect(x0, y, panel_w - 16, 150)
        pygame.draw.rect(screen, (24, 30, 44), sketch)
        xyz = np.array([p.xyz for p in ref3d_points], dtype=float)
        iso = ref3d_builder.sketch_projection(xyz)
        lo = np.minimum(iso.min(axis=0), 0.0)  # keep the origin (axes) in view
        hi = np.maximum(iso.max(axis=0), 0.0)
        span = np.maximum(hi - lo, 1e-6)
        scale = min((sketch.width - 30) / span[0], (sketch.height - 30) / span[1])
        mid = (lo + hi) / 2

        def sk(px: float, py: float) -> tuple[int, int]:
            return (
                int(sketch.centerx + (px - mid[0]) * scale),
                int(sketch.centery + (py - mid[1]) * scale),
            )

        origin = sk(0.0, 0.0)
        reach = float(max(np.abs(xyz).max(), 1e-6)) * 0.35
        for axis, colour in (("x", (230, 80, 80)), ("y", (80, 210, 100)), ("z", (90, 140, 255))):
            dx, dy = ref3d_builder.SKETCH_AXES[axis]
            end = sk(dx * reach, dy * reach)
            pygame.draw.line(screen, colour, origin, end, 2)
            screen.blit(small.render(axis.upper(), True, colour), (end[0] + 3, end[1] - 7))
        screen.blit(
            small.render("X x Y = Z (right-handed)", True, (150, 160, 185)),
            (sketch.x + 4, sketch.bottom - 15),
        )
        blink = (pygame.time.get_ticks() // 400) % 2 == 0
        for p, (ix, iy) in zip(ref3d_points, iso, strict=True):
            pt = sk(ix, iy)
            if p.index == next_idx:
                if blink:
                    pygame.draw.circle(screen, (255, 220, 60), pt, 6)
            elif p.index in pixels:
                pygame.draw.circle(screen, (60, 220, 90), pt, 3)
            else:
                pygame.draw.circle(screen, (150, 155, 170), pt, 3, 1)
        y = sketch.bottom + 6

        # The list: a window of rows around the next point; click a row to select it.
        row_h = 16
        n_rows = max(3, (panel.bottom - y - 4) // row_h)
        first = max(0, min(next_idx - n_rows // 3, len(ref3d_points) - n_rows))
        for p in ref3d_points[first : first + n_rows]:
            row = pygame.Rect(panel.x + 2, y, panel_w - 4, row_h)
            if p.index == next_idx:
                pygame.draw.rect(screen, (70, 60, 20), row)
            if p.index in pixels:
                err = check.error_px.get(p.index) if check is not None else None
                state, colour = (f"{err:.1f}px" if err is not None else "ok"), (90, 230, 120)
            elif p.index < len(one_line_markers):
                state, colour = "empty", (170, 170, 180)
            else:
                state, colour = "-", (200, 205, 215)
            text = f"p{p.index}  {p.label}  ({p.x:g}, {p.y:g}, {p.z:g})"
            screen.blit(small.render(text[:44], True, colour), (x0, y + 1))
            st = small.render(state, True, colour)
            screen.blit(st, (panel.right - st.get_width() - 8, y + 1))
            ref3d_row_rects.append((p.index, row))
            y += row_h

    def add_new_marker():
        """Adiciona um novo marcador vazio após o último marcador visível"""
        nonlocal \
            coordinates, \
            one_line_markers, \
            selected_marker_idx, \
            showing_save_message, \
            save_message_timer, \
            save_message_text

        if not _require_insert():
            return

        _push_undo()

        if one_line_mode:
            # An empty slot at the end, selected: the next click fills it, and a
            # point that is not visible in the video keeps its number (blank in the CSV).
            one_line_markers.append((frame_count, None, None))
            new_idx = len(one_line_markers) - 1
            selected_marker_idx = new_idx

            save_message_text = f"Added empty p{new_idx}: click fills it, Tab skips it"
            if ref3d_mode:
                # REF3D: a point the camera cannot see stays empty; go on to the next.
                selected_marker_idx = -1
                save_message_text = (
                    f"p{new_idx} not visible (left empty) - next click = p{new_idx + 1}"
                )
            showing_save_message = True
            save_message_timer = 60
        else:
            # In normal mode, we'll check the maximum number of visible markers
            max_visible_marker = -1

            if coordinates is None:
                return

            for frame in range(total_frames):
                for i in range(len(coordinates[frame])):
                    if i not in deleted_positions[frame]:
                        max_visible_marker = max(max_visible_marker, i)

            new_marker_idx = max_visible_marker + 1

            # Add one more marker at each frame with empty position (None, None)
            for frame in range(total_frames):
                while len(coordinates[frame]) <= new_marker_idx:
                    coordinates[frame].append((None, None))

                # Add the marker as "deleted" in all frames except the current one
                if frame != frame_count:
                    deleted_positions[frame].add(new_marker_idx)

            # Remove the marker from the deleted list in the current frame to make it visible
            if new_marker_idx in deleted_positions[frame_count]:
                deleted_positions[frame_count].remove(new_marker_idx)

            # Select the new added marker
            selected_marker_idx = new_marker_idx

            save_message_text = f"Added new empty marker {new_marker_idx}"
            showing_save_message = True
            save_message_timer = 60

        # Make automatic backup of the original file
        make_backup()

    def remove_marker():
        """Remove the selected marker in the current frame (1-line: selected or last point)."""
        nonlocal \
            coordinates, \
            one_line_markers, \
            selected_marker_idx, \
            showing_save_message, \
            save_message_timer, \
            save_message_text
        if not _require_insert():
            return
        if one_line_mode:
            # The selected point, else the last one, whatever frame or video it is from.
            if (
                one_line_remove_target(one_line_markers, deleted_markers, selected_marker_idx)
                is None
            ):
                save_message_text = (
                    f"p{selected_marker_idx} is already empty: click to place it"
                    if selected_marker_idx >= 0
                    else "1-line: no points to remove"
                )
                showing_save_message = True
                save_message_timer = 60
                return
            _push_undo()
            removed_idx, selected_marker_idx = one_line_remove(
                one_line_markers, deleted_markers, selected_marker_idx
            )
            n_left = len(one_line_live_indices(one_line_markers, deleted_markers))
            save_message_text = f"Removed p{removed_idx} ({n_left} points left)" + (
                f": next click re-places p{selected_marker_idx}"
                if selected_marker_idx >= 0
                else f": next click = p{len(one_line_markers)}"
            )
            showing_save_message = True
            save_message_timer = 60
            make_backup()
            return
        _push_undo()
        if selected_marker_idx >= 0 and coordinates is not None:
            # Add the selected marker to the deleted list only in the current frame
            if selected_marker_idx < len(coordinates[frame_count]):
                deleted_positions[frame_count].add(selected_marker_idx)
                save_message_text = f"Removed marker {selected_marker_idx} in the current frame"
                showing_save_message = True
                save_message_timer = 60
                if not marker_selection_locked:
                    # Move selection backwards for quick repeated deletes.
                    selected_marker_idx = max(0, selected_marker_idx - 1)
            else:
                save_message_text = "Marker does not exist in this frame"
                showing_save_message = True
                save_message_timer = 60
        else:
            save_message_text = "No marker selected to remove"
            showing_save_message = True
            save_message_timer = 60

        # Make automatic backup of the original file
        make_backup()

    def make_backup():
        """Make timestamped marker backups in a hidden local history folder."""
        if not os.path.exists(video_path):
            return

        video_dir, base_name = _media_out_dir_and_stem()
        history_root = (
            marker_history_dir_override
            if marker_history_dir_override
            else os.path.join(video_dir, ".vaila_markers_history")
        )
        history_dir = os.path.join(history_root, base_name)
        os.makedirs(history_dir, exist_ok=True)

        # Get current timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Check if there is a normal coordinates file
        coords_file = os.path.join(video_dir, f"{base_name}_markers.csv")
        if os.path.exists(coords_file):
            backup_file = os.path.join(history_dir, f"{base_name}_markers_bk_{timestamp}.csv")
            try:
                shutil.copy2(coords_file, backup_file)
            except Exception as e:
                print(f"Error making backup: {e}")

        # Check if there is a sequential file
        seq_file = os.path.join(video_dir, f"{base_name}_markers_sequential.csv")
        if os.path.exists(seq_file):
            backup_file = os.path.join(
                history_dir, f"{base_name}_markers_sequential_bk_{timestamp}.csv"
            )
            try:
                shutil.copy2(seq_file, backup_file)
            except Exception as e:
                print(f"Error making sequential backup: {e}")

        # Also check the 1 line file
        line_file = os.path.join(video_dir, f"{base_name}_markers_1_line.csv")
        if os.path.exists(line_file):
            backup_file = os.path.join(
                history_dir, f"{base_name}_markers_1_line_bk_{timestamp}.csv"
            )
            try:
                shutil.copy2(line_file, backup_file)
            except Exception as e:
                print(f"Error trying to backup 1-line: {e}")

        # Keep only latest 100 backups per video to avoid unlimited growth.
        try:
            files = [
                os.path.join(history_dir, f)
                for f in os.listdir(history_dir)
                if f.endswith(".csv") and "_bk_" in f
            ]
            files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
            for old in files[100:]:
                with suppress(Exception):
                    os.remove(old)
        except Exception:
            pass

    def show_file_path_dialog():
        """
        Select a CSV file or YOLO dataset directory.
        On Linux: Uses Pygame-native dialog to avoid conflicts/freezes.
        On others: Uses Tkinter dialog with option to select file or directory.
        """
        import platform

        # Determine initial directory from video path
        initial_dir = os.path.dirname(video_path) if video_path else os.path.expanduser("~")

        if platform.system() == "Linux":
            # Use the Pygame native dialog (CSV files only for now)
            # User can manually type directory path if needed
            return pygame_file_dialog(
                initial_dir=initial_dir,
                file_extensions=[".csv"],
                restore_size=(window_width, window_height + control_panel_height),
            )
        else:
            # Use Tkinter for Windows/Mac with option to select file or directory
            from tkinter import Tk, messagebox
            from tkinter.filedialog import askdirectory, askopenfilename

            # Block Pygame from processing mouse and keyboard events while Tkinter is open
            pygame.event.set_blocked(
                [
                    pygame.MOUSEBUTTONDOWN,
                    pygame.MOUSEBUTTONUP,
                    pygame.MOUSEMOTION,
                    pygame.KEYDOWN,
                    pygame.KEYUP,
                ]
            )

            # Clear any pending events
            pygame.event.clear()

            try:
                # Create Tkinter root window (hidden)
                root = Tk()
                root.withdraw()  # Hide the root window
                root.attributes("-topmost", True)  # Bring to front
                root.update_idletasks()  # Ensure window is ready

                # Ask user what they want to load
                choice = messagebox.askyesnocancel(
                    "Select Input Type",
                    "What do you want to load?\n\n"
                    "Yes = CSV file\n"
                    "No = YOLO dataset folder\n"
                    "Cancel = Cancel",
                )

                if choice is True:
                    # CSV file
                    filename = askopenfilename(
                        title="Select CSV File",
                        initialdir=initial_dir,
                        filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")],
                    )
                    result = filename if filename else None
                elif choice is False:
                    # YOLO dataset folder
                    directory = askdirectory(
                        title="Select YOLO Dataset Folder", initialdir=initial_dir
                    )
                    result = directory if directory else None
                else:
                    # Cancelled
                    result = None

            except Exception as e:
                print(f"Error in file dialog: {e}")
                result = None
            finally:
                # Clean up Tkinter
                with suppress(BaseException):
                    root.destroy()

                # Re-enable Pygame events
                pygame.event.set_allowed(
                    [
                        pygame.MOUSEBUTTONDOWN,
                        pygame.MOUSEBUTTONUP,
                        pygame.MOUSEMOTION,
                        pygame.KEYDOWN,
                        pygame.KEYUP,
                    ]
                )

                # Clear any events that accumulated while dialog was open
                pygame.event.clear()

            return result

    def _resolve_neighbor_fifa_toml(marker_csv_path: str) -> str | None:
        """Resolve ``{stem}_fifa_template.toml`` beside the open video or beside the CSV."""
        candidates: list[str] = []
        if video_path and not os.path.isdir(video_path):
            vstem = os.path.splitext(os.path.basename(video_path))[0]
            candidates.append(
                os.path.join(os.path.dirname(video_path), f"{vstem}_fifa_template.toml")
            )
        csv_dir = os.path.dirname(marker_csv_path) or "."
        csv_fn = os.path.splitext(os.path.basename(marker_csv_path))[0]
        if csv_fn.endswith("_markers"):
            candidates.append(
                os.path.join(csv_dir, f"{csv_fn[: -len('_markers')]}_fifa_template.toml")
            )
        candidates.append(os.path.join(csv_dir, f"{csv_fn}_fifa_template.toml"))
        seen: set[str] = set()
        for c in candidates:
            if not c or c in seen:
                continue
            seen.add(os.path.normpath(c))
            if os.path.isfile(c):
                return c
        return None

    def reload_coordinates():
        """Load a new coordinates file or YOLO dataset during execution"""
        nonlocal \
            coordinates, \
            one_line_markers, \
            deleted_markers, \
            deleted_positions, \
            selected_marker_idx, \
            one_line_mode, \
            save_message_text, \
            showing_save_message, \
            save_message_timer, \
            pitch_guide_points, \
            pitch_guide_source, \
            pitch_guide_fifa_mode, \
            pitch_guide_mode, \
            template_mode, \
            fifa_fixed_keypoints, \
            labels

        # Make backup of the current before loading a new one
        make_backup()

        # Use simple pygame dialog to enter file/folder path
        # First, try to detect if user wants to select a folder (YOLO dataset)
        # We'll use a simple approach: check if the selected path is a directory

        # For now, use file dialog but allow directory selection
        # On Linux, use pygame dialog; on Windows/Mac, use tkinter with directory option
        import platform

        initial_dir = os.path.dirname(video_path) if video_path else os.path.expanduser("~")
        input_path = None

        if platform.system() == "Linux":
            # Use pygame dialog on Linux - first try CSV file dialog, then allow manual path entry
            # Try CSV file dialog first
            csv_path = pygame_file_dialog(
                initial_dir=initial_dir,
                file_extensions=[".csv", ".json", ".yaml"],
                restore_size=(window_width, window_height + control_panel_height),
            )

            if csv_path:
                input_path = csv_path
            else:
                # If cancelled, try input dialog for directory path
                input_path = show_input_dialog(
                    "Enter CSV file path or YOLO dataset folder path:", ""
                )
        else:
            # Use tkinter with both file and directory options on Windows/Mac
            from tkinter import Tk, filedialog

            pygame.event.set_blocked(
                [
                    pygame.MOUSEBUTTONDOWN,
                    pygame.MOUSEBUTTONUP,
                    pygame.MOUSEMOTION,
                    pygame.KEYDOWN,
                    pygame.KEYUP,
                ]
            )
            pygame.event.clear()

            try:
                root = Tk()
                root.withdraw()
                root.attributes("-topmost", True)
                root.update_idletasks()

                # Ask user what they want to load
                import tkinter.messagebox as msgbox

                choice = msgbox.askyesnocancel(
                    "Select Input Type",
                    "What do you want to load?\n\n"
                    "Yes = CSV file\n"
                    "No = YOLO dataset folder\n"
                    "Cancel = Cancel",
                )

                if choice is True:
                    # CSV file
                    input_path = filedialog.askopenfilename(
                        title="Select CSV File",
                        filetypes=[
                            ("Markers / FreeKiki session", "*.csv *.json *.yaml"),
                            ("All Files", "*.*"),
                        ],
                        initialdir=initial_dir,
                    )
                elif choice is False:
                    # YOLO dataset folder
                    input_path = filedialog.askdirectory(
                        title="Select YOLO Dataset Folder", initialdir=initial_dir
                    )
                else:
                    # Cancelled
                    input_path = None

                root.destroy()
            except Exception as e:
                print(f"Error in file dialog: {e}")
                input_path = None
            finally:
                pygame.event.set_allowed(
                    [
                        pygame.MOUSEBUTTONDOWN,
                        pygame.MOUSEBUTTONUP,
                        pygame.MOUSEMOTION,
                        pygame.KEYDOWN,
                        pygame.KEYUP,
                    ]
                )
                pygame.event.clear()

        # If user cancelled or error occurred, show message
        if not input_path:
            save_message_text = "File/folder selection cancelled."
            showing_save_message = True
            save_message_timer = 60
            return

        # A corrected dataset/session takes precedence over the original predictions.
        source = Path(input_path)
        folder = source if source.is_dir() else source.parent
        if (folder / "session.json").is_file():
            try:
                save_message_text = _resume_freekiki(folder / "session.json")
            except (OSError, ValueError, KeyError) as exc:
                save_message_text = f"FreeKiki session not loaded: {exc}"
            showing_save_message = True
            save_message_timer = 240
            return

        # A freekiki detect output (folder or one of its CSVs): correction mode.
        try:
            from .freekiki import detect_output_dir
        except ImportError:
            from freekiki import detect_output_dir  # ty: ignore[unresolved-import]
        run_dir = detect_output_dir(input_path)
        if run_dir is not None:
            try:
                save_message_text = _load_freekiki_run(run_dir)
            except (OSError, ValueError, KeyError) as exc:
                save_message_text = f"FreeKiki run not loaded: {exc}"
            showing_save_message = True
            save_message_timer = 240
            return

        # Check if it's a YOLO dataset directory
        is_yolo, images_dir, labels_dir, classes_file = is_yolo_dataset(input_path)

        if is_yolo:
            try:
                print(f"Loading YOLO dataset from: {input_path}")
                loaded_coords = load_yolo_dataset(
                    input_path, video_path, total_frames, original_width, original_height
                )

                if loaded_coords:
                    coordinates = loaded_coords
                    # Fix: Re-apply active swap rules after loading new data
                    if active_swap_rules:
                        print(f"Re-applying {len(active_swap_rules)} swap rules to loaded data...")
                        coordinates = apply_swap_config(coordinates, active_swap_rules)

                    deleted_positions = {i: set() for i in range(total_frames)}
                    one_line_mode = False
                    selected_marker_idx = 0

                    total_loaded = sum(len(coords) for coords in coordinates.values())
                    save_message_text = f"Loaded YOLO dataset: {total_loaded} annotations"
                    showing_save_message = True
                    save_message_timer = 90
                else:
                    save_message_text = "Failed to load YOLO dataset"
                    showing_save_message = True
                    save_message_timer = 90
                return
            except Exception as e:
                save_message_text = f"Error loading YOLO dataset: {e}"
                showing_save_message = True
                save_message_timer = 90
                return

        # Otherwise, treat as CSV file
        input_file = input_path

        try:
            _toml_sync_note = ""
            # Check if it's a 1 line or normal file
            df = pd.read_csv(input_file)
            if not ("_1_line" in input_file or len(df) == 1):
                _toml_neigh = _resolve_neighbor_fifa_toml(input_file)
                if _toml_neigh:
                    ok_sync, msg_sync = _apply_fifa_toml_config(_toml_neigh, marker_load_only=True)
                    if ok_sync:
                        pitch_guide_points, pitch_guide_source = _load_pitch_guide_points(
                            prefer_fifa_dataset=pitch_guide_fifa_mode
                        )
                        _toml_sync_note = f" — {msg_sync}"
                        print(msg_sync)
                    else:
                        print(f"[getpixelvideo] FIFA TOML sync skipped: {msg_sync}")
                elif pitch_guide_fifa_mode:
                    # Sync keypoint count only if user was already in FIFA mode
                    _kp_sync = _vaila_pitch_p_indices_from_columns(df.columns)
                    if _kp_sync:
                        fifa_fixed_keypoints = max(
                            len(pitch_guide_points) if pitch_guide_points else 48,
                            _kp_sync[-1] + 1,
                        )
            is_one_line_csv = "_1_line" in input_file and "frame" in df.columns
            if is_one_line_csv:
                one_line_markers, deleted_markers = read_one_line_csv(input_file, video_path)
                _ol_live = one_line_live_indices(one_line_markers, deleted_markers)
                _ol_other = sum(
                    one_line_marker_source(one_line_markers[i]) is not None for i in _ol_live
                )
                save_message_text = (
                    f"Loaded 1-line: {os.path.basename(input_file)} ({len(_ol_live)} points"
                    + (f", {_ol_other} from other videos" if _ol_other else "")
                    + f") - next click = p{len(one_line_markers)}"
                )
                one_line_mode = True
                selected_marker_idx = -1
            else:
                coordinates, loaded_labels, load_msg = load_marker_csv_df(
                    df,
                    total_frames=total_frames,
                    input_file=input_file,
                    video_width=original_width,
                    video_height=original_height,
                )
                labels = loaded_labels
                deleted_positions = {i: set() for i in range(total_frames)}

                if active_swap_rules:
                    print(f"Re-applying {len(active_swap_rules)} swap rules to loaded data...")
                    coordinates = apply_swap_config(coordinates, active_swap_rules)

                # Ensure all frames have at least fifa_fixed_keypoints slots if in FIFA mode
                if pitch_guide_fifa_mode and fifa_fixed_keypoints:
                    n_fix = max(1, int(fifa_fixed_keypoints))
                    for fi in range(total_frames):
                        row = coordinates.get(fi, [])
                        if len(row) < n_fix:
                            coordinates[fi] = list(row) + [(None, None)] * (n_fix - len(row))
                    cur_row = coordinates.get(frame_count, [])
                    first_missing = next(
                        (
                            idx
                            for idx, pt in enumerate(cur_row[:n_fix])
                            if pt is None or (pt[0] is None and pt[1] is None)
                        ),
                        0,
                    )
                    selected_marker_idx = first_missing
                else:
                    selected_marker_idx = 0

                save_message_text = (
                    f"Loaded {load_msg}: {os.path.basename(input_file)}{_toml_sync_note}"
                )
                one_line_mode = False

            showing_save_message = True
            save_message_timer = 90

        except Exception as e:
            save_message_text = f"Error loading file: {e}"
            showing_save_message = True
            save_message_timer = 90

    # --- Key binding reference (main window only; check for overlaps when adding new keys) ---
    # ESC=quit | Space=play/pause | Left/Right/Up/Down=seek | Shift+Left/Right=marked frames
    # marker timeline strip: click/drag to jump (control panel)
    # C=1-line mode | M=auto-marking | D=delete all markers of the frame | L=labeling mode
    # Z=remove last bbox (labeling) | N=rename label (labeling) | F5=Save project | F6=Load project
    # F7=Load dataset folder | F8=Open another video | Tab=next marker | P=persistence
    # 1/2/3=persistence frames | H=help | A=add marker | R / Delete=remove selected marker
    # ]=speed x2 | [=speed /2 | J=pose (MediaPipe) | W=swap dialog | O or S=sequential mode
    # (Save/Load coordinates = buttons only; no key overlap)
    running = True
    saved = False
    showing_save_message = False
    save_message_timer = 0
    save_message_text = ""
    if one_line_mode and one_line_markers:
        save_message_text = (
            f"1-line: {len(one_line_live_indices(one_line_markers, deleted_markers))} points "
            f"kept (cyan rings) - next click = p{len(one_line_markers)}"
            + ("" if editor_mode == "insert" else " - Ctrl+I to edit")
        )
        showing_save_message = True
        save_message_timer = 300

    def _clone_marker_state() -> dict[str, Any]:
        return clone_marker_editor_state(
            coordinates=coordinates,
            deleted_positions=deleted_positions,
            one_line_markers=one_line_markers,
            deleted_markers=deleted_markers,
            bboxes=bboxes,
            selected_marker_idx=selected_marker_idx,
        )

    def _apply_marker_state(state: dict[str, Any]) -> None:
        nonlocal coordinates, deleted_positions, one_line_markers, deleted_markers
        nonlocal bboxes, selected_marker_idx
        coordinates = {
            int(k): [tuple(p) if p is not None else (None, None) for p in v]
            for k, v in state.get("coordinates", {}).items()
        }
        deleted_positions = {int(k): set(v) for k, v in state.get("deleted_positions", {}).items()}
        one_line_markers = [tuple(m) for m in state.get("one_line_markers", [])]
        deleted_markers = set(state.get("deleted_markers", set()))
        bboxes = {int(k): [dict(box) for box in v] for k, v in state.get("bboxes", {}).items()}
        selected_marker_idx = int(state.get("selected_marker_idx", 0))

    def _refresh_restore_snapshot() -> None:
        nonlocal restore_snapshot
        restore_snapshot = _clone_marker_state()

    def _push_undo() -> None:
        push_marker_undo(undo_stack, _clone_marker_state())

    def _can_edit_markers() -> bool:
        return editor_mode == "insert"

    def _require_insert() -> bool:
        """Return True if INSERT; else show banner and return False."""
        nonlocal showing_save_message, save_message_text, save_message_timer
        if editor_mode == "insert":
            return True
        save_message_text = "VISUAL — Ctrl+I to edit"
        showing_save_message = True
        save_message_timer = 45
        return False

    def _draw_toolbar_hint() -> None:
        """Say what the toolbar button under the mouse does, and its shortcut key."""
        mouse_xy = pygame.mouse.get_pos()
        for button_id, rect in TOOLBAR_HIT_RECTS.items():
            if not rect.collidepoint(mouse_xy):
                continue
            hint = gpv_help.toolbar_hint(button_id, HELP_STATE["lang"])
            if hint is None:
                return
            keys, text = hint
            hint_font = pygame.font.SysFont("verdana,arial,helvetica", 12)
            key_font = pygame.font.SysFont("verdana,arial,helvetica", 11, bold=True)
            label = hint_font.render(text, True, (240, 242, 248))
            keys_w = keycaps_width(key_font, keys) + 10 if keys else 0
            box = pygame.Rect(0, 0, label.get_width() + keys_w + 16, _KEYCAP_H + 10)
            box.midbottom = (rect.centerx, rect.top - 4)
            box.clamp_ip(screen.get_rect())
            pygame.draw.rect(screen, (22, 26, 36), box, border_radius=5)
            pygame.draw.rect(screen, (95, 110, 145), box, width=1, border_radius=5)
            screen.blit(label, (box.x + 8, box.centery - label.get_height() // 2))
            if keys:
                draw_keycaps(screen, key_font, keys, box.x + 8 + label.get_width() + 10, box.y + 5)
            return

    def open_another_media() -> None:
        """Open another video or still image in this window (F8 / Open button).

        The dataset folder stays; with 1-line mode on, the points go to the new video.
        """
        nonlocal switch_to_video, running
        nonlocal showing_save_message, save_message_text, save_message_timer
        n_carried = _count_marked_frames() if one_line_mode else 0
        title = (
            f"Select video to ADD ({n_carried} 1-line points go with you)"
            if n_carried
            else "Select another video or still image"
        )
        start_dir = os.path.dirname(video_path) if video_path else os.path.expanduser("~")
        still_exts = sorted(STILL_IMAGE_EXTENSIONS)
        if sys.platform == "linux":
            new_path = show_file_browser(
                start_dir,
                title=title,
                extensions=[".mp4", ".avi", ".mkv", ".mov", ".webm", *still_exts],
            )
        else:
            new_path = None
            try:
                from tkinter import Tk, filedialog

                root = Tk()
                root.withdraw()
                root.attributes("-topmost", True)
                still_globs = _still_image_dialog_globs()
                new_path = filedialog.askopenfilename(
                    title=title,
                    initialdir=start_dir,
                    filetypes=[
                        ("Video", "*.mp4 *.avi *.mkv *.mov *.webm"),
                        ("Still image", still_globs),
                        ("All files", "*.*"),
                    ],
                )
                root.destroy()
            except Exception:
                pass
        if new_path and os.path.isfile(new_path) and new_path != video_path:
            switch_to_video = new_path
            running = False
            if n_carried:
                print(
                    f"1-line: {n_carried} points go to "
                    f"{os.path.basename(new_path)} (not saved yet: Save there)"
                )
        elif new_path:
            save_message_text = "Select a different video file."
            showing_save_message = True
            save_message_timer = 60

    def _toggle_editor_mode() -> None:
        nonlocal editor_mode, showing_save_message, save_message_text, save_message_timer
        editor_mode = "insert" if editor_mode == "visual" else "visual"
        save_message_text = (
            "INSERT — markers editable (Ctrl+Z undo)"
            if editor_mode == "insert"
            else "VISUAL — browse only (Ctrl+I to edit)"
        )
        showing_save_message = True
        save_message_timer = 60

    def _undo_last_marker_edit() -> None:
        nonlocal showing_save_message, save_message_text, save_message_timer
        if editor_mode != "insert":
            save_message_text = "VISUAL — Ctrl+I to edit"
            showing_save_message = True
            save_message_timer = 45
            return
        prev = pop_marker_undo(undo_stack)
        if prev is None:
            save_message_text = "Nothing to undo"
            showing_save_message = True
            save_message_timer = 45
            return
        _apply_marker_state(prev)
        save_message_text = "Undo"
        showing_save_message = True
        save_message_timer = 30

    def _restore_marker_checkpoint() -> None:
        nonlocal undo_stack, showing_save_message, save_message_text, save_message_timer
        if restore_snapshot is None:
            save_message_text = "No restore checkpoint"
            showing_save_message = True
            save_message_timer = 45
            return
        _apply_marker_state(restore_snapshot)
        undo_stack.clear()
        save_message_text = "Restored to last Save (or open)"
        showing_save_message = True
        save_message_timer = 60

    # Session-open restore checkpoint (refreshed after successful Save).
    _refresh_restore_snapshot()

    def _review_sync(fi: int) -> None:
        if (
            freekiki_session is None
            or not isinstance(coordinates, dict)
            or not 0 <= fi < total_frames
        ):
            return
        freekiki_session["cursor"] = {"frame": frame_count, "point": selected_marker_idx}
        pts = coordinates.get(fi, [])
        if (
            str(fi) not in freekiki_session["frames"]
            and not any(p is not None and p != (None, None) for p in pts)
            and not deleted_positions.get(fi)
        ):
            return
        row = freekiki_api.review_frame(freekiki_session, fi)
        if len(pts) > 49 and any(p != (None, None) for p in pts[49:]):
            raise ValueError("FreeKiki frame has markers beyond slot 48")
        w = float(freekiki_session.get("width") or original_width or 0)
        h = float(freekiki_session.get("height") or original_height or 0)
        for i in range(49):
            point = pts[i] if i < len(pts) else None
            if i in deleted_positions.get(fi, set()):
                point = None
            if point is None or point[0] is None or point[1] is None:
                point = None
            else:
                try:
                    px, py = float(point[0]), float(point[1])
                    if math.isfinite(px) and math.isfinite(py):
                        if w > 0 and h > 0:
                            px = max(0.0, min(w, px))
                            py = max(0.0, min(h, py))
                        point = [px, py]
                    else:
                        point = None
                except (TypeError, ValueError):
                    point = None
            if point != row["points"][i]:
                try:
                    freekiki_api.edit_review_point(freekiki_session, fi, i, point)
                except Exception as exc:
                    print(f"Warning: FreeKiki sync failed for frame {fi}, marker {i}: {exc}")
        hidden = sorted(deleted_positions.get(fi, set()))
        if hidden != row.get("hidden", []) and row["state"] in ("HUMAN_REVIEWED", "EXPORTED"):
            row["state"] = "DRAFT_MANUAL"
        row["hidden"] = hidden

    def _review_sync_all() -> None:
        if freekiki_session is None or not isinstance(coordinates, dict):
            return
        for fi in list(coordinates.keys()):
            _review_sync(int(fi))

    def _review_action(action: str) -> str:
        nonlocal selected_marker_idx, frame_count, paused, freekiki_export_mode
        if freekiki_session is None or not isinstance(coordinates, dict):
            return "FreeKiki session is not active"
        _review_sync(frame_count)
        if action == "mode":
            freekiki_export_mode = "only_correct" if freekiki_export_mode == "full" else "full"
            mode_desc = (
                "FULL (corrected + predicted)"
                if freekiki_export_mode == "full"
                else "ONLY CORRECT (reviewed only)"
            )
            return f"FreeKiki: Save dataset mode set to {mode_desc}"
        if action == "load":
            # Same as Tpl -> L: a freekiki run/batch folder opens its video to correct.
            return _freekiki_load()
        if action == "discard":
            # X: a bad frame (wrong camera, blur, replay graphics) leaves the dataset.
            state = freekiki_api.discard_review_frame(freekiki_session, frame_count)
            row = freekiki_api.review_frame(freekiki_session, frame_count)
            coordinates[frame_count] = [
                tuple(p) if p is not None else (None, None) for p in row["points"]
            ]
            deleted_positions[frame_count] = set()
            freekiki_api.save_review_session(freekiki_session)
            if state != "DISCARDED":
                return f"Frame {frame_count} restored ({state}); X again discards it"
            nxt = _review_action("next")
            return f"Frame {frame_count} discarded (not in the dataset; X restores) | {nxt}"
        if action == "next":
            pending = sorted(
                int(f)
                for f, row in freekiki_session["frames"].items()
                if row["state"] in ("AI_DRAFT", "DRAFT_MANUAL")
            )
            if not pending:
                return "No draft frames left: F9 = save dataset"
            frame_count = next((f for f in pending if f > frame_count), pending[0])
            paused = True
            return f"Draft frame {frame_count} ({len(pending)} drafts left)"
        if action == "accept":
            # F10: take the ghost of the selected point (or the first ghost).
            ghosts = freekiki_api.review_suggestions(freekiki_session, frame_count)["suggestions"]
            ghost = next((g for g in ghosts if g["index"] == selected_marker_idx), None)
            ghost = ghost or (ghosts[0] if ghosts else None)
            if ghost is None:
                return "No ghost to accept on this frame"
            _push_undo()
            i = ghost["index"]
            pts = coordinates.setdefault(frame_count, [])
            while len(pts) < 49:
                pts.append((None, None))
            pts[i] = (float(ghost["xy"][0]), float(ghost["xy"][1]))
            deleted_positions[frame_count].discard(i)
            _review_sync(frame_count)
            rest = [
                g["index"]
                for g in freekiki_api.review_suggestions(freekiki_session, frame_count)[
                    "suggestions"
                ]
            ]
            if rest:
                selected_marker_idx = next((j for j in rest if j > i), rest[0])
            return f"Accepted p{i} {freekiki_session['names'][i]} ({ghost['source']})"
        if action == "predict":
            ws = freekiki_options.get("workspace") if freekiki_options else None
            if not ws:
                return "Predict requires --freekiki-workspace"
            model = freekiki_api.resolve_model(Path(ws), "active")
            settings = freekiki_api.load_settings(Path(ws))["detect"]
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count)
            ok, source = cap.read()
            if not ok:
                raise ValueError(f"Could not read frame {frame_count}")
            # YOLO or heatmap checkpoint, same (box conf, xy, kp conf) contract.
            predictor = freekiki_api.load_predictor(model, imgsz=int(settings["imgsz"]))
            box, xy, kc = predictor.predict(source)
            freekiki_api.apply_review_prediction(
                freekiki_session,
                frame_count,
                xy,
                kc,
                freekiki_api.file_sha256(model),
                kp_conf=float(settings["kp_conf"]),
                box_conf=box,
            )
            row = freekiki_api.review_frame(freekiki_session, frame_count)
            coordinates[frame_count] = [
                tuple(p) if p is not None else (None, None) for p in row["points"]
            ]
            deleted_positions[frame_count].clear()
            return f"Prediction draft: frame {frame_count}"
        if action == "review":
            freekiki_api.mark_reviewed(freekiki_session, frame_count)
            freekiki_api.save_review_session(freekiki_session)
            return f"Human reviewed: frame {frame_count}"
        if action == "save":
            _review_sync_all()
            path = freekiki_api.save_review_session(freekiki_session)
            try:
                save_coordinates(
                    video_path,
                    coordinates,
                    total_frames,
                    deleted_positions,
                    is_sequential=False,
                    fixed_keypoints_count=49,
                    coord_format="float",
                    coord_decimals=2,
                )
            except Exception as e:
                print(f"Warning: could not save coordinates CSV: {e}")
            return f"Review session saved: {path} (F9 = save dataset)"
        if action == "export":
            _review_sync_all()
            cur_default = "1" if freekiki_export_mode == "full" else "2"
            mode_prompt = (
                "Save dataset mode:\n\n"
                "1 = Full (all frames: corrected + uncorrected/predicted)\n"
                "2 = Lite (human-reviewed/corrected frames only)\n\n"
                "Enter 1 for Full, 2 for Lite:"
            )
            mode_choice = show_input_dialog(mode_prompt, cur_default)
            if mode_choice is None or not mode_choice.strip():
                return "Save dataset cancelled"
            mode_str = mode_choice.strip().lower()
            if mode_str in ("1", "full", "f", "completo", "all"):
                freekiki_export_mode = "full"
            elif mode_str in (
                "2",
                "lite",
                "l",
                "only",
                "only_correct",
                "only correct",
                "correct",
                "c",
                "corrigidos",
            ):
                freekiki_export_mode = "only_correct"
            else:
                return f"Save dataset cancelled: unknown mode '{mode_choice}'"

            if not freekiki_session.get("dataset_folder"):
                video = Path(freekiki_session["video"])
                suffix = "full" if freekiki_export_mode == "full" else "corrections"
                default = video.parent / f"freekiki_{suffix}_{video.stem}"
                prompt_folder = f"Save {'FULL' if freekiki_export_mode == 'full' else 'LITE'} dataset in folder:"
                answer = show_input_dialog(prompt_folder, str(default))
                if not answer or not answer.strip():
                    return "Save dataset cancelled"
                freekiki_api.relocate_review_session(freekiki_session, answer.strip())
            root = freekiki_api.export_reviewed_session(freekiki_session, mode=freekiki_export_mode)
            with contextlib.suppress(Exception):
                save_coordinates(
                    video_path,
                    coordinates,
                    total_frames,
                    deleted_positions,
                    is_sequential=False,
                    fixed_keypoints_count=49,
                    coord_format="float",
                    coord_decimals=2,
                )
            done = sum(r["state"] == "EXPORTED" for r in freekiki_session["frames"].values())
            if freekiki_export_mode == "full":
                n_corr = sum(
                    r.get("point_sources", []).count("corrected") > 0
                    or r.get("state") == "HUMAN_REVIEWED"
                    for r in freekiki_session["frames"].values()
                    if r.get("state") == "EXPORTED"
                )
                n_ai = done - n_corr
                return (
                    f"Full dataset saved: {done} frames "
                    f"({n_corr} corrected, {n_ai} predicted/uncorrected) -> {root}"
                )
            else:
                left = sum(
                    r["state"] == "DRAFT_MANUAL" for r in freekiki_session["frames"].values()
                )
                return (
                    f"Lite dataset saved: {done} frames ({left} incomplete left as draft) -> {root}"
                )
        raise ValueError(action)

    def _coordinates_from_session() -> None:
        """Show every session frame (points + hidden) in the marker grid."""
        assert freekiki_session is not None and isinstance(coordinates, dict)
        for frame_str, row in freekiki_session["frames"].items():
            fi = int(frame_str)
            coordinates[fi] = [tuple(p) if p is not None else (None, None) for p in row["points"]]
            deleted_positions[fi] = set(row.get("hidden", []))

    def _pick_freekiki_point(vx: float, vy: float, radius_px: float = 15.0) -> int | None:
        """Nearest labelled point or ghost to a click (within ``radius_px`` on screen)."""
        assert isinstance(coordinates, dict)
        candidates = [
            (i, p)
            for i, p in enumerate(coordinates.get(frame_count, [])[:49])
            if p is not None
            and p[0] is not None
            and p[1] is not None
            and i not in deleted_positions.get(frame_count, set())
        ]
        candidates += [(g["index"], g["xy"]) for g in _review_hints()["suggestions"]]
        best = min(
            candidates,
            key=lambda c: math.hypot(float(c[1][0]) - vx, float(c[1][1]) - vy),
            default=None,
        )
        if best is None:
            return None
        dist = math.hypot(float(best[1][0]) - vx, float(best[1][1]) - vy) * zoom_level
        return int(best[0]) if dist <= radius_px else None

    def _resume_freekiki(path) -> str:
        nonlocal freekiki_session
        try:
            from . import freekiki as fk
        except ImportError:
            import freekiki as fk
        restored = fk.load_review_session(path, video_path, original_width, original_height, fps)
        if freekiki_session is None:
            _apply_template_mode("freekiki")
        freekiki_session = restored
        coordinates.clear()
        coordinates.update({i: [] for i in range(total_frames)})
        deleted_positions.clear()
        deleted_positions.update({i: set() for i in range(total_frames)})
        _coordinates_from_session()
        _enter_correction_mode(len(restored["frames"]))
        _refresh_restore_snapshot()
        return f"Resumed corrections: frame {frame_count}, p{selected_marker_idx} ({path})"

    def _load_freekiki_run(folder: Path) -> str:
        """Load button on a freekiki detect output: predictions become editable drafts."""
        nonlocal freekiki_options, selected_marker_idx, sequential_mode, one_line_mode
        if freekiki_session is None:
            _apply_template_mode("freekiki")  # 49 slots + session; raises if markers would be lost
        assert freekiki_session is not None and freekiki_api is not None
        try:
            folder = freekiki_api.resolve_detect_predictions(folder, video_path)
        except ValueError as exc:
            return f"FreeKiki run not loaded: {exc}"
        readme = (folder / "README.txt").read_text(encoding="utf-8").splitlines()
        model = next((line[7:] for line in readme if line.startswith("model: ")), "")
        ws = freekiki_api.workspace_for_model_file(model) if model else None
        if ws is not None:
            freekiki_options = {**(freekiki_options or {}), "workspace": str(ws)}
        saved = freekiki_api.find_review_session(
            video_path, folder, (freekiki_options or {}).get("workspace")
        )
        if saved:
            return _resume_freekiki(saved)
        freekiki_session["prediction_source"] = str(folder.resolve())
        kp_conf = float(freekiki_api.load_settings(ws)["detect"]["kp_conf"]) if ws else 0.5
        n = freekiki_api.load_raw_review_predictions(freekiki_session, folder, kp_conf=kp_conf)
        _coordinates_from_session()
        freekiki_api.save_review_session(freekiki_session)
        return _enter_correction_mode(n)

    def _enter_correction_mode(n: int) -> str:
        """INSERT + Mark mode on the first missing point; returns the how-to line."""
        nonlocal selected_marker_idx, sequential_mode, one_line_mode, frame_count, paused
        cursor = freekiki_session.get("cursor", {}).copy()
        if cursor:
            frame_count = max(0, min(total_frames - 1, int(cursor.get("frame", 0))))
            paused = True
        if editor_mode != "insert":
            _toggle_editor_mode()
        sequential_mode = one_line_mode = False
        suspects = _review_hints()["suspects"]
        selected_marker_idx = (
            max(0, min(48, int(cursor.get("point", 0))))
            if cursor
            else (suspects[0] if suspects else 0)
        )
        return (
            f"FreeKiki run: {n} frames drafted. Left-click place · right-click pick · "
            "Del/Del Range not visible · F10 ghost · F3 frame OK · F9 save dataset"
        )

    def _freekiki_load() -> str:
        """Tpl -> L FreeKiki Load: pick a freekiki run (or batch) folder, open its video to correct."""
        nonlocal switch_to_video, switch_freekiki_run, running
        try:
            from . import freekiki as fk
        except ImportError:
            import freekiki as fk  # ty: ignore[unresolved-import]

        start = os.path.dirname(video_path) if video_path else os.path.expanduser("~")
        if sys.platform == "linux":
            pick = show_file_browser(
                start,
                title="FreeKiki Load: open the run (or batch) folder, then Enter = use this folder",
                extensions=[".csv", ".txt"],
                select_dir=True,
            )
        else:
            pick = None
            try:
                from tkinter import Tk, filedialog

                root = Tk()
                root.withdraw()
                root.attributes("-topmost", True)
                pick = filedialog.askdirectory(
                    title="FreeKiki run or batch folder", initialdir=start
                )
                root.destroy()
            except Exception:
                pass
        if not pick:
            return "FreeKiki Load cancelled"
        try:
            runs = fk.detect_runs(pick)
        except (OSError, ValueError) as exc:
            return f"FreeKiki Load: {exc}"
        if not runs:
            # Parent of *_3d_* (or a 3D folder): resolve the detect run under work/
            try:
                if video_path:
                    run = fk.resolve_detect_predictions(pick, video_path)
                    runs = [(run, Path(video_path).resolve())]
                else:
                    run = fk.resolve_detect_predictions(pick)
                    runs = [(run, fk.run_video(run))]
            except (OSError, ValueError):
                return "Not a freekiki detect folder (no README.txt from detect)"
        run, video = runs[0]
        if len(runs) > 1:
            menu = "  ".join(f"{i}) {v.name}" for i, (_, v) in enumerate(runs, 1))
            answer = show_input_dialog(f"Which video? {menu}", "1")
            if not answer or not answer.strip().isdecimal():
                return "FreeKiki Load cancelled"
            k = int(answer.strip())
            if not 1 <= k <= len(runs):
                return f"Choose 1..{len(runs)}"
            run, video = runs[k - 1]
        print(
            f">> vaila/getpixelvideo: uv run --no-sync vaila/getpixelvideo.py --freekiki-run {shlex.quote(str(run))}"
        )
        if video_path and Path(video_path).resolve() == video:
            try:
                return _load_freekiki_run(run)
            except (OSError, ValueError, KeyError) as exc:
                return f"FreeKiki run not loaded: {exc}"
        if freekiki_session is not None:
            _review_sync_all()
            freekiki_api.save_review_session(freekiki_session)
        switch_to_video, switch_freekiki_run, running = str(video), str(run), False
        return f"Opening {video.name} for correction..."

    def _kick_ball_to_p0() -> int:
        """Copy the ball track of the kick run into marker p0 (a frame that already has a p0
        keeps it, so a click or an AI Track result is never overwritten). Returns how many."""
        nonlocal selected_marker_idx
        run = kick_run_data
        n_ball = 0
        if run is None or not isinstance(coordinates, dict) or not run.ball_uv:
            return 0
        for fi, (u, v) in run.ball_uv.items():
            if not 0 <= int(fi) < total_frames:
                continue
            row = coordinates.setdefault(int(fi), [])
            if not row:
                row.append((float(u), float(v)))
            elif row[0] is None or row[0][0] is None or row[0][1] is None:
                row[0] = (float(u), float(v))
            else:
                continue  # a p0 already clicked / loaded: never overwritten
            n_ball += 1
        selected_marker_idx = 0
        _refresh_restore_snapshot()
        return n_ball

    def _session_has_calibration() -> bool:
        session = quickmeasure_session
        return session is not None and (
            session.calibration is not None or bool(session.calibrations_by_frame)
        )

    def _install_frames_calibration(path, *, origin: str, force: bool = False) -> str | None:
        """Install a per-frame calibration file (``*_frames.dlt3d`` camera3d, or ``.dlt2d``).

        Without ``force`` nothing is replaced when the session already has a calibration.
        Returns the status text (also printed, with the command that repeats it) or ``None``
        when nothing was installed.
        """
        if not force and _session_has_calibration():
            return None
        path = Path(path)
        try:
            loaded = quickmeasure.load_frames_calibration(path, total_frames=total_frames)
        except quickmeasure.QuickMeasureError as exc:
            print(f"Warning: per-frame calibration not loaded ({path}): {exc}")
            return f"Calib frames not loaded: {exc}"
        session = _ensure_quickmeasure_session()
        session.calibration = None
        session.calibrations_by_frame.clear()
        calibs = loaded if isinstance(loaded, list) else [loaded]
        if len(calibs) == 1:
            session.set_calibration(calibs[0])  # one fixed row / the camera3d track: the default
        else:
            for index, frame_calib in enumerate(calibs):
                session.set_calibration(frame_calib, frame=index)
        session.calibration_skipped = False
        sources = quickmeasure.read_frame_sources(path)
        frames_calib.update(path=str(path), kind=calibs[0].kind, origin=origin, sources=sources)
        counts: dict[str, int] = {}
        for src in sources.values():
            counts[src] = counts.get(src, 0) + 1
        detail = ", ".join(f"{n} {k}" for k, n in sorted(counts.items()))
        n_cal = len(calibs) if len(calibs) > 1 else total_frames
        print(
            f">> vaila/getpixelvideo: per-frame calibration installed ({origin}): {path} -> "
            f"{calibs[0].kind} for {n_cal} frames{f' ({detail})' if detail else ''}"
        )
        import builtins

        builtins.print(
            ">> uv run --no-sync vaila/getpixelvideo.py "
            f"-f {shlex.quote(str(video_path))} --calib-frames {shlex.quote(str(path))}"
        )
        n_approx = counts.get(quickmeasure.FRAMES_CAMERA_SOURCES_APPROX, 0)
        return (
            f"Calibrated frame by frame ({calibs[0].kind}, {origin}): {path.name}"
            f"{f' - {n_approx} approx. frames' if n_approx else ''}. MEASURE (Q): keys 1-6 in metres"
        )

    def _auto_install_frames_calibration(path, origin: str) -> str | None:
        """Install ``path`` only when the session has no calibration yet (auto-load rules)."""
        if path is None:
            return None
        return _install_frames_calibration(path, origin=origin)

    def _frames_calib_hud(frame: int) -> tuple[str, bool]:
        """``(text, warning)`` of the per-frame calibration HUD for ``frame``.

        Calibrated frames show the file; frames whose camera is ``approximate`` show a warning
        (EN/PT from the Help language). Other sources (dlt3d, solved, tracked) need none.
        """
        lang = HELP_STATE["lang"]
        source = frames_calib["sources"].get(int(frame))
        warn = quickmeasure.approximate_frame_warning(source, lang)
        if warn:
            return warn, True
        if not frames_calib["path"]:
            return "", False
        pt = str(lang).lower().startswith("pt")
        label = "Calibrado por quadro" if pt else "Calibrated per frame"
        name = Path(frames_calib["path"]).name
        extra = f" | camera {source}" if source else ""
        return f"{label}: {name}{extra}", False

    def _install_run_camera(run) -> None:
        """The camera of every frame of the kick run becomes the default calibration (``camera3d``)
        of the Quick Measure session, replacing any other calibration (a loaded DLT, clicks)."""
        session = _ensure_quickmeasure_session()
        session.calibration = None
        session.calibrations_by_frame.clear()
        calib = quickmeasure.QuickMeasureCalibration.from_camera_track(
            run.cameras, source=str(run.run_dir)
        )
        session.set_calibration(calib)  # the video default: no frame=, source_frame stays None
        session.calibration_skipped = False
        frames_calib.update(
            path=None,
            kind="camera3d",
            origin="kick run",
            sources={int(f): fc.source for f, fc in run.cameras.frames.items()},
        )

    def _load_kick_run(folder) -> str:
        """Kick Measure: open a kick_analysis folder on this video, ready to measure in metres.

        One ``camera3d`` calibration (the camera of every frame) becomes the default of the
        Quick Measure session. Nothing else is drawn but the pitch lines (to check the
        calibration): the Kick panel on the right turns on the boxes, the 2D pose and the ball,
        picks the metrics and exports; the ball is copied into marker p0 only when asked.
        """
        nonlocal kick_run_data, kick_panel_obj, kick_pose_by_frame, kick_pose_conns
        nonlocal kick_people_info
        folder = Path(folder)
        try:
            camera, cam_note = kick_run_pick_camera(folder, video_path)
            run = kick_measure.load_kick_measure_run(folder, camera=camera)
        except (OSError, ValueError, KeyError) as exc:
            return f"Kick run not loaded: {exc}"
        _install_run_camera(run)
        kick_run_data = run
        # Where the cameras come from: the per-frame file of the SAM 3 folder when there is one.
        cam_origin = "built from the FreeKiki DLT3D + raw keypoints"
        finder = getattr(kick_measure, "find_frame_calibration", None)
        if finder is not None:
            try:
                found = finder(run.run_dir / "work" / run.stem, run.stem)
            except (OSError, ValueError):
                found = None
            if found:
                cam_origin = f"per-frame file {Path(found).name}"
        poses = kick_measure.load_pose_2d(run)
        by_frame: dict[int, dict[int, Any]] = {}
        for (fi, pid), arr in poses.items():
            by_frame.setdefault(int(fi), {})[int(pid)] = arr
        kick_pose_by_frame = by_frame
        kick_pose_conns = kick_measure.pose_connections()
        kick_people_info = kick_measure.load_people_info(run)
        counts = run.cameras.counts()
        kick_panel_obj = kick_panel.KickPanel(
            [
                kick_panel.PanelPerson(
                    id=info.id,
                    role=info.role,
                    team=info.team,
                    first=info.first_frame,
                    last=info.last_frame,
                    n=info.n_frames,
                    has_pose=info.has_pose_2d or info.has_pose_3d,
                )
                for info in kick_people_info.values()
            ],
            counts,
            run.n_frames,
            lang=HELP_STATE["lang"],
            has_pose=bool(poses),
            has_ball=bool(run.ball_uv),
            ball_frames=len(run.ball_uv),
        )
        kick_panel_obj.speed_unit = speed_display_unit  # the panel starts in the toolbar's state
        kick_metric_cache.clear()
        kick_eff_cache.update(sig=None, run=None, metrics_sig=None, ball=None)
        kick_field_cache.update(frame=None, segments=[])
        n_approx = counts.get(kick_measure.SOURCE_APPROX, 0)
        print(
            f">> vaila/getpixelvideo: Kick run loaded: {run.run_dir.name} ({camera} camera), "
            f"calibration camera3d installed for {run.cameras.n_frames} frames {counts} "
            f"({cam_origin}), "
            f"ball track {len(run.ball_uv)} frames ({run.ball_source or 'none'}), "
            f"{run.n_people()} people ids, 2D pose {len({p for _f, p in poses})} ids"
        )
        for warning in run.warnings:
            print(f"Warning: Kick run: {warning}")
        # Same command line again: copy it to repeat this session from a terminal.
        import builtins

        builtins.print(
            ">> uv run --no-sync vaila/getpixelvideo.py "
            f"--kick-run {shlex.quote(str(run.run_dir))} -f {shlex.quote(str(video_path))}"
        )
        text = (
            f"Kick run ({camera}): camera3d for {run.cameras.n_frames} frames"
            f"{f', {n_approx} approx.' if n_approx else ''} ({cam_origin}). Check that the pitch "
            "lines sit on the grass, then follow the Kick panel on the right (2 Layers, 3 Metrics, "
            "4 Export)"
        )
        if cam_note:
            text = f"{cam_note} | {text}"
        return text

    def _kick_load() -> str:
        """Tpl -> K Kick Measure: pick a kick_analysis folder and measure on its camera video."""
        nonlocal switch_to_video, switch_kick_run, running
        start = os.path.dirname(video_path) if video_path else os.path.expanduser("~")
        if sys.platform == "linux":
            pick = show_file_browser(
                start,
                title="Kick Measure: open the kick_analysis folder, then Enter = use this folder",
                extensions=[".csv", ".txt"],
                select_dir=True,
            )
        else:
            pick = None
            try:
                from tkinter import Tk, filedialog

                root = Tk()
                root.withdraw()
                root.attributes("-topmost", True)
                pick = filedialog.askdirectory(title="kick_analysis folder", initialdir=start)
                root.destroy()
            except Exception:
                pass
        if not pick:
            return "Kick Measure Load cancelled"
        try:
            camera, cam_note = kick_run_pick_camera(pick, video_path)
            video = kick_run_video(pick, camera)
        except (OSError, ValueError, KeyError) as exc:
            return f"Kick Measure Load: {exc}"
        if not cam_note:
            return _load_kick_run(pick)
        if freekiki_session is not None:
            _review_sync_all()
            freekiki_api.save_review_session(freekiki_session)
        switch_to_video, switch_kick_run, running = str(video), str(pick), False
        return f"Opening {video.name} to measure the kick..."

    def _kick_run_now() -> kick_measure.KickMeasureRun | None:
        """The kick run with the ball as the user left it: a p0 marker that differs from the run
        ball track (a click on the video, AI Track, the ball -> p0 copy edited) replaces that frame
        of ``ball_uv`` and the frame goes into ``ball_hand`` (it wins over ``ball_3d.csv``). The
        result is cached by the moved markers, so it is cheap to ask for every frame."""
        run = kick_run_data
        if run is None or not isinstance(coordinates, dict):
            return run
        moved: dict[int, tuple[float, float]] = {}
        for fi, row in coordinates.items():
            if not row or row[0] is None or row[0][0] is None or row[0][1] is None:
                continue
            fi = int(fi)
            if not 0 <= fi < run.n_frames:
                continue
            u, v = float(row[0][0]), float(row[0][1])
            base = run.ball_uv.get(fi)
            if base is None or abs(base[0] - u) > 0.5 or abs(base[1] - v) > 0.5:
                moved[fi] = (u, v)
        sig = (id(run), tuple(sorted(moved.items())))
        if kick_eff_cache["sig"] == sig and kick_eff_cache["run"] is not None:
            return kick_eff_cache["run"]
        eff = (
            dataclasses.replace(
                run, ball_uv={**run.ball_uv, **moved}, ball_hand=tuple(sorted(moved))
            )
            if moved
            else run
        )
        kick_eff_cache.update(sig=sig, run=eff, ball=None)
        return eff

    def _kick_ball_field(frame: int) -> tuple[tuple[float, float] | None, str]:
        """``((x, y) m or None, source)`` of the ball on the pitch in ``frame`` (one source per
        frame: ``ball_3d`` / ``projected_uv`` / ``hand``)."""
        run = _kick_run_now()
        if run is None:
            return None, ""
        if kick_eff_cache["ball"] is None:
            kick_eff_cache["ball"] = kick_measure.ball_field_track(run)
        xy, src = kick_eff_cache["ball"]
        f = int(frame)
        if not 0 <= f < len(xy) or not np.isfinite(xy[f]).all():
            return None, ""
        return (float(xy[f, 0]), float(xy[f, 1])), str(src[f])

    def _kick_update_metrics() -> None:
        """(Re)compute the series of the metrics the panel lists (cached by request key); a
        request that cannot be computed is dropped and the reason goes to ``panel.message``.
        A change of the ball markers (p0) recomputes them all."""
        run, panel = _kick_run_now(), kick_panel_obj
        if run is None or panel is None:
            return
        if kick_eff_cache["metrics_sig"] != kick_eff_cache["sig"]:
            kick_metric_cache.clear()
            kick_eff_cache["metrics_sig"] = kick_eff_cache["sig"]
        keys = {req.key() for req in panel.metrics}
        for key in [k for k in kick_metric_cache if k not in keys]:
            del kick_metric_cache[key]
        for req in list(panel.metrics):
            key = req.key()
            if key in kick_metric_cache:
                continue
            try:
                series = kick_measure.metric_series(
                    run, req.kind, req.person, other=req.other, point=req.point or "pelvis"
                )
            except (ValueError, KeyError, OSError) as exc:
                panel.remove_metric(key)
                panel.message = str(exc)
                continue
            kick_metric_cache[key] = (series, series.summary())

    def _kick_metric_texts(frame: int) -> tuple[dict[str, str], list[tuple[int, str]]]:
        """``({key: "now 11.23 km/h · max 12.64"}, [(person, "label: 11.23 km/h")])`` of ``frame``."""
        panel = kick_panel_obj
        if panel is None:
            return {}, []
        unit = (
            panel.speed_unit
            if panel.speed_unit in quickmeasure.SPEED_UNIT_CYCLE
            else speed_display_unit
        )
        now_word, max_word = ("agora", "máx") if panel.lang == "pt" else ("now", "max")
        panel_text: dict[str, str] = {}
        on_video: list[tuple[int, str]] = []
        for req in panel.metrics:
            entry = kick_metric_cache.get(req.key())
            if entry is None:
                continue
            series, summary = entry
            value = series.at(frame)
            if series.values_y is not None:  # position: "(x, y) m", no maximum
                y = float(series.values_y[frame]) if 0 <= frame < len(series.values_y) else math.nan
                now = (
                    f"({value:.1f}, {y:.1f}) m"
                    if math.isfinite(value) and math.isfinite(y)
                    else "—"
                )
                panel_text[req.key()] = f"{now_word} {now}"
            elif series.unit == "m/s":
                digits = 1 if unit == "both" else 2  # two units on one line: 1 decimal each
                now = (
                    quickmeasure.format_speed(float(value), unit=unit, digits=digits)
                    if math.isfinite(value)
                    else "—"
                )
                top = summary.get("max", math.nan)
                if isinstance(top, float) and math.isfinite(top):
                    if unit == "both":  # the "now" part names the units: keep the line short
                        peak = f"{top:.1f} ({top * quickmeasure.MPS_TO_KMH:.1f})"
                    else:
                        peak = quickmeasure.format_speed(float(top), unit=unit, digits=2)
                else:
                    peak = "—"
                panel_text[req.key()] = f"{now_word} {now} · {max_word} {peak}"
            else:
                now = f"{value:.2f} {series.unit}" if math.isfinite(value) else "—"
                top = summary.get("max", math.nan)
                peak = f"{top:.2f}" if isinstance(top, float) and math.isfinite(top) else "—"
                panel_text[req.key()] = f"{now_word} {now} · {max_word} {peak}"
            on_video.append((req.person, f"{panel.metric_label(req)}: {now}"))
        return panel_text, on_video

    def _kick_pick_threed(run) -> Path | None:
        """Ask for the ``<stem>_3d_*`` folder with the 3D poses of this run (None = cancelled or
        a folder with no ``poses_3d_on_field.csv`` / ``ball_3d.csv``)."""
        start = str(run.video.parent)
        title = "Kick Measure: pick the *_3d_* folder with poses_3d_on_field.csv"
        pick = None
        if sys.platform == "linux":
            pick = show_file_browser(start, title=title, extensions=[".csv"], select_dir=True)
        else:
            try:
                from tkinter import Tk, filedialog

                root = Tk()
                root.withdraw()
                root.attributes("-topmost", True)
                pick = filedialog.askdirectory(title=title, initialdir=start)
                root.destroy()
            except Exception:
                pick = None
        if not pick:
            return None
        folder = Path(pick)
        if (folder / "poses_3d_on_field.csv").is_file() or (folder / "ball_3d.csv").is_file():
            return folder
        return None

    def _kick_export(what: str) -> str:
        """Write the scene (mkvis3d C3D, Blender BVH + script, metrics) of the ticked people
        into ``<run>/processed_kickmeasure_<stamp>/`` and print the CLI line that repeats it."""
        nonlocal kick_run_data
        run, panel = _kick_run_now(), kick_panel_obj
        if run is None or panel is None:
            return ""
        people = sorted(pid for pid in panel.selected if pid != kick_measure.BALL_ID)
        if not people:  # nobody ticked: everybody with a 3D pose (the CLI default as well)
            people = [pid for pid, info in kick_people_info.items() if info.has_pose_3d]
        do_mkvis3d = what in ("mkvis3d", "all")
        do_blender = what in ("blender", "all")
        metrics = list(panel.metrics) if what in ("metrics", "all") else []
        if what == "metrics" and not metrics:
            panel.message = "Add a metric in step 3 first"
            return ""
        out_dir = run.run_dir / f"processed_kickmeasure_{datetime.now():%Y%m%d_%H%M%S}"
        try:
            try:
                written = kick_measure.export_scene(
                    run, out_dir, people, metrics=metrics, mkvis3d=do_mkvis3d, blender=do_blender
                )
            except ValueError as exc:
                if "no 3D stage" not in str(exc):
                    raise
                # The run has no 3D folder of its own (the pipeline stopped before that stage):
                # let the user pick the <stem>_3d_* folder that holds poses_3d_on_field.csv.
                picked = _kick_pick_threed(run)
                if picked is None:
                    raise
                base_run = kick_run_data
                assert base_run is not None
                kick_run_data = dataclasses.replace(base_run, threed=picked)
                run = _kick_run_now()
                assert run is not None
                kick_people_info.clear()
                kick_people_info.update(kick_measure.load_people_info(run))
                kick_metric_cache.clear()
                _kick_update_metrics()
                people = people or [
                    pid for pid, info in kick_people_info.items() if info.has_pose_3d
                ]
                written = kick_measure.export_scene(
                    run, out_dir, people, metrics=metrics, mkvis3d=do_mkvis3d, blender=do_blender
                )
        except (ValueError, OSError, KeyError) as exc:
            panel.message = f"Export failed: {exc}"
            return ""
        panel.last_export = str(out_dir)
        panel.message = ""
        cmd = ["uv", "run", "--no-sync", "python", "-m", "vaila.kick_measure"]
        cmd += ["--run", str(run.run_dir)]
        if run.camera_name != "reference":
            cmd += ["--camera", run.camera_name]
        cmd += ["--export-scene", str(out_dir)]
        if people and any(pid != kick_measure.BALL_ID for pid in panel.selected):
            cmd += ["--people", ",".join(str(pid) for pid in people)]
        for req in metrics:
            spec = f"{req.kind}:{req.person}"
            if req.other is not None:
                spec += f":{req.other}"
            elif req.point and req.kind in ("height_kpt", "kpt_speed"):
                spec += f":{req.point}"
            cmd += ["--metric", spec]
        if not do_blender:
            cmd.append("--no-blender")
        if not do_mkvis3d:
            cmd.append("--no-mkvis3d")
        import builtins

        for key, path in written.items():
            builtins.print(f">> vaila/getpixelvideo: Kick export {key}: {path}")
        builtins.print(">> " + shlex.join(cmd))
        return f"Exported {len(written)} files to {out_dir}"

    def _kick_open(what: str) -> str:
        """Open the last export in mkvis3d or in Blender (a separate process, never blocks)."""
        panel = kick_panel_obj
        if panel is None:
            return ""
        import builtins

        last = Path(panel.last_export) if panel.last_export else None
        if what == "mkvis3d":
            c3d = last / "kick_scene.c3d" if last else None
            if c3d is None or not c3d.is_file():
                panel.message = "Export for mkvis3d first (step 4)"
                return ""
            argv = kick_measure.mkvis3d_argv(c3d)
            if argv is None:
                panel.message = "mkvis3d not found: set VAILA_MKVIS3D=/path/to/mkvis3d.py"
                return ""
            try:
                subprocess.Popen(argv, start_new_session=True)
            except OSError as exc:
                panel.message = f"mkvis3d not started: {exc}"
                return ""
            builtins.print(">> " + shlex.join(argv))
            return "mkvis3d opened with kick_scene.c3d"
        script = last / "blender" / "kick_scene_blender.py" if last else None
        if script is None or not script.is_file():
            panel.message = "Export for Blender first (step 4)"
            return ""
        try:
            from . import blender_viz
        except ImportError:
            import blender_viz  # ty: ignore[unresolved-import]
        exe = blender_viz.find_blender_executable(gui=False)
        if exe is None:
            panel.message = "Blender not found: install it or set VAILA_BLENDER=/path/to/blender"
            return ""
        try:
            blender_viz.launch_blender(script, exe)
        except OSError as exc:
            panel.message = f"Blender not started: {exc}"
            return ""
        return "Blender opened with kick_scene_blender.py"

    def _kick_ball_track_to_plane() -> str:
        """Step 3 button: the ball track (marker p0 where it was edited) goes into the line plane
        of mode 8, so s, z, speed and acceleration come without one click per frame."""
        run = kick_run_data
        if run is None or not run.ball_uv:
            return "Ball track: this run has no ball track"
        if not measure_mode:
            _toggle_measure_mode()
        session = _ensure_quickmeasure_session()
        session.fps = fps
        track = {int(f): (float(u), float(v)) for f, (u, v) in run.ball_uv.items()}
        if isinstance(coordinates, dict):  # p0 (ball -> p0, then edited / AI Track) wins
            for fi, row in coordinates.items():
                if row and row[0] is not None and row[0][0] is not None and row[0][1] is not None:
                    track[int(fi)] = (float(row[0][0]), float(row[0][1]))
        try:
            counts = session.add_track_to_plane(track)
        except quickmeasure.QuickMeasureError as exc:
            if "line on the grass" in str(exc):
                try:
                    session.set_live_mode("8")
                except quickmeasure.QuickMeasureError as exc2:
                    return f"Ball track: {exc2}"
                return (
                    "Ball track: mark the kick line first - 2 clicks on the grass (kick point, "
                    "arrival point) in one frame, then press this button again"
                )
            return f"Ball track: {exc}"
        extra = []
        if counts["approximate"]:
            extra.append(f"{counts['approximate']} on an approx. camera left out")
        if counts["no_plane"] or counts["no_camera"]:
            extra.append(f"{counts['no_plane'] + counts['no_camera']} off the plane/camera")
        text = f"Ball track in the line plane: {counts['added']} frames"
        try:
            series = session.lineplane_series()
            top = float(series["speed"].max())
            if math.isfinite(top):
                text += f", max {quickmeasure.format_speed(top, unit=speed_display_unit, digits=1)}"
        except quickmeasure.QuickMeasureError:
            pass
        text += f" ({'; '.join(extra)})" if extra else ""
        return text + ". Mode 8 HUD shows s, z, v, a; save with the measure menu"

    def _kick_load_calib() -> str:
        """Step 1 button: a ``.dlt2d`` / ``.dlt3d`` (fixed camera or one row per frame) replaces
        the run camera for the free measures (keys 1-6, and 7/8 with a DLT3D)."""
        panel = kick_panel_obj
        if panel is None:
            return ""
        start = os.path.dirname(video_path) if video_path else os.path.expanduser("~")
        title = "Load a .dlt2d / .dlt3d file for free measures"
        pick = None
        if sys.platform == "linux":
            pick = show_file_browser(start, title=title, extensions=[".dlt2d", ".dlt3d", ".csv"])
        else:
            try:
                from tkinter import Tk, filedialog

                root = Tk()
                root.withdraw()
                root.attributes("-topmost", True)
                pick = filedialog.askopenfilename(
                    title=title,
                    initialdir=start,
                    filetypes=[("DLT2D / DLT3D", "*.dlt2d *.dlt3d"), ("CSV", "*.csv")],
                )
                root.destroy()
            except Exception:
                pick = None
        if not pick:
            return "Load DLT cancelled"
        text = _install_frames_calibration(pick, origin="Kick panel", force=True)
        if text is None or frames_calib.get("path") != str(Path(pick)):
            return text or "DLT not loaded"
        panel.calib_file = str(pick)
        return text

    def _kick_restore_calib() -> str:
        """Step 1 button: back to the camera of the kick run after a loaded DLT."""
        run, panel = kick_run_data, kick_panel_obj
        if run is None or panel is None:
            return ""
        _install_run_camera(run)
        panel.calib_file = ""
        return "Calibration: back to the camera of the kick run"

    def _cycle_speed_unit() -> str:
        """Spd button: m/s and km/h together -> m/s -> km/h -> together; the Kick panel follows."""
        nonlocal speed_display_unit
        import builtins

        speed_display_unit = quickmeasure.next_speed_unit(speed_display_unit)
        if kick_panel_obj is not None:
            kick_panel_obj.speed_unit = speed_display_unit
        builtins.print(f">> vaila/getpixelvideo: speed unit -> {speed_display_unit}")
        return f"Speed unit: {_SPEED_UNIT_WORDS[speed_display_unit]}"

    def _kick_panel_action(action: tuple[str, ...]) -> str:
        """React to what ``KickPanel.handle_click`` returned; the text is the status message."""
        nonlocal speed_display_unit
        kind = action[0]
        panel = kick_panel_obj
        if panel is None:
            return ""
        if kind == "measure":
            if not measure_mode:
                _toggle_measure_mode()
            session = _ensure_quickmeasure_session()
            session.fps = fps
            try:
                return session.set_live_mode(action[1]) + " (Q = leave the measure)"
            except quickmeasure.QuickMeasureError as exc:
                return f"Measure: {exc}"
        if kind == "ball_track_plane":
            return _kick_ball_track_to_plane()
        if kind == "load_calib":
            return _kick_load_calib()
        if kind == "restore_calib":
            return _kick_restore_calib()
        if kind == "ball_to_p0":
            n = _kick_ball_to_p0()
            if n:
                return f"Ball track copied into marker p0 in {n} frames (AI Track / edit it now)"
            return "Ball -> p0: nothing to copy (no ball track, or p0 already filled)"
        if kind == "metrics":
            _kick_update_metrics()
            return ""
        if kind == "speed_unit":
            if panel.speed_unit in quickmeasure.SPEED_UNIT_CYCLE:
                speed_display_unit = panel.speed_unit
            else:
                speed_display_unit = panel.speed_unit = "both"
            return f"Speed unit: {_SPEED_UNIT_WORDS[speed_display_unit]}"
        if kind == "export":
            return _kick_export(action[1])
        if kind == "open":
            return _kick_open(action[1])
        return ""  # consumed / layers / selection: the panel state is read when drawing

    def _measure_view_rect() -> tuple[int, int, int, int]:
        """Where the video image shows: not the black bars, not under the open Kick panel.

        Quick Measure clips the lines anchored on the pitch to it and puts the edge marker of a
        spot that left the image on its border.
        """
        view = pygame.Rect(
            int(pad_x - crop_x),
            int(pad_y - crop_y),
            int(original_width * zoom_level),
            int(original_height * zoom_level),
        ).clip(pygame.Rect(0, 0, window_width, window_height))
        panel = kick_panel_obj
        panel_rect = getattr(panel, "_rect", None) if kick_run_data is not None else None
        if (
            panel is not None
            and panel.is_open
            and panel_rect is not None
            and view.left < panel_rect.left < view.right
        ):
            view.width = panel_rect.left - view.left
        return view.x, view.y, view.w, view.h

    def _draw_kick_layers() -> None:
        """Kick run on the video: only the layers the panel switched on (pitch lines first)."""
        run, panel = kick_run_data, kick_panel_obj
        if run is None or panel is None:
            return
        frame = frame_count
        geo = {"crop_x": crop_x, "crop_y": crop_y, "pad_x": pad_x, "pad_y": pad_y}
        if panel.layers.get("field"):
            if kick_field_cache["frame"] != frame:
                kick_field_cache.update(
                    frame=frame, segments=kick_measure.field_segments_px(run, frame)
                )
            draw_kick_field(
                screen,
                kick_field_cache["segments"],
                KICK_FIELD_COLOURS.get(run.cameras.source(frame), (255, 255, 255)),
                zoom_level,
                clip=pygame.Rect(  # the image itself, not the black bars around it
                    int(pad_x - crop_x),
                    int(pad_y - crop_y),
                    int(original_width * zoom_level),
                    int(original_height * zoom_level),
                ).clip(pygame.Rect(0, 0, window_width, window_height)),
                **geo,
            )
        if panel.layers.get("boxes"):
            draw_kick_people(
                screen,
                run,
                frame,
                zoom_level,
                geo["crop_x"],
                geo["crop_y"],
                font,
                pad_x=pad_x,
                pad_y=pad_y,
                visible=panel.person_visible,
                selected=panel.selected,
                labels=bool(panel.layers.get("labels")),
            )
        if panel.layers.get("pose"):
            for pid, pose in kick_pose_by_frame.get(frame, {}).items():
                if panel.person_visible(pid):
                    draw_kick_pose(
                        screen,
                        pose,
                        kick_pose_conns,
                        KICK_PERSON_COLORS[pid % len(KICK_PERSON_COLORS)],
                        zoom_level,
                        width=3 if pid in panel.selected else 2,
                        **geo,
                    )
        ball_run = _kick_run_now() or run  # the ball as the user left it (p0 markers)
        ball_on = kick_measure.BALL_ID in panel.selected
        if (panel.layers.get("ball") or ball_on) and frame in ball_run.ball_uv:
            bu, bv = ball_run.ball_uv[frame]
            centre = (
                int(bu * zoom_level - crop_x + pad_x),
                int(bv * zoom_level - crop_y + pad_y),
            )
            xy_m, src_m = _kick_ball_field(frame)
            draw_kick_ball(
                screen,
                centre,
                zoom_level,
                font,
                selected=ball_on,
                active=panel.active_person == kick_measure.BALL_ID,
                caption=kick_ball_caption(xy_m, src_m, panel.lang),
            )
        _texts, on_video = _kick_metric_texts(frame)
        if on_video:
            draw_kick_metric_texts(
                screen,
                ball_run,
                frame,
                on_video,
                zoom_level,
                geo["crop_x"],
                geo["crop_y"],
                font,
                pad_x=pad_x,
                pad_y=pad_y,
                labels=bool(panel.layers.get("boxes") and panel.layers.get("labels")),
            )

    def _draw_kick_panel() -> None:
        """The Kick panel docked on the right of the video, over it."""
        run, panel = kick_run_data, kick_panel_obj
        if run is None or panel is None:
            return
        panel.lang = "pt" if HELP_STATE["lang"] == "pt" else "en"
        if "panel" not in kick_panel_fonts:
            kick_panel_fonts["panel"] = pygame.font.SysFont("verdana,arial,helvetica", 12)
        _kick_update_metrics()  # recomputes when the ball markers (p0) changed
        texts, _on_video = _kick_metric_texts(frame_count)
        rect = panel.panel_rect(window_width, window_height)
        if panel.is_open:  # the panel paints a translucent veil: opaque below it, so boxes and
            pygame.draw.rect(screen, (16, 20, 26), rect)  # labels of the video never show through
        panel.draw(
            screen,
            rect,
            kick_panel_fonts["panel"],
            frame=frame_count,
            frame_source=run.cameras.source(frame_count),
            metric_text=texts,
        )

    kick_hud_cache: dict = {"key": None, "series": None}

    def _kick_series_hud(frame: int) -> str:
        """Mode 8: s, z, v, a of the ball of the current frame (blank in any other mode)."""
        session = quickmeasure_session
        if session is None or session.active_mode != "lineplane" or not session.plane_ready:
            return ""
        key = (len(session.results), session.fps)
        if kick_hud_cache["key"] != key:
            try:
                series = session.lineplane_series()
            except quickmeasure.QuickMeasureError:
                series = None
            kick_hud_cache.update(key=key, series=series)
        series = kick_hud_cache["series"]
        if series is None:
            return "Line plane: click the ball in 2 frames for s, z, v, a"
        row = series[series["frame"] == frame]
        if row.empty:
            return f"Line plane: frame {frame} is outside the clicked frames"
        r = row.iloc[0]
        unit = (
            kick_panel_obj.speed_unit
            if kick_panel_obj is not None
            and kick_panel_obj.speed_unit in quickmeasure.SPEED_UNIT_CYCLE
            else speed_display_unit
        )
        text = (
            f"Frame {frame}: s {r['s']:.2f} m  z {r['z']:.2f} m  "
            f"v {quickmeasure.format_speed(float(r['speed']), unit=unit, digits=1)}  "
            f"a {quickmeasure.format_accel(float(r['accel']), unit=unit, digits=1)}"
        )
        return text if bool(r["clicked"]) else text + " (interpolated)"

    review_hints_memo: dict = {"key": None, "hints": None}
    # Discarded review frames (X) are hidden from navigation; Shift+X shows them again.
    review_nav: dict = {"show_discarded": False, "last_frame": frame_count}

    def _is_discarded(fi: int) -> bool:
        if freekiki_session is None:
            return False
        return freekiki_session["frames"].get(str(fi), {}).get("state") == "DISCARDED"

    def _skip_discarded(prev: int, cur: int) -> int:
        """First non-discarded frame from ``cur`` in the direction of travel."""
        if review_nav["show_discarded"] or not _is_discarded(cur):
            return cur
        for step in ((1 if cur >= prev else -1), (-1 if cur >= prev else 1)):
            fi = cur
            while 0 <= fi < total_frames and _is_discarded(fi):
                fi += step
            if 0 <= fi < total_frames:
                return fi
        return cur  # every frame is discarded

    def _review_hints() -> dict:
        """Ghosts + completeness of the current frame, recomputed when its markers change."""
        empty = {"status": "", "suspects": [], "suggestions": []}
        if freekiki_session is None or not isinstance(coordinates, dict):
            return empty
        key = (
            frame_count,
            tuple(coordinates.get(frame_count, [])),
            frozenset(deleted_positions.get(frame_count, ())),
        )
        if review_hints_memo["key"] != key:
            try:
                _review_sync(frame_count)
                hints = freekiki_api.review_suggestions(freekiki_session, frame_count)
            except (ValueError, OSError) as exc:
                print(f"Warning: FreeKiki hints failed for frame {frame_count}: {exc}")
                hints = empty
            review_hints_memo.update(key=key, hints=hints)
        return review_hints_memo["hints"]

    def _review_point_status(row: dict | None, index: int) -> str:
        if row is None:
            return "absent"
        if index in row.get("hidden", []):
            return "hidden"
        source = row["point_sources"][index]
        if source in ("predicted", "manual") and row["state"] in ("HUMAN_REVIEWED", "EXPORTED"):
            return "accepted"
        return source

    if initial_track_csv:
        load_tracking_csv(preset_path=initial_track_csv)

    if initial_kick_run:
        save_message_text = _load_kick_run(initial_kick_run)
        showing_save_message = True
        save_message_timer = 300

    # Per-frame calibration: the explicit file wins; otherwise a SAM 3 / kick run file of this
    # video, found without scanning deep trees. Nothing is replaced when a calibration exists.
    if initial_calib_frames:
        _msg = _install_frames_calibration(
            initial_calib_frames, origin="--calib-frames", force=True
        )
    elif not _session_has_calibration():
        _msg = _auto_install_frames_calibration(
            find_frames_calibration_for_video(video_path), "next to the video / kick run"
        )
    else:
        _msg = None
    if _msg:
        save_message_text = _msg
        showing_save_message = True
        save_message_timer = 300

    if freekiki_session is not None:
        if (
            freekiki_options
            and freekiki_options.get("predictions")
            and not freekiki_session["frames"]
        ):
            try:
                save_message_text = _load_freekiki_run(Path(freekiki_options["predictions"]))
            except (OSError, ValueError, KeyError) as exc:
                save_message_text = f"FreeKiki run not loaded: {exc}"
        else:
            save_message_text = _enter_correction_mode(len(freekiki_session["frames"]))
        showing_save_message = True
        save_message_timer = 300

    last_valid_frame = None
    slow_mo_accumulator = 0.0
    hover_pixel_xy: tuple[float, float] | None = None
    while running:
        # Once per run: if we have a dataset dir, load project for this video
        if current_dataset_dir and not auto_load_project_done:
            auto_load_project_done = True
            load_labeling_project()
            _refresh_restore_snapshot()
            undo_stack.clear()

        if paused:
            # When paused, we'll use the set method to position exactly on the frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count)
            ret, frame = cap.read()
        else:
            # When playing, handle speed logic
            # Calculate frames to advance based on speed
            # Accumulate fractional frames for smooth slow playback is tricky in simple loop
            # Simple integer logic:
            if playback_speed >= 1.0:
                skip = int(playback_speed)
                if track_ai_active and live_tracker is not None:
                    # Sequential frame-by-frame tracking during accelerated burst
                    for _ in range(skip):
                        ret, frame = cap.read()
                        if not ret or frame is None:
                            break
                        sub_f = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                        _perform_live_ai_tracking(sub_f, frame)
                        frame_count = sub_f
                else:
                    for _ in range(skip):
                        ret, frame = cap.read()
                        if not ret:
                            break
                    if ret:
                        frame_count = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
            else:
                # Slow motion: skip READING new frames based on speed
                # E.g. 0.5X -> read every 2nd loop
                # This requires keeping track of time or loop counts
                # Let's rely on slowing down the loop tick? No, simpler to just wait
                # To simulate slow motion without complex buffering, we just don't read every frame
                # Actually, cap.read() advances the frame. If we want slowmo, we must NOT call read()
                # and use the LAST read frame for multiple loop iterations.

                # Simple implementation: use a counter
                # Initialize static var for slow mo if not exists (hacky in local scope but works if var external)
                # Better: use floating point frame index target?

                # Let's try controlling the actual frame position
                # This is safer for consistency

                # We need to accumulate this... but we don't have a persistent accumulator easily here
                # without restructuring.

                # Alternative: Use Time-based approach
                # But for now, let's use the simple logic valid for high speeds, and for low speeds
                # we just modify wait time?
                # The loop runs at 30Hz (clock.tick(30)).
                # To get 0.5X speed (15fps effective), we should update frame every 2 ticks.

                slow_mo_accumulator += playback_speed
                if slow_mo_accumulator >= 1.0:
                    slow_mo_accumulator -= 1.0
                    ret, frame = cap.read()
                    if ret:
                        frame_count = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                else:
                    # Don't read, just keep current frame (last_valid_frame)
                    # But we need 'ret' to be True to show something
                    if last_valid_frame is not None:
                        frame = last_valid_frame.copy()
                        ret = True
                    else:
                        ret, frame = cap.read()  # Force read first time
                        if ret:
                            frame_count = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1

            if not ret:
                # End of video reached or short/merged video read failure.
                # Gracefully pause at the last known frame instead of exiting.
                paused = True
                # If total_frames is known, clamp to last frame; else keep current index
                if total_frames and total_frames > 0:
                    frame_count = max(0, min(frame_count, total_frames - 1))
                # Try to show the last valid frame if available
                if last_valid_frame is not None:
                    frame = last_valid_frame.copy()
                    ret = True
                else:
                    # Attempt to reposition and read the current frame
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count)
                    ret, frame = cap.read()
                    if not ret:
                        # If still failing, do not crash: continue loop in paused state
                        # and wait for user input (e.g., ESC or navigation)
                        clock.tick(30)
                        continue

        if not ret:
            # If we still couldn't get a frame, try to keep showing the last valid one
            if last_valid_frame is not None:
                frame = last_valid_frame.copy()
                ret = True
            else:
                # Nothing to show; avoid abrupt exit, but limit CPU
                clock.tick(30)
                continue
        else:
            last_valid_frame = frame

        # Re-assert the lock invariant every tick: a locked marker index
        # must stay pinned regardless of frame navigation, even if the
        # current frame has no data yet for that marker. No-op when
        # marker_selection_locked is True (clamp_selected_marker_index's
        # own contract); guards against any future mutation site.
        if ref3d_mode and not one_line_mode:
            ref3d_mode = False  # leaving 1-line (C / Mode button) also leaves REF3D
        if one_line_mode:
            # A 1-line selection is a slot of the whole row (or -1), on any frame.
            selected_marker_idx = clamp_selected_marker_index_sparse(
                selected_marker_idx,
                marker_selection_locked,
                one_line_selectable_indices(one_line_markers, selected_marker_idx),
            )
        else:
            cur_list = coordinates.get(frame_count) if isinstance(coordinates, dict) else None
            selected_marker_idx = clamp_selected_marker_index(
                selected_marker_idx,
                marker_selection_locked,
                len(cur_list) if isinstance(cur_list, list) else 0,
            )

        # Perform live AI tracking during playback or frame advance
        if track_ai_active and ret and frame is not None:
            _perform_live_ai_tracking(frame_count, frame)

        # Fit frame into the session canvas without stretching (mixed-size
        # still sequences / wrong CAP_PROP dims), then apply zoom.
        canvas_w = max(1, int(original_width))
        canvas_h = max(1, int(original_height))
        if frame.shape[1] != canvas_w or frame.shape[0] != canvas_h:
            frame = letterbox_frame_to_canvas(frame, canvas_w, canvas_h)
        zoomed_width = int(canvas_w * zoom_level)
        zoomed_height = int(canvas_h * zoom_level)
        zoomed_frame = cv2.resize(frame, (zoomed_width, zoomed_height))
        crop_x = int(max(0, min(zoomed_width - window_width, offset_x)))
        crop_y = int(max(0, min(zoomed_height - window_height, offset_y)))
        pad_x, pad_y = compute_letterbox_pads(
            zoomed_width, zoomed_height, window_width, window_height
        )
        cropped_frame = zoomed_frame[
            crop_y : crop_y + window_height, crop_x : crop_x + window_width
        ]

        # Clear video viewport each frame so zoom-out / letterboxing never leaves stale pixels.
        screen.fill((0, 0, 0), pygame.Rect(0, 0, window_width, window_height))

        frame_surface = pygame.surfarray.make_surface(
            cv2.cvtColor(cropped_frame, cv2.COLOR_BGR2RGB).swapaxes(0, 1)
        )
        # Center letterboxed media so markers can be placed outside on all sides.
        screen.blit(frame_surface, (pad_x, pad_y))

        # Pose skeleton guide overlay (catalog presets) — translucent lines + dots.
        if (
            pitch_guide_mode
            and template_mode not in ("free", "fifa")
            and coordinates is not None
            and not one_line_mode
            and frame_count in coordinates
        ):
            pts = coordinates[frame_count]
            if template_connections is not None:
                connections = template_connections
            elif template_mode == "mediapipe":
                connections = POSE_CONNECTIONS
            elif template_mode == "yolo":
                connections = COCO17_CONNECTIONS
            else:
                connections = frozenset()
            guide_alpha = 95
            overlay = pygame.Surface((window_width, window_height), pygame.SRCALPHA)
            line_color = (0, 160, 255, guide_alpha)
            dot_color = (255, 255, 255, guide_alpha)
            deleted_now = deleted_positions.get(frame_count, set())
            for a, b in connections:
                if a >= len(pts) or b >= len(pts):
                    continue
                if a in deleted_now or b in deleted_now:
                    continue
                p1 = pts[a]
                p2 = pts[b]
                if not p1 or not p2:
                    continue
                x1, y1 = p1
                x2, y2 = p2
                if x1 is None or y1 is None or x2 is None or y2 is None:
                    continue
                sx1, sy1 = video_to_screen_coords(
                    x1,
                    y1,
                    zoom_level=zoom_level,
                    crop_x=crop_x,
                    crop_y=crop_y,
                    pad_x=pad_x,
                    pad_y=pad_y,
                )
                sx2, sy2 = video_to_screen_coords(
                    x2,
                    y2,
                    zoom_level=zoom_level,
                    crop_x=crop_x,
                    crop_y=crop_y,
                    pad_x=pad_x,
                    pad_y=pad_y,
                )
                pygame.draw.line(overlay, line_color, (sx1, sy1), (sx2, sy2), 3)
            for idx, p in enumerate(pts):
                if idx in deleted_now:
                    continue
                if not p:
                    continue
                x, y = p
                if x is None or y is None:
                    continue
                sx, sy = video_to_screen_coords(
                    x,
                    y,
                    zoom_level=zoom_level,
                    crop_x=crop_x,
                    crop_y=crop_y,
                    pad_x=pad_x,
                    pad_y=pad_y,
                )
                pygame.draw.circle(overlay, dot_color, (sx, sy), 4)
            screen.blit(overlay, (0, 0))

        # Geo Homog wireframe from resolved marker pixels (not H @ world).
        if geom_overlay_enabled and geom_overlay_geometry is not None:
            try:
                from vaila.planar_geometry_tracker import wireframe_segments_from_pixels
            except ImportError:
                from planar_geometry_tracker import (  # type: ignore[no-redef]
                    wireframe_segments_from_pixels,
                )
            pts_now = coordinates.get(frame_count, []) if isinstance(coordinates, dict) else []
            resolved_px: dict[int, tuple[float, float]] = {}
            for pid in geom_overlay_geometry.sorted_ids:
                if pid < len(pts_now) and pts_now[pid] is not None:
                    xy = pts_now[pid]
                    if (
                        isinstance(xy, (tuple, list))
                        and len(xy) >= 2
                        and xy[0] is not None
                        and xy[1] is not None
                    ):
                        resolved_px[pid] = (float(xy[0]), float(xy[1]))
            if resolved_px:
                wire_overlay = pygame.Surface((window_width, window_height), pygame.SRCALPHA)
                wire_color = (0, 220, 180, 200)
                segments = wireframe_segments_from_pixels(geom_overlay_geometry, resolved_px)
                for seg in segments:
                    if len(seg) < 2:
                        continue
                    screen_pts = []
                    for vx, vy in seg:
                        sx, sy = video_to_screen_coords(
                            vx,
                            vy,
                            zoom_level=zoom_level,
                            crop_x=crop_x,
                            crop_y=crop_y,
                            pad_x=pad_x,
                            pad_y=pad_y,
                        )
                        screen_pts.append((sx, sy))
                    if len(screen_pts) == 2:
                        pygame.draw.line(wire_overlay, wire_color, screen_pts[0], screen_pts[1], 2)
                    else:
                        pygame.draw.lines(wire_overlay, wire_color, False, screen_pts, 2)
                screen.blit(wire_overlay, (0, 0))

        # Draw persistent markers first (draw in order from oldest to newest)
        font = pygame.font.SysFont("verdana", 14)
        if persistence_enabled:
            # Calculate range of frames to show
            start_frame = max(0, frame_count - persistence_frames)

            # Collect marker positions across frames for each ID
            marker_trails = {}  # Dictionary: marker_id -> list of (frame_num, x, y) points

            if one_line_mode:
                # In one_line mode, collect marker positions by their index
                for idx in one_line_live_indices(one_line_markers, deleted_markers):
                    if one_line_marker_source(one_line_markers[idx]) is not None:
                        continue  # clicked in another video: no trail in this one
                    f_num, x, y = one_line_markers[idx][:3]

                    if start_frame <= f_num <= frame_count:
                        if idx not in marker_trails:
                            marker_trails[idx] = []
                        # Store with frame number to sort by time later
                        marker_trails[idx].append((f_num, x, y))
            else:
                # In regular mode, need to track same marker ID across frames
                if coordinates is not None:
                    for f_num in range(start_frame, frame_count + 1):
                        for i, (x, y) in enumerate(coordinates[f_num]):
                            if i in deleted_positions[f_num]:
                                continue  # Skip deleted markers

                            if i not in marker_trails:
                                marker_trails[i] = []
                            marker_trails[i].append((f_num, x, y))

            # Draw trails for each marker
            for marker_id, positions in marker_trails.items():
                # Sort positions by frame number
                positions.sort(key=lambda p: p[0])

                # Need at least 2 points to draw a line
                if len(positions) < 2:
                    continue

                # Get marker's color - we'll base trail color on the marker's color
                color = get_color_for_id(marker_id)

                # Draw line segments with decreasing opacity
                for i in range(1, len(positions)):
                    # Calculate opacity based on how recent this segment is
                    segment_opacity = int(
                        200 * (positions[i][0] - start_frame) / (frame_count - start_frame + 1)
                    )

                    # Get screen coordinates for this segment
                    prev_frame, prev_x, prev_y = positions[i - 1]
                    curr_frame, curr_x, curr_y = positions[i]

                    # Skip if any coordinates are None
                    if prev_x is None or prev_y is None or curr_x is None or curr_y is None:
                        continue

                    prev_screen_x, prev_screen_y = video_to_screen_coords(
                        prev_x,
                        prev_y,
                        zoom_level=zoom_level,
                        crop_x=crop_x,
                        crop_y=crop_y,
                        pad_x=pad_x,
                        pad_y=pad_y,
                    )
                    curr_screen_x, curr_screen_y = video_to_screen_coords(
                        curr_x,
                        curr_y,
                        zoom_level=zoom_level,
                        crop_x=crop_x,
                        crop_y=crop_y,
                        pad_x=pad_x,
                        pad_y=pad_y,
                    )

                    # Create a temporary surface for the semi-transparent line
                    # Make it large enough to contain the line with padding
                    min_x = min(prev_screen_x, curr_screen_x) - 2
                    min_y = min(prev_screen_y, curr_screen_y) - 2
                    width = abs(curr_screen_x - prev_screen_x) + 4
                    height = abs(curr_screen_y - prev_screen_y) + 4

                    # Handle zero dimensions
                    width = max(width, 1)
                    height = max(height, 1)

                    line_surface = pygame.Surface((width, height), pygame.SRCALPHA)

                    # Line color with opacity
                    line_color = (color[0], color[1], color[2], segment_opacity)

                    # Draw the line segment on the surface
                    pygame.draw.line(
                        line_surface,
                        line_color,
                        (prev_screen_x - min_x, prev_screen_y - min_y),
                        (curr_screen_x - min_x, curr_screen_y - min_y),
                        max(3, int(6 * segment_opacity / 200)),  # Linha mais espessa
                    )

                    # Blit the line segment to the screen
                    screen.blit(line_surface, (min_x, min_y))

                    # Desenhar ponto no início do segmento (ponto adicional)
                    point_surface = pygame.Surface((8, 8), pygame.SRCALPHA)
                    point_color = (
                        0,
                        0,
                        0,
                        segment_opacity,
                    )  # Cor preta com a mesma opacidade da linha
                    pygame.draw.circle(point_surface, point_color, (4, 4), 2)  # Círculo de raio 2
                    screen.blit(point_surface, (prev_screen_x - 4, prev_screen_y - 4))

                # Still draw the most recent point as a small circle
                last_frame, last_x, last_y = positions[-1]
                if (
                    last_frame < frame_count and last_x is not None and last_y is not None
                ):  # Don't draw current frame again and check for None
                    last_screen_x, last_screen_y = video_to_screen_coords(
                        last_x,
                        last_y,
                        zoom_level=zoom_level,
                        crop_x=crop_x,
                        crop_y=crop_y,
                        pad_x=pad_x,
                        pad_y=pad_y,
                    )

                    # Draw a small circle for the most recent position
                    pygame.draw.circle(screen, color, (last_screen_x, last_screen_y), 2)

        # Draw current frame markers

        if one_line_mode:
            # Every point of the row, on every frame: green when it was clicked in this
            # frame, a cyan ring when it is from another frame or another video.
            for idx in one_line_live_indices(one_line_markers, deleted_markers):
                x, y = one_line_markers[idx][1], one_line_markers[idx][2]
                screen_x, screen_y = video_to_screen_coords(
                    x,
                    y,
                    zoom_level=zoom_level,
                    crop_x=crop_x,
                    crop_y=crop_y,
                    pad_x=pad_x,
                    pad_y=pad_y,
                )

                # Outline-only rings (no filled disc) so the click pixel stays visible.
                if idx == selected_marker_idx:
                    pygame.draw.circle(
                        screen, (255, 165, 0), (screen_x, screen_y), 5, 1
                    )  # Orange ring
                    if marker_selection_locked:
                        pygame.draw.circle(screen, (40, 200, 255), (screen_x, screen_y), 7, 2)

                if one_line_marker_in_frame(one_line_markers[idx], frame_count):
                    _core_r = 2 if idx == selected_marker_idx else 3
                    pygame.draw.circle(screen, (0, 255, 0), (screen_x, screen_y), _core_r)
                    _label_rgb = (255, 255, 255)
                else:
                    pygame.draw.circle(screen, (0, 200, 255), (screen_x, screen_y), 4, 1)
                    _label_rgb = (150, 225, 255)
                if template_mode != "free":
                    display_idx = int(fifa_start_keypoint) + idx + int(fifa_index_base)
                else:
                    display_idx = idx
                text_surface = font.render(str(display_idx), True, _label_rgb)
                screen.blit(text_surface, (screen_x + 5, screen_y - 15))
        else:
            for i, (x, y) in enumerate(coordinates[frame_count]):
                if i in deleted_positions[frame_count]:
                    continue

                if x is None or y is None:
                    continue

                screen_x, screen_y = video_to_screen_coords(
                    x,
                    y,
                    zoom_level=zoom_level,
                    crop_x=crop_x,
                    crop_y=crop_y,
                    pad_x=pad_x,
                    pad_y=pad_y,
                )

                # Selected marker: thin outline rings only (no filled disc) so the
                # underlying pixel stays visible while still marking the active slot.
                if i == selected_marker_idx:
                    pygame.draw.circle(
                        screen, (255, 165, 0), (screen_x, screen_y), 5, 1
                    )  # Orange ring
                    if marker_selection_locked:
                        # Compact cyan ring so Lock (B) is visible without covering detail
                        pygame.draw.circle(screen, (40, 200, 255), (screen_x, screen_y), 7, 2)
                        pygame.draw.circle(screen, (255, 255, 255), (screen_x, screen_y), 9, 1)

                # Shape-aware outline when AI tracking is active on this marker
                if track_ai_active and i == live_track_target_marker:
                    bw, bh = (
                        track_ai_params.block_window if track_ai_params is not None else (36, 36)
                    )
                    if track_ai_shape == "circle":
                        r_shape = max(5, int((min(bw, bh) // 2) * zoom_level))
                        pygame.draw.circle(screen, (0, 220, 255), (screen_x, screen_y), r_shape, 1)
                    elif track_ai_shape in ("box", "rectangle"):
                        bw_shape = max(6, int(bw * zoom_level))
                        bh_shape = max(6, int(bh * zoom_level))
                        shape_box = pygame.Rect(
                            screen_x - bw_shape // 2,
                            screen_y - bh_shape // 2,
                            bw_shape,
                            bh_shape,
                        )
                        pygame.draw.rect(screen, (0, 220, 255), shape_box, 1)

                # Inactive markers stay r=3; active slot uses a tighter core so the
                # click target (and image under it) remains readable.
                _core_r = 2 if i == selected_marker_idx else 3
                _current_review = (
                    freekiki_session["frames"].get(str(frame_count))
                    if freekiki_session is not None
                    else None
                )
                _predicted = (
                    _current_review is not None
                    and i < 49
                    and _current_review["point_sources"][i] == "predicted"
                )
                if _predicted:
                    pygame.draw.rect(
                        screen, (255, 210, 40), pygame.Rect(screen_x - 4, screen_y - 4, 8, 8), 2
                    )
                else:
                    pygame.draw.circle(screen, (0, 255, 0), (screen_x, screen_y), _core_r)
                if template_mode != "free":
                    display_idx = int(fifa_start_keypoint) + i + int(fifa_index_base)
                else:
                    display_idx = i
                text_surface = font.render(str(display_idx), True, (255, 255, 255))
                screen.blit(text_surface, (screen_x + 5, screen_y - 15))

        # Live preview while dragging circle/box size for AI Track
        if (
            track_shape_dragging
            and track_shape_drag_origin is not None
            and track_shape_drag_current is not None
        ):
            ox, oy = track_shape_drag_origin
            cx, cy = track_shape_drag_current
            sox, soy = video_to_screen_coords(
                ox,
                oy,
                zoom_level=zoom_level,
                crop_x=crop_x,
                crop_y=crop_y,
                pad_x=pad_x,
                pad_y=pad_y,
            )
            if track_ai_shape == "circle":
                r_px = max(4, int(np.hypot(cx - ox, cy - oy) * zoom_level))
                pygame.draw.circle(screen, (0, 255, 180), (sox, soy), r_px, 2)
                pygame.draw.circle(screen, (255, 255, 0), (sox, soy), 3)
            else:
                half_w = max(4, int(abs(cx - ox) * zoom_level))
                half_h = max(4, int(abs(cy - oy) * zoom_level))
                prev_box = pygame.Rect(sox - half_w, soy - half_h, half_w * 2, half_h * 2)
                pygame.draw.rect(screen, (0, 255, 180), prev_box, 2)
                pygame.draw.circle(screen, (255, 255, 0), (sox, soy), 3)

        # Draw YOLO tracking bounding boxes
        if show_tracking and csv_loaded and frame_count in tracking_data:
            boxes = tracking_data[frame_count]
            for box in boxes:
                # Convert video coordinates to screen coordinates (account for zoom/offset)
                screen_x1, screen_y1 = video_to_screen_coords(
                    box["x1"],
                    box["y1"],
                    zoom_level=zoom_level,
                    crop_x=crop_x,
                    crop_y=crop_y,
                    pad_x=pad_x,
                    pad_y=pad_y,
                )
                screen_x2, screen_y2 = video_to_screen_coords(
                    box["x2"],
                    box["y2"],
                    zoom_level=zoom_level,
                    crop_x=crop_x,
                    crop_y=crop_y,
                    pad_x=pad_x,
                    pad_y=pad_y,
                )

                # Only draw if box is visible on screen
                if (
                    screen_x2 > 0
                    and screen_x1 < window_width
                    and screen_y2 > 0
                    and screen_y1 < window_height
                ):
                    # Get color from box (RGB tuple)
                    box_color = box.get("color", (0, 255, 0))

                    # Draw rectangle outline with tracking color
                    pygame.draw.rect(
                        screen,
                        box_color,
                        (screen_x1, screen_y1, screen_x2 - screen_x1, screen_y2 - screen_y1),
                        2,
                    )

                    label_text = tracking_bbox_label_text(box, tracking_display_mode)

                    # Draw complete label text above the box
                    if label_text:
                        # Create text surface with background for readability
                        text_surface = font.render(label_text, True, (255, 255, 255))
                        text_bg = pygame.Surface(
                            (text_surface.get_width() + 4, text_surface.get_height() + 2)
                        )
                        text_bg.fill(box_color)
                        text_bg.set_alpha(200)
                        # Position above the box
                        text_y = screen_y1 - text_surface.get_height() - 2
                        screen.blit(text_bg, (screen_x1, text_y))
                        screen.blit(text_surface, (screen_x1 + 2, text_y + 1))

        # Draw bounding boxes when in labeling mode
        if labeling_mode:
            # Draw existing boxes for current frame
            if frame_count in bboxes:
                for bbox in bboxes[frame_count]:
                    # Convert video coordinates to screen coordinates (account for zoom/offset)
                    screen_x, screen_y = video_to_screen_coords(
                        bbox["x"],
                        bbox["y"],
                        zoom_level=zoom_level,
                        crop_x=crop_x,
                        crop_y=crop_y,
                        pad_x=pad_x,
                        pad_y=pad_y,
                    )
                    screen_w = int(bbox["w"] * zoom_level)
                    screen_h = int(bbox["h"] * zoom_level)
                    # Draw rectangle outline (red color)
                    pygame.draw.rect(
                        screen, (255, 0, 0), (screen_x, screen_y, screen_w, screen_h), 2
                    )

            # Draw current box being drawn (preview)
            if drawing_box and current_box_rect is not None:
                pygame.draw.rect(screen, (255, 0, 0), current_box_rect, 2)

        # Draw Quick Measure geometry. Completed results honour the MEASURE
        # checkbox; drafts / active mode banner stay visible while measuring.
        if quickmeasure_session is not None and (
            (show_measure_overlay and quickmeasure_session.results)
            or quickmeasure_session.draft_points
            or quickmeasure_session.active_mode is not None
            or (show_measure_overlay and quickmeasure_session.points)
        ):
            quickmeasure.draw_quickmeasure_overlay(
                screen,
                quickmeasure_session,
                zoom_level,
                crop_x,
                crop_y,
                font,
                pad_x=pad_x,
                pad_y=pad_y,
                show_results=show_measure_overlay,
                frame=frame_count,
                lang=HELP_STATE["lang"],
                view_rect=_measure_view_rect(),
                speed_unit=speed_display_unit,
            )

        # Kick Measure: only the layers the Kick panel switched on (pitch lines at the start),
        # then the series HUD of mode 8.
        if kick_run_data is not None:
            _draw_kick_layers()
        if kick_run_data is not None and quickmeasure_session is not None:
            _kick_hud = _kick_series_hud(frame_count)
            if _kick_hud:
                _hud_surf = render_text_fit(
                    font, _kick_hud, window_width - 16, (255, 255, 255), (0, 0, 0)
                )
                screen.blit(_hud_surf, (8, max(0, window_height - _hud_surf.get_height() - 6)))
        else:
            _kick_hud = ""

        # Per-frame calibration: which file calibrates the video, and a warning on frames whose
        # camera is only approximate (copied from another frame).
        _fc_text, _fc_warn = _frames_calib_hud(frame_count)
        if _fc_text:
            _fc_surf = font.render(
                _fc_text, True, (255, 200, 120) if _fc_warn else (160, 235, 170), (0, 0, 0)
            )
            _fc_y = window_height - _fc_surf.get_height() - 6
            if _kick_hud:
                _fc_y -= _fc_surf.get_height() + 4
            screen.blit(_fc_surf, (8, max(0, _fc_y)))

        # Calibration-first overlay: clicked calibration points + next step.
        if calib_mode and quick_measure_calibrating and quickmeasure_draft is not None:
            calib_cursor = pygame.mouse.get_pos()
            if calib_cursor[1] >= window_height:
                calib_cursor = None
            quickmeasure.draw_calibration_overlay(
                screen,
                quickmeasure_draft,
                zoom_level,
                crop_x,
                crop_y,
                font,
                pad_x=pad_x,
                pad_y=pad_y,
                cursor_pos=calib_cursor,
            )

        _mx_scr, _my_scr = pygame.mouse.get_pos()
        if _my_scr < window_height:
            _vxf, _vyf = screen_to_video_coords(
                _mx_scr,
                _my_scr,
                zoom_level=zoom_level,
                crop_x=crop_x,
                crop_y=crop_y,
                pad_x=pad_x,
                pad_y=pad_y,
            )
            hover_pixel_xy = (
                max(0.0, min(float(original_width - 1), float(_vxf))),
                max(0.0, min(float(original_height - 1), float(_vyf))),
            )
        else:
            hover_pixel_xy = None

        _draw_kick_panel()

        (
            template_button_rect,
            marker_mode_button_rect,
            save_button_rect,
            help_button_rect,
            persist_button_rect,
            load_button_rect,
            mouse_play_button_rect,  # MousePlay tracking button (M key)
            click_pass_button_rect,  # Add ClickPass button to return
            labeling_button_rect,  # Add labeling button to return
            calib_button_rect,  # CALIB (Shift+Q)
            measure_button_rect,  # MEASURE (Q)
            measure_overlay_toggle_rect,  # Show/hide measure value overlays
            measure_clear_button_rect,  # Clear MEASURE feedback
            fps_button_rect,  # Manual video FPS in Hz (same as I)
            guide_button_rect,  # Guide button (field/skeleton)
            guide_toggle_rect,  # Guide on/off indicator
            tracking_csv_button_rect,  # Add tracking CSV button to return
            show_tracking_indicator_rect,  # Add tracking indicator to return
            bbox_coords_button_rect,  # Add BBox to Coords button to return
            track_rts_button_rect,  # AI Track on/off
            track_deep_button_rect,  # Deep checkbox (option for AI Track)
            track_net_button_rect,  # Net: AI Track network window
            track_shape_button_rect,  # Track AI Shape selector (Point/Circle/Box)
            track_cfg_button_rect,  # Track AI TOML configuration dialog
            track_weights_button_rect,  # Track AI Model weights (.pt/.pth) selector
            editor_mode_button_rect,  # VISUAL / INSERT (Ctrl+I)
            restore_button_rect,  # Restore to last Save / open
            rename_markers_button_rect,  # Rename p0/p1… → COCO/custom
            help_web_button_rect,  # Add help web button to return
            dataset_button_rect,  # Load dataset folder (multi-video)
            goto_marker_button_rect,  # Jump to marker index
            lock_marker_button_rect,  # Lock/pin selected marker (B key)
            delete_range_button_rect,  # Delete one marker/keypoint across a frame range
            gap_fill_button_rect,  # Kalman/RTS or linear gap fill for marker
            swap_range_button_rect,  # Swap marker/keypoint pairs across a frame range
            geom_tracker_button_rect,  # Geo Homog: standalone planar homography tracker
            open_media_button_rect,  # Open another video / Add video (F8)
            ref3d_button_rect,  # REF3D builder (Shift+R)
            kick_button_rect,  # Kick SAM: open a kick_analysis folder
            speed_unit_button_rect,  # Spd: speed unit (m/s + km/h, m/s, km/h)
            marker_timeline_rect,
            slider_x,
            slider_y,
            slider_width,
            slider_height,
        ) = draw_controls()

        # Show save message if needed
        if showing_save_message:
            save_message_timer -= 1
            if save_message_timer <= 0:
                showing_save_message = False
            else:
                # Draw save message notification at top of screen
                msg_font = pygame.font.SysFont("verdana", 14)
                msg_surface = msg_font.render(save_message_text, True, (255, 255, 255))
                msg_bg = pygame.Surface(
                    (msg_surface.get_width() + 20, msg_surface.get_height() + 10)
                )
                msg_bg.set_alpha(200)
                msg_bg.fill((0, 100, 0))
                message_y = (
                    86
                    if calib_mode and quick_measure_calibrating and quickmeasure_draft is not None
                    else 10
                )
                screen.blit(
                    msg_bg,
                    (window_width // 2 - msg_bg.get_width() // 2, message_y),
                )
                screen.blit(
                    msg_surface,
                    (window_width // 2 - msg_surface.get_width() // 2, message_y + 5),
                )

        # ---------------------------------------------------------------
        # Guide panel + upper-right reference map (visual only).
        # ---------------------------------------------------------------
        if pitch_guide_mode and template_mode != "free":
            _guide_font_big = pygame.font.SysFont("verdana", 18, bold=True)
            _guide_font_sm = pygame.font.SysFont("verdana", 13)
            _ov = selected_marker_idx if selected_marker_idx >= 0 else 0

            _reference_surface = None
            _rw = _rh = 0
            if pitch_guide_show_reference:
                if template_mode in ("fifa", "freekiki") and pitch_guide_points:
                    if pitch_guide_fifa_mode:
                        _reference_surface = _pitch_guide_reference_surface_fifa(_ov)
                    else:
                        _reference_surface = _pitch_guide_reference_surface(_ov)
                else:
                    _reference_surface = _pose_guide_reference_surface(template_mode, _ov)
                if _reference_surface is not None:
                    _rw, _rh = _reference_surface.get_size()

            _panel_w, _panel_h = 560, 92
            _panel_x = 10
            _panel_y = 10
            if _rw > 0 and _rh > 0:
                _ref_left = window_width - _rw - 10
                if _panel_x + _panel_w > _ref_left - 12:
                    _panel_y = 10 + _rh + 12

            _panel = pygame.Surface((_panel_w, _panel_h))
            _panel.set_alpha(142)
            _panel.fill((20, 55, 20))

            if template_mode in ("fifa", "freekiki") and pitch_guide_points:
                _total_pts = len(pitch_guide_points)
                _ov = selected_marker_idx if 0 <= selected_marker_idx < _total_pts else 0
                _pt = pitch_guide_points[_ov]
                _line1 = f"Field hint p{_pt['point_number']}/{_total_pts} (visual only)"
                _field_xy = (
                    f"field=({_pt['x']:.2f}, {_pt['y']:.2f})"
                    if _pt["x"] is not None and _pt["y"] is not None
                    else "field=(n/a)"
                )
                _line2 = f"  p{_pt['point_number']}: {_pt['point_name']}"
                _line3 = (
                    f"{_field_xy} | Same clicks as guide off | TAB / Ctrl+G | "
                    "V=toggle map (upper-right)"
                )
            else:
                _tpl = _TEMPLATE_LABELS.get(template_mode, template_mode)
                _n = int(fifa_fixed_keypoints) if fifa_fixed_keypoints else 0
                shown_idx = int(fifa_start_keypoint) + _ov + int(fifa_index_base)
                _line1 = f"Pose guide {_tpl} (visual only)"
                _line2 = f"  kp {shown_idx}/{max(0, _n - 1)} (TAB / Ctrl+G)"
                _line3 = "Same clicks as guide off | V=toggle map (upper-right)"

            _panel.blit(_guide_font_sm.render(_line1, True, (255, 230, 60)), (8, 5))
            _panel.blit(_guide_font_big.render(_line2, True, (255, 255, 255)), (8, 28))
            _panel.blit(_guide_font_sm.render(_line3, True, (180, 220, 180)), (8, 62))

            screen.blit(_panel, (_panel_x, _panel_y))
            if _reference_surface is not None and _rw > 0:
                screen.blit(_reference_surface, (window_width - _rw - 10, 10))

        freekiki_buttons = {}
        if freekiki_session is not None:
            hints = _review_hints()
            if _is_discarded(frame_count):
                blit_translucent(
                    screen, pygame.Rect(0, 0, window_width, window_height), (0, 0, 0), 190
                )
                big = pygame.font.SysFont("verdana", 34, bold=True)
                msg = big.render("DISCARDED - not in the dataset", True, (255, 80, 80))
                screen.blit(msg, msg.get_rect(center=(window_width // 2, window_height // 2 - 20)))
                tip = pygame.font.SysFont("verdana", 16).render(
                    "X restores this frame  ·  Shift+X hides discarded frames again",
                    True,
                    (230, 230, 230),
                )
                screen.blit(tip, tip.get_rect(center=(window_width // 2, window_height // 2 + 22)))
            small = pygame.font.SysFont("verdana", 11)
            # Ghosts of missing points: circle = AI below kp_conf, cross = field homography.
            for ghost in hints["suggestions"]:
                gx, gy = video_to_screen_coords(
                    *ghost["xy"],
                    zoom_level=zoom_level,
                    crop_x=crop_x,
                    crop_y=crop_y,
                    pad_x=pad_x,
                    pad_y=pad_y,
                )
                width = 3 if ghost["index"] == selected_marker_idx else 1
                if ghost["source"] == "geometry":
                    color = (255, 120, 220)
                    pygame.draw.line(screen, color, (gx - 9, gy), (gx + 9, gy), width)
                    pygame.draw.line(screen, color, (gx, gy - 9), (gx, gy + 9), width)
                else:
                    color = (90, 220, 255)
                    pygame.draw.circle(screen, color, (gx, gy), 9, width)
                text = f"{ghost['index']}?"
                if ghost["conf"] is not None:
                    text += f" {ghost['conf']:.2f}"
                screen.blit(small.render(text, True, color), (gx + 10, gy - 16))
            review = freekiki_session["frames"].get(str(frame_count))

            panel = pygame.Rect(10, max(0, window_height - 106), min(window_width - 20, 605), 100)
            blit_translucent(screen, panel, (22, 34, 42), FREEKIKI_PANEL_ALPHA)
            pygame.draw.rect(screen, (220, 220, 220), panel, 1)
            point_i = max(0, min(48, selected_marker_idx))
            source = _review_point_status(review, point_i)
            state_text = (
                f"Kiki49 frame {frame_count} [{review['state'] if review else 'UNLABELED'}]  "
                f"{point_i:02d} {freekiki_session['names'][point_i]}: {source}"
            )
            label = pygame.font.SysFont("verdana", 12).render(
                state_text[:78], True, (255, 255, 255)
            )
            screen.blit(label, (panel.x + 7, panel.y + 6))
            if hints["suspects"]:
                missing = "missing: " + " ".join(f"p{i}" for i in hints["suspects"])
                missing += "  (F10 accept ghost, Del hide)"
                missing_color = (255, 170, 90)
            elif hints["status"] == "complete":
                missing, missing_color = "complete: every visible point labelled", (140, 230, 140)
            elif hints["status"]:
                missing = f"not verifiable ({hints['status']}): label >= 4 spread pitch points"
                missing_color = (255, 170, 90)
            else:
                missing, missing_color = "", (255, 255, 255)
            screen.blit(
                small.render(missing[:100], True, missing_color), (panel.x + 7, panel.y + 22)
            )
            hint = "Left-click place · Right-click pick · Del / Del Range = not visible"
            screen.blit(small.render(hint, True, (200, 210, 220)), (panel.x + 7, panel.y + 38))
            list_y = max(4, panel.y - 160)
            list_rect = pygame.Rect(10, list_y, min(window_width - 20, 360), 154)
            blit_translucent(screen, list_rect, (22, 34, 42), FREEKIKI_PANEL_ALPHA)
            pygame.draw.rect(screen, (180, 180, 180), list_rect, 1)
            first = max(0, min(42, point_i - 3))
            for index in range(first, first + 7):
                status = _review_point_status(review, index)
                line = f"{index:02d} {freekiki_session['names'][index]} — {status}"
                color = (255, 230, 120) if index == point_i else (235, 235, 235)
                screen.blit(
                    small.render(line[:52], True, color),
                    (list_rect.x + 7, list_rect.y + 5 + (index - first) * 20),
                )
            btn_font = pygame.font.SysFont("verdana", 10)
            btn_w = 94
            btn_h = 30
            btn_gap = 5
            for n, (action, caption) in enumerate(
                (
                    ("load", "Load run"),
                    ("review", "Frame OK (F3)"),
                    ("accept", "Ghost (F10)"),
                    ("next", "Next (PgDn)"),
                    ("discard", "Discard (X)"),
                    ("export", "Save (F9)"),
                )
            ):
                rect = pygame.Rect(panel.x + 6 + n * (btn_w + btn_gap), panel.y + 56, btn_w, btn_h)
                freekiki_buttons[action] = rect
                if action == "load":
                    btn_color = (30, 110, 60)
                elif action == "export":
                    btn_color = (35, 125, 95)
                elif action == "discard":
                    btn_color = (140, 50, 50)
                else:
                    btn_color = (50, 95, 115)
                blit_translucent(screen, rect, btn_color, 210)
                txt = btn_font.render(caption, True, (255, 255, 255))
                screen.blit(txt, txt.get_rect(center=rect.center))
        _draw_ref3d_overlay()
        _draw_toolbar_hint()
        pygame.display.flip()

        # Auto-marking logic - mark points automatically during playback
        if auto_marking_mode and not paused and not one_line_mode and _can_edit_markers():
            mouse_x, mouse_y = pygame.mouse.get_pos()
            if mouse_y < window_height:  # Only mark if mouse is in video area
                # Convert screen coordinates to video coordinates
                video_x, video_y = screen_to_video_coords(
                    mouse_x,
                    mouse_y,
                    zoom_level=zoom_level,
                    crop_x=crop_x,
                    crop_y=crop_y,
                    pad_x=pad_x,
                    pad_y=pad_y,
                )

                # Mark the point at the selected marker index
                if selected_marker_idx >= 0:
                    # Update existing marker
                    while len(coordinates[frame_count]) <= selected_marker_idx:
                        coordinates[frame_count].append((None, None))
                    coordinates[frame_count][selected_marker_idx] = (video_x, video_y)
                    if selected_marker_idx in deleted_positions[frame_count]:
                        deleted_positions[frame_count].remove(selected_marker_idx)

        _review_before_events = frame_count
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.VIDEORESIZE:
                min_gui_w = min(800, max(480, screen_width - 40))
                min_gui_h = control_panel_height + 150
                new_w = max(min_gui_w, event.w)
                new_h = max(min_gui_h, event.h)
                if new_h > control_panel_height:
                    window_width, window_height = new_w, new_h - control_panel_height
                    screen = pygame.display.set_mode((new_w, new_h), pygame.RESIZABLE)
                    apply_window_title(video_path, fps)

            elif event.type == pygame.KEYDOWN:
                if (
                    freekiki_session is not None
                    and event.key == pygame.K_x
                    and pygame.key.get_mods() & pygame.KMOD_SHIFT
                ):
                    review_nav["show_discarded"] = not review_nav["show_discarded"]
                    n_disc = sum(
                        r["state"] == "DISCARDED" for r in freekiki_session["frames"].values()
                    )
                    save_message_text = (
                        f"Showing {n_disc} discarded frames (X restores one)"
                        if review_nav["show_discarded"]
                        else f"{n_disc} discarded frames hidden from navigation"
                    )
                    showing_save_message = True
                    save_message_timer = 120
                elif freekiki_session is not None and event.key in (
                    pygame.K_F2,
                    pygame.K_F3,
                    pygame.K_F4,
                    pygame.K_F9,
                    pygame.K_F10,
                    pygame.K_x,
                ):
                    action = {
                        pygame.K_F2: "predict",
                        pygame.K_F3: "review",
                        pygame.K_F4: "save",
                        pygame.K_F9: "export",
                        pygame.K_F10: "accept",
                        pygame.K_x: "discard",
                    }[event.key]
                    try:
                        save_message_text = _review_action(action)
                    except (OSError, ValueError, RuntimeError) as exc:
                        save_message_text = f"FreeKiki: {exc}"
                    showing_save_message = True
                    save_message_timer = 180
                elif (
                    freekiki_session is not None
                    and event.key == pygame.K_f
                    and (pygame.key.get_mods() & pygame.KMOD_CTRL)
                ):
                    answer = show_input_dialog("Go to frame index (0-based):", str(frame_count))
                    if answer and answer.isdecimal() and int(answer) < total_frames:
                        frame_count = int(answer)
                        paused = True
                elif freekiki_session is not None and event.key in (
                    pygame.K_PAGEUP,
                    pygame.K_PAGEDOWN,
                ):
                    pending = sorted(
                        int(f)
                        for f, row in freekiki_session["frames"].items()
                        if row["state"] in ("AI_DRAFT", "DRAFT_MANUAL")
                    )
                    if pending:
                        if event.key == pygame.K_PAGEDOWN:
                            frame_count = next((f for f in pending if f > frame_count), pending[0])
                        else:
                            frame_count = next(
                                (f for f in reversed(pending) if f < frame_count), pending[-1]
                            )
                        paused = True
                elif event.key == pygame.K_ESCAPE:
                    if freekiki_session is not None:
                        _review_sync(frame_count)
                        freekiki_api.save_review_session(freekiki_session)
                        running = False
                        continue
                    if labeling_mode and bboxes:
                        # Export labeling dataset
                        dataset_dir, message = export_labeling_dataset(
                            video_path, bboxes, total_frames, original_width, original_height
                        )
                        if dataset_dir:
                            saved = True
                            save_message_text = f"Dataset exported: {os.path.basename(dataset_dir)}"
                            showing_save_message = True
                            save_message_timer = 120
                        else:
                            save_message_text = message
                            showing_save_message = True
                            save_message_timer = 60
                    elif one_line_mode:
                        save_message_text = _save_one_line()
                        showing_save_message = True
                        save_message_timer = 90  # Show for about 3 seconds at 30fps
                    else:
                        output_file, detail = _save_markers_csv_smart()
                        if active_swap_rules:
                            out_dir, base_filename = _media_out_dir_and_stem()
                            swap_file = os.path.join(out_dir, f"{base_filename}_swap.toml")
                            save_swap_toml(swap_file, active_swap_rules)

                        saved = output_file is not None or "Quick Measure" in detail
                        save_message_text = f"Saved: {detail}"
                        showing_save_message = True
                        save_message_timer = 120
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                    _publish_scout_clock(force=True)
                elif event.key == pygame.K_g and (pygame.key.get_mods() & pygame.KMOD_CTRL):
                    ok_go, msg_go = _goto_marker_dialog()
                    save_message_text = msg_go
                    showing_save_message = True
                    save_message_timer = 60 if ok_go else 45
                elif event.key == pygame.K_g and (pygame.key.get_mods() & pygame.KMOD_SHIFT):
                    if geom_overlay_geometry is None:
                        save_message_text = "No Geo Homog overlay yet — run Geo Homog first"
                    else:
                        geom_overlay_enabled = not geom_overlay_enabled
                        save_message_text = (
                            "Geo Homog overlay ON"
                            if geom_overlay_enabled
                            else "Geo Homog overlay OFF"
                        )
                    showing_save_message = True
                    save_message_timer = 75
                elif event.key == pygame.K_g:
                    want = not pitch_guide_mode
                    if want:
                        if template_mode == "free":
                            pitch_guide_mode = False
                            save_message_text = "Guide not available in Template: Free"
                        elif template_mode == "fifa":
                            # Guide always prefers soccerfield_kiki.csv (visual walk/mark).
                            pitch_guide_points, pitch_guide_source = _load_pitch_guide_points(
                                prefer_fifa_dataset=False
                            )
                            labeling_mode = False
                            one_line_mode = False
                            auto_marking_mode = False
                            sequential_mode = False
                            click_pass_mode = False
                            measure_mode = False
                            calib_mode = False
                            if pitch_guide_points:
                                pitch_guide_mode = True
                                save_message_text = _pitch_guide_status_message("GUIDE ON: ")
                            else:
                                pitch_guide_mode = False
                                save_message_text = (
                                    "Guide (soccerfield): no field CSV found in models/"
                                )
                        elif template_mode == "mediapipe":
                            pitch_guide_mode = True
                            save_message_text = "GUIDE ON: MediaPipe Pose skeleton"
                        else:
                            pitch_guide_mode = True
                            save_message_text = "GUIDE ON: YOLO Pose (COCO-17) skeleton"
                    else:
                        pitch_guide_mode = False
                        save_message_text = "Guide disabled"
                    showing_save_message = True
                    save_message_timer = 120
                elif pitch_guide_mode and template_mode != "free" and event.key == pygame.K_v:
                    pitch_guide_show_reference = not pitch_guide_show_reference
                    save_message_text = (
                        f"Guide map {'enabled' if pitch_guide_show_reference else 'hidden'}"
                    )
                    showing_save_message = True
                    save_message_timer = 60
                elif event.key == pygame.K_RIGHT and paused:
                    _mods_nav = pygame.key.get_mods()
                    if _mods_nav & pygame.KMOD_SHIFT:
                        mf_nav = sorted_frames_with_visible_markers(
                            coordinates=coordinates,
                            deleted_positions=deleted_positions,
                            one_line_mode=one_line_mode,
                            one_line_markers=one_line_markers,
                            deleted_markers=deleted_markers,
                            total_frames=total_frames,
                        )
                        if mf_nav:
                            _nxt = next((ff for ff in mf_nav if ff > frame_count), None)
                            frame_count = _nxt if _nxt is not None else mf_nav[0]
                            save_message_text = f"Next marked frame: {frame_count + 1}"
                        else:
                            save_message_text = "No frames with markers yet"
                        showing_save_message = True
                        save_message_timer = 45
                    else:
                        frame_count = min(frame_count + 1, total_frames - 1)
                        _nav_hold_key = pygame.K_RIGHT
                        _nav_hold_started_ms = pygame.time.get_ticks()
                        _nav_hold_last_ms = _nav_hold_started_ms
                elif event.key == pygame.K_LEFT and paused:
                    _mods_nav = pygame.key.get_mods()
                    if _mods_nav & pygame.KMOD_SHIFT:
                        mf_nav = sorted_frames_with_visible_markers(
                            coordinates=coordinates,
                            deleted_positions=deleted_positions,
                            one_line_mode=one_line_mode,
                            one_line_markers=one_line_markers,
                            deleted_markers=deleted_markers,
                            total_frames=total_frames,
                        )
                        if mf_nav:
                            _prev = None
                            for ff in mf_nav:
                                if ff < frame_count:
                                    _prev = ff
                                else:
                                    break
                            frame_count = _prev if _prev is not None else mf_nav[-1]
                            save_message_text = f"Prev marked frame: {frame_count + 1}"
                        else:
                            save_message_text = "No frames with markers yet"
                        showing_save_message = True
                        save_message_timer = 45
                    else:
                        frame_count = max(frame_count - 1, 0)
                        _nav_hold_key = pygame.K_LEFT
                        _nav_hold_started_ms = pygame.time.get_ticks()
                        _nav_hold_last_ms = _nav_hold_started_ms
                elif event.key == pygame.K_UP and paused:
                    frame_count = min(frame_count + nav_jump_frames, total_frames - 1)
                    _nav_hold_key = pygame.K_UP
                    _nav_hold_started_ms = pygame.time.get_ticks()
                    _nav_hold_last_ms = _nav_hold_started_ms
                elif event.key == pygame.K_DOWN and paused:
                    frame_count = max(frame_count - nav_jump_frames, 0)
                    _nav_hold_key = pygame.K_DOWN
                    _nav_hold_started_ms = pygame.time.get_ticks()
                    _nav_hold_last_ms = _nav_hold_started_ms
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS):
                    zoom_level *= 1.2
                elif event.key == pygame.K_MINUS:
                    zoom_level = max(0.2, zoom_level / 1.2)
                elif event.key == pygame.K_c:
                    one_line_mode = not one_line_mode
                    if one_line_mode:
                        pitch_guide_mode = False
                        save_message_text = (
                            "Mode: 1-line - click adds a point, right-click removes the last, "
                            "Add video (F8) keeps the points"
                        )
                    else:
                        save_message_text = "Mode: Mark"
                    showing_save_message = True
                    save_message_timer = 120
                    selected_marker_idx = -1  # Reset selected marker when changing modes
                elif event.key == pygame.K_m and not (pygame.key.get_mods() & pygame.KMOD_CTRL):
                    auto_marking_mode = not auto_marking_mode
                    if auto_marking_mode:
                        pitch_guide_mode = False
                        save_message_text = (
                            "MousePlay tracking ON: press Space to play & track with mouse"
                        )
                    else:
                        save_message_text = "MousePlay tracking disabled"
                    showing_save_message = True
                    save_message_timer = 45
                elif event.key == pygame.K_q:
                    if pygame.key.get_mods() & pygame.KMOD_SHIFT:
                        save_message_text = _toggle_calib_mode()
                    else:
                        save_message_text = _toggle_measure_mode()
                    showing_save_message = True
                    save_message_timer = 90
                elif event.key == pygame.K_t:
                    # Hotkey T: Toggle Track AI (Shift+T for full video batch RTS smooth, Ctrl+T for TOML config)
                    _mods_t = pygame.key.get_mods()
                    if _mods_t & pygame.KMOD_SHIFT:
                        run_ai_batch_tracking()
                    elif _mods_t & pygame.KMOD_CTRL:
                        _handle_track_ai_toml_dialog()
                    else:
                        toggle_track_ai()
                elif (
                    measure_mode
                    and not quick_measure_calibrating
                    and quickmeasure_session is not None
                    and event.key
                    in (
                        pygame.K_0,
                        pygame.K_1,
                        pygame.K_2,
                        pygame.K_3,
                        pygame.K_4,
                        pygame.K_5,
                        pygame.K_6,
                        pygame.K_7,
                        pygame.K_8,
                        pygame.K_9,
                        pygame.K_KP0,
                        pygame.K_KP1,
                        pygame.K_KP2,
                        pygame.K_KP3,
                        pygame.K_KP4,
                        pygame.K_KP5,
                        pygame.K_KP6,
                        pygame.K_KP7,
                        pygame.K_KP8,
                        pygame.K_KP9,
                        pygame.K_COMMA,
                        pygame.K_PERIOD,
                    )
                ):
                    key_map = {
                        pygame.K_0: "0",
                        pygame.K_1: "1",
                        pygame.K_2: "2",
                        pygame.K_3: "3",
                        pygame.K_4: "4",
                        pygame.K_5: "5",
                        pygame.K_6: "6",
                        pygame.K_7: "7",
                        pygame.K_8: "8",
                        pygame.K_9: "9",
                        pygame.K_KP0: "0",
                        pygame.K_KP1: "1",
                        pygame.K_KP2: "2",
                        pygame.K_KP3: "3",
                        pygame.K_KP4: "4",
                        pygame.K_KP5: "5",
                        pygame.K_KP6: "6",
                        pygame.K_KP7: "7",
                        pygame.K_KP8: "8",
                        pygame.K_KP9: "9",
                        pygame.K_COMMA: ",",
                        pygame.K_PERIOD: ".",
                    }
                    quickmeasure_session.fps = fps
                    try:
                        save_message_text = quickmeasure_session.set_live_mode(key_map[event.key])
                    except quickmeasure.QuickMeasureError as exc:
                        save_message_text = f"Measure: {exc}"
                    showing_save_message = True
                    save_message_timer = 90
                elif event.key == pygame.K_RETURN and calib_mode and quick_measure_calibrating:
                    save_message_text = _finish_quickmeasure_calibration()
                    showing_save_message = True
                    save_message_timer = 120
                elif (
                    event.key == pygame.K_RETURN
                    and measure_mode
                    and quickmeasure_session is not None
                    and quickmeasure_session.active_mode in ("area", "spin", "arc")
                    and quickmeasure_session.draft_points
                ):
                    quickmeasure_session.fps = fps
                    try:
                        save_message_text, _done = quickmeasure_session.finalize_live_area(
                            frame_count
                        )
                    except quickmeasure.QuickMeasureError as exc:
                        save_message_text = f"Measure: {exc}"
                    showing_save_message = True
                    save_message_timer = 90
                elif (
                    event.key == pygame.K_RETURN
                    and measure_mode
                    and quickmeasure_session is not None
                ):
                    _qm_save_dir, _qm_save_stem = _media_out_dir_and_stem()
                    save_message_text = quickmeasure.show_quickmeasure_menu(
                        screen,
                        quickmeasure_session,
                        window_width,
                        window_height,
                        save_dir=_qm_save_dir,
                        save_stem=_qm_save_stem,
                    )
                    if quickmeasure_session.pending_ref3d_draft is not None:
                        quickmeasure_draft = quickmeasure_session.pending_ref3d_draft
                        quickmeasure_session.pending_ref3d_draft = None
                        quick_measure_calibrating = True
                        save_message_text = quickmeasure_draft.instructions()
                    showing_save_message = True
                    save_message_timer = 150
                elif (
                    event.key == pygame.K_BACKSPACE
                    and measure_mode
                    and quickmeasure_session is not None
                ):
                    save_message_text = quickmeasure_session.clear_measure_feedback()
                    showing_save_message = True
                    save_message_timer = 30
                elif event.key == pygame.K_DELETE and freekiki_session is not None:
                    if _require_insert() and 0 <= selected_marker_idx < 49:
                        _push_undo()
                        deleted_positions.setdefault(frame_count, set()).add(selected_marker_idx)
                        _review_sync(frame_count)
                        save_message_text = (
                            f"p{selected_marker_idx}: not visible in frame {frame_count}"
                        )
                        showing_save_message = True
                        save_message_timer = 60
                elif event.key == pygame.K_DELETE:
                    remove_marker()  # same as R / right click
                elif event.key == pygame.K_d:
                    # Delete all markers
                    if not _require_insert():
                        pass
                    elif one_line_mode:
                        # The row has no per-frame slots: drop the points of this frame.
                        _push_undo()
                        _ol_gone = one_line_remove_frame(
                            one_line_markers, deleted_markers, frame_count
                        )
                        selected_marker_idx = -1
                        save_message_text = (
                            f"1-line: removed the {_ol_gone} points of this frame"
                            if _ol_gone
                            else "1-line: no points were clicked in this frame"
                        )
                        showing_save_message = True
                        save_message_timer = 60
                    elif frame_count in coordinates:
                        _push_undo()
                        deleted_positions[frame_count] = set(range(len(coordinates[frame_count])))
                        save_message_text = "All markers from this frame were deleted"
                        showing_save_message = True
                        save_message_timer = 30

                elif event.key == pygame.K_l:
                    labeling_mode = not labeling_mode
                    if labeling_mode:
                        # Disable other modes when labeling is active
                        one_line_mode = False
                        auto_marking_mode = False
                        sequential_mode = False
                        pitch_guide_mode = False
                        save_message_text = (
                            "LABELING MODE: Click and DRAG to draw boxes. Press Z to undo."
                        )
                    else:
                        save_message_text = "Labeling mode disabled"
                    showing_save_message = True
                    save_message_timer = 90
                elif event.key == pygame.K_z and (pygame.key.get_mods() & pygame.KMOD_CTRL):
                    if measure_mode and quickmeasure_session is not None:
                        save_message_text = quickmeasure_session.undo_measure()
                        showing_save_message = True
                        save_message_timer = 45
                    else:
                        _undo_last_marker_edit()
                elif (
                    event.key == pygame.K_y
                    and (pygame.key.get_mods() & pygame.KMOD_CTRL)
                    and measure_mode
                    and quickmeasure_session is not None
                ):
                    save_message_text = quickmeasure_session.redo_measure()
                    showing_save_message = True
                    save_message_timer = 45
                elif event.key == pygame.K_z and labeling_mode:
                    # Undo last box in current frame
                    if not _require_insert():
                        pass
                    elif frame_count in bboxes and bboxes[frame_count]:
                        _push_undo()
                        bboxes[frame_count].pop()
                        save_message_text = "Removed last bounding box"
                        showing_save_message = True
                        save_message_timer = 30
                elif event.key == pygame.K_n and (pygame.key.get_mods() & pygame.KMOD_CTRL):
                    # Ctrl+N: rename marker slots (COCO/custom) — works in any mode
                    ok_rn, msg_rn = rename_marker_slots_dialog()
                    save_message_text = msg_rn
                    showing_save_message = True
                    save_message_timer = 120 if ok_rn else 60
                elif event.key == pygame.K_n and labeling_mode:
                    # Rename current label
                    new_label = show_input_dialog("Enter new label name:", current_label)
                    if new_label:
                        old_label = current_label
                        current_label = new_label

                        # Retroactively update existing boxes with the old label
                        updated_count = 0
                        for f_idx in bboxes:
                            for bbox in bboxes[f_idx]:
                                if bbox.get("label") == old_label:
                                    bbox["label"] = new_label
                                    updated_count += 1

                        save_message_text = (
                            f"Label changed: {old_label} -> {new_label} ({updated_count} updated)"
                        )
                        showing_save_message = True
                        save_message_timer = 60
                elif event.key == pygame.K_F5:
                    # Save Project
                    if labeling_mode:
                        save_labeling_project()
                    else:
                        save_message_text = "Enable Labeling Mode to save project"
                        showing_save_message = True
                        save_message_timer = 60
                elif event.key == pygame.K_F6:
                    # Load Project
                    if labeling_mode:
                        load_labeling_project()
                    else:
                        save_message_text = "Enable Labeling Mode to load project"
                        showing_save_message = True
                        save_message_timer = 60
                elif event.key == pygame.K_F7:
                    # Load dataset folder (next Save will append to it; multi-video)
                    load_dataset_folder()
                elif event.key == pygame.K_F8:
                    open_another_media()
                elif event.key == pygame.K_F9:
                    save_pose_dataset()
                elif event.key == pygame.K_e and (pygame.key.get_mods() & pygame.KMOD_CTRL):
                    save_split_dataset_with_all_labels()
                elif event.key == pygame.K_k:
                    if template_mode == "fifa":
                        ok_cfg, cfg_msg = configure_fifa_from_toml()
                        save_message_text = cfg_msg
                        showing_save_message = True
                        save_message_timer = 180 if ok_cfg else 90
                    elif labeling_mode:
                        save_message_text = "Exit Labeling mode first — Template manages keypoints."
                        showing_save_message = True
                        save_message_timer = 90
                    else:
                        chosen = _cycle_template_mode()
                        if chosen == "error":
                            pass
                        elif chosen is None:
                            save_message_text = "Template: cancelled"
                        else:
                            _tpl = _TEMPLATE_LABELS.get(template_mode, template_mode)
                            if template_mode == "free":
                                save_message_text = "Template: Free — variable-length markers"
                            elif template_mode == "fifa":
                                save_message_text = f"Template: {_tpl} — pitch guide. TOML: press K"
                            else:
                                _n = int(fifa_fixed_keypoints) if fifa_fixed_keypoints else 0
                                save_message_text = f"Template: {_tpl} — fixed slots N={_n}"
                        showing_save_message = True
                        save_message_timer = 180 if chosen == "error" else 45
                elif event.key == pygame.K_TAB:
                    if marker_selection_locked:
                        save_message_text = (
                            f"Marker {selected_marker_idx} LOCKED — unlock with B or Lock button"
                        )
                        showing_save_message = True
                        save_message_timer = 45
                        continue
                    if pitch_guide_fifa_mode and fifa_fixed_keypoints:
                        # Internal slot indices are always 0..(N-1). TOML start_keypoint/base_index
                        # only affect numbering in the CSV header and the UI display.
                        start_idx = 0
                        end_idx = max(1, int(fifa_fixed_keypoints)) - 1
                        if pygame.key.get_mods() & pygame.KMOD_SHIFT:
                            if selected_marker_idx < start_idx or selected_marker_idx > end_idx:
                                selected_marker_idx = end_idx
                            else:
                                selected_marker_idx -= 1
                                if selected_marker_idx < start_idx:
                                    selected_marker_idx = end_idx
                        else:
                            if selected_marker_idx < start_idx or selected_marker_idx > end_idx:
                                selected_marker_idx = start_idx
                            else:
                                selected_marker_idx += 1
                                if selected_marker_idx > end_idx:
                                    selected_marker_idx = start_idx
                        save_message_text = (
                            f"FIFA keypoint selected: p{int(fifa_start_keypoint) + selected_marker_idx + int(fifa_index_base)} "
                            f"(slot {selected_marker_idx})"
                        )
                        showing_save_message = True
                        save_message_timer = 45
                        continue
                    # Completely revamped marker navigation
                    if one_line_mode:
                        # Walk the slots of the row (any frame, any video), with one
                        # extra stop, -1, where a click appends the next point.
                        _ol_stops = [*range(len(one_line_markers)), -1]
                        _ol_step = -1 if pygame.key.get_mods() & pygame.KMOD_SHIFT else 1
                        _ol_at = (
                            _ol_stops.index(selected_marker_idx)
                            if selected_marker_idx in _ol_stops
                            else len(_ol_stops) - 1
                        )
                        selected_marker_idx = _ol_stops[(_ol_at + _ol_step) % len(_ol_stops)]
                        if selected_marker_idx < 0:
                            save_message_text = (
                                f"1-line: next click = p{len(one_line_markers)} (new point)"
                            )
                        else:
                            _ol_m = one_line_markers[selected_marker_idx]
                            _ol_from = one_line_marker_source(_ol_m) or f"frame {int(_ol_m[0]) + 1}"
                            save_message_text = (
                                f"p{selected_marker_idx} selected ({_ol_from}): "
                                "click re-places it, right-click removes it"
                            )
                        showing_save_message = True
                        save_message_timer = 90
                    else:
                        # Regular mode navigation
                        # Get indices of all markers in current frame
                        visible_markers = []
                        deleted_markers_in_frame = []

                        for i in range(len(coordinates[frame_count])):
                            if i in deleted_positions[frame_count]:
                                deleted_markers_in_frame.append(i)
                            else:
                                visible_markers.append(i)

                        # Get the max index that could be selected
                        max_index = max(
                            [len(coordinates[frame_count]) - 1]
                            + list(deleted_positions[frame_count])
                            + [-1]
                        )

                        if pygame.key.get_mods() & pygame.KMOD_SHIFT:
                            # Previous marker
                            if selected_marker_idx == -1:
                                # If no selection, go to the last available marker
                                if visible_markers:
                                    selected_marker_idx = max(visible_markers)
                                elif deleted_markers_in_frame:
                                    selected_marker_idx = max(deleted_markers_in_frame)
                                else:
                                    selected_marker_idx = max_index
                            else:
                                # Find the previous marker
                                prev_visible = [
                                    idx for idx in visible_markers if idx < selected_marker_idx
                                ]
                                prev_deleted = [
                                    idx
                                    for idx in deleted_markers_in_frame
                                    if idx < selected_marker_idx
                                ]
                                prev_indices = prev_visible + prev_deleted

                                if prev_indices:
                                    selected_marker_idx = max(prev_indices)
                                else:
                                    # Wrap around to highest marker
                                    all_markers = visible_markers + deleted_markers_in_frame
                                    if all_markers:
                                        selected_marker_idx = max(all_markers)
                                    else:
                                        selected_marker_idx = max_index
                        else:
                            # Next marker
                            if selected_marker_idx == -1:
                                # If no selection, start with the first marker
                                if visible_markers:
                                    selected_marker_idx = min(visible_markers)
                                elif deleted_markers_in_frame:
                                    selected_marker_idx = min(deleted_markers_in_frame)
                                else:
                                    selected_marker_idx = 0
                            else:
                                # Find the next marker
                                next_visible = [
                                    idx for idx in visible_markers if idx > selected_marker_idx
                                ]
                                next_deleted = [
                                    idx
                                    for idx in deleted_markers_in_frame
                                    if idx > selected_marker_idx
                                ]
                                next_indices = next_visible + next_deleted

                                if next_indices:
                                    selected_marker_idx = min(next_indices)
                                else:
                                    # Wrap around to first marker
                                    all_markers = visible_markers + deleted_markers_in_frame
                                    selected_marker_idx = min(all_markers) if all_markers else 0

                elif event.key == pygame.K_b:
                    # Lock/unlock the selected marker so it stays fixed
                    # (TAB, Go KP, R deletes, sequential advance, AI Track target).
                    marker_selection_locked = not marker_selection_locked
                    save_message_text = (
                        f"Marker {selected_marker_idx} LOCKED (TAB / Go KP / AI Track pinned)"
                        if marker_selection_locked
                        else "Marker selection unlocked"
                    )
                    showing_save_message = True
                    save_message_timer = 60

                # Add persistence toggle with 'p' key
                elif event.key == pygame.K_p:
                    persistence_enabled = not persistence_enabled
                    # Show confirmation message
                    save_message_text = (
                        f"Persistence {'enabled' if persistence_enabled else 'disabled'}"
                    )
                    showing_save_message = True
                    save_message_timer = 30

                # Adjust persistence frames with '1', '2', and '3' keys
                # (disabled while Quick Measure owns digit keys 1–0 as live modes).
                elif event.key == pygame.K_1 and not measure_mode:  # Decrease persistence
                    if persistence_enabled:
                        persistence_frames = max(1, persistence_frames - 1)
                        save_message_text = f"Persistence: {persistence_frames} frames"
                        showing_save_message = True
                        save_message_timer = 30

                elif event.key == pygame.K_2 and not measure_mode:  # Increase persistence
                    if persistence_enabled:
                        persistence_frames += 1  # Sem limite máximo
                        save_message_text = f"Persistence: {persistence_frames} frames"
                        showing_save_message = True
                        save_message_timer = 30

                elif event.key == pygame.K_3 and not measure_mode:  # Alternar persistência
                    if not persistence_enabled:
                        # Modo 1: Ativar com persistência completa
                        persistence_enabled = True
                        persistence_frames = total_frames
                        save_message_text = "Full persistence enabled"
                    elif persistence_frames == total_frames:
                        # Modo 2: Mudar de full para número específico de frames
                        persistence_frames = 10
                        save_message_text = f"Persistence: {persistence_frames} frames"
                    else:
                        # Modo 3: Desativar completamente
                        persistence_enabled = False
                        save_message_text = "Persistence disabled"

                    showing_save_message = True
                    save_message_timer = 30

                # Show help dialog with 'h'
                elif event.key == pygame.K_h:
                    show_help_dialog()

                # Open the HTML documentation in the browser with F1 or ?; with REF3D on,
                # the illustrated calibration guide.
                elif event.key in (pygame.K_F1, pygame.K_QUESTION) or (
                    event.key == pygame.K_SLASH and (pygame.key.get_mods() & pygame.KMOD_SHIFT)
                ):
                    open_help_page(
                        ref3d_guide_page(HELP_STATE["lang"]) if ref3d_mode else "getpixelvideo.html"
                    )

                # Define video frequency manually (Hz); P remains persistence only.
                # Ctrl+I toggles VISUAL ↔ INSERT (bare I stays FPS dialog).
                elif event.key == pygame.K_i and (pygame.key.get_mods() & pygame.KMOD_CTRL):
                    _toggle_editor_mode()
                elif event.key == pygame.K_i:
                    save_message_text = _prompt_manual_fps()
                    showing_save_message = True
                    save_message_timer = 120

                # Adicionar novo marcador
                elif event.key == pygame.K_a:
                    add_new_marker()

                # Remover marcador
                elif event.key == pygame.K_r and (pygame.key.get_mods() & pygame.KMOD_SHIFT):
                    save_message_text = toggle_ref3d()
                    showing_save_message = True
                    save_message_timer = 180
                elif event.key == pygame.K_r:
                    remove_marker()

                elif event.key == pygame.K_RIGHTBRACKET:  # ]
                    playback_speed *= 2.0
                    if playback_speed > 16.0:
                        playback_speed = 16.0
                    save_message_text = f"Speed: {playback_speed}X"
                    showing_save_message = True
                    save_message_timer = 30

                # Add Pose detection hotkey 'J'
                elif event.key == pygame.K_j:
                    if not _require_insert():
                        pass
                    elif MEDIAPIPE_AVAILABLE:
                        landmarks = detect_pose_mediapipe(frame)
                        if landmarks:
                            _push_undo()
                            # Ensure coordinate list is large enough
                            if frame_count not in coordinates:
                                coordinates[frame_count] = []

                            # Add points
                            for px, py in landmarks:
                                coordinates[frame_count].append((px, py))

                            save_message_text = f"Pose: Added {len(landmarks)} points"
                            showing_save_message = True
                            save_message_timer = 60
                        else:
                            save_message_text = "Pose: No person detected"
                            showing_save_message = True
                            save_message_timer = 60
                    else:
                        save_message_text = "MediaPipe not installed"
                        showing_save_message = True
                        save_message_timer = 60

                elif event.key == pygame.K_LEFTBRACKET:  # [
                    playback_speed /= 2.0
                    if playback_speed < 0.0625:
                        playback_speed = 0.0625
                    save_message_text = f"Speed: {playback_speed}X"
                    showing_save_message = True
                    save_message_timer = 30

                # Track AI Backbone Weights Hotkey (Ctrl+W, Alt+W, or Ctrl+M)
                elif (
                    event.key == pygame.K_w
                    and (pygame.key.get_mods() & (pygame.KMOD_CTRL | pygame.KMOD_ALT))
                ) or (event.key == pygame.K_m and (pygame.key.get_mods() & pygame.KMOD_CTRL)):
                    select_track_ai_weights()

                # Swap Hotkey (W) and Load Config (Shift+W)
                elif event.key == pygame.K_w:
                    # New Multi-Swap Manager
                    # Loop to allow saving/loading and returning to dialog
                    dialog_rules = active_swap_rules  # Start with current session rules

                    while True:
                        # Call Dialog
                        result = show_multi_swap_dialog(
                            frame_count, total_frames, dialog_rules, labels
                        )

                        if result is None:
                            # Cancelled
                            break

                        if isinstance(result, list):
                            # Apply All (result is the new list of rules)
                            new_rules = result
                            old_rules = active_swap_rules

                            # 1. Revert removed rules (Diff: Old - New)
                            # Swapping is its own inverse, so applying the same rule again undoes it.
                            for r in old_rules:
                                if r not in new_rules:
                                    print(f"Reverting swap: {r}")
                                    coordinates = apply_swap_config(coordinates, [r])

                            # 2. Apply new rules (Diff: New - Old)
                            for r in new_rules:
                                if r not in old_rules:
                                    print(f"Applying new swap: {r}")
                                    coordinates = apply_swap_config(coordinates, [r])

                            # Update session state
                            active_swap_rules = new_rules

                            save_message_text = (
                                f"Swap Rules Updated: {len(active_swap_rules)} active"
                            )
                            showing_save_message = True
                            save_message_timer = 60
                            break  # Close dialog after applying

                        elif isinstance(result, tuple):
                            action, r_data = result
                            if action == "SAVE":
                                # Input filename
                                default_name = (
                                    f"{os.path.basename(video_path).rsplit('.', 1)[0]}_swap.toml"
                                )
                                fname = show_input_dialog("Save Config As:", default_name)
                                if fname:
                                    # Ensure .toml
                                    if not fname.endswith(".toml"):
                                        fname += ".toml"
                                    # Path: use dirname of video
                                    save_path = os.path.join(os.path.dirname(video_path), fname)
                                    save_swap_toml(save_path, r_data)
                                    save_message_text = f"Saved {fname}"
                                    showing_save_message = True
                                    save_message_timer = 60
                                # Loop continues with same rules
                                dialog_rules = r_data

                            elif action == "LOAD":
                                # Select file
                                fpath = pygame_file_dialog(
                                    initial_dir=os.path.dirname(video_path),
                                    file_extensions=[".toml"],
                                    restore_size=(window_width, window_height),
                                )
                                # IMMEDIATE FIX: Restore Dialog Size because we are still in the loop!
                                pygame.display.set_mode((900, 600), pygame.RESIZABLE)

                                if fpath and os.path.exists(fpath):
                                    loaded = load_swap_toml(fpath)
                                    if loaded is not None:
                                        dialog_rules = loaded  # Replace internal dialog state
                                        save_message_text = f"Loaded {len(loaded)} rules"
                                        showing_save_message = True
                                        save_message_timer = 60
                                # Loop continues with loaded rules

                    # RESTORE MAIN WINDOW STATE
                    screen = pygame.display.set_mode(
                        (window_width, window_height + control_panel_height), pygame.RESIZABLE
                    )
                    apply_window_title(video_path, fps)

                # Save & Export Hub hotkey (Ctrl+S)
                elif event.key == pygame.K_s and (pygame.key.get_mods() & pygame.KMOD_CTRL):
                    show_save_menu_dialog()

                # Add sequential mode toggle with 'o' key or bare 's' key (without Ctrl)
                elif (
                    event.key == pygame.K_o or event.key == pygame.K_s
                ):  # Toggle sequential mode with 'o' key or bare 's' key
                    if not one_line_mode:  # Only toggle if not in one-line mode
                        sequential_mode = not sequential_mode
                        save_message_text = (
                            f"Sequential mode {'enabled' if sequential_mode else 'disabled'}"
                        )
                        showing_save_message = True
                        save_message_timer = 30

            elif event.type == pygame.KEYUP:
                if (
                    event.key
                    in (
                        pygame.K_LEFT,
                        pygame.K_RIGHT,
                        pygame.K_UP,
                        pygame.K_DOWN,
                    )
                    and _nav_hold_key == event.key
                ):
                    _nav_hold_key = None
            elif event.type == pygame.MOUSEBUTTONDOWN:
                x, y = event.pos
                if (
                    ref3d_panel_rect is not None
                    and ref3d_panel_rect.collidepoint(x, y)
                    and y < window_height
                    and event.button in (1, 3)
                ):
                    # REF3D panel: Hide / Show, or a click on a row selects that point.
                    hit = next((i for i, r in ref3d_row_rects if r.collidepoint(x, y)), -1)
                    if (
                        event.button == 1
                        and ref3d_toggle_rect is not None
                        and ref3d_toggle_rect.collidepoint(x, y)
                    ):
                        ref3d_panel_open = not ref3d_panel_open
                    elif (
                        event.button == 1
                        and ref3d_guide_rect is not None
                        and ref3d_guide_rect.collidepoint(x, y)
                    ):
                        open_help_page(ref3d_guide_page(HELP_STATE["lang"]))
                        save_message_text = "Guide opened in the web browser"
                        showing_save_message = True
                        save_message_timer = 60
                    elif event.button == 1 and hit >= 0:
                        if hit < len(one_line_markers):
                            selected_marker_idx = hit
                            save_message_text = f"p{hit} selected: click its place on the video"
                        else:
                            selected_marker_idx = -1
                            save_message_text = (
                                f"Points go in order: the next click is p{len(one_line_markers)}"
                                " (A leaves a point empty)"
                            )
                        showing_save_message = True
                        save_message_timer = 60
                    continue
                if kick_panel_obj is not None and kick_run_data is not None and y < window_height:
                    # Kick panel: its buttons, its list wheel, and a click on a player.
                    _kp = kick_panel_obj
                    if _kp.panel_rect(window_width, window_height).collidepoint(x, y):
                        if event.button == 1:
                            _kick_act = _kp.handle_click((x, y))
                            if _kick_act is not None:
                                _kick_msg = _kick_panel_action(_kick_act)
                                if _kick_msg:
                                    save_message_text = _kick_msg
                                    showing_save_message = True
                                    save_message_timer = 240
                        # Buttons 4/5 are the legacy twin of MOUSEWHEEL (which scrolls the panel):
                        # swallowed here so the list does not scroll twice and nothing zooms.
                        continue
                    _ball_actor = (
                        kick_measure.BALL_ID in _kp.selected
                        and _kp.active_person == kick_measure.BALL_ID
                    )
                    if (
                        event.button == 1
                        and _kp.step in (2, 3)
                        and (
                            _kp.layers.get("boxes")
                            or _kp.layers.get("pose")
                            or _kp.layers.get("ball")
                            or _ball_actor
                        )
                        and not measure_mode
                        and not calib_mode
                    ):
                        if _ball_actor:
                            # The ball is the active actor: this click places it (marker p0 of
                            # this frame, in any editor mode); it never selects a person.
                            _kvx, _kvy = screen_to_video_coords(
                                x,
                                y,
                                zoom_level=zoom_level,
                                crop_x=crop_x,
                                crop_y=crop_y,
                                pad_x=pad_x,
                                pad_y=pad_y,
                            )
                            if (
                                isinstance(coordinates, dict)
                                and 0 <= _kvx < original_width
                                and 0 <= _kvy < original_height
                            ):
                                _push_undo()
                                _krow = coordinates.setdefault(frame_count, [])
                                if not _krow:
                                    _krow.append((None, None))
                                _krow[0] = (float(_kvx), float(_kvy))
                                if frame_count in deleted_positions:
                                    deleted_positions[frame_count].discard(0)
                                selected_marker_idx = 0
                                save_message_text = (
                                    f"Ball: p0 at frame {frame_count + 1} "
                                    f"({_kvx:.0f}, {_kvy:.0f}); positions and metrics follow"
                                )
                                showing_save_message = True
                                save_message_timer = 60
                                continue
                        else:
                            _kvx, _kvy = screen_to_video_coords(
                                x,
                                y,
                                zoom_level=zoom_level,
                                crop_x=crop_x,
                                crop_y=crop_y,
                                pad_x=pad_x,
                                pad_y=pad_y,
                            )
                            _kball_run = _kick_run_now() or kick_run_data
                            _kball = _kball_run.ball_uv.get(frame_count) if _kball_run else None
                            _khit = kick_person_hit(
                                kick_run_data,
                                frame_count,
                                _kvx,
                                _kvy,
                                visible=_kp.person_visible,
                                boxes=bool(_kp.layers.get("boxes")),
                                poses_at=(
                                    kick_pose_by_frame.get(frame_count, {})
                                    if _kp.layers.get("pose")
                                    else None
                                ),
                                ball_uv=_kball,
                                ball_radius=18.0 / max(zoom_level, 0.05),
                            )
                            if _khit is not None:
                                _kp.toggle_person(_khit)
                                _kwho = "Ball" if _khit == kick_measure.BALL_ID else f"ID {_khit}"
                                save_message_text = (
                                    f"{_kwho} "
                                    f"{'selected' if _khit in _kp.selected else 'unselected'}"
                                    f" ({len(_kp.selected)} selected)"
                                )
                                if _khit == kick_measure.BALL_ID and _khit in _kp.selected:
                                    save_message_text += ": click on the video now places it (p0)"
                                showing_save_message = True
                                save_message_timer = 60
                                continue
                # Toolbar / control panel: primary (left) button only — ignore
                if freekiki_session is not None and event.button in (1, 3):
                    if event.button == 1 and any(
                        rect.collidepoint(x, y) for rect in freekiki_buttons.values()
                    ):
                        action = next(
                            name
                            for name, rect in freekiki_buttons.items()
                            if rect.collidepoint(x, y)
                        )
                        try:
                            save_message_text = _review_action(action)
                        except (OSError, ValueError, RuntimeError) as exc:
                            save_message_text = f"FreeKiki: {exc}"
                        showing_save_message = True
                        save_message_timer = 180
                        continue
                    elif any(rect.collidepoint(x, y) for rect in freekiki_buttons.values()):
                        continue
                # middle, right, and extra buttons so they cannot fire UI actions.
                if y >= window_height and event.button != 1:
                    pass
                elif y >= window_height:
                    # Clique na área de controles
                    rel_y = y - window_height
                    if open_media_button_rect.collidepoint(x, rel_y):
                        open_another_media()
                    elif kick_button_rect.collidepoint(x, rel_y):
                        # Kick SAM: same as Tpl -> K, without the Tpl dialog
                        save_message_text = _kick_load()
                        showing_save_message = True
                        save_message_timer = 240
                    elif load_button_rect.collidepoint(x, rel_y):
                        # Carregar novo arquivo
                        if editor_mode == "insert":
                            _push_undo()
                        reload_coordinates()
                    elif editor_mode_button_rect.collidepoint(x, rel_y):
                        _toggle_editor_mode()
                    elif restore_button_rect.collidepoint(x, rel_y):
                        _restore_marker_checkpoint()
                    elif template_button_rect.collidepoint(x, rel_y):
                        if labeling_mode:
                            save_message_text = (
                                "Exit Labeling mode first — Template/Mode buttons manage keypoints."
                            )
                            showing_save_message = True
                            save_message_timer = 90
                        else:
                            chosen = _cycle_template_mode()
                            if chosen == "error":
                                pass
                            elif chosen is None:
                                save_message_text = "Template: cancelled"
                            else:
                                _tpl = _TEMPLATE_LABELS.get(template_mode, template_mode)
                                if template_mode == "free":
                                    save_message_text = "Template: Free — variable-length markers"
                                elif template_mode == "fifa":
                                    save_message_text = (
                                        f"Template: {_tpl} — pitch guide on. TOML: press K"
                                    )
                                else:
                                    _n = int(fifa_fixed_keypoints) if fifa_fixed_keypoints else 0
                                    save_message_text = f"Template: {_tpl} — fixed slots N={_n}"
                            showing_save_message = True
                            save_message_timer = 180 if chosen == "error" else 45
                    elif marker_mode_button_rect.collidepoint(x, rel_y):
                        if labeling_mode:
                            save_message_text = (
                                "Exit Labeling mode first — Template/Mode buttons manage keypoints."
                            )
                            showing_save_message = True
                            save_message_timer = 90
                        elif freekiki_session is not None:
                            sequential_mode = not sequential_mode
                            one_line_mode = False
                            save_message_text = (
                                f"Mode: {'Seq' if sequential_mode else 'Mark'} (FreeKiki 49)"
                            )
                            showing_save_message = True
                            save_message_timer = 45
                        else:
                            if one_line_mode:
                                one_line_mode = False
                                sequential_mode = False
                                save_message_text = "Mode: Mark"
                            elif sequential_mode:
                                try:
                                    if template_mode != "free":
                                        _apply_template_mode("free")
                                    sequential_mode = False
                                    one_line_mode = True
                                    selected_marker_idx = -1
                                    save_message_text = "Mode: 1-line (Template free)"
                                except ValueError as exc:
                                    save_message_text = str(exc)
                            else:
                                sequential_mode = True
                                save_message_text = "Mode: Seq"
                                if template_mode != "free":
                                    save_message_text += f" · Template:{template_mode}"
                            showing_save_message = True
                            save_message_timer = 45
                    elif help_button_rect.collidepoint(x, rel_y):
                        show_help_dialog()
                    elif save_button_rect.collidepoint(x, rel_y):
                        show_save_menu_dialog()
                    elif persist_button_rect.collidepoint(x, rel_y):
                        # Remove persistence settings dialog
                        persistence_enabled = not persistence_enabled
                        save_message_text = (
                            f"Persistence {'enabled' if persistence_enabled else 'disabled'}"
                        )
                        showing_save_message = True
                        save_message_timer = 30
                    elif mouse_play_button_rect.collidepoint(x, rel_y):
                        if not one_line_mode:  # Only toggle if not in one-line mode
                            auto_marking_mode = not auto_marking_mode
                            if auto_marking_mode:
                                save_message_text = (
                                    "MousePlay tracking ON: press Space to play & track with mouse"
                                )
                            else:
                                save_message_text = "MousePlay tracking disabled"
                            showing_save_message = True
                            save_message_timer = 45
                    elif click_pass_button_rect.collidepoint(x, rel_y):
                        if not one_line_mode:
                            click_pass_mode = not click_pass_mode
                            save_message_text = (
                                f"ClickPass {'enabled' if click_pass_mode else 'disabled'}"
                            )
                            showing_save_message = True
                            save_message_timer = 30
                    elif labeling_button_rect.collidepoint(x, rel_y):
                        labeling_mode = not labeling_mode
                        if labeling_mode:
                            # Disable other modes when labeling is active
                            one_line_mode = False
                            auto_marking_mode = False
                            sequential_mode = False
                            pitch_guide_mode = False
                            measure_mode = False
                            calib_mode = False
                            save_message_text = (
                                "LABELING MODE: Click and DRAG to draw boxes. Press Z to undo."
                            )
                        else:
                            save_message_text = "Labeling mode disabled"
                        showing_save_message = True
                        save_message_timer = 90
                    elif calib_button_rect.collidepoint(x, rel_y):
                        save_message_text = _toggle_calib_mode()
                        showing_save_message = True
                        save_message_timer = 90
                    elif ref3d_button_rect.collidepoint(x, rel_y):
                        save_message_text = toggle_ref3d()
                        showing_save_message = True
                        save_message_timer = 180
                    elif measure_button_rect.collidepoint(x, rel_y):
                        save_message_text = _toggle_measure_mode()
                        showing_save_message = True
                        save_message_timer = 90
                    elif measure_overlay_toggle_rect.collidepoint(x, rel_y):
                        show_measure_overlay = not show_measure_overlay
                        save_message_text = (
                            "Measure overlay ON — values drawn on image"
                            if show_measure_overlay
                            else "Measure overlay OFF — values hidden"
                        )
                        showing_save_message = True
                        save_message_timer = 90
                    elif measure_clear_button_rect.collidepoint(x, rel_y):
                        if quickmeasure_session is None:
                            save_message_text = "Measure: nothing to clear"
                        else:
                            save_message_text = quickmeasure_session.clear_measure_feedback()
                        showing_save_message = True
                        save_message_timer = 60
                    elif fps_button_rect.collidepoint(x, rel_y):
                        save_message_text = _prompt_manual_fps()
                        showing_save_message = True
                        save_message_timer = 120
                    elif speed_unit_button_rect.collidepoint(x, rel_y):
                        save_message_text = _cycle_speed_unit()
                        showing_save_message = True
                        save_message_timer = 90
                    elif guide_toggle_rect.collidepoint(x, rel_y) or guide_button_rect.collidepoint(
                        x, rel_y
                    ):
                        want = not pitch_guide_mode
                        if want:
                            if template_mode == "free":
                                pitch_guide_mode = False
                                save_message_text = "Guide not available in Template: Free"
                            elif template_mode == "fifa":
                                # Guide always prefers soccerfield_kiki.csv (visual walk/mark).
                                pitch_guide_points, pitch_guide_source = _load_pitch_guide_points(
                                    prefer_fifa_dataset=False
                                )
                                labeling_mode = False
                                one_line_mode = False
                                auto_marking_mode = False
                                sequential_mode = False
                                click_pass_mode = False
                                measure_mode = False
                                calib_mode = False
                                if pitch_guide_points:
                                    pitch_guide_mode = True
                                    save_message_text = _pitch_guide_status_message("GUIDE ON: ")
                                else:
                                    save_message_text = (
                                        "Guide (soccerfield): no field CSV found in models/"
                                    )
                                    pitch_guide_mode = False
                            elif template_mode == "mediapipe":
                                pitch_guide_mode = True
                                save_message_text = "GUIDE ON: MediaPipe Pose skeleton"
                            else:
                                pitch_guide_mode = True
                                save_message_text = "GUIDE ON: YOLO Pose (COCO-17) skeleton"
                        else:
                            pitch_guide_mode = False
                            save_message_text = "Guide disabled"
                        showing_save_message = True
                        save_message_timer = 120
                    elif tracking_csv_button_rect.collidepoint(x, rel_y):
                        # Load tracking CSV
                        load_tracking_csv()
                    elif bbox_coords_button_rect.collidepoint(x, rel_y):
                        # Convert bbox/contour to coords CSVs
                        load_bbox_and_export_coords()
                    elif track_rts_button_rect.collidepoint(x, rel_y):
                        # Track AI: toggle live tracking (or Shift+Click for full batch RTS).
                        # TOML config: use Cfg button or Ctrl+T (not right-click).
                        _mods_click = pygame.key.get_mods()
                        if _mods_click & pygame.KMOD_SHIFT:
                            run_ai_batch_tracking()
                        else:
                            toggle_track_ai()
                    elif track_deep_button_rect.collidepoint(x, rel_y):
                        toggle_track_ai_deep()
                    elif track_net_button_rect.collidepoint(x, rel_y):
                        _open_ai_net_window()
                    elif track_shape_button_rect.collidepoint(x, rel_y):
                        if track_ai_shape == "point":
                            track_ai_shape = "circle"
                        elif track_ai_shape == "circle":
                            track_ai_shape = "box"
                        else:
                            track_ai_shape = "point"
                        if track_ai_params is not None:
                            track_ai_params.tracking_shape = track_ai_shape
                        if live_tracker is not None and hasattr(live_tracker, "params"):
                            live_tracker.params.tracking_shape = track_ai_shape
                        save_message_text = f"Track AI Shape: {track_ai_shape.capitalize()}"
                        showing_save_message = True
                        save_message_timer = 60
                    elif track_cfg_button_rect.collidepoint(x, rel_y):
                        _handle_track_ai_toml_dialog()
                    elif track_weights_button_rect.collidepoint(x, rel_y):
                        choose_track_ai_weights()
                    elif show_tracking_indicator_rect.collidepoint(x, rel_y):
                        # Toggle show tracking
                        show_tracking = not show_tracking
                        save_message_text = (
                            f"Tracking display {'enabled' if show_tracking else 'disabled'}"
                        )
                        showing_save_message = True
                        save_message_timer = 60
                    elif rename_markers_button_rect.collidepoint(x, rel_y):
                        ok_rn, msg_rn = rename_marker_slots_dialog()
                        save_message_text = msg_rn
                        showing_save_message = True
                        save_message_timer = 120 if ok_rn else 60
                    elif dataset_button_rect.collidepoint(x, rel_y):
                        # Load dataset folder (next Save appends; multi-video). Same as F7.
                        load_dataset_folder()
                    elif goto_marker_button_rect.collidepoint(x, rel_y):
                        ok_go, msg_go = _goto_marker_dialog()
                        save_message_text = msg_go
                        showing_save_message = True
                        save_message_timer = 60 if ok_go else 45
                    elif lock_marker_button_rect.collidepoint(x, rel_y):
                        marker_selection_locked = not marker_selection_locked
                        save_message_text = (
                            f"Marker {selected_marker_idx} LOCKED (TAB / Go KP / AI Track pinned)"
                            if marker_selection_locked
                            else "Marker selection unlocked"
                        )
                        showing_save_message = True
                        save_message_timer = 60
                    elif delete_range_button_rect.collidepoint(x, rel_y):
                        ok_del, msg_del = _delete_marker_range_dialog()
                        save_message_text = msg_del
                        showing_save_message = True
                        save_message_timer = 90 if ok_del else 60
                    elif gap_fill_button_rect.collidepoint(x, rel_y):
                        ok_gap, msg_gap = _gap_fill_marker_dialog()
                        save_message_text = msg_gap
                        showing_save_message = True
                        save_message_timer = 120 if ok_gap else 75
                    elif swap_range_button_rect.collidepoint(x, rel_y):
                        ok_swap, msg_swap = _swap_marker_range_dialog()
                        save_message_text = msg_swap
                        showing_save_message = True
                        save_message_timer = 120 if ok_swap else 70
                    elif geom_tracker_button_rect.collidepoint(x, rel_y):
                        ok_geom, msg_geom = _run_geometric_tracker_action()
                        save_message_text = msg_geom
                        showing_save_message = True
                        save_message_timer = 150 if ok_geom else 90
                    elif marker_timeline_rect.collidepoint(x, rel_y):
                        dragging_marker_timeline = True
                        paused = True
                        denom_nav = (
                            total_frames
                            if total_frames and total_frames > 0
                            else max(1, frame_count + 1)
                        )
                        timeline_drag_mf_snapshot = sorted_frames_with_visible_markers(
                            coordinates=coordinates,
                            deleted_positions=deleted_positions,
                            one_line_mode=one_line_mode,
                            one_line_markers=one_line_markers,
                            deleted_markers=deleted_markers,
                            total_frames=total_frames,
                        )
                        frame_count = frame_index_from_marker_timeline_x(
                            mouse_x=x,
                            strip_left=slider_x,
                            strip_width=slider_width,
                            denom_frames=denom_nav,
                            marked_sorted=timeline_drag_mf_snapshot,
                        )
                        if total_frames and total_frames > 0:
                            frame_count = max(0, min(frame_count, total_frames - 1))
                        save_message_text = f"Timeline → frame {frame_count + 1}"
                        showing_save_message = True
                        save_message_timer = 40
                    elif help_web_button_rect.collidepoint(x, rel_y):
                        # Open documentation in browser
                        open_help_page("getpixelvideo.html")

                    elif slider_y <= rel_y <= slider_y + slider_height:
                        dragging_slider = True
                        rel_x = x - slider_x
                        rel_x = max(0, min(rel_x, slider_width))
                        denom_frames = (
                            total_frames
                            if total_frames and total_frames > 0
                            else max(1, frame_count + 1)
                        )
                        # Map slider position proportionally; clamp when total_frames unknown
                        if total_frames and total_frames > 0:
                            # Both ends inclusive: the right end of the bar is the last frame.
                            frame_count = scrub_frame_from_x(rel_x, slider_width, total_frames)
                        else:
                            frame_count = max(0, int((rel_x / slider_width) * denom_frames))
                        paused = True
                else:
                    # Clique na área do vídeo
                    video_x, video_y = screen_to_video_coords(
                        x,
                        y,
                        zoom_level=zoom_level,
                        crop_x=crop_x,
                        crop_y=crop_y,
                        pad_x=pad_x,
                        pad_y=pad_y,
                    )

                    if calib_mode and quick_measure_calibrating and quickmeasure_draft is not None:
                        # CALIB mode: these clicks build the calibration.
                        if event.button == 1:
                            try:
                                quickmeasure_draft.add_point(video_x, video_y)
                            except quickmeasure.QuickMeasureError as exc:
                                save_message_text = f"Calibration: {exc}"
                            else:
                                save_message_text = quickmeasure_draft.instructions()
                            showing_save_message = True
                            save_message_timer = 90
                        elif event.button == 3:  # Right click: undo calibration point
                            if quickmeasure_draft.undo_last():
                                save_message_text = quickmeasure_draft.instructions()
                            else:
                                save_message_text = "Calibration: no points to remove"
                            showing_save_message = True
                            save_message_timer = 60
                        elif event.button == 2:  # Middle click: still allow panning
                            scrolling = True
                            pygame.mouse.get_rel()
                    elif measure_mode and quickmeasure_session is not None:
                        quickmeasure_session.fps = fps
                        if event.button == 1:  # Left click: live-mode or free point
                            if quickmeasure_session.active_mode is not None:
                                try:
                                    save_message_text, _done = quickmeasure_session.add_live_point(
                                        frame_count, video_x, video_y
                                    )
                                except quickmeasure.QuickMeasureError as exc:
                                    save_message_text = f"Measure: {exc}"
                            else:
                                quickmeasure_session.push_measure_undo()
                                n_pts = quickmeasure_session.add_point(
                                    frame_count, video_x, video_y
                                )
                                x_real, y_real = quickmeasure_session.points_dataframe().iloc[-1][
                                    ["x_real", "y_real"]
                                ]
                                save_message_text = (
                                    f"Measure: point {n_pts} @ frame {frame_count + 1} = "
                                    f"({x_real:.3f}, {y_real:.3f}) "
                                    f"{quickmeasure_session.unit_label} "
                                    f"— press 1–6 to choose a measure mode"
                                )
                            showing_save_message = True
                            save_message_timer = 60
                        elif event.button == 3:  # Right click: undo draft / last measure step
                            save_message_text = quickmeasure_session.undo_measure()
                            if (
                                save_message_text == "Measure: undo"
                                and quickmeasure_session.active_mode
                            ):
                                save_message_text = quickmeasure_session.live_mode_status()
                            showing_save_message = True
                            save_message_timer = 45
                        elif event.button == 2:  # Middle click: still allow panning
                            scrolling = True
                            pygame.mouse.get_rel()
                    elif event.button == 1:  # Left click
                        if not _require_insert():
                            pass
                        elif labeling_mode:
                            # Start drawing bounding box
                            drawing_box = True
                            box_start_pos = (video_x, video_y)
                            current_box_rect = None
                        elif (
                            track_ai_active
                            and track_ai_shape in ("circle", "box", "rectangle")
                            and not one_line_mode
                            and not measure_mode
                            and not calib_mode
                        ):
                            # Drag to define circle/box size; marker placed at centroid on release
                            track_shape_dragging = True
                            track_shape_drag_origin = (float(video_x), float(video_y))
                            track_shape_drag_current = (float(video_x), float(video_y))
                        elif one_line_mode:
                            # REF3D with a [videos] entry: this video's next empty point,
                            # not the next number in the list.
                            if ref3d_mode and selected_marker_idx < 0:
                                _r3_target = _ref3d_video_target()
                                if _r3_target >= 0:
                                    while len(one_line_markers) < _r3_target:
                                        one_line_markers.append((frame_count, None, None))
                                    selected_marker_idx = _r3_target
                            # Append the next point, or re-place the selected one.
                            _push_undo()
                            _ol_idx = one_line_place(
                                one_line_markers,
                                deleted_markers,
                                selected_marker_idx,
                                frame_count,
                                video_x,
                                video_y,
                            )
                            if not marker_selection_locked:
                                selected_marker_idx = -1
                            save_message_text = (
                                f"p{_ol_idx} @ frame {frame_count + 1} "
                                f"({video_x:.0f}, {video_y:.0f}) - next click = "
                                f"p{len(one_line_markers)}"
                            )
                            showing_save_message = True
                            save_message_timer = 60
                        else:
                            _push_undo()
                            placed_marker_idx = -1
                            if sequential_mode:
                                # FIFA fixed-keypoint sequential:
                                # - always write into the currently selected slot (0..N-1)
                                # - then advance selection by 1 (wrap only after the last)
                                # This guarantees you can mark the last keypoint (e.g. 31/31)
                                # without creating an out-of-range phantom slot.
                                if pitch_guide_fifa_mode and fifa_fixed_keypoints:
                                    n_fixed = max(1, int(fifa_fixed_keypoints))
                                    target_idx = selected_marker_idx
                                    if target_idx < 0 or target_idx >= n_fixed:
                                        target_idx = 0
                                    # Ensure row is exactly N slots (so we never grow beyond template).
                                    while len(coordinates[frame_count]) < n_fixed:
                                        coordinates[frame_count].append((None, None))
                                    coordinates[frame_count][target_idx] = (video_x, video_y)
                                    deleted_positions[frame_count].discard(target_idx)
                                    placed_marker_idx = target_idx

                                    if not marker_selection_locked:
                                        selected_marker_idx = target_idx + 1
                                        if selected_marker_idx >= n_fixed:
                                            selected_marker_idx = 0
                                    else:
                                        selected_marker_idx = target_idx
                                else:
                                    # Generic sequential (non-fixed): keep legacy behaviour.
                                    if selected_marker_idx >= 0:
                                        row = coordinates[frame_count]
                                        if selected_marker_idx < len(row):
                                            x_c, y_c = row[selected_marker_idx]
                                            slot_empty = (
                                                selected_marker_idx
                                                in deleted_positions[frame_count]
                                                or x_c is None
                                                or y_c is None
                                            )
                                        else:
                                            slot_empty = True
                                        if marker_selection_locked:
                                            target_idx = selected_marker_idx
                                        else:
                                            target_idx = (
                                                selected_marker_idx
                                                if slot_empty
                                                else selected_marker_idx + 1
                                            )
                                    else:
                                        target_idx = len(coordinates[frame_count])

                                    while len(coordinates[frame_count]) <= target_idx:
                                        coordinates[frame_count].append((None, None))
                                    coordinates[frame_count][target_idx] = (video_x, video_y)
                                    placed_marker_idx = target_idx
                                    selected_marker_idx = target_idx  # Auto-select the new marker
                                    deleted_positions[frame_count].discard(target_idx)
                            else:
                                # Use existing marker selection logic
                                if selected_marker_idx >= 0:
                                    # Update existing marker
                                    while len(coordinates[frame_count]) <= selected_marker_idx:
                                        coordinates[frame_count].append((None, None))
                                    coordinates[frame_count][selected_marker_idx] = (
                                        video_x,
                                        video_y,
                                    )
                                    placed_marker_idx = selected_marker_idx
                                    if selected_marker_idx in deleted_positions[frame_count]:
                                        deleted_positions[frame_count].remove(selected_marker_idx)
                                else:
                                    # Add new marker at the end
                                    coordinates[frame_count].append((video_x, video_y))
                                    selected_marker_idx = len(coordinates[frame_count]) - 1
                                    placed_marker_idx = selected_marker_idx

                            # Track AI live anchoring and retraining on marker placement
                            if track_ai_active and frame is not None:
                                if live_tracker is None:
                                    # ARMED state: initial click anchors and initializes AI tracker
                                    try:
                                        from vaila.tracking import AITracker, AITrackerParameters

                                        if track_ai_use_deep:
                                            _var = "resnet50"
                                            _wp = ""
                                            if track_ai_params is not None:
                                                _var = (
                                                    getattr(
                                                        track_ai_params,
                                                        "resnet_variant",
                                                        "resnet50",
                                                    )
                                                    or "resnet50"
                                                )
                                                _wp = (
                                                    getattr(
                                                        track_ai_params, "deep_weights_path", ""
                                                    )
                                                    or ""
                                                )
                                            _ensured = _ensure_track_ai_backbone_weights(
                                                _var, weights_path=_wp, interactive=True
                                            )
                                            if _ensured is None:
                                                track_ai_use_deep = False
                                                print(
                                                    ">> Track AI: Deep NN disabled "
                                                    "(no local backbone weights)."
                                                )

                                        if track_ai_params is not None:
                                            params = copy.deepcopy(track_ai_params)
                                        else:
                                            params = AITrackerParameters(
                                                search_window=(140, 140),
                                                block_window=(36, 36),
                                                similarity_threshold=0.45,
                                                template_update_threshold=0.70,
                                                spatial_sigma=22.0,
                                                template_learning_rate=0.12,
                                                use_mask=True,
                                            )
                                        params.use_deep_features = track_ai_use_deep
                                        params.deep_weight = 0.25 if track_ai_use_deep else 0.0
                                        params.tracking_shape = track_ai_shape
                                        if track_ai_params is not None and getattr(
                                            track_ai_params, "deep_weights_path", ""
                                        ):
                                            params.deep_weights_path = (
                                                track_ai_params.deep_weights_path
                                            )
                                        tracker = AITracker(parameters=params)
                                        _ai_tracker_prepare(tracker, placed_marker_idx)
                                        tracker.set_reference(
                                            frame, (video_x, video_y), frame_idx=frame_count
                                        )
                                        live_tracker = tracker
                                        live_track_target_marker = placed_marker_idx
                                        live_track_last_frame = frame_count
                                        track_ai_lost_streak = 0
                                        print(
                                            f">> AI Track [ON]: Initial anchor set @ f{frame_count + 1} for m{placed_marker_idx}."
                                        )
                                        save_message_text = f"AI Track: Initial anchor set @ f{frame_count + 1} (m{placed_marker_idx})"
                                        showing_save_message = True
                                        save_message_timer = 120
                                    except Exception as ex_init:
                                        print(f"AI Track initial anchor error: {ex_init}")
                                elif placed_marker_idx == live_track_target_marker:
                                    try:
                                        if hasattr(live_tracker, "update_from_correction"):
                                            live_tracker.update_from_correction(
                                                frame, (video_x, video_y), frame_count
                                            )
                                        else:
                                            live_tracker.add_anchor(
                                                frame, (video_x, video_y), frame_count
                                            )
                                            live_tracker.retrain_online_model()
                                            live_tracker.set_reference(
                                                frame,
                                                (video_x, video_y),
                                                frame_idx=frame_count,
                                                reset_online=False,
                                            )
                                        live_track_last_frame = frame_count
                                        track_ai_lost_streak = 0
                                        n_anch = len(getattr(live_tracker, "anchors", []))
                                        save_message_text = (
                                            f"AI Track: Added anchor @ f{frame_count + 1} "
                                            f"(m{placed_marker_idx}, {n_anch} anchors)"
                                        )
                                        showing_save_message = True
                                        save_message_timer = 90
                                    except Exception as ex_anch:
                                        print(f"AI Track online retraining error: {ex_anch}")

                            # Feature: ClickPass logic (advances frame on any marker placement)
                            if click_pass_mode:
                                # Visual Feedback: Redraw placed marker dot before advancing
                                screen_cx, screen_cy = video_to_screen_coords(
                                    video_x,
                                    video_y,
                                    zoom_level=zoom_level,
                                    crop_x=crop_x,
                                    crop_y=crop_y,
                                    pad_x=pad_x,
                                    pad_y=pad_y,
                                )

                                pygame.draw.circle(screen, (0, 255, 0), (screen_cx, screen_cy), 5)
                                pygame.display.flip()

                                pygame.time.delay(120)  # Brief 120ms visual confirmation

                                frame_count = min(frame_count + 1, total_frames - 1)
                                paused = True

                    elif event.button == 3 and freekiki_session is not None and not one_line_mode:
                        # FreeKiki correction: right-click picks the nearest point or ghost,
                        # so the next left-click moves it (Del hides it).
                        picked = _pick_freekiki_point(video_x, video_y)
                        if picked is None:
                            save_message_text = (
                                "Right-click on a point to select it (Del = not visible)"
                            )
                        else:
                            selected_marker_idx = picked
                            save_message_text = (
                                f"Selected p{picked} {freekiki_session['names'][picked]}: "
                                "left-click to place it"
                            )
                        showing_save_message = True
                        save_message_timer = 60

                    elif event.button == 3:  # Right click
                        # Remove currently selected marker (not the last one).
                        remove_marker()
                        # Reset selection if we removed the selected marker.
                        # clamp_selected_marker_index() keeps a locked
                        # selection pinned regardless of the current
                        # frame's marker count.
                        if one_line_mode:
                            selected_marker_idx = clamp_selected_marker_index_sparse(
                                selected_marker_idx,
                                marker_selection_locked,
                                one_line_selectable_indices(one_line_markers, selected_marker_idx),
                            )
                        else:
                            cur_list = (
                                coordinates.get(frame_count)
                                if isinstance(coordinates, dict)
                                else None
                            )
                            selected_marker_idx = clamp_selected_marker_index(
                                selected_marker_idx,
                                marker_selection_locked,
                                len(cur_list) if isinstance(cur_list, list) else 0,
                            )

                    elif event.button == 2:  # Middle click for panning
                        scrolling = True
                        pygame.mouse.get_rel()  # Zera o acumulador de movimento relativo para pan contínuo

            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 2:
                    scrolling = False
                elif event.button == 1:
                    dragging_slider = False
                    dragging_marker_timeline = False
                    timeline_drag_mf_snapshot = None
                    # Finalize AI Track shape drag (circle/box size → block_window + centroid marker)
                    if (
                        track_shape_dragging
                        and track_shape_drag_origin is not None
                        and _can_edit_markers()
                    ):
                        x, y = event.pos
                        if y < window_height and frame is not None:
                            video_x, video_y = screen_to_video_coords(
                                x,
                                y,
                                zoom_level=zoom_level,
                                crop_x=crop_x,
                                crop_y=crop_y,
                                pad_x=pad_x,
                                pad_y=pad_y,
                            )
                            track_shape_drag_current = (float(video_x), float(video_y))
                            ox, oy = track_shape_drag_origin
                            cx, cy = track_shape_drag_current
                            if track_ai_shape == "circle":
                                radius = max(6.0, float(np.hypot(cx - ox, cy - oy)))
                                bw = max(12, int(round(radius * 2)))
                                bh = bw
                            else:
                                bw = max(12, int(round(abs(cx - ox) * 2)))
                                bh = max(12, int(round(abs(cy - oy) * 2)))
                            center = (float(ox), float(oy))
                            from vaila.tracking import AITracker, AITrackerParameters

                            if track_ai_params is None:
                                track_ai_params = AITrackerParameters(
                                    search_window=(max(140, bw * 4), max(140, bh * 4)),
                                    block_window=(bw, bh),
                                    similarity_threshold=0.45,
                                    template_update_threshold=0.70,
                                    spatial_sigma=22.0,
                                    template_learning_rate=0.12,
                                    use_mask=True,
                                    use_deep_features=track_ai_use_deep,
                                    deep_weight=0.25 if track_ai_use_deep else 0.0,
                                    tracking_shape=track_ai_shape,
                                )
                            else:
                                track_ai_params.block_window = (bw, bh)
                                sw0, sh0 = track_ai_params.search_window
                                track_ai_params.search_window = (
                                    max(sw0, bw * 3),
                                    max(sh0, bh * 3),
                                )
                                track_ai_params.tracking_shape = track_ai_shape
                            patch = None
                            try:
                                tmp = AITracker(parameters=copy.deepcopy(track_ai_params))
                                patch = tmp.extract_patch(frame, center, (bw, bh))
                                cx_c, cy_c = AITracker.compute_shape_centroid(
                                    patch, track_ai_shape, bw, bh
                                )
                                marker_xy = (
                                    center[0] - bw / 2.0 + cx_c,
                                    center[1] - bh / 2.0 + cy_c,
                                )
                            except Exception:
                                marker_xy = center

                            target_idx = (
                                selected_marker_idx
                                if selected_marker_idx >= 0
                                else live_track_target_marker
                            )
                            if target_idx < 0:
                                target_idx = 0
                            selected_marker_idx = target_idx
                            _push_undo()
                            if coordinates is None:
                                coordinates = {i: [] for i in range(total_frames)}
                            while len(coordinates[frame_count]) <= target_idx:
                                coordinates[frame_count].append((None, None))
                            coordinates[frame_count][target_idx] = (
                                float(marker_xy[0]),
                                float(marker_xy[1]),
                            )
                            deleted_positions[frame_count].discard(target_idx)

                            try:
                                if track_ai_use_deep and live_tracker is None:
                                    _var = (
                                        getattr(track_ai_params, "resnet_variant", "resnet50")
                                        or "resnet50"
                                    )
                                    _wp = getattr(track_ai_params, "deep_weights_path", "") or ""
                                    _ensured = _ensure_track_ai_backbone_weights(
                                        _var, weights_path=_wp, interactive=True
                                    )
                                    if _ensured is None:
                                        track_ai_use_deep = False
                                        print(
                                            ">> Track AI: Deep NN disabled "
                                            "(no local backbone weights)."
                                        )
                                params = copy.deepcopy(track_ai_params)
                                params.use_deep_features = track_ai_use_deep
                                params.deep_weight = 0.25 if track_ai_use_deep else 0.0
                                params.tracking_shape = track_ai_shape
                                if track_ai_params is not None and getattr(
                                    track_ai_params, "deep_weights_path", ""
                                ):
                                    params.deep_weights_path = track_ai_params.deep_weights_path
                                if live_tracker is None:
                                    tracker = AITracker(parameters=params)
                                    _ai_tracker_prepare(tracker, target_idx)
                                    tracker.set_reference(
                                        frame,
                                        (float(marker_xy[0]), float(marker_xy[1])),
                                        frame_idx=frame_count,
                                    )
                                    live_tracker = tracker
                                else:
                                    live_tracker.params = params
                                    if hasattr(live_tracker, "_apply_shape_mask"):
                                        live_tracker._apply_shape_mask()
                                    live_tracker.update_from_correction(
                                        frame,
                                        (float(marker_xy[0]), float(marker_xy[1])),
                                        frame_count,
                                    )
                                live_track_target_marker = target_idx
                                live_track_last_frame = frame_count
                                track_ai_lost_streak = 0
                                save_message_text = (
                                    f"AI Track Shp:{track_ai_shape} size={bw}x{bh} "
                                    f"@ centroid ({marker_xy[0]:.0f},{marker_xy[1]:.0f})"
                                )
                                showing_save_message = True
                                save_message_timer = 120
                                print(f">> {save_message_text}")
                            except Exception as ex_shp:
                                print(f">> AI Track shape drag error: {ex_shp}")
                        track_shape_dragging = False
                        track_shape_drag_origin = None
                        track_shape_drag_current = None
                    elif track_shape_dragging:
                        track_shape_dragging = False
                        track_shape_drag_origin = None
                        track_shape_drag_current = None
                    # Finalize bounding box if drawing
                    elif (
                        labeling_mode
                        and drawing_box
                        and box_start_pos is not None
                        and _can_edit_markers()
                    ):
                        x, y = event.pos
                        if y < window_height:  # Only if released in video area
                            video_x, video_y = screen_to_video_coords(
                                x,
                                y,
                                zoom_level=zoom_level,
                                crop_x=crop_x,
                                crop_y=crop_y,
                                pad_x=pad_x,
                                pad_y=pad_y,
                            )

                            # Calculate box coordinates
                            x1, y1 = box_start_pos
                            x2, y2 = video_x, video_y

                            # Normalize coordinates (handle drag direction)
                            box_x = min(x1, x2)
                            box_y = min(y1, y2)
                            box_w = abs(x2 - x1)
                            box_h = abs(y2 - y1)

                            # Validate box (minimum size threshold)
                            if box_w >= 5 and box_h >= 5:
                                # Ensure coordinates are within video bounds
                                box_x = max(0, min(box_x, original_width - 1))
                                box_y = max(0, min(box_y, original_height - 1))
                                box_w = min(box_w, original_width - box_x)
                                box_h = min(box_h, original_height - box_y)

                                _push_undo()
                                # Initialize frame list if needed
                                if frame_count not in bboxes:
                                    bboxes[frame_count] = []

                                # Add box to current frame
                                bboxes[frame_count].append(
                                    {
                                        "x": box_x,
                                        "y": box_y,
                                        "w": box_w,
                                        "h": box_h,
                                        "label": current_label,
                                    }
                                )

                        # Reset drawing state
                        drawing_box = False
                        box_start_pos = None
                        current_box_rect = None
                    elif drawing_box:
                        drawing_box = False
                        box_start_pos = None
                        current_box_rect = None

            elif event.type == pygame.MOUSEMOTION:
                if scrolling:
                    rel_dx, rel_dy = pygame.mouse.get_rel()
                    offset_x = max(0, min(zoomed_width - window_width, offset_x - rel_dx))
                    offset_y = max(0, min(zoomed_height - window_height, offset_y - rel_dy))
                elif track_shape_dragging and track_shape_drag_origin is not None:
                    x, y = event.pos
                    if y < window_height:
                        video_x, video_y = screen_to_video_coords(
                            x,
                            y,
                            zoom_level=zoom_level,
                            crop_x=crop_x,
                            crop_y=crop_y,
                            pad_x=pad_x,
                            pad_y=pad_y,
                        )
                        track_shape_drag_current = (float(video_x), float(video_y))
                elif labeling_mode and drawing_box and box_start_pos is not None:
                    # Update preview box while dragging
                    x, y = event.pos
                    if y < window_height:  # Only if mouse is in video area
                        video_x, video_y = screen_to_video_coords(
                            x,
                            y,
                            zoom_level=zoom_level,
                            crop_x=crop_x,
                            crop_y=crop_y,
                            pad_x=pad_x,
                            pad_y=pad_y,
                        )

                        # Calculate box coordinates
                        x1, y1 = box_start_pos
                        x2, y2 = video_x, video_y

                        # Normalize coordinates
                        box_x = min(x1, x2)
                        box_y = min(y1, y2)
                        box_w = abs(x2 - x1)
                        box_h = abs(y2 - y1)

                        # Convert to screen coordinates for preview
                        screen_x, screen_y = video_to_screen_coords(
                            box_x,
                            box_y,
                            zoom_level=zoom_level,
                            crop_x=crop_x,
                            crop_y=crop_y,
                            pad_x=pad_x,
                            pad_y=pad_y,
                        )
                        screen_w = int(box_w * zoom_level)
                        screen_h = int(box_h * zoom_level)

                        # Create preview rect
                        current_box_rect = pygame.Rect(screen_x, screen_y, screen_w, screen_h)

                if dragging_slider:
                    rel_x = event.pos[0] - slider_x
                    rel_x = max(0, min(rel_x, slider_width))
                    tf_int = int(total_frames or 0)
                    denom_frames = tf_int if tf_int > 0 else max(1, frame_count + 1)
                    if tf_int > 0:
                        # Both ends inclusive: dragging to the right end shows the last frame.
                        frame_count = scrub_frame_from_x(rel_x, slider_width, tf_int)
                    else:
                        frame_count = max(0, int((rel_x / slider_width) * denom_frames))
                    paused = True
                elif dragging_marker_timeline:
                    mx = event.pos[0]
                    tf_int = int(total_frames or 0)
                    denom_nav = tf_int if tf_int > 0 else max(1, frame_count + 1)
                    mf_drag = timeline_drag_mf_snapshot or sorted_frames_with_visible_markers(
                        coordinates=coordinates,
                        deleted_positions=deleted_positions,
                        one_line_mode=one_line_mode,
                        one_line_markers=one_line_markers,
                        deleted_markers=deleted_markers,
                        total_frames=tf_int,
                    )
                    frame_count = frame_index_from_marker_timeline_x(
                        mouse_x=mx,
                        strip_left=slider_x,
                        strip_width=slider_width,
                        denom_frames=denom_nav,
                        marked_sorted=mf_drag,
                    )
                    if tf_int > 0:
                        frame_count = max(0, min(frame_count, tf_int - 1))
                    paused = True

            elif event.type == pygame.MOUSEWHEEL:
                if kick_panel_obj is not None and kick_panel_obj.handle_wheel(
                    pygame.mouse.get_pos(), int(event.y)
                ):
                    continue  # the wheel over the Kick panel scrolls its lists, no zoom
                # Zoom on Scroll
                # event.y > 0 means scroll up (zoom in)
                # event.y < 0 means scroll down (zoom out)

                old_zoom = zoom_level
                zoom_factor = 1.1

                if event.y > 0:
                    zoom_level = min(10.0, zoom_level * zoom_factor)
                elif event.y < 0:
                    zoom_level = max(0.1, zoom_level / zoom_factor)

                # Adjust offsets to keep view centered on mouse if possible
                mx, my = pygame.mouse.get_pos()
                if my < window_height:  # Only if in video area
                    # Center zoom on mouse cursor (account for letterbox pads)
                    old_zw = int(original_width * old_zoom)
                    old_zh = int(original_height * old_zoom)
                    old_pad_x, old_pad_y = compute_letterbox_pads(
                        old_zw, old_zh, window_width, window_height
                    )
                    target_vx = (mx - old_pad_x + offset_x) / old_zoom
                    target_vy = (my - old_pad_y + offset_y) / old_zoom

                    zoomed_width = original_width * zoom_level
                    zoomed_height = original_height * zoom_level
                    new_pad_x, new_pad_y = compute_letterbox_pads(
                        int(zoomed_width), int(zoomed_height), window_width, window_height
                    )
                    offset_x = (target_vx * zoom_level) - (mx - new_pad_x)
                    offset_y = (target_vy * zoom_level) - (my - new_pad_y)

                    # Clamp offsets
                    if zoomed_width > window_width:
                        offset_x = max(0, min(zoomed_width - window_width, offset_x))
                    else:
                        offset_x = 0

                    if zoomed_height > window_height:
                        offset_y = max(0, min(zoomed_height - window_height, offset_y))
                    else:
                        offset_y = 0

                save_message_text = f"Zoom: {zoom_level:.2f}X"
                showing_save_message = True
                save_message_timer = 30

        # Hold-to-repeat arrow navigation (paused only)
        if freekiki_session is not None:
            _review_sync(_review_before_events)
        if paused and _nav_hold_key is not None:
            pressed = pygame.key.get_pressed()
            if not pressed[_nav_hold_key]:
                _nav_hold_key = None
            else:
                now_ms = pygame.time.get_ticks()
                if now_ms - _nav_hold_started_ms >= _NAV_HOLD_DELAY_MS:
                    is_ud = _nav_hold_key in (pygame.K_UP, pygame.K_DOWN)
                    repeat_ms = _NAV_HOLD_REPEAT_UD_MS if is_ud else _NAV_HOLD_REPEAT_LR_MS
                    if now_ms - _nav_hold_last_ms >= repeat_ms:
                        if _nav_hold_key == pygame.K_RIGHT:
                            frame_count = min(frame_count + 1, total_frames - 1)
                        elif _nav_hold_key == pygame.K_LEFT:
                            frame_count = max(frame_count - 1, 0)
                        elif _nav_hold_key == pygame.K_UP:
                            frame_count = min(frame_count + nav_jump_frames, total_frames - 1)
                        elif _nav_hold_key == pygame.K_DOWN:
                            frame_count = max(frame_count - nav_jump_frames, 0)
                        _nav_hold_last_ms = now_ms
                        if track_ai_active and live_tracker is not None:
                            # Seek+track so the marker follows hold-repeat nav (←→/↑↓)
                            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count)
                            ret_nav, frame_nav = cap.read()
                            if ret_nav and frame_nav is not None:
                                last_valid_frame = frame_nav
                                _perform_live_ai_tracking(frame_count, frame_nav)

        if freekiki_session is not None and frame_count != review_nav["last_frame"]:
            frame_count = _skip_discarded(review_nav["last_frame"], frame_count)
        review_nav["last_frame"] = frame_count

        if paused:
            # Se pausado, não limitamos a taxa de FPS para que a interface seja responsiva
            clock.tick(60)  # Taxa de atualização da interface
        else:
            # Se em reprodução, limitamos à taxa de FPS do vídeo
            clock.tick(fps)

    # Every way out of the window (quit, Esc, close, F8 / video switch, kick or FreeKiki
    # switch) lands here: save what AI Track learned even if it is still ON (defect 2).
    _persist_ai_tracker("exit")

    if switch_to_video:
        if freekiki_session is not None:
            freekiki_api.save_review_session(freekiki_session)
        cap.release()
        # Do not pygame.quit() so run_getpixelvideo can reopen with new video
        # 1-line mode on: the points go to the next video (one calibration row built
        # over several videos). Each one keeps the name of the video it was clicked in.
        carried_one_line = None
        if one_line_mode and (
            ref3d_mode or one_line_live_indices(one_line_markers, deleted_markers)
        ):
            carried_one_line = {
                "markers": one_line_carry(one_line_markers, video_path),
                "deleted": set(deleted_markers),
                "editor_mode": editor_mode,
                "ref3d": (
                    {"template": ref3d_template, "points": ref3d_points, "source": ref3d_source}
                    if ref3d_mode
                    else None
                ),
            }
        return (
            "switch_video",
            switch_to_video,
            current_dataset_dir,
            labeling_mode,
            switch_freekiki_run,
            carried_one_line,
            switch_kick_run,
            speed_display_unit,  # the Spd choice goes to the next video too
        )

    cap.release()
    pygame.quit()

    if freekiki_session is not None:
        _review_sync_all()
        freekiki_api.save_review_session(freekiki_session)
        with contextlib.suppress(Exception):
            freekiki_api.export_reviewed_session(freekiki_session)
            save_coordinates(
                video_path,
                coordinates,
                total_frames,
                deleted_positions,
                is_sequential=False,
                fixed_keypoints_count=49,
                coord_format="float",
                coord_decimals=2,
            )

    if saved:
        print("Coordinates were saved.")
    else:
        print("Coordinates were not saved.")


def is_yolo_dataset(path):
    """
    Check if a path is a YOLO dataset directory (AnyLabeling format).

    Expected structure:
    - images/ (or train/images/, val/images/, test/images/)
    - labels/ (or train/labels/, val/labels/, test/labels/)
    - classes.txt (optional)

    Args:
        path: Path to check

    Returns:
        tuple: (is_yolo_dataset, images_dir, labels_dir, classes_file) or (False, None, None, None)
    """
    if not os.path.isdir(path):
        return False, None, None, None

    # Check for standard YOLO structure
    images_dir = None
    labels_dir = None
    classes_file = None

    # Check for root-level images/labels
    if os.path.isdir(os.path.join(path, "images")) and os.path.isdir(os.path.join(path, "labels")):
        images_dir = os.path.join(path, "images")
        labels_dir = os.path.join(path, "labels")
    # Check for train/val/test structure
    elif os.path.isdir(os.path.join(path, "train", "images")) and os.path.isdir(
        os.path.join(path, "train", "labels")
    ):
        # Use train set by default
        images_dir = os.path.join(path, "train", "images")
        labels_dir = os.path.join(path, "train", "labels")

    if images_dir and labels_dir:
        # Check for classes.txt
        classes_file = os.path.join(path, "classes.txt")
        if not os.path.exists(classes_file):
            classes_file = None
        return True, images_dir, labels_dir, classes_file

    return False, None, None, None


def load_yolo_dataset(dataset_path, video_path, total_frames, video_width, video_height):
    """
    Load YOLO dataset labels and convert bounding boxes to point coordinates.

    YOLO format: class_id center_x center_y width height (all normalized 0-1)
    Converts to: center points of bounding boxes as markers

    Args:
        dataset_path: Path to YOLO dataset directory
        video_path: Path to video file (to match frame names)
        total_frames: Total number of frames in video
        video_width: Video width in pixels
        video_height: Video height in pixels

    Returns:
        dict: Coordinates dictionary {frame_index: [(x, y), ...]}
    """
    is_yolo, images_dir, labels_dir, classes_file = is_yolo_dataset(dataset_path)

    if not is_yolo:
        return None

    print("Detected YOLO dataset structure:")
    print(f"  Images directory: {images_dir}")
    print(f"  Labels directory: {labels_dir}")
    if classes_file:
        print(f"  Classes file: {classes_file}")

    # Load class names if available
    class_names = []
    if classes_file and os.path.exists(classes_file):
        try:
            with open(classes_file, encoding="utf-8") as f:
                class_names = [line.strip() for line in f if line.strip()]
            print(f"  Found {len(class_names)} classes: {class_names}")
        except Exception as e:
            print(f"  Warning: Could not read classes.txt: {e}")

    # Get video base name to match with label files
    os.path.splitext(os.path.basename(video_path))[0]

    # Initialize coordinates dictionary
    coordinates = {i: [] for i in range(total_frames)}

    # Get list of label files
    label_files = [f for f in os.listdir(labels_dir) if f.endswith(".txt")]

    if not label_files:
        print(f"  Warning: No .txt label files found in {labels_dir}")
        return coordinates

    print(f"  Found {len(label_files)} label files")

    # Process each label file
    matched_frames = 0
    for label_file in label_files:
        label_path = os.path.join(labels_dir, label_file)

        # Try to match label file with video frame
        # Label files might be named: frame_000001.txt, image001.txt, etc.
        frame_num = None

        # Try to extract frame number from filename
        # Remove extension and try different patterns
        base_name = os.path.splitext(label_file)[0]

        # Pattern 1: frame_XXXXXX or frame_XXX
        if "frame_" in base_name.lower():
            try:
                frame_str = base_name.lower().split("frame_")[-1]
                frame_num = int(frame_str)
            except ValueError:
                pass

        # Pattern 2: imageXXX or imgXXX
        if frame_num is None:
            numbers = re.findall(r"\d+", base_name)
            if numbers:
                with suppress(ValueError):
                    # Use the last number found (usually the frame number)
                    frame_num = int(numbers[-1])

        # Pattern 3: Just a number
        if frame_num is None:
            with suppress(ValueError):
                frame_num = int(base_name)

        # If still no match, try to match by image filename
        if frame_num is None:
            # Check if corresponding image exists
            image_extensions = [".jpg", ".jpeg", ".png", ".bmp"]
            for ext in image_extensions:
                image_file = base_name + ext
                image_path = os.path.join(images_dir, image_file)
                if os.path.exists(image_path):
                    # Try to extract frame number from image filename
                    img_base = os.path.splitext(image_file)[0]
                    numbers = re.findall(r"\d+", img_base)
                    if numbers:
                        try:
                            frame_num = int(numbers[-1])
                            break
                        except ValueError:
                            pass

        if frame_num is None or frame_num < 0 or frame_num >= total_frames:
            # Skip if we can't determine frame number or it's out of range
            continue

        # Read YOLO label file
        try:
            with open(label_path, encoding="utf-8") as f:
                lines = f.readlines()

            frame_points = []
            for line in lines:
                line = line.strip()
                if not line:
                    continue

                parts = line.split()
                if len(parts) < 5:
                    continue

                try:
                    int(parts[0])
                    center_x_norm = float(parts[1])  # Normalized 0-1
                    center_y_norm = float(parts[2])  # Normalized 0-1
                    float(parts[3])  # Normalized 0-1
                    float(parts[4])  # Normalized 0-1

                    # Convert normalized coordinates to pixel coordinates
                    center_x = center_x_norm * video_width
                    center_y = center_y_norm * video_height

                    # Add center point as marker
                    frame_points.append((center_x, center_y))

                except (ValueError, IndexError) as e:
                    print(f"  Warning: Skipping invalid line in {label_file}: {line} ({e})")
                    continue

            if frame_points:
                coordinates[frame_num] = frame_points
                matched_frames += 1

        except Exception as e:
            print(f"  Warning: Error reading {label_file}: {e}")
            continue

    print(f"  Successfully loaded {matched_frames} frames with annotations")
    total_annotations = sum(len(coords) for coords in coordinates.values())
    print(f"  Total bounding boxes converted: {total_annotations}")

    return coordinates


def _vaila_pitch_p_indices_from_columns(columns: Any) -> list[int]:
    """Return sorted keypoint indices ``N`` parsed from ``pN_x`` column names."""
    found: set[int] = set()
    for col in columns:
        if not isinstance(col, str):
            continue
        if col.startswith("p") and col.endswith("_x"):
            mid = col[1:-2]
            try:
                found.add(int(mid))
            except ValueError:
                continue
    return sorted(found)


def load_vaila_p_xy_markers_df(
    df: Any, *, total_frames: int
) -> tuple[dict[int, list[Any]], list[str]]:
    """Parse ``frame`` + ``pN_x`` / ``pN_y`` into slot-aligned per-frame lists.

    Column index ``N`` maps to list slot ``N - min(indices)``, so FIFA **0-based**
    templates (``p0_x`` = ``top_left_corner`` / YOLO kp 0) round-trip correctly.
    Legacy **1-based** exports (``p1_x`` …) still map list slot 0 to ``p1``.
    """
    kp_ids = _vaila_pitch_p_indices_from_columns(df.columns)
    if not kp_ids:
        raise ValueError("no pN_x columns found")
    if "frame" not in df.columns:
        raise ValueError("no frame column")

    min_kp, max_kp = kp_ids[0], kp_ids[-1]
    n_slots = max_kp - min_kp + 1
    coordinates: dict[int, list[Any]] = {i: [] for i in range(total_frames)}

    for _, row in df.iterrows():
        try:
            frame_raw = row.get("frame", 0)
            frame_num = int(frame_raw) if pd.notna(frame_raw) else 0
        except (TypeError, ValueError):
            frame_num = 0

        pts: list[Any] = [(None, None)] * n_slots
        for k in kp_ids:
            slot = k - min_kp
            x_val = row.get(f"p{k}_x")
            y_val = row.get(f"p{k}_y")
            try:
                if pd.notna(x_val) and pd.notna(y_val):
                    pts[slot] = (float(x_val), float(y_val))
                else:
                    pts[slot] = (None, None)
            except (TypeError, ValueError):
                pts[slot] = (None, None)

        coordinates[frame_num] = pts

    labels = [f"Pixel {i}" for i in range(min_kp, max_kp + 1)]
    return coordinates, labels


def _frame_column_from_df(df: Any) -> str | None:
    """Return likely frame-index column for marker CSVs."""
    exact_candidates = ("frame", "frame_index", "Frame", "FRAME", "frame_number", "frame_num")
    for col in exact_candidates:
        if col in df.columns:
            return col
    for col in df.columns:
        if isinstance(col, str) and "frame" in col.lower():
            return col
    if len(df.columns) > 0:
        first = df.columns[0]
        series = pd.to_numeric(df[first], errors="coerce")
        if series.notna().all():
            diffs = series.diff().dropna()
            if series.iloc[0] in (0, 1) and (diffs >= 0).all():
                return str(first)
    return None


def _ordered_xy_column_pairs(df: Any) -> list[tuple[str, str, str]]:
    """Return ordered (label, x_col, y_col) pairs for named/pN marker CSVs.

    Supports both ``name_x/name_y`` (MediaPipe/vailá modern) and ``namex/namey``
    (legacy p1x/p1y style). ``*_z``/``*z`` columns are ignored.
    """
    columns = [str(c) for c in df.columns]
    column_set = set(columns)
    pairs: list[tuple[str, str, str]] = []
    seen: set[str] = set()

    for col in columns:
        low = col.lower()
        if low in {"frame", "frame_index", "frame_number", "frame_num"}:
            continue
        label = ""
        y_col = ""
        if low.endswith("_x"):
            label = col[:-2]
            y_col = f"{label}_y"
        elif low.endswith("x") and len(col) > 1 and not low.endswith(("max", "min")):
            label = col[:-1]
            y_col = f"{label}y"
        if not label or label in seen or y_col not in column_set:
            continue
        pairs.append((label, col, y_col))
        seen.add(label)
    return pairs


def _detect_xy_scale(
    df: Any,
    pairs: list[tuple[str, str, str]],
    *,
    input_file: str = "",
    video_width: int | float | None = None,
    video_height: int | float | None = None,
) -> tuple[float, float, str]:
    """Infer whether x/y coordinates are normalized and return scale factors."""
    filename_lower = input_file.lower()
    if "_pixel" in filename_lower or "pixel" in filename_lower:
        return 1.0, 1.0, "pixel"

    sample_cols = [col for _, x_col, y_col in pairs[: min(8, len(pairs))] for col in (x_col, y_col)]
    is_norm = False
    if sample_cols:
        with suppress(Exception):
            sample_vals = pd.concat(
                [pd.to_numeric(df[c], errors="coerce").dropna().head(200) for c in sample_cols]
            )
            if not sample_vals.empty:
                max_val = float(sample_vals.max())
                min_val = float(sample_vals.min())
                is_norm = max_val <= 1.2 and min_val >= -0.2
                print(
                    f"Coordinate range: {min_val:.3f} to {max_val:.3f} - "
                    f"{'Normalized' if is_norm else 'Pixel'}"
                )

    if "_norm" in filename_lower or "normalized" in filename_lower:
        is_norm = True
    if is_norm and video_width and video_height:
        return float(video_width), float(video_height), "normalized"
    if is_norm:
        return 1.0, 1.0, "normalized (video size unavailable; kept 0..1)"
    return 1.0, 1.0, "pixel"


def load_named_xy_markers_df(
    df: Any,
    *,
    total_frames: int,
    input_file: str = "",
    video_width: int | float | None = None,
    video_height: int | float | None = None,
) -> tuple[dict[int, list[Any]], list[str], str]:
    """Load marker CSVs with ordered named x/y columns.

    Intended for ``markerless_2d_analysis.py`` outputs such as
    ``frame_index,nose_x,nose_y,nose_z,...`` and similar CSVs with meaningful
    landmark names. Column order defines marker order.
    """
    frame_col = _frame_column_from_df(df)
    if frame_col is None:
        raise ValueError(
            "Could not identify frame column. Expected 'frame'/'frame_index' or a first numeric frame column."
        )
    pairs = _ordered_xy_column_pairs(df)
    if not pairs:
        raise ValueError(
            "Could not identify x/y landmark columns. Expected pairs like 'nose_x,nose_y' or 'p1x,p1y'."
        )

    sx, sy, coord_kind = _detect_xy_scale(
        df,
        pairs,
        input_file=input_file,
        video_width=video_width,
        video_height=video_height,
    )
    coordinates: dict[int, list[Any]] = {i: [] for i in range(total_frames)}
    labels = [label for label, _, _ in pairs]
    loaded_rows = 0

    for row_idx, row in df.iterrows():
        try:
            frame_raw = row.get(frame_col, row_idx)
            frame_num = int(frame_raw) if pd.notna(frame_raw) else int(row_idx)
        except (TypeError, ValueError):
            print(f"Warning: invalid frame value at row {row_idx}; row skipped")
            continue
        if frame_num < 0 or frame_num >= total_frames:
            continue

        pts: list[Any] = []
        for _, x_col, y_col in pairs:
            x_val = row.get(x_col)
            y_val = row.get(y_col)
            try:
                if pd.notna(x_val) and pd.notna(y_val):
                    pts.append((float(x_val) * sx, float(y_val) * sy))
                else:
                    pts.append((None, None))
            except (TypeError, ValueError):
                pts.append((None, None))
        coordinates[frame_num] = pts
        loaded_rows += 1

    msg = f"named x/y CSV ({len(labels)} landmarks, {coord_kind}, {loaded_rows} rows)"
    return coordinates, labels, msg


def load_marker_csv_df(
    df: Any,
    *,
    total_frames: int,
    input_file: str = "",
    video_width: int | float | None = None,
    video_height: int | float | None = None,
) -> tuple[dict[int, list[Any]], list[str], str]:
    """Load supported marker CSV layouts into getpixelvideo coordinate rows."""
    kp_cols = _vaila_pitch_p_indices_from_columns(df.columns)
    if "frame" in df.columns and kp_cols:
        coordinates, labels = load_vaila_p_xy_markers_df(df, total_frames=total_frames)
        msg = f"vailá pN_x/pN_y CSV ({len(labels)} keypoints)"
        return coordinates, labels, msg

    coordinates, labels, msg = load_named_xy_markers_df(
        df,
        total_frames=total_frames,
        input_file=input_file,
        video_width=video_width,
        video_height=video_height,
    )
    return coordinates, labels, msg


# ============================================================================
# Smart tracking CSV detection + bbox -> marker anchor helpers
#
# Recognised formats (auto-detected by column names):
#
#   * "sam_tracks"        SAM3 ``sam_tracks.csv``
#                         frame, obj_id, x_px, y_px, w_px, h_px, [score, cx_px, cy_px]
#   * "sam_frames_meta"   SAM3 ``sam_frames_meta.csv`` (normalised 0..1)
#                         frame, box_x_<oid>, box_y_<oid>, box_w_<oid>, box_h_<oid>, prob_<oid>
#   * "sam_points"        SAM3 ``sam_points.csv``   (already marker format)
#                         frame, p1_x, p1_y, [p1_cx, p1_cy, p1_mx, p1_my], p2_x, p2_y, ...
#   * "yolo_multi"        vailá YOLO ``all_id_detection.csv`` style
#                         Frame, X_min_<label>, Y_min_<label>, X_max_<label>, Y_max_<label>, ...
#   * "yolo_single"       per-id YOLO export (``person_id_01.csv``)
#                         Frame, X_min, Y_min, X_max, Y_max, [Confidence, Label, ID]
#   * "sapiens_pose_long" Sapiens2 ``*_sapiens_vaila.csv``
#                         frame, person_id, kpt_idx, x, y, [score]
#   * "sapiens_tracks"    legacy Sapiens2 ``sapiens_tracks.csv``
#                         frame, stable_id, x1, y1, x2, y2, [mean_kpt_score]
# ============================================================================

_BBOX_ANCHOR_ALIASES: dict[str, str] = {
    "1": "center",
    "c": "center",
    "center": "center",
    "2": "bottom",
    "b": "bottom",
    "bottom": "bottom",
    "foot": "bottom",
    "3": "top",
    "t": "top",
    "top": "top",
    "head": "top",
    "4": "left",
    "l": "left",
    "left": "left",
    "5": "right",
    "r": "right",
    "right": "right",
    "6": "top-left",
    "tl": "top-left",
    "top-left": "top-left",
    "7": "top-right",
    "tr": "top-right",
    "top-right": "top-right",
    "8": "bottom-left",
    "bl": "bottom-left",
    "bottom-left": "bottom-left",
    "9": "bottom-right",
    "br": "bottom-right",
    "bottom-right": "bottom-right",
}


def _anchor_xy_from_bbox(
    x1: float, y1: float, x2: float, y2: float, anchor: str
) -> tuple[float, float]:
    """Compute (x, y) anchor coordinate for a bbox (top-left x1y1, bottom-right x2y2).

    Supported anchor names: ``center``, ``bottom`` (bottom-center / foot),
    ``top`` (top-center), ``left`` (center-left), ``right`` (center-right),
    ``top-left``, ``top-right``, ``bottom-left``, ``bottom-right``.
    """
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    a = (anchor or "center").strip().lower()
    a = _BBOX_ANCHOR_ALIASES.get(a, a)
    if a == "center":
        return cx, cy
    if a == "bottom":
        return cx, y2
    if a == "top":
        return cx, y1
    if a == "left":
        return x1, cy
    if a == "right":
        return x2, cy
    if a == "top-left":
        return x1, y1
    if a == "top-right":
        return x2, y1
    if a == "bottom-left":
        return x1, y2
    if a == "bottom-right":
        return x2, y2
    return cx, cy


def _detect_frame_col(columns: list[str]) -> str | None:
    """Return the frame column name regardless of capitalisation."""
    for c in columns:
        if str(c).strip().lower() in {"frame", "frame_index", "frame_number", "frame_num"}:
            return str(c)
    return None


def _sapiens_long_to_marker_df(
    df: Any,
    person_id: int,
    *,
    kpt_thr: float = 0.0,
) -> Any:
    """Pivot Sapiens2 long pose CSV to wide marker layout for ``load_marker_csv_df``."""
    cols_lower = {str(c).lower(): str(c) for c in df.columns}
    frame_col = _detect_frame_col([str(c) for c in df.columns])
    if frame_col is None:
        raise ValueError("no frame column in Sapiens2 long pose CSV")
    pid_col = cols_lower.get("person_id")
    kidx_col = cols_lower.get("kpt_idx")
    x_col = cols_lower.get("x")
    y_col = cols_lower.get("y")
    sc_col = cols_lower.get("score")
    if not all([pid_col, kidx_col, x_col, y_col]):
        raise ValueError("missing Sapiens2 long pose columns (person_id,kpt_idx,x,y)")

    sub = df[pd.to_numeric(df[pid_col], errors="coerce") == person_id].copy()
    if sub.empty:
        raise ValueError(f"no rows for person_id={person_id}")

    kpt_series = pd.to_numeric(sub[kidx_col], errors="coerce").dropna()
    if kpt_series.empty:
        raise ValueError(f"no keypoints for person_id={person_id}")
    n_kp = int(kpt_series.max()) + 1

    frame_vals = sorted(pd.to_numeric(sub[frame_col], errors="coerce").dropna().unique())
    rows: list[dict[str, Any]] = []
    for fr_raw in frame_vals:
        fr = int(fr_raw)
        row: dict[str, Any] = {"frame": fr}
        for i in range(n_kp):
            row[f"kp{i:03d}_x"] = ""
            row[f"kp{i:03d}_y"] = ""
        fr_mask = pd.to_numeric(sub[frame_col], errors="coerce") == fr
        for _, r in sub.loc[fr_mask].iterrows():
            try:
                ki = int(float(r[kidx_col]))
                sc = float(r[sc_col]) if sc_col and pd.notna(r.get(sc_col)) else 1.0
                if sc < kpt_thr:
                    continue
                row[f"kp{ki:03d}_x"] = f"{float(r[x_col]):.4f}"
                row[f"kp{ki:03d}_y"] = f"{float(r[y_col]):.4f}"
            except (TypeError, ValueError):
                continue
        rows.append(row)
    return pd.DataFrame(rows)


def _detect_tracking_format(df: Any) -> str:
    """Classify a tracking CSV by its column names. Returns format key or ``""``.

    See module docstring above for the recognised format keys.
    """
    cols = [str(c) for c in df.columns]
    cols_lower = {c.lower() for c in cols}
    has_frame = _detect_frame_col(cols) is not None

    if has_frame:
        sapiens_long_required = {"person_id", "kpt_idx", "x", "y"}
        if sapiens_long_required.issubset(cols_lower):
            return "sapiens_pose_long"

        sam_tracks_required = {"obj_id", "x_px", "y_px", "w_px", "h_px"}
        if sam_tracks_required.issubset(cols_lower):
            return "sam_tracks"

        if {"stable_id", "x1", "y1", "x2", "y2"}.issubset(cols_lower):
            return "sapiens_tracks"

        meta_pat = re.compile(r"^box_x_\d+$", re.IGNORECASE)
        if any(meta_pat.match(c) for c in cols):
            return "sam_frames_meta"

        pn_pat = re.compile(r"^p\d+_x$", re.IGNORECASE)
        if any(pn_pat.match(c) for c in cols):
            return "sam_points"

        if {"x_min", "y_min", "x_max", "y_max"}.issubset(cols_lower):
            return "yolo_single"

        suffix_pat = re.compile(r"^X_min_(.+)$")
        if any(suffix_pat.match(c) for c in cols):
            return "yolo_multi"

    return ""


def _iter_bboxes_from_df(
    df: Any,
    fmt: str,
    *,
    video_width: int | float | None = None,
    video_height: int | float | None = None,
) -> list[dict[str, Any]]:
    """Yield uniform ``{frame, obj_id, x1, y1, x2, y2, label}`` rows from any
    supported tracking CSV. Returns ``[]`` for unsupported formats.

    Coordinates are returned in **pixel space**. For ``sam_frames_meta`` the
    normalised fractions are scaled by ``video_width`` / ``video_height``; if
    those are missing the function returns ``[]`` so callers can fall back.
    """
    out: list[dict[str, Any]] = []
    frame_col = _detect_frame_col([str(c) for c in df.columns])
    if frame_col is None:
        return out
    cols_lower = {str(c).lower(): str(c) for c in df.columns}

    if fmt == "sam_tracks":
        x_col = cols_lower.get("x_px")
        y_col = cols_lower.get("y_px")
        w_col = cols_lower.get("w_px")
        h_col = cols_lower.get("h_px")
        oid_col = cols_lower.get("obj_id")
        if not (x_col and y_col and w_col and h_col and oid_col):
            return out
        score_col = cols_lower.get("score")
        for _, row in df.iterrows():
            try:
                fr = int(float(row[frame_col]))
                oid = int(float(row[oid_col]))
                x = float(row[x_col])
                y = float(row[y_col])
                w = float(row[w_col])
                h = float(row[h_col])
            except (TypeError, ValueError):
                continue
            if not (np.isfinite([x, y, w, h]).all() and w > 0 and h > 0):
                continue
            out.append(
                {
                    "frame": fr,
                    "obj_id": oid,
                    "x1": x,
                    "y1": y,
                    "x2": x + w,
                    "y2": y + h,
                    "label": f"id{oid}",
                    "score": float(row[score_col])
                    if score_col and pd.notna(row.get(score_col))
                    else 1.0,
                }
            )
        return out

    if fmt == "sam_frames_meta":
        if not video_width or not video_height:
            return out
        W = float(video_width)
        H = float(video_height)
        pat = re.compile(r"^box_x_(\d+)$", re.IGNORECASE)
        oid_columns: list[tuple[int, str, str, str, str, str | None]] = []
        for c in df.columns:
            m = pat.match(str(c))
            if not m:
                continue
            oid = int(m.group(1))
            suffix = m.group(1)
            x_col = str(c)
            y_col = f"box_y_{suffix}"
            w_col = f"box_w_{suffix}"
            h_col = f"box_h_{suffix}"
            p_col = f"prob_{suffix}"
            if {y_col, w_col, h_col}.issubset(df.columns):
                oid_columns.append(
                    (oid, x_col, y_col, w_col, h_col, p_col if p_col in df.columns else None)
                )
        for _, row in df.iterrows():
            try:
                fr = int(float(row[frame_col]))
            except (TypeError, ValueError):
                continue
            for oid, x_col, y_col, w_col, h_col, p_col in oid_columns:
                x = row.get(x_col)
                y = row.get(y_col)
                w = row.get(w_col)
                h = row.get(h_col)
                if not (pd.notna(x) and pd.notna(y) and pd.notna(w) and pd.notna(h)):
                    continue
                try:
                    xf = float(x) * W
                    yf = float(y) * H
                    wf = float(w) * W
                    hf = float(h) * H
                except (TypeError, ValueError):
                    continue
                if not (np.isfinite([xf, yf, wf, hf]).all() and wf > 0 and hf > 0):
                    continue
                out.append(
                    {
                        "frame": fr,
                        "obj_id": oid,
                        "x1": xf,
                        "y1": yf,
                        "x2": xf + wf,
                        "y2": yf + hf,
                        "label": f"id{oid}",
                        "score": float(row[p_col]) if p_col and pd.notna(row.get(p_col)) else 1.0,
                    }
                )
        return out

    if fmt == "sapiens_tracks":
        sid_col = cols_lower.get("stable_id")
        x1c = cols_lower.get("x1")
        y1c = cols_lower.get("y1")
        x2c = cols_lower.get("x2")
        y2c = cols_lower.get("y2")
        score_col = cols_lower.get("mean_kpt_score") or cols_lower.get("score")
        if not all([sid_col, x1c, y1c, x2c, y2c]):
            return out
        for _, row in df.iterrows():
            try:
                fr = int(float(row[frame_col]))
                oid = int(float(row[sid_col]))
                x1 = float(row[x1c])
                y1 = float(row[y1c])
                x2 = float(row[x2c])
                y2 = float(row[y2c])
            except (TypeError, ValueError, KeyError):
                continue
            if not (np.isfinite([x1, y1, x2, y2]).all() and x2 > x1 and y2 > y1):
                continue
            out.append(
                {
                    "frame": fr,
                    "obj_id": oid,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "label": f"id{oid}",
                    "score": float(row[score_col])
                    if score_col and pd.notna(row.get(score_col))
                    else 1.0,
                }
            )
        return out

    if fmt == "yolo_single":
        x1c = cols_lower.get("x_min")
        y1c = cols_lower.get("y_min")
        x2c = cols_lower.get("x_max")
        y2c = cols_lower.get("y_max")
        id_col = cols_lower.get("id") or cols_lower.get("tracker_id") or cols_lower.get("track_id")
        lbl_col = cols_lower.get("label")
        conf_col = cols_lower.get("confidence") or cols_lower.get("conf")
        for _, row in df.iterrows():
            try:
                fr = int(float(row[frame_col]))
                x1 = float(row[x1c])
                y1 = float(row[y1c])
                x2 = float(row[x2c])
                y2 = float(row[y2c])
            except (TypeError, ValueError, KeyError):
                continue
            if not (np.isfinite([x1, y1, x2, y2]).all() and x2 > x1 and y2 > y1):
                continue
            oid = 0
            if id_col and pd.notna(row.get(id_col)):
                with suppress(ValueError, TypeError):
                    oid = int(float(row[id_col]))
            out.append(
                {
                    "frame": fr,
                    "obj_id": oid,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "label": str(row[lbl_col])
                    if lbl_col and pd.notna(row.get(lbl_col))
                    else "object",
                    "score": float(row[conf_col])
                    if conf_col and pd.notna(row.get(conf_col))
                    else 1.0,
                }
            )
        return out

    if fmt == "yolo_multi":
        suffix_pat = re.compile(r"^X_min_(.+)$")
        suffixes: list[str] = []
        for c in df.columns:
            m = suffix_pat.match(str(c))
            if m:
                suffixes.append(m.group(1))
        for _, row in df.iterrows():
            try:
                fr = int(float(row[frame_col]))
            except (TypeError, ValueError):
                continue
            for suffix in suffixes:
                x1c = f"X_min_{suffix}"
                y1c = f"Y_min_{suffix}"
                x2c = f"X_max_{suffix}"
                y2c = f"Y_max_{suffix}"
                if not all(c in df.columns for c in (x1c, y1c, x2c, y2c)):
                    continue
                if not (
                    pd.notna(row.get(x1c))
                    and pd.notna(row.get(y1c))
                    and pd.notna(row.get(x2c))
                    and pd.notna(row.get(y2c))
                ):
                    continue
                try:
                    x1 = float(row[x1c])
                    y1 = float(row[y1c])
                    x2 = float(row[x2c])
                    y2 = float(row[y2c])
                except (TypeError, ValueError):
                    continue
                if not (np.isfinite([x1, y1, x2, y2]).all() and x2 > x1 and y2 > y1):
                    continue
                oid = 0
                id_match = re.search(r"id[_\s]*(\d+)", suffix, re.IGNORECASE)
                if id_match:
                    with suppress(ValueError, TypeError):
                        oid = int(id_match.group(1))
                out.append(
                    {
                        "frame": fr,
                        "obj_id": oid,
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "label": suffix,
                        "score": 1.0,
                    }
                )
        return out

    return out


def bboxes_to_marker_coordinates(
    bboxes: list[dict[str, Any]],
    *,
    total_frames: int,
    anchor: str = "bottom",
) -> tuple[dict[int, list[Any]], list[str]]:
    """Convert a flat list of bbox rows to vailá marker coordinates + labels.

    Each unique ``obj_id`` is mapped to a stable slot (sorted ascending). For
    each frame, slots without a detection are filled with ``(None, None)``.
    The point per bbox uses :func:`_anchor_xy_from_bbox` (``anchor`` controls
    center / bottom-center / top-center / left / right / corners).
    """
    if not bboxes:
        return {i: [] for i in range(max(0, total_frames))}, []

    oids = sorted({int(b["obj_id"]) for b in bboxes})
    slot_by_oid = {oid: i for i, oid in enumerate(oids)}
    n_slots = len(oids)
    coordinates: dict[int, list[Any]] = {
        i: [(None, None)] * n_slots for i in range(max(0, total_frames))
    }
    for b in bboxes:
        fr = int(b["frame"])
        if fr < 0 or fr >= total_frames:
            continue
        slot = slot_by_oid[int(b["obj_id"])]
        x, y = _anchor_xy_from_bbox(
            float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"]), anchor
        )
        coordinates[fr][slot] = (x, y)
    labels = [f"id{oid}" for oid in oids]
    return coordinates, labels


def parse_contours_json(file_path):
    """Parse JSON or JSONL format contours, supporting gzip compressed files (.gz)."""
    import gzip
    import json
    from pathlib import Path

    file_path = Path(file_path)
    is_gz = file_path.suffix == ".gz"
    real_suffix = Path(file_path.stem).suffix if is_gz else file_path.suffix

    if is_gz:
        with gzip.open(file_path, "rt", encoding="utf-8") as f:
            content = f.read()
    else:
        with open(file_path, encoding="utf-8") as f:
            content = f.read()

    bboxes = []
    content_stripped = content.strip()

    # Check if JSONL (multiple lines of json records, or ends with jsonl)
    if real_suffix == ".jsonl" or (
        content_stripped.startswith("{")
        and "\n" in content_stripped
        and not content_stripped.endswith("}")
    ):
        lines = [ln.strip() for ln in content_stripped.split("\n") if ln.strip()]
        for line in lines:
            try:
                data = json.loads(line)
                if "frame" in data:
                    fr = int(data["frame"])
                    for obj in data.get("objects") or []:
                        oid = obj.get("obj_id")
                        if oid is None:
                            continue
                        bbox = obj.get("bbox_xywh_px") or obj.get("bbox")
                        x, y, w, h = None, None, None, None
                        if bbox and len(bbox) == 4 and all(v is not None for v in bbox):
                            x, y, w, h = bbox
                        else:
                            polys = obj.get("polygons") or obj.get("polygon")
                            if polys:
                                xs = []
                                ys = []

                                def extract_pts(p, x_list, y_list):
                                    for item in p:
                                        if isinstance(item, (list, tuple)):
                                            if len(item) == 2 and isinstance(item[0], (int, float)):
                                                x_list.append(item[0])
                                                y_list.append(item[1])
                                            else:
                                                extract_pts(item, x_list, y_list)

                                extract_pts(polys, xs, ys)
                                if xs and ys:
                                    x = min(xs)
                                    y = min(ys)
                                    w = max(xs) - x
                                    h = max(ys) - y
                        if x is not None and y is not None and w is not None and h is not None:
                            bboxes.append(
                                {
                                    "frame": fr,
                                    "obj_id": int(oid),
                                    "x1": float(x),
                                    "y1": float(y),
                                    "x2": float(x) + float(w),
                                    "y2": float(y) + float(h),
                                    "score": float(obj.get("score") or 1.0),
                                }
                            )
            except Exception:
                continue
    else:
        # Standard JSON
        try:
            data = json.loads(content)
            frames = data.get("frames") or []
            for fr_data in frames:
                if "frame" in fr_data:
                    fr = int(fr_data["frame"])
                    for obj in fr_data.get("objects") or []:
                        oid = obj.get("obj_id")
                        if oid is None:
                            continue
                        bbox = obj.get("bbox_xywh_px") or obj.get("bbox")
                        x, y, w, h = None, None, None, None
                        if bbox and len(bbox) == 4 and all(v is not None for v in bbox):
                            x, y, w, h = bbox
                        else:
                            polys = obj.get("polygons") or obj.get("polygon")
                            if polys:
                                xs = []
                                ys = []

                                def extract_pts(p, x_list, y_list):
                                    for item in p:
                                        if isinstance(item, (list, tuple)):
                                            if len(item) == 2 and isinstance(item[0], (int, float)):
                                                x_list.append(item[0])
                                                y_list.append(item[1])
                                            else:
                                                extract_pts(item, x_list, y_list)

                                extract_pts(polys, xs, ys)
                                if xs and ys:
                                    x = min(xs)
                                    y = min(ys)
                                    w = max(xs) - x
                                    h = max(ys) - y
                        if x is not None and y is not None and w is not None and h is not None:
                            bboxes.append(
                                {
                                    "frame": fr,
                                    "obj_id": int(oid),
                                    "x1": float(x),
                                    "y1": float(y),
                                    "x2": float(x) + float(w),
                                    "y2": float(y) + float(h),
                                    "score": float(obj.get("score") or 1.0),
                                }
                            )
        except Exception as e:
            print(f"Error parsing JSON contours file: {e}")
    return bboxes


def do_export_bbox_coords(input_file_path, video_file_path=None):
    """
    Parses tracking bounding boxes from input_file_path (contours JSON or tracking CSV)
    and exports 5 CSV files of coordinates in standard vailá format:
    center, bottom, top, left, and right.
    """
    import gzip
    import json
    from pathlib import Path

    input_path = Path(input_file_path)
    if not input_path.exists():
        print(f"Error: Input file does not exist: {input_file_path}")
        return False

    print(f"Processing bbox/contour file: {input_path}")

    # Determine base name and output directory
    base_dir = input_path.parent
    stem = input_path.name
    if stem.endswith(".gz"):
        stem = stem[:-3]
    stem = os.path.splitext(stem)[0]

    # Initialize variables
    bboxes = []
    width = None
    height = None
    total_frames = None

    # Try resolving video file path
    video_path_resolved = None
    if video_file_path and os.path.isfile(video_file_path):
        video_path_resolved = Path(video_file_path)
    else:
        # Check if there is a video file matching the input name in same directory
        video_exts = {".mp4", ".avi", ".mov", ".mkv", ".mpeg", ".mpg"}
        for ext in video_exts:
            test_v = base_dir / f"{stem}{ext}"
            if test_v.is_file():
                video_path_resolved = test_v
                break

        if not video_path_resolved:
            for f in base_dir.iterdir():
                if f.suffix.lower() in video_exts:
                    video_path_resolved = f
                    break

        if not video_path_resolved and base_dir.parent != base_dir:
            for f in base_dir.parent.iterdir():
                if f.suffix.lower() in video_exts:
                    video_path_resolved = f
                    break

    lower_name = input_path.name.lower()
    is_json = ".json" in lower_name

    if is_json:
        try:
            is_gz = input_path.suffix == ".gz"
            if is_gz:
                with gzip.open(input_path, "rt", encoding="utf-8") as f:
                    content = f.read(2000)
            else:
                with open(input_path, encoding="utf-8") as f:
                    content = f.read(2000)

            if content.strip().startswith("{"):
                meta_part = content.split('"frames"')[0]
                if not meta_part.endswith("{"):
                    meta_part = meta_part.rstrip(", ") + "}"
                try:
                    data = json.loads(meta_part)
                    width = data.get("width")
                    height = data.get("height")
                    total_frames = data.get("n_frames")
                    v_name = data.get("video")
                    if v_name and not video_path_resolved:
                        test_v = base_dir / v_name
                        if test_v.is_file():
                            video_path_resolved = test_v
                        else:
                            test_v = base_dir.parent / v_name
                            if test_v.is_file():
                                video_path_resolved = test_v
                except Exception:
                    pass
        except Exception:
            pass

        bboxes = parse_contours_json(input_path)
    else:
        # CSV file
        try:
            df = pd.read_csv(input_path)
            detected_fmt = _detect_tracking_format(df)
            print(f"Detected CSV format: {detected_fmt}")

            if video_path_resolved:
                meta = get_precise_video_metadata(video_path_resolved)
                width = meta.get("width")
                height = meta.get("height")
                total_frames = meta.get("nb_frames")

            bboxes = _iter_bboxes_from_df(df, detected_fmt, video_width=width, video_height=height)
        except Exception as e:
            print(f"Error parsing tracking CSV file: {e}")
            return False

    if not bboxes:
        print("No bounding boxes found/parsed.")
        return False

    if total_frames is None and video_path_resolved:
        meta = get_precise_video_metadata(video_path_resolved)
        total_frames = meta.get("nb_frames")

    max_frame = max(b["frame"] for b in bboxes)
    total_frames = max_frame + 1 if total_frames is None else max(total_frames, max_frame + 1)

    oids = sorted({int(b["obj_id"]) for b in bboxes})
    n_slots = len(oids)
    print(f"Total frames: {total_frames}, Tracked object IDs: {oids} ({n_slots} objects)")

    # Create five such CSV files: center, bottom, top, left, and right
    anchors = ["center", "bottom", "top", "left", "right"]
    exported_files = []

    for anchor in anchors:
        output_file_name = f"{stem}_{anchor}.csv"
        output_path = base_dir / output_file_name

        coords_dict, _ = bboxes_to_marker_coordinates(
            bboxes, total_frames=total_frames, anchor=anchor
        )

        columns = ["frame"]
        for i in range(n_slots):
            columns.append(f"p{i}_x")
            columns.append(f"p{i}_y")

        arr = np.full((total_frames, n_slots * 2), np.nan, dtype=np.float64)
        for frame_num, points in coords_dict.items():
            if 0 <= frame_num < total_frames:
                for i, p in enumerate(points):
                    if p is not None and p[0] is not None and p[1] is not None:
                        arr[frame_num, i * 2] = p[0]
                        arr[frame_num, i * 2 + 1] = p[1]

        df_out = pd.DataFrame(arr, columns=pd.Index(columns[1:]))
        df_out.insert(0, "frame", np.arange(total_frames, dtype=np.int64))

        for c in df_out.columns:
            if c == "frame":
                continue
            df_out[c] = (
                df_out[c]
                .round()
                .astype(object)
                .where(df_out[c].notna(), "")
                .apply(lambda v: int(v) if isinstance(v, float) else v)
            )

        df_out.to_csv(output_path, index=False, na_rep="")
        print(f"Saved: {output_path}")
        exported_files.append(str(output_path))

    return exported_files


def _interior_gap_segments(
    valid_mask: np.ndarray,
    *,
    start: int,
    end: int,
    max_gap: int,
) -> list[tuple[int, int]]:
    """Return inclusive (gap_start, gap_end) interior gaps within [start, end].

    Only gaps that sit between two valid anchors and whose length is <= max_gap
    (or unlimited when max_gap <= 0) are returned.
    """
    n = len(valid_mask)
    lo = max(0, int(start))
    hi = min(n - 1, int(end))
    if hi < lo:
        return []
    segments: list[tuple[int, int]] = []
    i = lo
    while i <= hi:
        if valid_mask[i]:
            i += 1
            continue
        gap_start = i
        while i <= hi and not valid_mask[i]:
            i += 1
        gap_end = i - 1
        has_left = gap_start - 1 >= 0 and bool(valid_mask[gap_start - 1])
        has_right = gap_end + 1 < n and bool(valid_mask[gap_end + 1])
        gap_len = gap_end - gap_start + 1
        if has_left and has_right and (max_gap <= 0 or gap_len <= max_gap):
            segments.append((gap_start, gap_end))
    return segments


def gap_fill_marker_coordinates(
    coordinates: dict[int, list[Any]],
    deleted_positions: dict[int, set[int]],
    *,
    marker_idx: int,
    total_frames: int,
    fps: float = 60.0,
    method: str = "kalman_rts",
    max_gap: int = 60,
    start_frame: int = 0,
    end_frame: int | None = None,
) -> tuple[int, str]:
    """Fill interior gaps for one marker slot via Kalman/RTS or linear interpolation.

    Existing visible coordinates are never overwritten. Deleted/missing frames inside
    an interior gap (between two anchors) are filled and cleared from
    ``deleted_positions``. Uses ``RTSSmoother`` for ``kalman_rts`` (same family as
    AI Track batch / ``interp_smooth_split`` Kalman path) or pandas linear fill.

    Returns
    -------
    (n_filled, message)
    """
    if marker_idx < 0:
        return 0, "No marker selected for Gap Fill."
    if total_frames <= 0:
        return 0, "No frames available for Gap Fill."

    end = (total_frames - 1) if end_frame is None else int(end_frame)
    start = max(0, int(start_frame))
    end = max(0, min(int(end), total_frames - 1))
    if start > end:
        start, end = end, start

    measurements = np.full((total_frames, 2), np.nan, dtype=np.float64)
    valid_mask = np.zeros(total_frames, dtype=bool)
    for f_idx in range(total_frames):
        row = coordinates.get(f_idx, [])
        if marker_idx >= len(row):
            continue
        if marker_idx in deleted_positions.get(f_idx, set()):
            continue
        pt = row[marker_idx]
        if pt is None:
            continue
        try:
            x, y = pt[0], pt[1]
        except (TypeError, IndexError, ValueError):
            continue
        if x is None or y is None:
            continue
        measurements[f_idx, 0] = float(x)
        measurements[f_idx, 1] = float(y)
        valid_mask[f_idx] = True

    if int(valid_mask.sum()) < 2:
        return 0, "Gap Fill needs at least 2 anchors on this marker."

    segments = _interior_gap_segments(valid_mask, start=start, end=end, max_gap=int(max_gap))
    if not segments:
        return 0, (
            f"No interior gaps ≤{max_gap} frames for marker {marker_idx} "
            f"in frames {start + 1}-{end + 1}."
        )

    method_key = (method or "kalman_rts").strip().lower()
    filled_xy = measurements.copy()

    if method_key in {"kalman_rts", "kalman", "rts"}:
        try:
            from vaila.tracking import RTSSmoother
        except ImportError:
            from tracking import RTSSmoother  # ty: ignore[unresolved-import]

        fps_safe = float(fps) if fps and fps > 0 else 60.0
        smoother = RTSSmoother(fps=fps_safe, sigma_a=50.0, sigma_manual=0.5)
        is_anchor = valid_mask.copy()
        smoothed_states, _ = smoother.smooth(measurements, is_anchor=is_anchor)
        filled_xy = smoothed_states[:, 0:2].copy()
    elif method_key in {"linear", "interp", "interpolation"}:
        try:
            from vaila.interp_smooth_core import apply_interpolation_1d
        except ImportError:
            from interp_smooth_core import (  # ty: ignore[unresolved-import]
                apply_interpolation_1d,
            )

        # Unlimited interior fill here; segment filter already enforces max_gap.
        filled_xy[:, 0] = apply_interpolation_1d(measurements[:, 0], "linear", max_gap=0)
        filled_xy[:, 1] = apply_interpolation_1d(measurements[:, 1], "linear", max_gap=0)
    else:
        return 0, f"Unknown Gap Fill method: {method}"

    n_filled = 0
    for gap_start, gap_end in segments:
        for f_idx in range(gap_start, gap_end + 1):
            if valid_mask[f_idx]:
                continue
            x_f = float(filled_xy[f_idx, 0])
            y_f = float(filled_xy[f_idx, 1])
            if not np.isfinite(x_f) or not np.isfinite(y_f):
                continue
            row = coordinates.setdefault(f_idx, [])
            while len(row) <= marker_idx:
                row.append((None, None))
            row[marker_idx] = (x_f, y_f)
            deleted_positions.setdefault(f_idx, set()).discard(marker_idx)
            n_filled += 1

    if n_filled == 0:
        return 0, f"Gap Fill produced no new points for marker {marker_idx}."
    method_label = "Kalman/RTS" if method_key in {"kalman_rts", "kalman", "rts"} else "linear"
    return n_filled, (
        f"Gap Fill ({method_label}): marker {marker_idx} — filled {n_filled} frame(s) "
        f"across {len(segments)} gap(s) (max_gap={max_gap})."
    )


def frames_with_marker_index(
    *,
    coordinates: dict[int, list[Any]] | None,
    deleted_positions: dict[int, set[int]] | None,
    marker_idx: int,
    total_frames: int,
) -> list[int]:
    """Return sorted frame indices where marker SLOT `marker_idx` has a visible coordinate.

    Unlike `sorted_frames_with_visible_markers` (any marker slot), this isolates a
    single slot so the timeline strip can be colored per-marker: with several markers
    tracked, slot 0 filling a frame no longer visually masks whether slot 1, 2, ... is
    also present there. Only meaningful for indexed marker slots (normal/sequential
    mode) -- one-line mode has no persistent per-frame marker identity, so callers
    should fall back to `sorted_frames_with_visible_markers` there.
    """
    if coordinates is None or marker_idx < 0:
        return []
    del_pos = deleted_positions or {}
    out: list[int] = []
    for f_idx in range(max(0, total_frames)):
        pts = coordinates.get(f_idx)
        if not pts or marker_idx >= len(pts):
            continue
        if marker_idx in del_pos.get(f_idx, set()):
            continue
        p = pts[marker_idx]
        if p is None:
            continue
        try:
            x, y = p[0], p[1]
        except (TypeError, ValueError, IndexError):
            continue
        if x is not None and y is not None:
            out.append(f_idx)
    return out


def sorted_frames_with_visible_markers(
    *,
    coordinates: dict[int, list[Any]] | None,
    deleted_positions: dict[int, set[int]] | None,
    one_line_mode: bool,
    one_line_markers: list[Any],
    deleted_markers: set[int] | None,
    total_frames: int,
) -> list[int]:
    """Return sorted frame indices that have at least one visible marker coordinate."""
    del_pos = deleted_positions or {}
    del_one = deleted_markers or set()

    if one_line_mode:
        frames_hit: set[int] = set()
        for idx, m in enumerate(one_line_markers):
            if idx in del_one or one_line_marker_source(m) is not None:
                continue  # removed, or clicked in another video
            try:
                f_num, x, y = int(m[0]), m[1], m[2]
            except (TypeError, ValueError, IndexError):
                continue
            if x is not None and y is not None and 0 <= f_num < total_frames:
                frames_hit.add(f_num)
        return sorted(frames_hit)

    if coordinates is None:
        return []

    out: list[int] = []
    for f_idx in range(max(0, total_frames)):
        pts = coordinates.get(f_idx)
        if not pts:
            continue
        deleted_here = del_pos.get(f_idx, set())
        found = False
        for i, p in enumerate(pts):
            if i in deleted_here:
                continue
            if p is None:
                continue
            try:
                x, y = p[0], p[1]
            except (TypeError, ValueError, IndexError):
                continue
            if x is not None and y is not None:
                found = True
                break
        if found:
            out.append(f_idx)
    return out


def scrub_frame_from_x(rel_x: float, width: int, total_frames: int) -> int:
    """Frame under ``rel_x`` px of a scrub bar ``width`` px wide, both ends inclusive.

    Frame 0 sits at the left end (``rel_x`` 0) and frame ``total_frames - 1`` at the right
    end (``rel_x`` ``width``), so the thumb can reach the last frame. The old map
    (``rel_x / width * total_frames``) put the last frame at ``(N - 1) / N`` of the bar: the
    thumb stopped one frame short of the end. Result clamped to ``[0, total_frames - 1]``.
    """
    if width <= 0 or total_frames <= 1:
        return 0
    rel = max(0.0, min(float(rel_x), float(width)))
    return max(0, min(int(rel / width * (total_frames - 1) + 0.5), total_frames - 1))


def scrub_x_from_frame(frame: int, width: int, total_frames: int) -> int:
    """Pixel (0..``width``) of ``frame`` on the scrub bar; inverse of :func:`scrub_frame_from_x`."""
    if width <= 0 or total_frames <= 1:
        return 0
    f = max(0, min(int(frame), total_frames - 1))
    return int(f / (total_frames - 1) * width + 0.5)


def scrub_column_frame_range(px_col: int, width: int, total_frames: int) -> tuple[int, int]:
    """Frames ``[f0, f1)`` that bar column ``px_col`` stands for (every frame in one column).

    Same map as :func:`scrub_frame_from_x`: a column owns the frames from its own frame up to,
    not including, the frame of the next column; the last column also owns the last frame.
    Never empty, so the marker strip stays filled when the bar is wider than the video.
    """
    f0 = scrub_frame_from_x(px_col, width, total_frames)
    f1 = (
        total_frames if px_col >= width - 1 else scrub_frame_from_x(px_col + 1, width, total_frames)
    )
    return f0, max(f0 + 1, min(f1, total_frames))


def frame_index_from_marker_timeline_x(
    *,
    mouse_x: int,
    strip_left: int,
    strip_width: int,
    denom_frames: int,
    marked_sorted: list[int],
) -> int:
    """Map a click (or drag) X position on the marker strip to a frame index.

    If the timeline column under the cursor contains marked frames, snap to the
    middle marked frame in that column; otherwise use the same proportional map
    as the main scrub slider.
    """
    if strip_width <= 0 or denom_frames <= 0:
        return 0
    rel_xx = float(mouse_x - strip_left)
    rel_xx = max(0.0, min(rel_xx, float(strip_width)))
    px_col = min(strip_width - 1, int(rel_xx))
    f0, f1 = scrub_column_frame_range(px_col, strip_width, denom_frames)
    lo = bisect.bisect_left(marked_sorted, f0)
    hi = bisect.bisect_left(marked_sorted, f1)
    segment = marked_sorted[lo:hi]
    if segment:
        return segment[len(segment) // 2]
    return scrub_frame_from_x(rel_xx, strip_width, denom_frames)


def load_coordinates_from_file(total_frames, video_width=None, video_height=None):
    # Use CLI input for file path to avoid Tkinter issues on Linux
    # This is also more robust for remote execution or when GUI is busy

    print("\n--- Select Keypoint File or YOLO Dataset ---")
    print("Enter the full path to:")
    print("  - A .csv file with keypoints, OR")
    print("  - A YOLO dataset directory (with images/ and labels/ folders)")
    print("You can drag and drop the file/folder into this terminal.")

    # Try to offer a default if we are in a likely directory
    default_hint = "(Press Enter to skip/cancel)"

    input_path = input(f"File/Folder path {default_hint}: ").strip()

    # Remove quotes if user dragged and dropped 'filename'
    if (
        input_path.startswith("'")
        and input_path.endswith("'")
        or input_path.startswith('"')
        and input_path.endswith('"')
    ):
        input_path = input_path[1:-1]

    input_path = input_path.strip()

    if not input_path:
        # User cancelled or empty input
        input_path = None

    if not input_path:
        print("No file/folder selected. Starting fresh.")
        return {i: [] for i in range(total_frames)}, []

    # Check if it's a YOLO dataset directory
    is_yolo, images_dir, labels_dir, classes_file = is_yolo_dataset(input_path)
    if is_yolo:
        print(f"\nDetected YOLO dataset directory: {input_path}")
        # Note: We need video_path, video_width, video_height for YOLO loading
        # These will be passed from the calling function
        # For now, return a special marker that indicates YOLO dataset
        # For now, return a special marker that indicates YOLO dataset
        # YOLO doesn't have consistent keypoint labels in the same way, usually just class IDs
        # We can map class IDs if class file exists
        labels = []
        if classes_file and os.path.exists(classes_file):
            try:
                with open(classes_file) as f:
                    labels = [line.strip() for line in f.readlines()]
            except Exception:
                pass
        return {"_yolo_dataset": input_path}, labels

    # Otherwise, treat as CSV file
    input_file = input_path

    try:
        print(f"Attempting to load coordinates from: {input_file}")
        df = pd.read_csv(input_file)
        print("File loaded successfully!")
        print(f"File columns: {list(df.columns)}")
        print(f"DataFrame shape: {df.shape}")

        # Validate that we have data
        if df.empty:
            print("WARNING: File is empty!")
            return {i: [] for i in range(total_frames)}

    except pd.errors.EmptyDataError:
        print(f"ERROR: File {input_file} is empty or contains no data")
        return {i: [] for i in range(total_frames)}
    except pd.errors.ParserError as e:
        print(f"ERROR: Failed to parse CSV file {input_file}: {e}")
        print("This might be due to malformed CSV data or wrong file format")
        return {i: [] for i in range(total_frames)}
    except FileNotFoundError:
        print(f"ERROR: File not found: {input_file}")
        return {i: [] for i in range(total_frames)}
    except PermissionError:
        print(f"ERROR: Permission denied accessing file: {input_file}")
        return {i: [] for i in range(total_frames)}
    except Exception as e:
        print(f"ERROR: Unexpected error reading file {input_file}: {e}")
        print(f"Error type: {type(e).__name__}")
        import traceback

        traceback.print_exc()
        return {i: [] for i in range(total_frames)}, []

    # Case A: vailá format (frame + pN_x/pN_y) - from markerless_2d_analysis.py
    if "frame" in df.columns and any(
        col.startswith("p") and col.endswith("_x") for col in df.columns
    ):
        print("Detected format: vailá (pN_x, pN_y)")
        try:
            coordinates, labels = load_vaila_p_xy_markers_df(df, total_frames=total_frames)
        except ValueError as e:
            print(f"ERROR: failed to parse vailá CSV: {e}")
            return {i: [] for i in range(total_frames)}, []

        kp_ids = _vaila_pitch_p_indices_from_columns(df.columns)
        print(f"Keypoint column indices: {kp_ids[0]}..{kp_ids[-1]} ({len(kp_ids)} slots)")
        print(f"Coordinates successfully loaded (vailá format): {len(kp_ids)} keypoints per row")
        return coordinates, labels

    # Case B: named/generic x-y marker CSVs (MediaPipe/vailá markerless outputs and similar).
    try:
        coordinates, labels, load_msg = load_marker_csv_df(
            df,
            total_frames=total_frames,
            input_file=input_file,
            video_width=video_width,
            video_height=video_height,
        )
        print(f"Detected format: {load_msg}")
        print(f"Coordinates successfully loaded: {len(labels)} landmarks")
        return coordinates, labels
    except ValueError as e:
        print(f"Could not auto-load as marker CSV: {e}")
        print("Trying legacy fallback parsers...")

    # Case C: MediaPipe format (frame_index + landmark_x/y/z) - legacy fallback
    if "frame_index" in df.columns and any(col.endswith("_x") for col in df.columns):
        print("Detected format: MediaPipe (landmark_x, landmark_y, landmark_z)")

        # Get landmark base names (e.g., "nose", "left_eye", etc.)
        base_names = []
        for col in df.columns:
            if col.endswith("_x") and col != "frame_index":
                base_name = col[:-2]  # Remove "_x"
                if f"{base_name}_y" in df.columns:
                    base_names.append(base_name)

        print(f"Found {len(base_names)} landmarks: {base_names[:5]}...")  # Show first 5

        # Detect if coordinates are normalized (0-1) or pixel values
        def _is_normalized(sample_cols):
            try:
                sample_vals = pd.concat([df[c].dropna().head(200) for c in sample_cols])
                max_val = sample_vals.max()
                min_val = sample_vals.min()
                # Normalized coordinates typically range from 0-1, pixel coordinates are much larger
                is_norm = (max_val <= 1.2) and (min_val >= -0.2)
                print(
                    f"Coordinate range: {min_val:.3f} to {max_val:.3f} - {'Normalized' if is_norm else 'Pixel'}"
                )
                return is_norm
            except Exception as e:
                print(f"ERROR detecting normalization: {e}")
                print(f"Error type: {type(e).__name__}")
                import traceback

                traceback.print_exc()
                return False

        # Check a sample of columns to determine if normalized
        sample_cols = [f"{base}_x" for base in base_names[: min(5, len(base_names))]]
        is_norm = _is_normalized(sample_cols)

        # Determine file type based on filename
        filename_lower = input_file.lower()
        if "_norm.csv" in filename_lower:
            file_type = "normalized"
            print("Detected _norm.csv file - will convert normalized coordinates to pixel")
            # Force conversion for normalized files
            sx = video_width if video_width else 1.0
            sy = video_height if video_height else 1.0
            print(
                f"Converting normalized coordinates to pixel coordinates using video dimensions: {video_width}x{video_height}"
            )
        elif "_pixel.csv" in filename_lower:
            file_type = "pixel"
            print("Detected _pixel.csv file - using pixel coordinates directly (ignoring Z)")
            # Use pixel coordinates as-is
            sx = 1.0
            sy = 1.0
            print("Using coordinates as-is (pixel coordinates, no scaling)")
        else:
            file_type = "auto"
            print("Auto-detecting coordinate type")
            # Use auto-detection
            sx = video_width if (is_norm and video_width) else 1.0
            sy = video_height if (is_norm and video_height) else 1.0
            if is_norm and video_width and video_height:
                print(
                    f"Converting normalized coordinates to pixel coordinates using video dimensions: {video_width}x{video_height}"
                )
            else:
                print("Using coordinates as-is (no scaling)")

        coordinates = {i: [] for i in range(total_frames)}

        for row_idx, row in df.iterrows():
            try:
                frame_num = int(row.get("frame_index", 0))
                pts = []

                for base in base_names:
                    try:
                        x_val = row.get(f"{base}_x")
                        y_val = row.get(f"{base}_y")
                        # Note: We ignore the Z coordinate (f"{base}_z") as requested

                        if pd.notna(x_val) and pd.notna(y_val):
                            # Apply scaling if coordinates are normalized
                            x_coord = float(x_val) * sx
                            y_coord = float(y_val) * sy
                            pts.append((x_coord, y_coord))
                        else:
                            pts.append((None, None))
                    except Exception as e:
                        print(f"ERROR processing landmark {base} in row {row_idx}: {e}")
                        pts.append((None, None))

                # Remove trailing None values
                while pts and (pts[-1][0] is None or pts[-1][1] is None):
                    pts.pop()

                coordinates[frame_num] = pts

            except Exception as e:
                print(f"ERROR processing row {row_idx}: {e}")
                print(f"Row data: {dict(row)}")
                # Add empty coordinates for this frame
                coordinates[int(cast(Any, row_idx))] = []

        print(
            f"Coordinates successfully loaded (MediaPipe {file_type} format): {len(base_names)} landmarks"
        )
        return coordinates, base_names

    # Case C: Legacy format or other CSV formats
    print(f"Unknown format detected. Columns: {list(df.columns)}")
    print("Attempting to load as generic CSV format...")

    # Try to find coordinate columns
    coord_cols = []
    for col in df.columns:
        if any(suffix in col.lower() for suffix in ["_x", "_y", "x", "y"]):
            coord_cols.append(col)

    if coord_cols:
        coordinates = {i: [] for i in range(total_frames)}

        # Try to determine frame column
        frame_col = None
        for col in df.columns:
            if "frame" in col.lower() or col == "0":
                frame_col = col
                break

        if frame_col is None:
            frame_col = df.columns[0]  # Use first column as frame

        print(f"Using '{frame_col}' as frame column")

        for _, row in df.iterrows():
            frame_num = int(row.get(frame_col, 0)) if pd.notna(row.get(frame_col)) else 0
            pts = []

            # Group x,y pairs
            i = 0
            while i < len(coord_cols) - 1:
                x_col = coord_cols[i]
                y_col = coord_cols[i + 1]

                x_val = row.get(x_col)
                y_val = row.get(y_col)

                if pd.notna(x_val) and pd.notna(y_val):
                    pts.append((float(x_val), float(y_val)))
                else:
                    pts.append((None, None))

                i += 2

            # Remove trailing None values
            while pts and (pts[-1][0] is None or pts[-1][1] is None):
                pts.pop()

            coordinates[frame_num] = pts

        print(f"Coordinates loaded (generic CSV format): {len(coord_cols) // 2} coordinate pairs")
        labels = [f"Pixel {i}" for i in range(len(coord_cols) // 2)]
        return coordinates, labels

    print(f"File format not recognized: {input_file}. Starting fresh.")
    print("Supported formats:")
    print(
        "  1. vailá format: 'frame', 'p0_x', 'p0_y', … (FIFA 0-based) "
        "or 'p1_x', 'p1_y', … (legacy 1-based)"
    )
    print("  2. MediaPipe format: 'frame_index', 'landmark_x', 'landmark_y', 'landmark_z', ...")
    print("  3. Generic CSV with coordinate columns")
    print("  4. YOLO dataset directory (with images/ and labels/ folders)")
    return {i: [] for i in range(total_frames)}, []


def resolve_media_output_dir_and_stem(
    media_path: str | None,
    *,
    frame_file: str | None = None,
) -> tuple[str, str]:
    """Return ``(output_dir, stem)`` for files saved next to the opened media.

    Image sequences set ``video_path`` to the folder of frames. Using
    ``os.path.dirname`` on that path wrongly points at the parent (often
    ``$HOME``). When ``media_path`` is a directory, use the directory itself
    as ``output_dir``, but name files from ``frame_file`` (the concrete
    PNG/JPG/…) when provided — never from the folder name alone.
    """
    frame = os.path.abspath(str(frame_file)) if frame_file else None
    if frame and not os.path.isfile(frame):
        frame = None

    if not media_path:
        if frame:
            parent = os.path.dirname(frame) or os.getcwd()
            stem = os.path.splitext(os.path.basename(frame))[0] or "media"
            return parent, stem
        return os.getcwd(), "media"

    path = os.path.abspath(str(media_path))
    if os.path.isdir(path):
        if frame:
            stem = os.path.splitext(os.path.basename(frame))[0] or "media"
        else:
            stem = os.path.basename(path.rstrip(os.sep)) or "media"
        return path, stem

    parent = os.path.dirname(path) or os.getcwd()
    stem = os.path.splitext(os.path.basename(path))[0] or "media"
    return parent, stem


def save_coordinates(
    video_path,
    coordinates,
    total_frames,
    deleted_positions=None,
    is_sequential=False,
    fixed_keypoints_count=None,
    keypoint_start_idx=0,
    keypoint_index_base=0,
    *,
    coord_format: str = "int",
    coord_decimals: int = 1,
    output_file: str | None = None,
    frame_file: str | None = None,
):
    video_dir, base_name = resolve_media_output_dir_and_stem(video_path, frame_file=frame_file)

    # Create different filenames based on the mode
    if output_file is not None:
        output_file = str(output_file)
    elif is_sequential:
        output_file = os.path.join(video_dir, f"{base_name}_markers_sequential.csv")
    elif fixed_keypoints_count == 49:
        # Soccer-Kiki / FreeKiki (49 points) has its own file: <stem>_markers.csv is the ball.
        output_file = os.path.join(video_dir, f"{base_name}_kiki49.csv")
    else:
        output_file = os.path.join(video_dir, f"{base_name}_markers.csv")

    # Determina o número máximo de pontos marcados em qualquer frame.
    max_points_detected = max((len(points) for points in (coordinates or {}).values()), default=0)
    n_marked = sum(
        1
        for pts in (coordinates or {}).values()
        for p in pts
        if p is not None and p[0] is not None and p[1] is not None
    )

    # Never overwrite a filled markers CSV with a frame-only empty file
    # (Escape quit used to wipe Quick Measure exports this way).
    if n_marked == 0 and not (fixed_keypoints_count is not None and int(fixed_keypoints_count) > 0):
        print(
            f">> vaila/getpixelvideo: skip empty markers write "
            f"(keep existing if any): {output_file}"
        )
        return output_file

    # Initialize deleted_positions if not provided
    if deleted_positions is None:
        deleted_positions = {i: set() for i in range(total_frames)}
    if fixed_keypoints_count is not None and fixed_keypoints_count > 0:
        max_points = fixed_keypoints_count
    else:
        max_points = max_points_detected
    start_idx = max(0, int(keypoint_start_idx))
    base_idx = 0 if int(keypoint_index_base) == 0 else 1

    # Build columns: 'frame' + (p{i}_x, p{i}_y) pairs.
    columns = ["frame"]
    for i in range(max_points):
        kp_idx = start_idx + i + base_idx
        columns.append(f"p{kp_idx}_x")
        columns.append(f"p{kp_idx}_y")

    # ----- Vectorised fill (NumPy bulk assignment instead of df.at[] loop) -----
    # The legacy implementation looped over every (frame, slot) pair and called
    # ``df.at[frame_num, f"p{N}_x"]``, which is O(N_frames * N_slots) pandas
    # label lookups. On a 16k-frame video with 62 SAM3 obj_ids (~1M cells,
    # ~500k actual writes), that froze the GUI for many minutes. We now write
    # straight into a 2-D float64 array and only build the DataFrame once.
    n_frames = int(total_frames)
    n_cols = int(max_points) * 2
    arr = np.full((n_frames, n_cols), np.nan, dtype=np.float64)
    for frame_num, points in coordinates.items():
        if not 0 <= int(frame_num) < n_frames:
            continue
        deleted_here = deleted_positions.get(frame_num, set())
        for i, p in enumerate(points):
            if p is None:
                continue
            if i in deleted_here:
                continue
            if i < start_idx or (i - start_idx) >= max_points:
                continue
            x, y = p[0], p[1]
            if x is None or y is None:
                continue
            slot = (i - start_idx) * 2
            try:
                arr[int(frame_num), slot] = float(x)
                arr[int(frame_num), slot + 1] = float(y)
            except (TypeError, ValueError):
                continue

    df = pd.DataFrame(arr, columns=pd.Index(columns[1:]))
    df.insert(0, "frame", np.arange(n_frames, dtype=np.int64))

    coord_format = str(coord_format).strip().lower()
    if coord_format not in ("int", "float"):
        coord_format = "int"
    coord_decimals = max(0, int(coord_decimals))

    float_format = None
    if coord_format == "int":
        for col in df.columns:
            if col == "frame":
                continue
            df[col] = pd.to_numeric(df[col], errors="coerce").round(0).astype("Int64")
    else:
        for col in df.columns:
            if col == "frame":
                continue
            df[col] = pd.to_numeric(df[col], errors="coerce").round(coord_decimals)
        float_format = f"%.{coord_decimals}f"

    df.to_csv(output_file, index=False, na_rep="", float_format=float_format)
    print(f"Coordinates saved to: {output_file}")
    return output_file


def _ensure_marker_slot_names_list(
    marker_slot_names: list[str],
    coordinates: dict | None,
    deleted_positions: dict | None = None,
    template_keypoint_names: list[str] | None = None,
) -> list[str]:
    """Grow ``marker_slot_names`` in-place to cover active marker slots.

    Defaults new slots to ``p0``, ``p1``, … unless ``template_keypoint_names``
    supplies a name for that index.
    """
    n = 0
    if coordinates:
        for f_idx, pts in coordinates.items():
            if not pts:
                continue
            deleted = deleted_positions.get(f_idx, set()) if deleted_positions else set()
            for i, p in enumerate(pts):
                if i in deleted or p is None:
                    continue
                if p[0] is None or p[1] is None:
                    continue
                n = max(n, i + 1)
    if template_keypoint_names:
        n = max(n, len(template_keypoint_names))
    n = max(n, len(marker_slot_names), 1)
    while len(marker_slot_names) < n:
        idx = len(marker_slot_names)
        if template_keypoint_names and idx < len(template_keypoint_names):
            marker_slot_names.append(str(template_keypoint_names[idx]))
        else:
            marker_slot_names.append(f"p{idx}")
    return marker_slot_names


def markers_to_detection_bboxes(
    coordinates: dict,
    deleted_positions: dict | None,
    original_width: int,
    original_height: int,
    marker_slot_names: list[str],
    box_wh_px: tuple[int, int] | None = None,
) -> dict[int, list[dict[str, Any]]]:
    """Convert marker points into labeling-style detection boxes.

    Each visible marker becomes one box with ``label`` from ``marker_slot_names``.
    Box size uses ``box_wh_px`` (Track AI block_window) when given; otherwise a
    default fraction of the frame (same soft-box scale as typical pose exports).
    """
    if box_wh_px is not None and box_wh_px[0] > 0 and box_wh_px[1] > 0:
        bw = float(box_wh_px[0])
        bh = float(box_wh_px[1])
    else:
        bw = float(original_width) * _DEFAULT_DETECT_BOX_W_FRAC
        bh = float(original_height) * _DEFAULT_DETECT_BOX_H_FRAC

    out: dict[int, list[dict[str, Any]]] = {}
    for f_idx, pts in coordinates.items():
        if not pts:
            continue
        deleted = deleted_positions.get(f_idx, set()) if deleted_positions else set()
        frame_boxes: list[dict[str, Any]] = []
        for i, p in enumerate(pts):
            if i in deleted or p is None:
                continue
            if p[0] is None or p[1] is None:
                continue
            cx, cy = float(p[0]), float(p[1])
            x = max(0.0, cx - bw / 2.0)
            y = max(0.0, cy - bh / 2.0)
            w = min(float(original_width) - x, bw)
            h = min(float(original_height) - y, bh)
            if w < 2.0 or h < 2.0:
                continue
            label = (
                marker_slot_names[i]
                if i < len(marker_slot_names) and marker_slot_names[i]
                else f"p{i}"
            )
            frame_boxes.append(
                {
                    "x": int(round(x)),
                    "y": int(round(y)),
                    "w": int(round(w)),
                    "h": int(round(h)),
                    "label": label,
                }
            )
        if frame_boxes:
            out[int(f_idx)] = frame_boxes
    return out


def write_ai_tracker_train_manifest(
    dataset_dir: str,
    *,
    task: str,
    classes: list[str],
    source_video: str | None = None,
    marker_slot_names: list[str] | None = None,
) -> str:
    """Write ``ai_tracker_train.json`` next to ``data.yaml`` for the offline trainer."""
    payload = {
        "version": "0.4.4",
        "task": task,
        "classes": list(classes),
        "source_video": os.path.abspath(source_video) if source_video else "",
        "marker_slot_names": list(marker_slot_names or []),
    }
    path = os.path.join(dataset_dir, "ai_tracker_train.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f">> vaila/getpixelvideo: ai_tracker_train.json -> {path}")
    return path


def export_labeling_dataset(
    video_path,
    bboxes,
    total_frames,
    original_width,
    original_height,
    output_dataset_dir=None,
    split_mode="temporal",
):
    """
    Export bounding boxes to structured dataset format.
    Creates train/val/test split with images, JSON annotations, and YOLO .txt labels
    plus classes.txt and data.yaml so the dataset works with yolotrain.py / Ultralytics.

    If output_dataset_dir is set, appends to that dataset (multi-video): uses video
    base name as prefix for filenames and merges class names with existing classes.txt.

    ``split_mode`` controls how frames are assigned to train/val/test:
      * ``"temporal"`` (default) — chronological blocks (first frames train,
        middle val, last test). Recommended for video: consecutive frames are
        near-duplicates, so a random split leaks them across train/val and
        inflates mAP.
      * ``"random"`` — shuffle frames before splitting.
    """
    import json
    import random

    # Collect all annotated frames
    annotated_frames = [f for f in bboxes if bboxes[f]]
    if not annotated_frames:
        return None, "No bounding boxes to export"

    base_name = os.path.splitext(os.path.basename(video_path))[0]
    video_dir = os.path.dirname(video_path)
    is_append = output_dataset_dir is not None and os.path.isdir(output_dataset_dir)

    if is_append:
        dataset_dir = os.path.abspath(str(output_dataset_dir))
        # Load existing classes and merge with new labels
        existing_classes = []
        classes_file = os.path.join(dataset_dir, "classes.txt")
        if os.path.exists(classes_file):
            try:
                with open(classes_file, encoding="utf-8") as f:
                    existing_classes = [line.strip() for line in f if line.strip()]
            except Exception:
                pass
        new_labels = set()
        for frame_num in annotated_frames:
            for bbox in bboxes[frame_num]:
                new_labels.add(bbox.get("label", "object"))
        class_names = sorted(set(existing_classes) | new_labels)
        # Prefix for filenames to avoid collisions across videos
        file_prefix = f"{base_name}_"
    else:
        # Single shared dataset dir per export: dataset_<timestamp> (reuse by loading it)
        dataset_dir = os.path.join(video_dir, f"dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        all_labels = set()
        for frame_num in annotated_frames:
            for bbox in bboxes[frame_num]:
                all_labels.add(bbox.get("label", "object"))
        class_names = sorted(all_labels)
        file_prefix = ""

    label_to_id = {name: i for i, name in enumerate(class_names)}

    # Create split indices (70/20/10 for this export only).
    if str(split_mode).lower() == "random":
        random.shuffle(annotated_frames)
        print(">> vaila/getpixelvideo: split=random (frames shuffled)")
    else:
        annotated_frames = sorted(annotated_frames)
        print(
            ">> vaila/getpixelvideo: split=temporal "
            "(chronological train/val/test; no video frame leakage)"
        )
    n_total = len(annotated_frames)
    n_train = int(n_total * 0.7)
    n_val = int(n_total * 0.2)
    splits = {
        "train": annotated_frames[:n_train],
        "val": annotated_frames[n_train : n_train + n_val],
        "test": annotated_frames[n_train + n_val :],
    }

    # Create directory structure
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(dataset_dir, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(dataset_dir, split, "labels"), exist_ok=True)

    # Write or update classes.txt
    classes_file = os.path.join(dataset_dir, "classes.txt")
    with open(classes_file, "w", encoding="utf-8") as f:
        for name in class_names:
            f.write(name + "\n")

    # Open video to extract frames
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, "Could not open video"

    # Get precise metadata for rotation check
    metadata_export = get_precise_video_metadata(video_path)

    # Terminal feedback: the per-frame extraction + 3 file writes per frame can
    # take several minutes on long broadcast clips loaded from a SAM3 export.
    # Without progress output the user sees a frozen pygame window AND a quiet
    # terminal and assumes the process hung. We print a banner + a tqdm bar
    # per split so it is obvious work is happening.
    _save_banner(
        f"YOLO detection dataset -> {dataset_dir}",
        f"{n_total} annotated frames -> "
        f"train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}; "
        f"{len(class_names)} class(es); writing JPG + JSON + .txt per frame",
    )
    tqdm_cls = _try_import_tqdm()

    # Process each split
    for split_name, frames in splits.items():
        iterator = (
            tqdm_cls(
                frames,
                desc=f"[ML save] {split_name:5s}",
                unit="frame",
                dynamic_ncols=True,
                leave=False,
            )
            if tqdm_cls is not None
            else frames
        )
        for frame_num in iterator:
            # Extract frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            if not ret:
                continue
            frame = check_and_rotate_frame(frame, metadata_export)

            # Save image (with optional prefix for multi-video append)
            img_filename = f"{file_prefix}frame_{frame_num:06d}.jpg"
            img_path = os.path.join(dataset_dir, split_name, "images", img_filename)
            cv2.imwrite(img_path, frame)

            # Create JSON annotation (kept for compatibility)
            annotation = {
                "image": img_filename,
                "width": original_width,
                "height": original_height,
                "annotations": [],
            }

            # YOLO .txt lines: class_id x_center y_center width height (normalized 0-1)
            yolo_lines = []
            for bbox in bboxes[frame_num]:
                x = int(bbox["x"])
                y = int(bbox["y"])
                w = int(bbox["w"])
                h = int(bbox["h"])
                annotation["annotations"].append(
                    {"x": x, "y": y, "w": w, "h": h, "label": bbox.get("label", "object")}
                )
                # Normalize: center and size relative to image dimensions
                x_center = (x + w / 2.0) / original_width
                y_center = (y + h / 2.0) / original_height
                w_norm = w / original_width
                h_norm = h / original_height
                cls_id = label_to_id.get(bbox.get("label", "object"), 0)
                yolo_lines.append(
                    f"{cls_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}"
                )

            # Save JSON
            json_filename = f"{file_prefix}frame_{frame_num:06d}.json"
            json_path = os.path.join(dataset_dir, split_name, "labels", json_filename)
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(annotation, f, indent=2)

            # Save YOLO .txt (same base name as image; required by Ultralytics)
            txt_filename = f"{file_prefix}frame_{frame_num:06d}.txt"
            txt_path = os.path.join(dataset_dir, split_name, "labels", txt_filename)
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write("\n".join(yolo_lines))

    cap.release()

    # Write data.yaml so yolotrain can use the dataset directly
    _write_data_yaml(dataset_dir)

    _save_done(f"YOLO detection dataset written to {dataset_dir}")
    return (
        dataset_dir,
        f"Dataset exported: {len(annotated_frames)} frames (train: {len(splits['train'])}, val: {len(splits['val'])}, test: {len(splits['test'])})\n"
        f"YAML: {os.path.join(dataset_dir, 'data.yaml')}",
    )


def _write_data_yaml(dataset_dir):
    """Write data.yaml (YOLO/Ultralytics format) into dataset_dir. Reads classes from classes.txt."""
    classes_file = os.path.join(dataset_dir, "classes.txt")
    if not os.path.exists(classes_file):
        return
    class_names = []
    try:
        with open(classes_file, encoding="utf-8") as f:
            class_names = [line.strip() for line in f if line.strip()]
    except Exception:
        return
    if not class_names:
        return
    train_path = os.path.join(dataset_dir, "train", "images")
    val_path = os.path.join(dataset_dir, "val", "images")
    train_path = os.path.abspath(train_path).replace("\\", "/")
    val_path = os.path.abspath(val_path).replace("\\", "/")
    test_path = os.path.join(dataset_dir, "test", "images")
    test_line = (
        f"\ntest: {os.path.abspath(test_path).replace(os.sep, '/')}"
        if os.path.isdir(test_path)
        else ""
    )
    yaml_content = f"""# YOLO dataset - generated by {VAILA_MARK} getpixelvideo
path: .
train: {train_path}
val: {val_path}{test_line}
nc: {len(class_names)}
names: {class_names}
"""
    yaml_path = os.path.join(dataset_dir, "data.yaml")
    try:
        with open(yaml_path, "w", encoding="utf-8") as f:
            f.write(yaml_content)
        print(f">> vaila/getpixelvideo: YOLO data.yaml -> {yaml_path}")
        print(
            ">> vaila/getpixelvideo: validate with: "
            f"uv run python -m vaila.yolotrain --data {yaml_path} "
            "--task auto --model auto --dry-run"
        )
    except Exception as exc:
        print(f"ERROR: failed to write YOLO data.yaml at {yaml_path}: {exc}")


def _detect_dataset_layout(dataset_dir: str) -> str:
    """Return ``"fifa"`` for ``<dir>/{images,labels}/{split}`` (the FIFA dataset
    layout used at ``<dataset_root>/unified``) or
    ``"vaila"`` for the legacy ``<dir>/{split}/{images,labels}`` layout.

    Heuristics, in order:
    1. Read ``data.yaml`` and inspect ``train:`` (``images/train`` -> fifa,
       ``train/images`` -> vaila).
    2. Look at existing folders.
    3. Default to ``"vaila"``.
    """
    yaml_path = os.path.join(dataset_dir, "data.yaml")
    if os.path.exists(yaml_path):
        try:
            with open(yaml_path, encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if s.startswith("train:"):
                        value = s.split(":", 1)[1].strip()
                        low = value.lower().replace("\\", "/")
                        if "images/train" in low:
                            return "fifa"
                        if "train/images" in low:
                            return "vaila"
                        break
        except Exception:
            pass
    if os.path.isdir(os.path.join(dataset_dir, "images", "train")) and os.path.isdir(
        os.path.join(dataset_dir, "labels", "train")
    ):
        return "fifa"
    if os.path.isdir(os.path.join(dataset_dir, "train", "images")) and os.path.isdir(
        os.path.join(dataset_dir, "train", "labels")
    ):
        return "vaila"
    return "vaila"


def _split_paths(dataset_dir: str, split: str, layout: str) -> tuple[str, str]:
    """Return (images_dir, labels_dir) for ``split`` given ``layout``."""
    if layout == "fifa":
        return (
            os.path.join(dataset_dir, "images", split),
            os.path.join(dataset_dir, "labels", split),
        )
    return (
        os.path.join(dataset_dir, split, "images"),
        os.path.join(dataset_dir, split, "labels"),
    )


def export_pose_dataset(
    video_path,
    coordinates,
    total_frames,
    original_width,
    original_height,
    bboxes=None,
    deleted_positions=None,
    class_name="object",
    output_dataset_dir=None,
    split_ratios=(0.7, 0.2, 0.1),
    bbox_pad_ratio=0.04,
    keypoint_names=None,
    flip_idx=None,
    keypoint_start_idx: int = 0,
    keypoint_index_base: int = 0,
    coord_format: str = "int",
    coord_decimals: int = 1,
    layout=None,
    image_format="jpg",
    split_mode="temporal",
):
    """Export a YOLO-pose training dataset from the markers clicked in `coordinates`.

    Produces an Ultralytics-compatible layout. Two layouts are supported:

    * ``layout="vaila"`` (default for new exports)::

        dataset_dir/
            classes.txt
            data.yaml      # kpt_shape: [Nkp, 3], nc: 1, names: [class_name]
            train/images/*.jpg|png    train/labels/*.txt
            val/images/*.jpg|png      val/labels/*.txt
            test/images/*.jpg|png     test/labels/*.txt

    * ``layout="fifa"`` (matches ``<dataset_root>/unified``)::

        dataset_dir/
            data.yaml      # path: <dir>, train: images/train, ...
            images/{train,val,test}/*.jpg|png
            labels/{train,val,test}/*.txt

    When appending (``output_dataset_dir`` valid), the existing layout is
    auto-detected from ``data.yaml`` / folders, and the existing ``kpt_shape``
    and ``flip_idx`` are preserved.

    Each annotated frame yields one instance (class ``class_name``):
    - bbox = first user-drawn box in ``bboxes[frame]`` if available, else a tight
      bbox around visible keypoints expanded by ``bbox_pad_ratio`` of image size
    - keypoints = the clicked markers, padded/truncated to ``Nkp`` with
      visibility ``v=2`` (visible) or ``v=0`` (missing/deleted)

    YOLO-pose label line (all normalized to [0, 1] except visibility 0/1/2)::

        cls cx cy w h  kp1_x kp1_y v1  kp2_x kp2_y v2  ...

    Append mode also prefixes filenames with ``<video_base_name>_`` so multiple
    videos can share one dataset without collisions.

    Returns ``(dataset_dir, message)`` or ``(None, error_message)``.
    """
    import random

    try:
        from .freekiki import write_pose_pair
    except ImportError:
        from freekiki import write_pose_pair  # ty: ignore[unresolved-import]

    image_ext = str(image_format or "jpg").lower().lstrip(".")
    if image_ext != "png":
        image_ext = "jpg"

    annotated_frames = []
    per_frame_valid_kpts = {}
    for f_idx, pts in coordinates.items():
        if not pts:
            continue
        deleted_set = deleted_positions.get(f_idx, set()) if deleted_positions else set()
        valid_pts = []
        for i, p in enumerate(pts):
            if i in deleted_set:
                valid_pts.append(None)
                continue
            if p is None:
                valid_pts.append(None)
                continue
            x, y = p
            if x is None or y is None:
                valid_pts.append(None)
                continue
            valid_pts.append((float(x), float(y)))
        if any(p is not None for p in valid_pts):
            annotated_frames.append(int(f_idx))
            per_frame_valid_kpts[int(f_idx)] = valid_pts

    if not annotated_frames:
        return None, "No keypoints to export (click markers on at least one frame)."

    base_name = os.path.splitext(os.path.basename(video_path))[0]
    video_dir = os.path.dirname(video_path)
    is_append = output_dataset_dir is not None and os.path.isdir(output_dataset_dir)

    existing_nkp = None
    existing_classes = []
    existing_flip_idx: list[int] | None = None
    if is_append:
        dataset_dir = os.path.abspath(str(output_dataset_dir))
        yaml_path = os.path.join(dataset_dir, "data.yaml")
        if os.path.exists(yaml_path):
            try:
                with open(yaml_path, encoding="utf-8") as f:
                    for line in f:
                        s = line.strip()
                        if s.startswith("kpt_shape:"):
                            inside = s.split(":", 1)[1].strip().strip("[]")
                            parts = [p.strip() for p in inside.split(",") if p.strip()]
                            if parts:
                                existing_nkp = int(parts[0])
                        elif s.startswith("flip_idx:"):
                            inside = s.split(":", 1)[1].strip().strip("[]")
                            parts = [p.strip() for p in inside.split(",") if p.strip()]
                            try:
                                existing_flip_idx = [int(p) for p in parts]
                            except Exception:
                                existing_flip_idx = None
            except Exception:
                existing_nkp = None
        classes_file = os.path.join(dataset_dir, "classes.txt")
        if os.path.exists(classes_file):
            try:
                with open(classes_file, encoding="utf-8") as f:
                    existing_classes = [line.strip() for line in f if line.strip()]
            except Exception:
                existing_classes = []
        if not existing_classes:
            # FIFA-style: no classes.txt, names are inside data.yaml as "names: {0: football_pitch}"
            yaml_p = os.path.join(dataset_dir, "data.yaml")
            if os.path.exists(yaml_p):
                try:
                    in_names_block = False
                    with open(yaml_p, encoding="utf-8") as f:
                        for line in f:
                            s = line.rstrip()
                            if s.startswith("names:"):
                                rest = s.split(":", 1)[1].strip()
                                if rest.startswith("[") and rest.endswith("]"):
                                    inside = rest.strip("[]")
                                    existing_classes = [
                                        n.strip().strip("'\"")
                                        for n in inside.split(",")
                                        if n.strip()
                                    ]
                                    break
                                in_names_block = True
                                continue
                            if in_names_block:
                                if not s or not s.startswith((" ", "\t")):
                                    break
                                key_val = s.strip()
                                if ":" in key_val:
                                    nm = key_val.split(":", 1)[1].strip().strip("'\"")
                                    if nm:
                                        existing_classes.append(nm)
                except Exception:
                    pass
        file_prefix = f"{base_name}_"
    else:
        dataset_dir = os.path.join(
            video_dir, f"vaila_dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        file_prefix = ""

    detected_layout = _detect_dataset_layout(dataset_dir) if is_append else "vaila"
    layout_to_use = (layout or detected_layout) if is_append else (layout or "vaila")
    if layout_to_use not in ("vaila", "fifa"):
        layout_to_use = "vaila"

    expected_nkp = len(keypoint_names) if keypoint_names else 0
    if existing_nkp is not None and existing_nkp > 0:
        nkp = existing_nkp
    else:
        nkp = max(len(per_frame_valid_kpts[f]) for f in annotated_frames)
        nkp = max(1, nkp, expected_nkp)

    flip_idx_final: list[int]
    if existing_flip_idx and len(existing_flip_idx) == nkp:
        flip_idx_final = existing_flip_idx
    elif flip_idx and len(flip_idx) == nkp:
        flip_idx_final = list(flip_idx)
    else:
        flip_idx_final = list(range(nkp))

    class_names = sorted(set(existing_classes) | {class_name})
    cls_id = class_names.index(class_name) if class_name in class_names else 0

    for split in ("train", "val", "test"):
        img_dir, lbl_dir = _split_paths(dataset_dir, split, layout_to_use)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

    # Also store a readable vailá markers CSV in dataset root (easy Load in vailá).
    try:
        csv_video_stub = os.path.join(dataset_dir, f"{base_name}.mp4")
        save_coordinates(
            csv_video_stub,
            coordinates,
            total_frames,
            deleted_positions=deleted_positions,
            is_sequential=False,
            fixed_keypoints_count=(nkp if nkp else None),
            keypoint_start_idx=int(keypoint_start_idx),
            keypoint_index_base=int(keypoint_index_base),
            coord_format=coord_format,
            coord_decimals=coord_decimals,
        )
    except Exception:
        pass

    # classes.txt is kept for vaila layout (FIFA layout encodes names inside data.yaml).
    if layout_to_use == "vaila" or os.path.exists(os.path.join(dataset_dir, "classes.txt")):
        with open(os.path.join(dataset_dir, "classes.txt"), "w", encoding="utf-8") as f:
            for name in class_names:
                f.write(name + "\n")

    if len(split_ratios) != 3:
        split_ratios = (0.7, 0.2, 0.1)
    ratio_sum = float(sum(split_ratios))
    if ratio_sum <= 0:
        split_ratios = (0.7, 0.2, 0.1)
        ratio_sum = 1.0
    r_train, r_val, _ = (float(v) / ratio_sum for v in split_ratios)
    frames_ordered = list(annotated_frames)
    if str(split_mode).lower() == "random":
        random.shuffle(frames_ordered)
        print(">> vaila/getpixelvideo: pose split=random (frames shuffled)")
    else:
        frames_ordered = sorted(frames_ordered)
        print(
            ">> vaila/getpixelvideo: pose split=temporal "
            "(chronological train/val/test; no video frame leakage)"
        )
    n_total = len(frames_ordered)
    n_train = int(round(n_total * r_train))
    n_val = int(round(n_total * r_val))
    splits = {
        "train": frames_ordered[:n_train],
        "val": frames_ordered[n_train : n_train + n_val],
        "test": frames_ordered[n_train + n_val :],
    }

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, f"Could not open video: {video_path}"

    # Get precise metadata for rotation check
    metadata_export = get_precise_video_metadata(video_path)

    _save_banner(
        f"YOLO pose dataset -> {dataset_dir}",
        f"{n_total} annotated frames -> "
        f"train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}; "
        f"{nkp} keypoints; writing {image_ext.upper()} + .txt per frame",
    )
    tqdm_cls = _try_import_tqdm()

    written = 0
    for split_name, frames in splits.items():
        iterator = (
            tqdm_cls(
                frames,
                desc=f"[ML pose] {split_name:5s}",
                unit="frame",
                dynamic_ncols=True,
                leave=False,
            )
            if tqdm_cls is not None
            else frames
        )
        for frame_num in iterator:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            if not ret:
                continue
            frame = check_and_rotate_frame(frame, metadata_export)

            valid_pts = per_frame_valid_kpts[frame_num]
            kpts = list(valid_pts[:nkp]) + [None] * max(0, nkp - len(valid_pts))

            user_bbox = None
            if bboxes and frame_num in bboxes and bboxes[frame_num]:
                b = bboxes[frame_num][0]
                user_bbox = (
                    float(b["x"]),
                    float(b["y"]),
                    float(b["w"]),
                    float(b["h"]),
                )

            if user_bbox is not None:
                bx, by, bw, bh = user_bbox
            else:
                xs = [p[0] for p in kpts if p is not None]
                ys = [p[1] for p in kpts if p is not None]
                if not xs or not ys:
                    continue
                min_x, max_x = min(xs), max(xs)
                min_y, max_y = min(ys), max(ys)
                pad = bbox_pad_ratio * max(original_width, original_height)
                bx = max(0.0, min_x - pad)
                by = max(0.0, min_y - pad)
                bw = min(original_width - bx, (max_x - min_x) + 2 * pad)
                bh = min(original_height - by, (max_y - min_y) + 2 * pad)
                if bw <= 1 or bh <= 1:
                    bx = max(0.0, min_x - 2)
                    by = max(0.0, min_y - 2)
                    bw = min(original_width - bx, 4.0)
                    bh = min(original_height - by, 4.0)

            cx = (bx + bw / 2.0) / original_width
            cy = (by + bh / 2.0) / original_height
            w_n = bw / original_width
            h_n = bh / original_height
            cx = max(0.0, min(1.0, cx))
            cy = max(0.0, min(1.0, cy))
            w_n = max(0.0, min(1.0, w_n))
            h_n = max(0.0, min(1.0, h_n))

            parts = [f"{cls_id}", f"{cx:.6f}", f"{cy:.6f}", f"{w_n:.6f}", f"{h_n:.6f}"]
            for p in kpts:
                if p is None:
                    parts += ["0.000000", "0.000000", "0"]
                else:
                    kx = max(0.0, min(1.0, p[0] / original_width))
                    ky = max(0.0, min(1.0, p[1] / original_height))
                    parts += [f"{kx:.6f}", f"{ky:.6f}", "2"]

            img_dir, lbl_dir = _split_paths(dataset_dir, split_name, layout_to_use)
            img_filename = f"{file_prefix}frame_{frame_num:06d}.{image_ext}"
            img_path = os.path.join(img_dir, img_filename)
            txt_filename = f"{file_prefix}frame_{frame_num:06d}.txt"
            txt_path = os.path.join(lbl_dir, txt_filename)
            write_pose_pair(Path(img_path), Path(txt_path), frame, " ".join(parts) + "\n")
            written += 1

    cap.release()

    _write_pose_data_yaml(
        dataset_dir,
        nkp=nkp,
        keypoint_names=keypoint_names,
        flip_idx=flip_idx_final,
        layout=layout_to_use,
    )
    yaml_path = os.path.join(dataset_dir, "data.yaml")
    if keypoint_names:
        metadata_path = os.path.join(dataset_dir, "keypoints.json")
        metadata = {
            "kpt_shape": [nkp, 3],
            "keypoint_names": list(keypoint_names[:nkp])
            + [f"kp_{i + 1}" for i in range(len(keypoint_names), nkp)],
            "format": "Ultralytics YOLO pose: cls cx cy w h x y v...",
        }
        try:
            with open(metadata_path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2)
        except Exception:
            pass

    _save_done(f"YOLO pose dataset written to {dataset_dir} ({written} frames)")
    return (
        dataset_dir,
        "Pose dataset exported: "
        f"{written} frames, Nkp={nkp} (train: {len(splits['train'])}, "
        f"val: {len(splits['val'])}, test: {len(splits['test'])}, images: {image_ext})\n"
        f"YAML: {yaml_path}",
    )


def _write_pose_data_yaml(
    dataset_dir,
    nkp,
    keypoint_names=None,
    flip_idx=None,
    layout: str = "vaila",
):
    """Write ``data.yaml`` for YOLO pose training into ``dataset_dir``.

    Reads class names from ``classes.txt`` (or ``names:`` already in
    ``data.yaml`` for FIFA layout). ``layout`` selects between:

    * ``"vaila"`` - absolute paths to ``<dir>/{split}/images``
      (legacy / standalone export).
    * ``"fifa"`` - relative ``images/{split}`` (matches
      ``<dataset_root>/unified/data.yaml``).
    """
    classes_file = os.path.join(dataset_dir, "classes.txt")
    class_names: list[str] = []
    if os.path.exists(classes_file):
        try:
            with open(classes_file, encoding="utf-8") as f:
                class_names = [line.strip() for line in f if line.strip()]
        except Exception:
            class_names = []
    if not class_names:
        # Fallback: pull names from existing data.yaml (e.g. FIFA dataset before our write)
        yaml_p = os.path.join(dataset_dir, "data.yaml")
        if os.path.exists(yaml_p):
            try:
                in_names_block = False
                with open(yaml_p, encoding="utf-8") as f:
                    for line in f:
                        s = line.rstrip()
                        if s.startswith("names:"):
                            rest = s.split(":", 1)[1].strip()
                            if rest.startswith("[") and rest.endswith("]"):
                                inside = rest.strip("[]")
                                class_names = [
                                    n.strip().strip("'\"") for n in inside.split(",") if n.strip()
                                ]
                                break
                            in_names_block = True
                            continue
                        if in_names_block:
                            if not s or not s.startswith((" ", "\t")):
                                break
                            key_val = s.strip()
                            if ":" in key_val:
                                nm = key_val.split(":", 1)[1].strip().strip("'\"")
                                if nm:
                                    class_names.append(nm)
            except Exception:
                pass
    if not class_names:
        class_names = ["object"]

    flip_idx_use = list(flip_idx) if flip_idx and len(flip_idx) == nkp else list(range(nkp))
    keypoint_names = list(keypoint_names[:nkp]) if keypoint_names else []
    if len(keypoint_names) < nkp:
        keypoint_names.extend(f"kp_{i + 1}" for i in range(len(keypoint_names), nkp))

    if layout == "fifa":
        # FIFA dataset format: path + relative split directories, names as a YAML map.
        path_abs = os.path.abspath(dataset_dir).replace("\\", "/")
        names_block_lines = [f"  {i}: {nm}" for i, nm in enumerate(class_names)]
        names_block = "\n".join(names_block_lines)
        test_line = (
            "\ntest: images/test"
            if os.path.isdir(os.path.join(dataset_dir, "images", "test"))
            else ""
        )
        yaml_content = (
            f"# YOLO pose dataset - generated by {VAILA_MARK} getpixelvideo (FIFA layout)\n"
            f"path: {path_abs}\n"
            "train: images/train\n"
            f"val: images/val{test_line}\n"
            "\n"
            f"kpt_shape: [{nkp}, 3]\n"
            f"flip_idx: {flip_idx_use}\n"
            "\n"
            f"names:\n{names_block}\n"
            "\n"
            f"# kpt_names (informational): {keypoint_names}\n"
        )
    else:
        train_path = os.path.abspath(os.path.join(dataset_dir, "train", "images")).replace(
            "\\", "/"
        )
        val_path = os.path.abspath(os.path.join(dataset_dir, "val", "images")).replace("\\", "/")
        test_abs = os.path.abspath(os.path.join(dataset_dir, "test", "images")).replace("\\", "/")
        test_line = (
            f"\ntest: {test_abs}"
            if os.path.isdir(os.path.join(dataset_dir, "test", "images"))
            else ""
        )
        yaml_content = (
            f"# YOLO pose dataset - generated by {VAILA_MARK} getpixelvideo\n"
            "path: .\n"
            f"train: {train_path}\n"
            f"val: {val_path}{test_line}\n"
            f"nc: {len(class_names)}\n"
            f"names: {class_names}\n"
            f"kpt_shape: [{nkp}, 3]\n"
            f"flip_idx: {flip_idx_use}\n"
            f"kpt_names: {keypoint_names}\n"
        )
    yaml_path = os.path.join(dataset_dir, "data.yaml")
    try:
        with open(yaml_path, "w", encoding="utf-8") as f:
            f.write(yaml_content)
        print(f">> vaila/getpixelvideo: YOLO pose data.yaml -> {yaml_path}")
        print(
            ">> vaila/getpixelvideo: validate with: "
            f"uv run python -m vaila.yolotrain --data {yaml_path} "
            "--task auto --model auto --dry-run"
        )
    except Exception as exc:
        print(f"ERROR: failed to write YOLO pose data.yaml at {yaml_path}: {exc}")


def _dir_contains_png_files(directory: str) -> bool:
    """True when ``directory`` holds at least one still image (historical name)."""
    try:
        return os.path.isdir(directory) and any(_is_still_image(f) for f in os.listdir(directory))
    except OSError:
        return False


def _resolve_png_sequence_directory(directory: str, *, max_subdirs: int = 500) -> str | None:
    """Use directory if it contains stills, else first immediate subdirectory that does."""
    if not directory or not os.path.isdir(directory):
        return None
    if _dir_contains_png_files(directory):
        return os.path.abspath(directory)
    try:
        entries = sorted(os.listdir(directory))
    except OSError:
        return None
    checked = 0
    for name in entries:
        if checked >= max_subdirs:
            break
        sub = os.path.join(directory, name)
        if os.path.isdir(sub):
            checked += 1
            if _dir_contains_png_files(sub):
                return os.path.abspath(sub)
    return None


def classify_media_path(path: str) -> tuple[str | None, str | None, int]:
    """Auto-detect video / single still / image sequence from a file or directory path.

    Still extensions: png, jpg, jpeg, bmp, tif, tiff, webp. Source types stay
    ``single_png`` and ``png_sequence`` for every still extension.

    Rules:
    - Directory → image sequence (this dir or first child with stills), start frame 0.
    - A still with sibling stills (>1) → image sequence of the parent folder, starting
      at the selected file's natural-sorted index (not always the alphabetically
      first frame). Mixed extensions in one folder share that list.
    - Lone still → single image.
    - Any other existing file → video.

    Returns:
        ``(resolved_path, source_type, start_frame_index)`` or ``(None, None, 0)``
        if unusable. ``start_frame_index`` is only meaningful for ``png_sequence``.
    """
    if not path:
        return (None, None, 0)
    path = os.path.abspath(str(path).strip())
    if os.path.isdir(path):
        resolved = _resolve_png_sequence_directory(path)
        if resolved:
            count = sum(1 for f in os.listdir(resolved) if _is_still_image(f))
            print(f"Image sequence selected: {resolved} ({count} images)")
            return (resolved, "png_sequence", 0)
        print(f"Directory has no still images: {path}")
        return (None, None, 0)
    if not os.path.isfile(path):
        print(f"Path not found: {path}")
        return (None, None, 0)
    if _is_still_image(path):
        parent = os.path.dirname(path)
        try:
            still_count = sum(1 for f in os.listdir(parent) if _is_still_image(f))
        except OSError:
            still_count = 1
        if still_count > 1:
            start_idx = _png_sequence_index_for_file(parent, path)
            print(
                f"Image sequence detected from frame: {parent} ({still_count} images); "
                f"start index {start_idx} ({Path(path).name})"
            )
            return (parent, "png_sequence", start_idx)
        print(f"Image selected: {path}")
        return (path, "single_png", 0)
    print(f"Video selected: {path}")
    return (path, "video", 0)


def _get_media_path_linux():
    """Linux-native media selection using zenity to avoid Tkinter/Pygame conflicts.

    Single file dialog — source type is auto-detected (pick any still in a sequence folder).

    Returns:
        tuple: (path, source_type, start_frame) or (None, None, 0) if cancelled.
    """
    try:
        subprocess.run(["zenity", "--version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return _get_media_path_terminal()

    still_globs = _still_image_dialog_globs()
    video_globs = "*.mp4 *.avi *.mov *.mkv *.webm *.MP4 *.AVI *.MOV *.MKV *.WEBM"
    result = subprocess.run(
        [
            "zenity",
            "--file-selection",
            "--title=Select video, still image, or any frame from an image sequence folder",
            f"--file-filter=Video files|{video_globs}",
            f"--file-filter=Still image|{still_globs}",
            f"--file-filter=All supported|{video_globs} {still_globs}",
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode != 0 or not result.stdout.strip():
        return (None, None, 0)
    return classify_media_path(result.stdout.strip())


def _get_media_path_terminal():
    """Terminal fallback when no GUI dialog is available."""
    try:
        print("\nOpen media - Terminal mode (zenity not available)")
        print("Enter path to a video, still image, or image-sequence folder (q = cancel)")
        path = input("Path: ").strip()
    except EOFError:
        print("No interactive terminal. Install zenity for GUI: sudo apt install zenity")
        return (None, None, 0)
    if not path or path.lower() == "q":
        return (None, None, 0)
    return classify_media_path(path)


def ensure_decodable_video(path: str) -> str | None:
    """``path`` when OpenCV decodes it, else (after asking) an H.264 copy, else None.

    opencv-python's bundled FFmpeg has no software AV1 decoder, so AV1 videos
    (e.g. YouTube downloads) open but never return a frame. The copy
    (``<stem>_h264.mp4`` beside the source) keeps every frame and timestamp;
    an existing readable copy is reused without asking.
    """
    try:
        from .ffmpeg_utils import (
            opencv_compatible_copy,
            opencv_copy_path,
            opencv_needs_compatible_copy,
            opencv_reads_video,
            video_is_interlaced,
        )
    except ImportError:
        from ffmpeg_utils import (  # ty: ignore[unresolved-import]
            opencv_compatible_copy,
            opencv_copy_path,
            opencv_needs_compatible_copy,
            opencv_reads_video,
            video_is_interlaced,
        )

    if not opencv_needs_compatible_copy(path):
        return path
    copy_path = opencv_copy_path(path)
    if copy_path.is_file() and opencv_reads_video(copy_path) and not video_is_interlaced(copy_path):
        print(f"OpenCV cannot decode {Path(path).name}; opening its H.264 copy: {copy_path}")
        return str(copy_path)
    codec = get_precise_video_metadata(path).get("codec") or "unknown"
    interlaced = video_is_interlaced(path)
    message = (
        f"OpenCV cannot decode {Path(path).name} "
        f"({'interlaced video' if interlaced else f'video codec: {codec}'}).\n"
        + (
            "Interlaced frames cannot be converted to progressive BGR by OpenCV's "
            "FFmpeg (swscaler). A progressive H.264 copy (yadif) is needed.\n\n"
            if interlaced
            else "The FFmpeg inside opencv-python has no software AV1 decoder.\n\n"
        )
        + f"Create an H.264 copy beside it and open that?\n{copy_path.name}\n\n"
        "Same frames and timestamps; the original is kept. Takes a few minutes."
    )
    print(message)
    import tkinter as tk
    from tkinter import messagebox

    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        convert = messagebox.askyesno("Video codec not supported", message, parent=root)
        root.destroy()
    except tk.TclError:
        convert = input("Convert to H.264? [y/N] ").strip().lower() in ("y", "yes")
    if not convert:
        print("Video not opened (codec not supported by OpenCV).")
        return None
    try:
        copy_path = opencv_compatible_copy(path)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"H.264 conversion failed: {exc}")
        return None
    print(f"Opening H.264 copy: {copy_path}")
    return str(copy_path)


def get_media_path():
    """Open one file picker; auto-detect video, single still, or image sequence.

    On Linux, uses zenity to avoid Tkinter/Pygame display conflicts.
    For an image sequence, select any frame in the folder (or pass the folder path
    via CLI / terminal). The selected still becomes the starting frame index.

    Returns:
        tuple: (path, source_type, start_frame) where source_type is
        "video" | "single_png" | "png_sequence", or (None, None, 0) if cancelled.
    """
    if platform.system() == "Linux":
        return _get_media_path_linux()

    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        root.update_idletasks()

        still_globs = _still_image_dialog_globs()
        file_types = [
            ("Video Files", "*.mp4 *.MP4 *.avi *.AVI *.mov *.MOV *.mkv *.MKV *.webm *.WEBM"),
            ("Still image", still_globs),
            ("All supported", f"*.mp4 *.avi *.mov *.mkv *.webm {still_globs}"),
        ]
        path = filedialog.askopenfilename(
            title="Select video, still image, or any frame from an image sequence folder",
            filetypes=file_types,
        )
        root.destroy()
        if not path:
            return (None, None, 0)
        return classify_media_path(path.strip())

    except Exception as e:
        print(f"Error with file dialog: {e}")
        import traceback

        traceback.print_exc()
        return (None, None, 0)


def get_video_path():
    """Return single path for backward compatibility; prefers video/single_png from get_media_path."""
    path, _source_type, _start = get_media_path()
    return path


# This function is a duplicate/legacy version - keeping for compatibility
# The main load_coordinates_from_file function is defined above


def run_getpixelvideo(
    initial_dataset_dir=None,
    initial_media_path=None,
    initial_source_type=None,
    initial_fifa_mode: bool = False,
    initial_start_frame: int = 0,
    freekiki_options: dict | None = None,
    initial_track_csv: str | None = None,
    initial_one_line_csv: str | None = None,
    initial_kick_run: str | None = None,
    initial_calib_frames: str | None = None,
    initial_speed_unit: str | None = None,
):
    # Print the script version and directory
    print(f"Running script: {Path(__file__).name}")
    print(f"Script directory: {Path(__file__).parent}")
    print("Starting GetPixelVideo...")
    print("-" * 80)

    start_frame = max(0, int(initial_start_frame or 0))
    if initial_media_path and initial_source_type:
        media_path, source_type = initial_media_path, initial_source_type
        print(f"Using CLI media: {media_path} ({source_type})")
        if source_type == "png_sequence" and start_frame:
            print(f"Image sequence start frame index: {start_frame}")
    else:
        media_path, source_type, start_frame = get_media_path()
    if not media_path or not source_type:
        print("No media selected. Exiting.")
        return
    if source_type == "video":
        media_path = ensure_decodable_video(media_path)
        if media_path is None:
            return

    video_path = media_path  # logical path for saving (file or dir)

    # User requested to remove the startup prompt since there is a Load button in the GUI.
    print("\n" + "=" * 50)
    print(f"{VAILA_MARK} – Pixel Coordinate Tool")
    print("=" * 50)
    print("Starting fresh. Use the 'Load' button to import keypoints.")

    load_existing = False

    frame_source = create_frame_source(media_path, source_type, start_index=start_frame)
    if not frame_source.isOpened():
        print("Error opening media.")
        return
    if source_type == "video":
        metadata = align_video_metadata(frame_source, get_precise_video_metadata(media_path))
    else:
        metadata = get_image_sequence_metadata(media_path, source_type, start_index=start_frame)
    total_frames = metadata.get("nb_frames") or int(frame_source.get(cv2.CAP_PROP_FRAME_COUNT))
    vw = metadata.get("width") or int(frame_source.get(cv2.CAP_PROP_FRAME_WIDTH))
    vh = metadata.get("height") or int(frame_source.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if source_type == "png_sequence" and total_frames:
        start_frame = max(0, min(start_frame, int(total_frames) - 1))

    if load_existing:
        loaded_data, labels = load_coordinates_from_file(total_frames, vw, vh)

        # Check if it's a YOLO dataset marker
        if isinstance(loaded_data, dict) and "_yolo_dataset" in loaded_data:
            # User selected a YOLO dataset, load it now
            dataset_path = loaded_data["_yolo_dataset"]
            print(f"\nLoading YOLO dataset from: {dataset_path}")
            coordinates = load_yolo_dataset(dataset_path, video_path, total_frames, vw, vh)
            if not coordinates:
                print("Failed to load YOLO dataset. Starting fresh.")
                coordinates = None
        else:
            coordinates = loaded_data
    else:
        coordinates = None
        labels = []

    # --one-line CSV: open in 1-line mode with the points of that file, to add to them.
    initial_one_line = None
    if initial_one_line_csv:
        try:
            ol_markers, ol_deleted = read_one_line_csv(initial_one_line_csv, video_path)
        except (OSError, ValueError) as exc:
            print(f"Error: --one-line: {exc}")
            return
        initial_one_line = {"markers": ol_markers, "deleted": ol_deleted}
        print(
            f"1-line: {len(one_line_live_indices(ol_markers, ol_deleted))} points from "
            f"{initial_one_line_csv}; Ctrl+I to edit, the next click is p{len(ol_markers)}"
        )

    while True:
        initial_labeling_mode = getattr(run_getpixelvideo, "_initial_labeling_mode", None)
        result = play_video_with_controls(
            video_path,
            coordinates,
            labels,
            initial_dataset_dir=initial_dataset_dir,
            initial_labeling_mode=initial_labeling_mode,
            frame_source=frame_source,
            metadata=metadata,
            initial_fifa_mode=initial_fifa_mode,
            initial_frame=start_frame,
            freekiki_options=freekiki_options,
            initial_track_csv=initial_track_csv,
            initial_one_line=initial_one_line,
            initial_kick_run=initial_kick_run,
            initial_calib_frames=initial_calib_frames,
            initial_speed_unit=initial_speed_unit,
        )
        initial_calib_frames = None  # an explicit calibration file is for the first video only
        initial_track_csv = None  # the preset track is for the first video only
        # F8 with 1-line on hands the points over to the next video.
        initial_one_line = result[5] if result and len(result) > 5 else None
        # Tpl -> K: the folder to measure on the video opened next (None for a plain F8).
        initial_kick_run = result[6] if result and len(result) > 6 else None
        # The speed unit chosen with the Spd button stays for the next video (F8).
        if result and len(result) > 7 and result[7] in quickmeasure.SPEED_UNIT_CYCLE:
            initial_speed_unit = result[7]
        # F8 "Open another video" returns (switch_video, new_path, current_dataset_dir, labeling_mode)
        if result and len(result) >= 3 and result[0] == "switch_video":
            if len(result) > 4 and result[4]:
                # FreeKiki Load: the new video opens in FreeKiki correction mode.
                try:
                    from . import freekiki as _freekiki
                except ImportError:
                    import freekiki as _freekiki  # ty: ignore[unresolved-import]
                freekiki_options = _freekiki.freekiki_run_options(result[4])
                initial_fifa_mode = True  # same as the --freekiki CLI flags
            elif freekiki_options is not None:
                freekiki_options["session"] = None
                freekiki_options["predictions"] = None
            video_path = result[1]
            initial_dataset_dir = result[2]
            initial_labeling_mode = result[3] if len(result) > 3 else False
            coordinates = None
            labels = []
            # Re-open media for next iteration (path may be video, single_png, or png_sequence dir)
            frame_source.release()
            media_path, source_type, start_frame = classify_media_path(video_path)
            if not media_path or not source_type:
                break
            if source_type == "video":
                media_path = ensure_decodable_video(media_path)
                if media_path is None:
                    break
            video_path = media_path
            frame_source = create_frame_source(media_path, source_type, start_index=start_frame)
            if not frame_source.isOpened():
                print("Error opening media.")
                break
            if source_type == "video":
                metadata = align_video_metadata(
                    frame_source, get_precise_video_metadata(media_path)
                )
            else:
                metadata = get_image_sequence_metadata(
                    media_path, source_type, start_index=start_frame
                )
            total_frames = metadata.get("nb_frames") or int(
                frame_source.get(cv2.CAP_PROP_FRAME_COUNT)
            )
            if source_type == "png_sequence" and total_frames:
                start_frame = max(0, min(start_frame, int(total_frames) - 1))
            total_frames = metadata.get("nb_frames") or int(
                frame_source.get(cv2.CAP_PROP_FRAME_COUNT)
            )
            vw = metadata.get("width") or int(frame_source.get(cv2.CAP_PROP_FRAME_WIDTH))
            vh = metadata.get("height") or int(frame_source.get(cv2.CAP_PROP_FRAME_HEIGHT))
            continue
        break


if __name__ == "__main__":
    if "-h" in sys.argv or "--help" in sys.argv:
        print(
            "Usage: uv run vaila/getpixelvideo.py [options]\n"
            "  -f, --file PATH     Video, single still image, or folder of frames (auto-detect)\n"
            "  -d, --dir DIR       Folder of still images (png/jpg/jpeg/bmp/tif/tiff/webp)\n"
            "  --sequence DIR      Folder of still images (same as --dir; subfolders ok)\n"
            "  --dataset DIR       YOLO / multi-video dataset root\n"
            "  --fifa / --fifa-dataset [DIR]  FIFA labeling mode\n"
            "  --freekiki  Manual Kiki49 review session\n"
            "  --freekiki-workspace WS  Save under WS/incoming; enable active-model prediction\n"
            "  --freekiki-session SESSION.json  Reopen reviewed markers and states\n"
            "  --freekiki-predictions DIR  Load detect's field_kps_raw.csv\n"
            "  --freekiki-export-mode MODE  Default export mode: full (all frames) or only_correct\n"
            "  --freekiki-videos DIR  Review videos in a folder\n"
            "  --freekiki-run DIR  FreeKiki Load: open a freekiki detect run/batch folder (finds the video)\n"
            "  --kick-run DIR  Kick Measure: open a FreeKiki kick_analysis folder to measure on its video\n"
            "                  (with -f VIDEO: that camera; without: the reference camera)\n"
            "  --calib-frames PATH  Per-frame calibration: a <stem>_frames.dlt3d (camera of every frame,\n"
            "                  metres + heights) or <stem>_frames.dlt2d written next to the SAM 3 outputs;\n"
            "                  also loaded by itself from the SAM 3 folder / kick_analysis_*/work\n"
            "  --track-csv PATH  Load a tracking CSV at start-up (no dialog), e.g. a FreeKiki ball track\n"
            "  --ai-models DIR  Folder where the AI Track network is kept (beats VAILA_AI_MODELS_HOME);\n"
            "                  the Net button opens its window (python -m vaila.ai_tracker_hub gui)\n"
            "  --speed-unit {both,m/s,km/h}  Speed display at start (default both = m/s and km/h\n"
            "                  together); the Spd toolbar button changes it. CSVs stay in m/s\n"
            "  --one-line CSV  Open in 1-line mode with the points of a *_markers_1_line.csv and add\n"
            "                  to them (build one DLT calibration row over several videos; F8 = next)\n"
            "  --export-bbox-coords PATH  Convert bbox tracking/contours to five coordinate CSVs and exit\n"
            "Run without arguments to open one file picker (type auto-detected).\n"
            "Full options are documented in the module docstring (top of getpixelvideo.py)."
        )
        raise SystemExit(0)

    if "--ai-models" in sys.argv:
        pos = sys.argv.index("--ai-models")
        if pos + 1 >= len(sys.argv) or sys.argv[pos + 1].startswith("-"):
            raise SystemExit("--ai-models requires a folder")
        ai_tracker_store.set_session_home(sys.argv[pos + 1])
        try:
            ai_tracker_store.resolve_home()  # creates the folder now: a bad path stops here
        except ValueError as exc:
            raise SystemExit(f"--ai-models: {exc}") from exc

    initial_speed_unit = None
    if "--speed-unit" in sys.argv:
        pos = sys.argv.index("--speed-unit")
        choices = ", ".join(quickmeasure.SPEED_UNIT_CYCLE)
        if pos + 1 >= len(sys.argv) or sys.argv[pos + 1] not in quickmeasure.SPEED_UNIT_CYCLE:
            given = sys.argv[pos + 1] if pos + 1 < len(sys.argv) else "nothing"
            raise SystemExit(f"--speed-unit must be one of {choices} (got: {given})")
        initial_speed_unit = sys.argv[pos + 1]

    if "--export-bbox-coords" in sys.argv:
        idx = sys.argv.index("--export-bbox-coords")
        if idx + 1 < len(sys.argv):
            target_path = sys.argv[idx + 1]
            video_path = None
            if "-f" in sys.argv:
                v_idx = sys.argv.index("-f")
                if v_idx + 1 < len(sys.argv):
                    video_path = sys.argv[v_idx + 1]
            elif "--file" in sys.argv:
                v_idx = sys.argv.index("--file")
                if v_idx + 1 < len(sys.argv):
                    video_path = sys.argv[v_idx + 1]
            res = do_export_bbox_coords(target_path, video_path)
            if res:
                print(">> BBox / Contour conversion completed successfully!")
                sys.exit(0)
            else:
                print(">> BBox / Contour conversion failed!")
                sys.exit(1)
        else:
            print("Error: --export-bbox-coords requires a file path.")
            sys.exit(1)

    initial_dataset_dir = None
    initial_media_path = None
    initial_source_type = None
    initial_start_frame = 0
    initial_fifa_mode = False
    freekiki_options = None
    if any(
        arg in sys.argv
        for arg in (
            "--freekiki",
            "--freekiki-workspace",
            "--freekiki-session",
            "--freekiki-predictions",
            "--freekiki-export-mode",
            "--freekiki-videos",
        )
    ):
        freekiki_options = {}
        for flag, key in (
            ("--freekiki-workspace", "workspace"),
            ("--freekiki-session", "session"),
            ("--freekiki-predictions", "predictions"),
            ("--freekiki-export-mode", "export_mode"),
        ):
            if flag in sys.argv:
                pos = sys.argv.index(flag)
                if pos + 1 >= len(sys.argv) or sys.argv[pos + 1].startswith("-"):
                    raise SystemExit(f"{flag} requires a path")
                freekiki_options[key] = sys.argv[pos + 1]
        initial_fifa_mode = True

    if "--dataset" in sys.argv:
        idx = sys.argv.index("--dataset")
        if idx + 1 < len(sys.argv):
            initial_dataset_dir = sys.argv[idx + 1]
            if not os.path.isdir(initial_dataset_dir):
                print(f"Error: --dataset path is not a directory: {initial_dataset_dir}")
                initial_dataset_dir = None

    if "--fifa-dataset" in sys.argv:
        idx = sys.argv.index("--fifa-dataset")
        # Accept --fifa-dataset DIR (with arg) or --fifa-dataset (flag-only, opens picker later).
        if idx + 1 < len(sys.argv) and not sys.argv[idx + 1].startswith("-"):
            fifa_dir = sys.argv[idx + 1]
            if os.path.isdir(fifa_dir):
                initial_dataset_dir = os.path.abspath(fifa_dir)
                initial_fifa_mode = True
                print(f"FIFA dataset mode: appending to {initial_dataset_dir}")
            else:
                print(f"Error: --fifa-dataset path is not a directory: {fifa_dir}")
        else:
            initial_fifa_mode = True
            print("FIFA dataset mode enabled (no dataset dir given; F9 will create a new one)")
    elif "--fifa" in sys.argv:
        # Short alias: enable FIFA labeling mode without specifying a dataset directory.
        initial_fifa_mode = True
        print("FIFA labeling mode enabled (no dataset dir given; F9 will create a new one)")

    if "--sequence" in sys.argv:
        idx = sys.argv.index("--sequence")
        if idx + 1 < len(sys.argv):
            seq_dir = sys.argv[idx + 1]
            resolved = _resolve_png_sequence_directory(seq_dir)
            if resolved:
                initial_media_path = resolved
                initial_source_type = "png_sequence"
                initial_start_frame = 0
                if resolved != os.path.abspath(seq_dir):
                    print(f"Image sequence: using subdirectory with frames: {resolved}")
            else:
                print(f"Error: --sequence path has no folder with still images: {seq_dir}")

    if initial_media_path is None and ("-d" in sys.argv or "--dir" in sys.argv):
        opt = "-d" if "-d" in sys.argv else "--dir"
        idx = sys.argv.index(opt)
        if idx + 1 < len(sys.argv):
            seq_dir = sys.argv[idx + 1]
            resolved = _resolve_png_sequence_directory(seq_dir)
            if resolved:
                initial_media_path = resolved
                initial_source_type = "png_sequence"
                initial_start_frame = 0
                if resolved != os.path.abspath(seq_dir):
                    print(f"Image sequence: using subdirectory with frames: {resolved}")
            else:
                print(f"Error: {opt} path has no folder with still images: {seq_dir}")

    if initial_media_path is None and ("-f" in sys.argv or "--file" in sys.argv):
        opt = "-f" if "-f" in sys.argv else "--file"
        idx = sys.argv.index(opt)
        if idx + 1 < len(sys.argv):
            file_path = sys.argv[idx + 1]
            resolved_path, resolved_type, resolved_start = classify_media_path(file_path)
            if resolved_path and resolved_type:
                initial_media_path = resolved_path
                initial_source_type = resolved_type
                initial_start_frame = resolved_start
            else:
                print(f"Error: {opt} path is not usable media: {file_path}")

    if (
        freekiki_options is not None
        and freekiki_options.get("session")
        and initial_media_path is None
    ):
        try:
            from . import freekiki as _freekiki
        except ImportError:
            import freekiki as _freekiki  # ty: ignore[unresolved-import]
        session = _freekiki.load_review_session(freekiki_options["session"])
        initial_media_path = session["video"]
        initial_source_type = "video"
    if "--freekiki-run" in sys.argv:
        pos = sys.argv.index("--freekiki-run")
        if pos + 1 >= len(sys.argv):
            raise SystemExit("--freekiki-run requires a freekiki detect run or batch folder")
        try:
            from . import freekiki as _fk
        except ImportError:
            import freekiki as _fk  # ty: ignore[unresolved-import]
        runs = _fk.detect_runs(sys.argv[pos + 1])
        if not runs:
            raise SystemExit(f"Not a freekiki detect run or batch: {sys.argv[pos + 1]}")
        for run, video in runs:  # a batch opens its videos one after the other
            run_getpixelvideo(
                initial_media_path=str(video),
                initial_source_type="video",
                initial_fifa_mode=True,
                freekiki_options=_fk.freekiki_run_options(run),
                initial_speed_unit=initial_speed_unit,
            )
        raise SystemExit(0)

    if "--freekiki-videos" in sys.argv:
        assert freekiki_options is not None
        pos = sys.argv.index("--freekiki-videos")
        if pos + 1 >= len(sys.argv):
            raise SystemExit("--freekiki-videos requires a directory")
        directory = Path(sys.argv[pos + 1])
        videos = sorted(
            p
            for p in directory.iterdir()
            if p.suffix.lower() in (".mp4", ".avi", ".mkv", ".mov", ".webm")
        )
        if not videos:
            raise SystemExit(f"No videos in {directory}")
        for video in videos:
            run_getpixelvideo(
                initial_media_path=str(video),
                initial_source_type="video",
                initial_fifa_mode=True,
                freekiki_options=dict(freekiki_options),
                initial_speed_unit=initial_speed_unit,
            )
        raise SystemExit(0)

    initial_track_csv = None
    if "--track-csv" in sys.argv:
        pos = sys.argv.index("--track-csv")
        if pos + 1 >= len(sys.argv) or sys.argv[pos + 1].startswith("-"):
            raise SystemExit("--track-csv requires a path")
        initial_track_csv = sys.argv[pos + 1]
        if not os.path.isfile(initial_track_csv):
            raise SystemExit(f"--track-csv file not found: {initial_track_csv}")

    initial_one_line_csv = None
    if "--one-line" in sys.argv:
        pos = sys.argv.index("--one-line")
        if pos + 1 >= len(sys.argv) or sys.argv[pos + 1].startswith("-"):
            raise SystemExit("--one-line requires a *_markers_1_line.csv path")
        initial_one_line_csv = sys.argv[pos + 1]
        if not os.path.isfile(initial_one_line_csv):
            raise SystemExit(f"--one-line file not found: {initial_one_line_csv}")

    initial_kick_run = None
    if "--kick-run" in sys.argv:
        pos = sys.argv.index("--kick-run")
        if pos + 1 >= len(sys.argv) or sys.argv[pos + 1].startswith("-"):
            raise SystemExit("--kick-run requires a kick_analysis folder")
        initial_kick_run = sys.argv[pos + 1]
        if initial_media_path is None:  # no -f: the reference camera video of the run
            try:
                kick_video = kick_run_video(initial_kick_run)
            except (OSError, ValueError, KeyError) as exc:
                raise SystemExit(f"--kick-run: {exc}") from exc
            resolved_path, resolved_type, resolved_start = classify_media_path(str(kick_video))
            if not (resolved_path and resolved_type):
                raise SystemExit(f"--kick-run: video not usable: {kick_video}")
            initial_media_path = resolved_path
            initial_source_type = resolved_type
            initial_start_frame = resolved_start

    initial_calib_frames = parse_calib_frames_arg(sys.argv)

    run_getpixelvideo(
        initial_dataset_dir=initial_dataset_dir,
        initial_media_path=initial_media_path,
        initial_source_type=initial_source_type,
        initial_fifa_mode=initial_fifa_mode,
        initial_start_frame=initial_start_frame,
        freekiki_options=freekiki_options,
        initial_track_csv=initial_track_csv,
        initial_one_line_csv=initial_one_line_csv,
        initial_kick_run=initial_kick_run,
        initial_calib_frames=initial_calib_frames,
        initial_speed_unit=initial_speed_unit,
    )
