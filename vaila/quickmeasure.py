"""
================================================================================
Script: quickmeasure.py
================================================================================
vailá - Multimodal Toolbox
© Paulo Santiago, Guilherme Cesar, Ligia Mochida, Bruno Bedo
https://github.com/vaila-multimodaltoolbox/vaila
Please see AUTHORS for contributors.

Author: Paulo Santiago
Version: 0.4.19
Created: 06 September 2026
Update Date: 07 December 2026
================================================================================
Description:
    Kinovea-style on-image calibration and measurements for `getpixelvideo.py`.

    Host UI splits into **CALIB** (build / load planar calibrations) and
    **MEASURE** (digit-key distance / area / angle / velocity / accel / level).
    A session may hold one **default** (whole-video) calibration plus optional
    **per-frame** overrides; measures resolve ``frame → override → default``.

    Calibration modes now: ``line``, ``plane`` (DLT2D), ``ref3d`` (drop one
    world axis → planar DLT2D) and ``camera3d`` (one 3x4 camera per video frame
    from ``vaila.kick_measure.CameraTrack``: a pixel becomes a point on the
    pitch grass of *its own frame*, so modes 1–6 give real metres in any frame
    of a ``kick_analysis_*`` folder). Future: ``dlt3d`` (11 params); when one
    world axis is held at 0 that model is usable as planar 2D — not implemented yet.

    After ``MEASURE`` is on (and optionally calibrated):
      ``1`` distance   — 2 clicks → line + length label (repeat for more pairs)
      ``2`` area       — ≥3 clicks, ``Enter`` closes the polygon → area label
      ``3`` angle      — 3 clicks (vertex in the middle) → angle label
      ``4`` velocity   — 2 clicks on different frames (needs FPS)
      ``5`` acceleration — 3 clicks on distinct frames (needs FPS)
      ``6`` level      — laser-style H+V crosshair + axis-snapped tape (2 clicks)
      ``7`` height     — 2 clicks, same frame: base on the grass, top (needs ``camera3d``)
      ``8`` plane line — 2 clicks on the grass (kick → arrival) fix a vertical plane; every
                         click after that gives the ball's distance along the line ``s`` and
                         height ``z`` in that plane, plus 3D speed / acceleration of the
                         sequence (needs ``camera3d``; FPS optional, for speed / acceleration)
      ``9`` event      — 2 clicks on different frames: start and end → duration, mean speed
      ``0`` spin       — each click marks the *same* ball mark in another frame; from the
                         2nd click the result updates (turns, rps, rpm, ±1 frame)
      ``,`` arc/curve  — polyline of ≥3 clicks: curve length + fitted arc (radius, angle,
                         sagitta); the result updates on every click
      ``.`` height line— 1 click in the plane of ``8`` → guide at that height, drawn over
                         the video in every frame (``QuickMeasureSession.height_line_guides``)
      ``,`` and ``.`` are the free keys of getpixelvideo's main loop (no other binding), exist
      on US and ABNT2 keyboards, and cannot be confused with the digit row.
      Clear / Backspace — wipe draft + points + drawn results (keeps calib)
      Ctrl+Z / Ctrl+Y  — undo / redo measure actions

    Calibration flow (CALIB button / Shift+Q):
      - ``line``  — 2 clicks on a segment of known length + the typed length.
      - ``plane`` — 4 clicks around a rectangle of known width/height.
      - ``ref3d`` — load a ``.ref3d`` (modes 1–3 / dlt3d formats 1–4), drop one
                    world axis for planar ``rec2d``, then pixel CSV or guide clicks.
      - Scope: default (all frames) or this frame only.

    The first save in a session creates ``processed_quickmeasure_<timestamp>/``;
    calibration autosaves and later ``S`` saves update that same directory.
    It contains CSV data plus a didactic ``quickmeasure_report.html`` explaining
    every measurement, metric, result, and exported column. Results use a
    matrix-friendly layout: one result per row and scalar ``point_N_*`` columns,
    never packed coordinate/list strings. Velocity/acceleration require video FPS.
    Hover status can show pixel and real-world coords via ``format_hover_coords``.

Units:
    - Uncalibrated session: pixel units ("px", "px/s", "px/s^2").
    - Calibrated session (DLT2D loaded): whatever unit the REF2D file used
      (assumed metres, "m"/"m/s"/"m/s^2", matching dlt2d.py/rec2d.py's own
      convention) — the caller may override `unit_label`.
    - Display-only toggle: ``format_speed`` / ``format_result(..., speed_unit=)`` show
      metres-per-second as ``m/s``, ``km/h`` (×3.6) or ``both`` (``11.2 m/s (40.3 km/h)``,
      the default; cycle ``SPEED_UNIT_CYCLE``); stored CSVs stay in SI.

License:
    This program is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by the
    Free Software Foundation, either version 3 of the License, or (at your
    option) any later version.

    This program is distributed in the hope that it will be useful, but
    WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
    General Public License for more details.

    You should have received a copy of the GNU GPLv3 (General Public
    License Version 3) along with this program. If not, see
    <https://www.gnu.org/licenses/>.
"""

from __future__ import annotations

import copy
import html
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

try:
    from .dlt2d import dlt2d as dlt2d_solve
    from .dlt2d import process_files as dlt2d_process_files
    from .dlt3d import detect_ref3d_format, normalize_ref3d_to_format1
    from .rec2d_one_dlt2d import rec2d
except ImportError:
    from dlt2d import dlt2d as dlt2d_solve  # ty: ignore[unresolved-import]
    from dlt2d import process_files as dlt2d_process_files  # ty: ignore[unresolved-import]
    from dlt3d import (  # ty: ignore[unresolved-import]
        detect_ref3d_format,
        normalize_ref3d_to_format1,
    )
    from rec2d_one_dlt2d import rec2d  # ty: ignore[unresolved-import]

if TYPE_CHECKING:  # kick_measure (scipy) is imported lazily: keep the GUI start-up light
    try:
        from .kick_measure import CameraTrack, LinePlane
    except ImportError:
        from kick_measure import CameraTrack, LinePlane  # ty: ignore[unresolved-import]


def _kick_measure():
    """Lazy import of ``kick_measure`` (dual-import pattern, loads scipy on first use)."""
    try:
        from . import kick_measure as km
    except ImportError:
        import kick_measure as km  # ty: ignore[unresolved-import]
    return km


MEASURE_TYPES: tuple[str, ...] = (
    "distance",
    "area",
    "angle",
    "velocity",
    "acceleration",
    "level",
)

# Digit keys after ``Q`` select the live measure mode (see LIVE_MODE_KEYS).
LIVE_MODE_KEYS: dict[str, str] = {
    "1": "distance",
    "2": "area",
    "3": "angle",
    "4": "velocity",
    "5": "acceleration",
    "6": "level",
    # Kick Measure modes (need a ``camera3d`` calibration unless noted).
    "7": "height",
    "8": "lineplane",
    "9": "event",
    "0": "spin",
    ",": "arc",
    ".": "heightline",
}
# Auto-finalize after this many draft clicks. ``None`` means press Enter (area) or, for the
# modes in LIVE_MODE_RUNNING_MIN, a result that updates on every click.
LIVE_MODE_AUTO_POINTS: dict[str, int | None] = {
    "distance": 2,
    "area": None,
    "angle": 3,
    "velocity": 2,
    "acceleration": 3,
    "level": 2,
    "height": 2,
    "lineplane": 2,  # 2 clicks fix the line, then 1 click per ball position (see _auto_points)
    "event": 2,
    "spin": None,
    "arc": None,
    "heightline": 1,
}
LIVE_MODE_NEEDS_FPS: frozenset[str] = frozenset({"velocity", "acceleration", "event", "spin"})
# Open-ended modes: the result appears at this many clicks and is replaced by every new click
# (Enter / another mode key closes it). The host needs no Enter handling for them.
LIVE_MODE_RUNNING_MIN: dict[str, int] = {"spin": 2, "arc": 3}
# Modes that only work with a ``camera3d`` calibration.
LIVE_MODE_NEEDS_CAMERA: frozenset[str] = frozenset({"height", "lineplane", "heightline"})
# Result ``type`` of each mode when it differs from the mode name.
LIVE_MODE_RESULT_TYPE: dict[str, str] = {"heightline": "height_line"}
KICK_MEASURE_TYPES: tuple[str, ...] = (
    "height",
    "line_plane",
    "plane_point",
    "height_line",
    "event",
    "spin",
    "arc",
)
# Scalar columns of ``results_dataframe`` filled from ``result["extra"]`` (blank when absent).
RESULT_EXTRA_COLUMNS: tuple[str, ...] = (
    "uncertainty",  # +- in the unit of ``value`` (see the per-type definition in the report)
    "length_unit",
    "camera_source",
    "approximate",
    "plane",
    "frame_start",
    "frame_end",
    "s",
    "x",
    "y",
    "z",
    "speed",
    "accel",
    "turns",
    "rps",
    "rpm",
    "rpm_uncertainty",
    "radius",
    "angle_deg",
    "sagitta",
    "arc_length",
    "note",
)

# In-memory undo depth for MEASURE draft / result edits (Ctrl+Z / Ctrl+Y).
MEASURE_UNDO_STACK_MAX = 50


def snap_level_endpoint(ox: float, oy: float, x: float, y: float) -> tuple[float, float, str]:
    """Snap ``(x, y)`` to the nearer image-space axis through ``(ox, oy)``.

    Returns ``(end_x, end_y, axis)`` where ``axis`` is ``\"H\"`` or ``\"V\"``.
    """
    dx = float(x) - float(ox)
    dy = float(y) - float(oy)
    if abs(dx) >= abs(dy):
        return float(x), float(oy), "H"
    return float(ox), float(y), "V"


# Click-based calibration modes and how many image clicks each one needs.
CALIBRATION_MODES: tuple[str, ...] = ("line", "plane")
CALIBRATION_CLICKS: dict[str, int] = {"line": 2, "plane": 4}
# Real-world measurements the user must type after clicking, per mode.
CALIBRATION_MEASURES: dict[str, tuple[str, ...]] = {
    "line": ("length",),
    "plane": ("width", "height"),
}

# Plane used for single-camera DLT2D from a 3D REF3D: drop one world axis.
PLANE_DROP_AXES: tuple[str, ...] = ("z", "y", "x")
PLANE_KEEP_AXES: dict[str, tuple[str, str]] = {
    "z": ("x", "y"),  # XY plane (floor / top-down)
    "y": ("x", "z"),  # XZ plane
    "x": ("y", "z"),  # YZ plane
}


class QuickMeasureError(ValueError):
    """Raised for invalid/insufficient quick-measurement input.

    A plain ValueError subclass so callers that already catch ValueError
    keep working, while UI code can special-case this type if it wants to.
    """


def _point_numbers_from_columns(columns) -> list[int]:
    numbers: set[int] = set()
    for col in columns:
        if isinstance(col, str) and col.startswith("p") and "_" in col:
            head = col.split("_", 1)[0][1:]
            if head.isdigit():
                numbers.add(int(head))
    return sorted(numbers)


def load_ref3d_format1(ref3d_file: str, *, min_points: int = 4) -> tuple[pd.DataFrame, int]:
    """Load a ``.ref3d`` (modes 1–3 / dlt3d formats 1–4) as format-1 + detect code."""
    if not os.path.isfile(ref3d_file):
        raise QuickMeasureError(f"REF3D file not found: {ref3d_file}")
    fmt = detect_ref3d_format(ref3d_file)
    if fmt is None:
        raise QuickMeasureError(
            f"Unrecognized REF3D layout (need mode1 wide, mode2 point/x/y/z, "
            f"or mode3 bare x,y,z): {ref3d_file}"
        )
    df = normalize_ref3d_to_format1(ref3d_file, min_points=min_points)
    if df is None or df.empty:
        raise QuickMeasureError(
            f"REF3D file could not be normalized (need >= {min_points} points): {ref3d_file}"
        )
    return df, int(fmt)


def ref3d_points_xyz(ref_df: pd.DataFrame) -> list[tuple[int, float, float, float]]:
    """Ordered ``(p_index, x, y, z)`` tuples from a format-1 REF3D DataFrame."""
    row = ref_df.iloc[0]
    points: list[tuple[int, float, float, float]] = []
    for idx in _point_numbers_from_columns(ref_df.columns):
        points.append(
            (
                idx,
                float(row[f"p{idx}_x"]),
                float(row[f"p{idx}_y"]),
                float(row[f"p{idx}_z"]),
            )
        )
    return points


def drop_axis_to_plane(
    points_xyz: Sequence[Sequence[float]],
    drop_axis: str = "z",
    *,
    dedupe: bool = True,
) -> tuple[list[tuple[float, float]], list[int], int]:
    """Project 3D REF points to 2D by dropping one axis.

    Returns ``(uv_points, kept_source_indices, n_duplicates_skipped)``.
    When ``dedupe`` is True, later points that collapse onto an earlier (u,v)
    are skipped — required for COD-style cages where posts share two axes.
    """
    axis = str(drop_axis).strip().lower()
    if axis not in PLANE_KEEP_AXES:
        raise QuickMeasureError(f"drop_axis must be one of {PLANE_DROP_AXES}, got {drop_axis!r}")
    keep = PLANE_KEEP_AXES[axis]
    axis_to_i = {"x": 0, "y": 1, "z": 2}
    i0, i1 = axis_to_i[keep[0]], axis_to_i[keep[1]]
    uv: list[tuple[float, float]] = []
    kept: list[int] = []
    seen: set[tuple[float, float]] = set()
    skipped = 0
    for src_i, pt in enumerate(points_xyz):
        if len(pt) < 3:
            raise QuickMeasureError("Each REF3D point needs x,y,z.")
        u, v = float(pt[i0]), float(pt[i1])
        key = (round(u, 9), round(v, 9))
        if dedupe and key in seen:
            skipped += 1
            continue
        seen.add(key)
        uv.append((u, v))
        kept.append(src_i)
    if len(uv) < 4:
        raise QuickMeasureError(
            f"After dropping {axis.upper()} only {len(uv)} unique planar points remain "
            f"(need >= 4). Try another drop axis or a planar subset of the REF3D."
        )
    return uv, kept, skipped


def ref3d_to_ref2d_dataframe(
    ref_df: pd.DataFrame, drop_axis: str = "z", *, dedupe: bool = True
) -> tuple[pd.DataFrame, list[int], int]:
    """Build a one-row REF2D-like DataFrame from format-1 REF3D by dropping an axis."""
    xyz = ref3d_points_xyz(ref_df)
    uv, kept_idx, skipped = drop_axis_to_plane(
        [(p[1], p[2], p[3]) for p in xyz], drop_axis, dedupe=dedupe
    )
    data: dict[str, list[float | int]] = {"frame": [0]}
    for out_i, src_i in enumerate(kept_idx, start=1):
        p_index = xyz[src_i][0]
        # Keep original pN labels so pixel CSVs from getpixelvideo still match.
        data[f"p{p_index}_x"] = [uv[out_i - 1][0]]
        data[f"p{p_index}_y"] = [uv[out_i - 1][1]]
    return pd.DataFrame(data), [xyz[i][0] for i in kept_idx], skipped


def read_pixel_calibration_points(
    pixel_file: str,
) -> list[tuple[int, float, float]]:
    """Read first-frame ``(p_index, x_px, y_px)`` from a getpixelvideo markers CSV."""
    if not os.path.isfile(pixel_file):
        raise QuickMeasureError(f"Calibration pixel file not found: {pixel_file}")
    df = pd.read_csv(pixel_file)
    if df.empty:
        raise QuickMeasureError(f"Calibration pixel file is empty: {pixel_file}")
    row = df.iloc[0]
    points: list[tuple[int, float, float]] = []
    for idx in _point_numbers_from_columns(df.columns):
        x = row.get(f"p{idx}_x")
        y = row.get(f"p{idx}_y")
        if pd.isna(x) or pd.isna(y):
            continue
        points.append((idx, float(x), float(y)))
    if len(points) < 4:
        raise QuickMeasureError(
            f"Pixel calibration CSV needs >= 4 valid points, found {len(points)}."
        )
    return points


def suggest_pixel_csv_for_ref3d(ref3d_file: str, video_path: str | None = None) -> str | None:
    """Guess a sibling getpixelvideo markers CSV near the REF3D / video."""
    candidates: list[str] = []
    ref_dir = os.path.dirname(os.path.abspath(ref3d_file))
    if video_path:
        stem = os.path.splitext(os.path.basename(video_path))[0]
        video_dir = os.path.dirname(os.path.abspath(video_path))
        for name in (
            f"{stem}_markers_1_line.csv",
            f"{stem}_markers.csv",
            f"{stem}.csv",
        ):
            candidates.append(os.path.join(video_dir, name))
            candidates.append(os.path.join(ref_dir, name))
    for name in sorted(os.listdir(ref_dir)):
        lower = name.lower()
        if lower.endswith(".csv") and ("marker" in lower or "pixel" in lower or "calib" in lower):
            candidates.append(os.path.join(ref_dir, name))
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


@dataclass
class QuickMeasureCalibration:
    """A single fixed-camera calibration used to convert pixel clicks to
    real-world units.

    Three ways to build it, all producing the same interface:

    - ``from_line_clicks``  — Kinovea-style scale calibration (``kind="line"``).
    - ``from_plane_clicks`` — Kinovea-style perspective calibration
      (``kind="plane"``), solved as an 8-parameter DLT2D homography.
    - ``from_dlt2d_file`` / ``from_calibration_points`` — reuse an existing
      vailá DLT2D calibration (``kind="dlt2d"``).

    DLT math is reused from `dlt2d.py` (`dlt2d()`, `process_files()`) and
    applied with `rec2d_one_dlt2d.py`'s `rec2d()`; nothing is reimplemented
    here.

    Future ``kind="dlt3d"`` (11 parameters) is reserved: when one world axis is
    held at 0 the same coefficients can serve planar 2D work — not solved here yet.
    """

    dlt_params: np.ndarray | None = None
    unit_label: str = "m"
    source: str = ""
    kind: str = "dlt2d"
    # ``line`` mode only: isotropic scale (unit per pixel) and image-space origin.
    scale: float | None = None
    origin_px: tuple[float, float] | None = None
    # Provenance of a click-built calibration (empty for file-based ones).
    calibration_pixels: list[tuple[float, float]] = field(default_factory=list)
    calibration_real: list[tuple[float, float]] = field(default_factory=list)
    real_measures: dict[str, float] = field(default_factory=dict)
    # REF3D → planar DLT2D provenance.
    drop_axis: str | None = None
    ref3d_format: int | None = None
    ref3d_path: str = ""
    pixel_csv_path: str = ""
    kept_point_indices: list[int] = field(default_factory=list)
    # None = video-wide default; int = per-frame override (0-based video frame).
    source_frame: int | None = None
    # ``camera3d`` only: one 3x4 camera per video frame (``kick_measure.CameraTrack``).
    camera_track: CameraTrack | None = None

    def pixel_to_real_at(self, frame: int, x: float, y: float) -> tuple[float, float]:
        """Like :meth:`pixel_to_real` but for a given video ``frame``.

        Only ``camera3d`` depends on the frame (each frame has its own camera); every other
        kind ignores it. ``camera3d`` returns the pitch point ``(x, y)`` m on the grass under
        the pixel, or ``(nan, nan)`` when the ray never reaches the grass (above the horizon).
        """
        if self.kind == "camera3d":
            if self.camera_track is None:
                raise QuickMeasureError("camera3d calibration is missing its camera track.")
            p = self.camera_track.ground_point(int(frame), float(x), float(y), 0.0)
            return float(p[0]), float(p[1])
        return self.pixel_to_real(x, y)

    def pixel_to_real(self, x: float, y: float) -> tuple[float, float]:
        if self.kind == "camera3d":
            # No frame argument here: use the frame this calibration was installed for.
            if self.source_frame is None:
                raise QuickMeasureError(
                    "camera3d calibration depends on the frame: use pixel_to_real_at(frame, x, y)."
                )
            return self.pixel_to_real_at(self.source_frame, x, y)
        if self.kind == "line":
            if self.scale is None or self.origin_px is None:
                raise QuickMeasureError("Line calibration is missing its scale/origin.")
            x0, y0 = self.origin_px
            # +x right, +y up: image rows grow downwards, so y is inverted.
            return (float(x) - x0) * self.scale, (y0 - float(y)) * self.scale
        if self.dlt_params is None:
            raise QuickMeasureError("Calibration is missing its DLT2D parameters.")
        out = rec2d(self.dlt_params, np.array([[x, y]], dtype=float))
        return float(out[0, 0]), float(out[0, 1])

    def describe(self) -> str:
        """One-line human-readable summary for UI status messages."""
        scope = (
            "default (all frames)" if self.source_frame is None else f"frame {self.source_frame}"
        )
        if self.kind == "line" and self.scale is not None:
            length = self.real_measures.get("length", float("nan"))
            return (
                f"Line calibration [{scope}]: {length:g} {self.unit_label} "
                f"({self.scale:.6g} {self.unit_label}/px)"
            )
        if self.kind == "plane":
            width = self.real_measures.get("width", float("nan"))
            height = self.real_measures.get("height", float("nan"))
            return (
                f"Plane calibration [{scope}]: {width:g} x {height:g} "
                f"{self.unit_label} (DLT2D homography)"
            )
        if self.kind == "ref3d":
            keep = PLANE_KEEP_AXES.get(self.drop_axis or "z", ("x", "y"))
            plane = "".join(a.upper() for a in keep)
            n = len(self.kept_point_indices) or len(self.calibration_real)
            return (
                f"REF3D→{plane} DLT2D [{scope}] ({self.unit_label}, drop "
                f"{(self.drop_axis or '?').upper()}, {n} pts) "
                f"from {os.path.basename(self.ref3d_path or self.source)}"
            )
        if self.kind == "camera3d":
            counts = {
                k[len("frames_") :]: int(v)
                for k, v in self.real_measures.items()
                if k.startswith("frames_")
            }
            detail = ", ".join(f"{n} {k}" for k, n in counts.items())
            return (
                f"Camera3D (one camera per frame) [{scope}] ({self.unit_label}"
                f"{', ' + detail if detail else ''}) from "
                f"{os.path.basename(self.source) or 'kick_measure CameraTrack'}"
            )
        if self.kind == "dlt3d":
            return (
                f"DLT3D calibration [{scope}] ({self.unit_label}) — "
                "11 params reserved / not solved in this build"
            )
        return (
            f"DLT2D calibration [{scope}] ({self.unit_label}) from {os.path.basename(self.source)}"
        )

    @classmethod
    def from_line_clicks(
        cls,
        p1: Sequence[float],
        p2: Sequence[float],
        real_length: float,
        unit_label: str = "m",
    ) -> QuickMeasureCalibration:
        """Kinovea-style line calibration: two clicks on a segment whose real
        length the user types.

        Assumes the measured plane is parallel to the sensor (isotropic
        scale). The origin is the FIRST click, ``+x`` points right and
        ``+y`` points up.
        """
        x1, y1 = float(p1[0]), float(p1[1])
        x2, y2 = float(p2[0]), float(p2[1])
        pixel_length = float(np.hypot(x2 - x1, y2 - y1))
        if pixel_length <= 0:
            raise QuickMeasureError(
                "Calibration line has zero pixel length — click two distinct points."
            )
        real_length = float(real_length)
        if not np.isfinite(real_length) or real_length <= 0:
            raise QuickMeasureError("Calibration length must be a finite number greater than 0.")
        scale = real_length / pixel_length
        return cls(
            unit_label=unit_label,
            kind="line",
            scale=scale,
            origin_px=(x1, y1),
            source="clicks:line",
            calibration_pixels=[(x1, y1), (x2, y2)],
            calibration_real=[(0.0, 0.0), (real_length, 0.0)],
            real_measures={"length": real_length},
        )

    @classmethod
    def from_plane_clicks(
        cls,
        pixel_points: Sequence[Sequence[float]],
        width: float,
        height: float,
        unit_label: str = "m",
    ) -> QuickMeasureCalibration:
        """Kinovea-style plane calibration: four clicks around a rectangle of
        known ``width`` x ``height``.

        Click order defines the frame: the first click is the origin
        ``(0, 0)``, the second sets ``+x`` at ``(width, 0)``, the third is the
        opposite corner ``(width, height)``, and the fourth is
        ``(0, height)``. Perspective is corrected by the DLT2D homography.
        """
        pts = [(float(p[0]), float(p[1])) for p in pixel_points]
        if len(pts) != 4:
            raise QuickMeasureError(
                f"Plane calibration needs exactly 4 clicked corners, got {len(pts)}."
            )
        width = float(width)
        height = float(height)
        if not np.isfinite(width) or width <= 0 or not np.isfinite(height) or height <= 0:
            raise QuickMeasureError(
                "Calibration width and height must be finite numbers greater than 0."
            )
        real = [(0.0, 0.0), (width, 0.0), (width, height), (0.0, height)]
        calib = cls.from_point_correspondences(pts, real, unit_label=unit_label)
        calib.kind = "plane"
        calib.source = "clicks:plane"
        calib.real_measures = {"width": width, "height": height}
        return calib

    @classmethod
    def from_point_correspondences(
        cls,
        pixel_points: Sequence[Sequence[float]],
        real_points: Sequence[Sequence[float]],
        unit_label: str = "m",
    ) -> QuickMeasureCalibration:
        """Solve DLT2D directly from >= 4 pixel/real point pairs, reusing
        `dlt2d.py`'s `dlt2d()` least-squares solver.
        """
        pixels = np.asarray([[float(p[0]), float(p[1])] for p in pixel_points], dtype=float)
        reals = np.asarray([[float(p[0]), float(p[1])] for p in real_points], dtype=float)
        if pixels.shape[0] != reals.shape[0]:
            raise QuickMeasureError(
                f"Calibration needs matching point counts "
                f"(got {pixels.shape[0]} pixel, {reals.shape[0]} real)."
            )
        if pixels.shape[0] < 4:
            raise QuickMeasureError("DLT2D calibration needs at least 4 point pairs.")
        try:
            params = np.asarray(dlt2d_solve(reals, pixels), dtype=float)
        except np.linalg.LinAlgError as exc:
            raise QuickMeasureError(
                f"Degenerate calibration geometry (collinear points?): {exc}"
            ) from exc
        if params.size != 8 or not np.isfinite(params).all():
            raise QuickMeasureError(
                "Calibration produced invalid DLT2D parameters — check the clicked points."
            )
        return cls(
            dlt_params=params,
            unit_label=unit_label,
            kind="dlt2d",
            source="clicks:points",
            calibration_pixels=[(float(p[0]), float(p[1])) for p in pixels],
            calibration_real=[(float(p[0]), float(p[1])) for p in reals],
        )

    @classmethod
    def from_camera_track(
        cls, track: CameraTrack, *, unit_label: str = "m", source: str = ""
    ) -> QuickMeasureCalibration:
        """``kind="camera3d"`` calibration holding a ``kick_measure.CameraTrack``.

        Install it as the video default (``session.set_calibration(calib)``): every click then
        uses the camera of its own frame (``pixel_to_real_at``), the pitch point on the grass
        in metres of the FreeKiki frame (x along, y across). The counts of frames per camera
        source (``dlt3d`` / ``solved`` / ``approximate`` / ``given``) are kept in
        ``real_measures`` so they reach the calibration CSV.
        """
        measures: dict[str, float] = {"n_frames": float(track.n_frames)}
        for name, n in track.counts().items():
            measures[f"frames_{name}"] = float(n)
        return cls(
            unit_label=unit_label,
            source=source,
            kind="camera3d",
            real_measures=measures,
            camera_track=track,
        )

    @classmethod
    def from_dlt2d_file(cls, dlt2d_file: str, unit_label: str = "m") -> QuickMeasureCalibration:
        """Load an existing `.dlt2d` coefficients CSV (as saved by
        `dlt2d.py`'s `save_dlt_parameters`): columns `frame,
        dlt_param_1..8`. Legacy single-calibration API: returns the first row.
        Use ``from_dlt2d_sequence`` for moving-camera video calibration.
        """
        return cls.from_dlt2d_sequence(dlt2d_file, unit_label=unit_label)[0]

    @classmethod
    def from_dlt2d_sequence(
        cls, dlt2d_file: str, *, total_frames: int | None = None, unit_label: str = "m"
    ) -> list[QuickMeasureCalibration]:
        """Read frame + eight coefficients; rows map to video frames by position.

        With a video frame count, accept only one fixed row or exactly one row
        per video frame. Validate the entire file before returning any calibration.
        Column labels and source frame identifiers do not affect row association.
        """
        try:
            df = pd.read_csv(dlt2d_file)
            if df.empty:
                raise QuickMeasureError("DLT2D file has no rows.")
            if df.shape[1] != 9:
                raise QuickMeasureError("Expected a frame column and 8 DLT2D parameters.")
            if total_frames is not None and len(df) != 1 and len(df) != total_frames:
                raise QuickMeasureError(
                    f"DLT2D has {len(df)} rows; video has {total_frames} frames. "
                    "Expected one fixed row or one row per video frame."
                )
            params = df.iloc[:, 1:].to_numpy(dtype=float)
            if not np.isfinite(params).all():
                raise QuickMeasureError("DLT2D parameters must be finite (no NaN or infinity).")
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            raise QuickMeasureError(f"Cannot load DLT2D file: {exc}") from exc
        return [
            cls(dlt_params=row.copy(), unit_label=unit_label, source=dlt2d_file) for row in params
        ]

    @classmethod
    def from_calibration_points(
        cls, pixel_file: str, ref_file: str, unit_label: str = "m"
    ) -> QuickMeasureCalibration:
        """Compute DLT2D parameters directly from a calibration pixel CSV
        plus a `.ref2d` real-world reference file, by calling `dlt2d.py`'s
        own `process_files()` (label-matched least squares) — no
        reimplementation of the calibration math here.
        """
        if not os.path.isfile(pixel_file):
            raise QuickMeasureError(f"Calibration pixel file not found: {pixel_file}")
        if not os.path.isfile(ref_file):
            raise QuickMeasureError(f"REF2D file not found: {ref_file}")
        dlt_params_by_frame = dlt2d_process_files(pixel_file, ref_file)
        if not dlt_params_by_frame:
            raise QuickMeasureError(
                "Could not compute DLT2D parameters from the given calibration files "
                "(no common labeled points, or frame-count mismatch)."
            )
        _frame, params = dlt_params_by_frame[0]
        params = np.asarray(params, dtype=float)
        if np.isnan(params).any():
            raise QuickMeasureError(
                "Computed DLT2D parameters contain NaN — check calibration points "
                "(need >= 4 valid common points)."
            )
        return cls(dlt_params=params, unit_label=unit_label, source=pixel_file)

    @classmethod
    def from_ref3d_point_pairs(
        cls,
        pixel_points: Sequence[Sequence[float]],
        real_points_2d: Sequence[Sequence[float]],
        *,
        unit_label: str = "m",
        drop_axis: str = "z",
        ref3d_path: str = "",
        ref3d_format: int | None = None,
        pixel_csv_path: str = "",
        kept_point_indices: Sequence[int] | None = None,
    ) -> QuickMeasureCalibration:
        """Solve DLT2D from pixel/real pairs already projected to a plane."""
        calib = cls.from_point_correspondences(pixel_points, real_points_2d, unit_label=unit_label)
        calib.kind = "ref3d"
        calib.drop_axis = str(drop_axis).strip().lower()
        calib.ref3d_path = ref3d_path
        calib.ref3d_format = ref3d_format
        calib.pixel_csv_path = pixel_csv_path
        calib.source = ref3d_path or calib.source
        calib.kept_point_indices = [int(i) for i in (kept_point_indices or [])]
        return calib

    @classmethod
    def from_ref3d_and_pixel_csv(
        cls,
        ref3d_file: str,
        pixel_file: str,
        drop_axis: str = "z",
        unit_label: str = "m",
        *,
        dedupe: bool = True,
    ) -> QuickMeasureCalibration:
        """Load ``.ref3d`` (any mode), drop one axis, pair with pixel CSV → DLT2D."""
        ref_df, fmt = load_ref3d_format1(ref3d_file, min_points=4)
        ref2d_df, kept_labels, skipped = ref3d_to_ref2d_dataframe(
            ref_df, drop_axis=drop_axis, dedupe=dedupe
        )
        pixel_pts = read_pixel_calibration_points(pixel_file)
        pixel_by_label = {idx: (x, y) for idx, x, y in pixel_pts}
        real_by_label: dict[int, tuple[float, float]] = {}
        row = ref2d_df.iloc[0]
        for label in kept_labels:
            if f"p{label}_x" in ref2d_df.columns:
                real_by_label[label] = (float(row[f"p{label}_x"]), float(row[f"p{label}_y"]))
        common = sorted(set(pixel_by_label) & set(real_by_label))
        if len(common) < 4:
            raise QuickMeasureError(
                f"REF3D/pixel CSV share only {len(common)} labeled points after "
                f"dropping {drop_axis.upper()} (need >= 4). "
                f"Pixel labels={sorted(pixel_by_label)}; REF labels={sorted(real_by_label)}."
            )
        pixels = [pixel_by_label[i] for i in common]
        reals = [real_by_label[i] for i in common]
        calib = cls.from_ref3d_point_pairs(
            pixels,
            reals,
            unit_label=unit_label,
            drop_axis=drop_axis,
            ref3d_path=ref3d_file,
            ref3d_format=fmt,
            pixel_csv_path=pixel_file,
            kept_point_indices=common,
        )
        if skipped:
            calib.real_measures["duplicates_skipped"] = float(skipped)
        return calib


@dataclass
class CalibrationDraft:
    """Collects the calibration clicks before the user types the real
    measurement(s). Owned by the UI layer, but all validation lives here so
    the flow is testable without pygame.
    """

    mode: str = "line"
    unit_label: str = "m"
    points: list[tuple[float, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.mode = str(self.mode).strip().lower()
        if self.mode not in CALIBRATION_MODES:
            raise QuickMeasureError(
                f"Unknown calibration mode {self.mode!r} (expected one of {CALIBRATION_MODES})."
            )

    @property
    def required_points(self) -> int:
        return CALIBRATION_CLICKS[self.mode]

    @property
    def required_measures(self) -> tuple[str, ...]:
        return CALIBRATION_MEASURES[self.mode]

    @property
    def is_complete(self) -> bool:
        return len(self.points) >= self.required_points

    @property
    def point_roles(self) -> tuple[str, ...]:
        """Human-readable meaning of each click, in required click order."""
        if self.mode == "line":
            return ("START", "END")
        return ("ORIGIN", "WIDTH", "OPPOSITE", "CLOSE")

    @property
    def edge_semantics(self) -> tuple[tuple[int, int, str], ...]:
        """Edges and dimension labels used by the on-image calibration guide."""
        if self.mode == "line":
            return ((0, 1, "LENGTH"),)
        return (
            (0, 1, "WIDTH"),
            (1, 2, "HEIGHT"),
            (2, 3, "WIDTH"),
            (3, 0, "HEIGHT"),
        )

    @property
    def remaining(self) -> int:
        return max(0, self.required_points - len(self.points))

    def add_point(self, x: float, y: float) -> int:
        if self.is_complete:
            raise QuickMeasureError(f"Calibration already has its {self.required_points} points.")
        self.points.append((float(x), float(y)))
        return len(self.points)

    def undo_last(self) -> bool:
        if self.points:
            self.points.pop()
            return True
        return False

    def instructions(self) -> str:
        """Status line telling the user exactly what to click next."""
        if self.is_complete:
            wanted = " and ".join(self.required_measures)
            return (
                f"CALIBRATION ({self.mode}): geometry complete — review it, right-click to undo, "
                f"or press Enter to type the real {wanted}."
            )
        idx = len(self.points)
        return (
            f"CALIBRATION ({self.mode}) {idx + 1}/{self.required_points}: "
            f"click point {idx + 1} {self.point_roles[idx]} "
            "(right-click undo, middle-click pan, Q leaves the mode)"
        )

    def guide_lines(self) -> tuple[str, ...]:
        """Short lines for the persistent calibration feedback panel."""
        mode_number = 1 if self.mode == "line" else 2
        if self.is_complete:
            return (
                f"CALIB {mode_number} - {self.mode.upper()} | {self.required_points}/{self.required_points}",
                "Geometry complete - review the points and dimension labels",
                "Right click: undo | Enter: enter real measurements | Q: exit",
            )
        next_index = len(self.points)
        return (
            f"CALIB {mode_number} - {self.mode.upper()} | Point {next_index + 1} of {self.required_points}",
            f"Next: {next_index + 1} {self.point_roles[next_index]}",
            "Left click: add | Right click: undo | Middle click: pan | Q: exit",
        )

    def build(self, measures: Sequence[float]) -> QuickMeasureCalibration:
        """Turn the collected clicks plus the typed real measurement(s) into
        a `QuickMeasureCalibration`.
        """
        if not self.is_complete:
            raise QuickMeasureError(
                f"Calibration needs {self.required_points} clicked points, got {len(self.points)}."
            )
        values = [float(v) for v in measures]
        if len(values) != len(self.required_measures):
            wanted = ", ".join(self.required_measures)
            raise QuickMeasureError(
                f"{self.mode.capitalize()} calibration needs {len(self.required_measures)} "
                f"real measurement(s): {wanted}."
            )
        if self.mode == "line":
            return QuickMeasureCalibration.from_line_clicks(
                self.points[0], self.points[1], values[0], unit_label=self.unit_label
            )
        return QuickMeasureCalibration.from_plane_clicks(
            self.points, values[0], values[1], unit_label=self.unit_label
        )


@dataclass
class Ref3dCalibrationDraft:
    """Guided click calibration against a loaded ``.ref3d`` (no pixel CSV yet).

    The scheme overlay highlights the next world point; the user clicks its
    image location until every kept planar point has a pixel correspondence.
    """

    ref3d_path: str
    drop_axis: str = "z"
    unit_label: str = "m"
    ref3d_format: int | None = None
    points_xyz: list[tuple[int, float, float, float]] = field(default_factory=list)
    kept_labels: list[int] = field(default_factory=list)
    real_uv: list[tuple[float, float]] = field(default_factory=list)
    pixel_points: list[tuple[float, float]] = field(default_factory=list)
    duplicates_skipped: int = 0

    @classmethod
    def from_ref3d_file(
        cls,
        ref3d_file: str,
        drop_axis: str = "z",
        unit_label: str = "m",
        *,
        dedupe: bool = True,
    ) -> Ref3dCalibrationDraft:
        ref_df, fmt = load_ref3d_format1(ref3d_file, min_points=4)
        xyz = ref3d_points_xyz(ref_df)
        uv, kept_src, skipped = drop_axis_to_plane(
            [(p[1], p[2], p[3]) for p in xyz], drop_axis, dedupe=dedupe
        )
        kept_labels = [xyz[i][0] for i in kept_src]
        return cls(
            ref3d_path=ref3d_file,
            drop_axis=str(drop_axis).strip().lower(),
            unit_label=unit_label,
            ref3d_format=fmt,
            points_xyz=xyz,
            kept_labels=kept_labels,
            real_uv=uv,
            duplicates_skipped=skipped,
        )

    @property
    def required_points(self) -> int:
        return len(self.real_uv)

    @property
    def is_complete(self) -> bool:
        return len(self.pixel_points) >= self.required_points

    @property
    def remaining(self) -> int:
        return max(0, self.required_points - len(self.pixel_points))

    @property
    def next_label(self) -> int | None:
        idx = len(self.pixel_points)
        if idx >= len(self.kept_labels):
            return None
        return self.kept_labels[idx]

    @property
    def next_xyz(self) -> tuple[float, float, float] | None:
        label = self.next_label
        if label is None:
            return None
        for p_idx, x, y, z in self.points_xyz:
            if p_idx == label:
                return (x, y, z)
        return None

    def add_point(self, x: float, y: float) -> int:
        if self.is_complete:
            raise QuickMeasureError(
                f"REF3D calibration already has its {self.required_points} image clicks."
            )
        self.pixel_points.append((float(x), float(y)))
        return len(self.pixel_points)

    def undo_last(self) -> bool:
        if self.pixel_points:
            self.pixel_points.pop()
            return True
        return False

    def instructions(self) -> str:
        keep = PLANE_KEEP_AXES[self.drop_axis]
        plane = "".join(a.upper() for a in keep)
        if self.is_complete:
            return (
                f"CALIBRATION (ref3d→{plane}): all {self.required_points} points clicked — "
                "press Enter to solve DLT2D."
            )
        label = self.next_label
        xyz = self.next_xyz
        xyz_txt = f"({xyz[0]:g}, {xyz[1]:g}, {xyz[2]:g})" if xyz is not None else "?"
        return (
            f"CALIBRATION (ref3d→{plane}) {len(self.pixel_points) + 1}/"
            f"{self.required_points}: click image location of p{label} "
            f"world {xyz_txt} (right-click undo)"
        )

    def build(self) -> QuickMeasureCalibration:
        if not self.is_complete:
            raise QuickMeasureError(
                f"REF3D guide needs {self.remaining} more click(s) "
                f"({len(self.pixel_points)}/{self.required_points})."
            )
        calib = QuickMeasureCalibration.from_ref3d_point_pairs(
            self.pixel_points,
            self.real_uv,
            unit_label=self.unit_label,
            drop_axis=self.drop_axis,
            ref3d_path=self.ref3d_path,
            ref3d_format=self.ref3d_format,
            kept_point_indices=self.kept_labels,
        )
        if self.duplicates_skipped:
            calib.real_measures["duplicates_skipped"] = float(self.duplicates_skipped)
        return calib


@dataclass
class QuickMeasurePoint:
    frame: int
    x: float
    y: float


@dataclass
class QuickMeasureSession:
    """Click-session state for one video. `getpixelvideo.py` calls
    `set_live_mode()` / `add_live_point()` for digit-key modes, or
    `add_point()` + `measure()` from the submenu; all geometry/kinematics
    math lives here so the host file stays a thin integration layer.

    Calibrations: ``calibration`` is the video-wide **default**; optional
    **per-frame** overrides live in ``calibrations_by_frame``. Resolution for
    a click on frame N: override for N, else default.
    """

    fps: float | None = None
    calibration: QuickMeasureCalibration | None = None  # video-wide default
    calibrations_by_frame: dict[int, QuickMeasureCalibration] = field(default_factory=dict)
    points: list[QuickMeasurePoint] = field(default_factory=list)
    results: list[dict] = field(default_factory=list)
    # Set when points are already stored in real-world units (e.g. reloaded
    # from a calibrated points CSV), so no further conversion is applied.
    unit_override: str | None = None
    # True once the user explicitly declined calibration (MEASURE in pixels).
    calibration_skipped: bool = False
    # Set when menu ``R`` starts a guided REF3D click calibration; host picks it up.
    pending_ref3d_draft: Ref3dCalibrationDraft | None = None
    # Live digit-key mode (``1``–``6``): in-progress clicks + active type.
    active_mode: str | None = None
    draft_points: list[QuickMeasurePoint] = field(default_factory=list)
    # Mode ``8``: True once the two grass clicks of the line are done (next clicks = ball).
    plane_ready: bool = False
    # Created once on the first calibration/result save. Every later save from
    # this video session updates the same export instead of minting another
    # timestamped directory.
    export_dir: str | None = field(default=None, init=False, repr=False)
    _measure_undo_stack: list[dict[str, Any]] = field(default_factory=list, init=False, repr=False)
    _measure_redo_stack: list[dict[str, Any]] = field(default_factory=list, init=False, repr=False)

    @property
    def default_calibration(self) -> QuickMeasureCalibration | None:
        """Alias for the video-wide default calibration."""
        return self.calibration

    @default_calibration.setter
    def default_calibration(self, value: QuickMeasureCalibration | None) -> None:
        if value is not None:
            value.source_frame = None
        self.calibration = value

    def calibration_for_frame(self, frame: int) -> QuickMeasureCalibration | None:
        """Per-frame override if present, otherwise the default calibration."""
        keyed = self.calibrations_by_frame.get(int(frame))
        if keyed is not None:
            return keyed
        return self.calibration

    def set_calibration(self, calib: QuickMeasureCalibration, *, frame: int | None = None) -> None:
        """Store ``calib`` as default (``frame is None``) or per-frame override."""
        if frame is None:
            calib.source_frame = None
            self.calibration = calib
        else:
            calib.source_frame = int(frame)
            self.calibrations_by_frame[int(frame)] = calib

    def iter_calibrations(self) -> list[tuple[int | None, QuickMeasureCalibration]]:
        """Return ``(frame_or_None, calib)`` pairs: default first, then frames sorted."""
        items: list[tuple[int | None, QuickMeasureCalibration]] = []
        if self.calibration is not None:
            items.append((None, self.calibration))
        for fr in sorted(self.calibrations_by_frame):
            items.append((fr, self.calibrations_by_frame[fr]))
        return items

    def has_any_calibration(self) -> bool:
        return self.calibration is not None or bool(self.calibrations_by_frame)

    def _calib_frame_tag(self, calib: QuickMeasureCalibration | None) -> int:
        """Export tag: ``-1`` = default / none, else the source video frame."""
        if calib is None or calib.source_frame is None:
            return -1
        return int(calib.source_frame)

    @property
    def unit_label(self) -> str:
        if self.unit_override:
            return self.unit_override
        if self.calibration is not None:
            return self.calibration.unit_label
        if self.calibrations_by_frame:
            first = next(iter(self.calibrations_by_frame.values()))
            return first.unit_label
        return "px"

    @property
    def is_calibrated(self) -> bool:
        return self.has_any_calibration() or self.unit_override is not None

    def add_point(self, frame: int, x: float, y: float) -> int:
        self.points.append(QuickMeasurePoint(int(frame), float(x), float(y)))
        return len(self.points)

    def undo_last(self) -> bool:
        """Legacy single-step pop (draft then points). Prefer ``undo_measure``."""
        if self.draft_points:
            self.draft_points.pop()
            return True
        if self.points:
            self.points.pop()
            return True
        return False

    def clear(self) -> None:
        self.points.clear()
        self.draft_points.clear()

    def clear_results(self) -> None:
        self.results.clear()

    def clear_measure_feedback(self) -> str:
        """Wipe draft, points, and drawn results; keep calibration. Resets undo/redo."""
        self.clear()
        self.clear_results()
        self.active_mode = None
        self.plane_ready = False
        self._measure_undo_stack.clear()
        self._measure_redo_stack.clear()
        return "Measure: points and results cleared"

    def has_measure_feedback(self) -> bool:
        return bool(self.points or self.results or self.draft_points)

    def _clone_measure_state(self) -> dict[str, Any]:
        return {
            "points": [QuickMeasurePoint(p.frame, p.x, p.y) for p in self.points],
            "results": copy.deepcopy(self.results),
            "draft_points": [QuickMeasurePoint(p.frame, p.x, p.y) for p in self.draft_points],
            "active_mode": self.active_mode,
            "plane_ready": self.plane_ready,
        }

    def _restore_measure_state(self, state: dict[str, Any]) -> None:
        self.points = list(state["points"])
        self.results = copy.deepcopy(state["results"])
        self.draft_points = list(state["draft_points"])
        self.active_mode = state["active_mode"]
        self.plane_ready = bool(state.get("plane_ready", False))

    def push_measure_undo(self) -> None:
        """Checkpoint current measure state; clears redo branch."""
        self._measure_undo_stack.append(self._clone_measure_state())
        if len(self._measure_undo_stack) > MEASURE_UNDO_STACK_MAX:
            del self._measure_undo_stack[: len(self._measure_undo_stack) - MEASURE_UNDO_STACK_MAX]
        self._measure_redo_stack.clear()

    def undo_measure(self) -> str:
        """Undo last measure action (draft click or completed result)."""
        if not self._measure_undo_stack:
            return "Measure: nothing to undo"
        self._measure_redo_stack.append(self._clone_measure_state())
        if len(self._measure_redo_stack) > MEASURE_UNDO_STACK_MAX:
            del self._measure_redo_stack[: len(self._measure_redo_stack) - MEASURE_UNDO_STACK_MAX]
        prev = self._measure_undo_stack.pop()
        self._restore_measure_state(prev)
        return "Measure: undo"

    def redo_measure(self) -> str:
        """Redo last undone measure action."""
        if not self._measure_redo_stack:
            return "Measure: nothing to redo"
        self._measure_undo_stack.append(self._clone_measure_state())
        if len(self._measure_undo_stack) > MEASURE_UNDO_STACK_MAX:
            del self._measure_undo_stack[: len(self._measure_undo_stack) - MEASURE_UNDO_STACK_MAX]
        nxt = self._measure_redo_stack.pop()
        self._restore_measure_state(nxt)
        return "Measure: redo"

    def live_mode_status(self) -> str:
        if self.active_mode is None:
            unit = self.unit_label
            hint = "" if self.has_any_calibration() else " (pixels — use CALIB for real units)"
            return (
                f"MEASURE ({unit}){hint}: press 1=distance 2=area 3=angle "
                "4=velocity 5=accel 6=level 7=height 8=line-plane 9=event 0=spin "
                ",=arc .=height-line then click"
            )
        n = len(self.draft_points)
        auto = LIVE_MODE_AUTO_POINTS.get(self.active_mode)
        if self.active_mode == "area":
            return (
                f"MODE area: {n} vertex(es) — click more, Enter closes polygon "
                f"(≥3), right-click undo"
            )
        if self.active_mode == "level":
            if n == 0:
                return "MODE level: 0/2 — click origin (H+V laser guide)"
            if n == 1:
                return "MODE level: 1/2 — click tape end (snaps to H/V)"
            return f"MODE level: {n}/2 point(s) (right-click undo)"
        if self.active_mode == "height":
            if n == 0:
                return "MODE height: 0/2 — click the BASE on the grass"
            return "MODE height: 1/2 — click the TOP (same frame)"
        if self.active_mode == "lineplane":
            if not self.plane_ready:
                if n == 0:
                    return "MODE line-plane: 0/2 — click the kick point on the grass"
                return "MODE line-plane: 1/2 — click the arrival point on the grass"
            return "MODE line-plane: click the ball in any frame -> (s, z); 8 again = new line"
        if self.active_mode == "event":
            if n == 0:
                return "MODE event: 0/2 — go to the START frame and click the point"
            return "MODE event: 1/2 — go to the END frame and click the point"
        if self.active_mode == "spin":
            return (
                f"MODE spin: {n} mark(s) — click the SAME ball mark each time it reappears "
                "(>=2 gives rps/rpm; key 0 again = new count)"
            )
        if self.active_mode == "arc":
            return (
                f"MODE arc: {n} point(s) — click along the curve (>=3 fits the arc; "
                "key , again = new curve)"
            )
        if self.active_mode == "heightline":
            return "MODE height-line: click at the wanted height (needs the line of key 8)"
        if auto is None:
            return f"MODE {self.active_mode}: {n} point(s)"
        return f"MODE {self.active_mode}: {n}/{auto} point(s) (right-click undo)"

    def set_live_mode(self, key: str) -> str:
        """Select a live measure mode from its key (see ``LIVE_MODE_KEYS``). Clears draft.

        Digits ``1``–``0`` plus ``,`` (arc) and ``.`` (height line). Modes 7, 8 and ``.`` need
        a ``camera3d`` calibration; 9 and 0 need the video FPS.
        """
        digit = str(key).strip()
        if digit not in LIVE_MODE_KEYS:
            raise QuickMeasureError(
                f"Live mode key must be one of {' '.join(LIVE_MODE_KEYS)}, got {key!r}"
            )
        mode = LIVE_MODE_KEYS[digit]
        if mode in LIVE_MODE_NEEDS_FPS:
            self._require_fps()
        if mode in LIVE_MODE_NEEDS_CAMERA and not self._has_camera3d():
            raise QuickMeasureError(
                f"Mode {digit} ({mode}) needs a camera3d calibration "
                "(open a kick_analysis run: --kick-run)."
            )
        if mode == "heightline" and self._active_line_plane() is None:
            raise QuickMeasureError("Height lines need the line of mode 8 (2 clicks on the grass).")
        self.push_measure_undo()
        self._close_running_result()
        # Mode 8 keeps its line while you leave and re-enter, unless pressed again in mode 8.
        self.plane_ready = (
            mode == "lineplane"
            and self.active_mode != "lineplane"
            and self._active_line_plane() is not None
        )
        self.active_mode = mode
        self.draft_points.clear()
        return self.live_mode_status()

    def _auto_points(self, mode: str) -> int | None:
        """Draft clicks that finalize ``mode`` now (mode 8: 2 for the line, then 1 per ball)."""
        if mode == "lineplane" and self.plane_ready:
            return 1
        return LIVE_MODE_AUTO_POINTS.get(mode)

    def _mode_kind(self, mode: str) -> str:
        """Measurement ``type`` produced by the active ``mode`` right now."""
        if mode == "lineplane":
            return "plane_point" if self.plane_ready else "line_plane"
        return LIVE_MODE_RESULT_TYPE.get(mode, mode)

    def _close_running_result(self) -> None:
        """Stop updating the open-ended result (spin / arc) that is still ``running``."""
        if self.results and self.results[-1].get("running"):
            self.results[-1].pop("running", None)

    def add_live_point(self, frame: int, x: float, y: float) -> tuple[str, dict | None]:
        """Add a click in the active live mode; auto-finalize when enough points.

        Returns ``(status_message, completed_result_or_None)``.
        """
        if self.active_mode is None:
            raise QuickMeasureError(
                "No live measure mode — press 1–6 first (distance/area/angle/velocity/accel/level; "
                "7 height, 8 line-plane, 9 event, 0 spin, ',' arc, '.' height-line)."
            )
        mode = self.active_mode
        if mode in LIVE_MODE_NEEDS_FPS:
            self._require_fps()
        self.push_measure_undo()
        point = QuickMeasurePoint(int(frame), float(x), float(y))
        self.draft_points.append(point)
        min_running = LIVE_MODE_RUNNING_MIN.get(mode)
        if min_running is not None:
            # Open-ended mode: every click is a point of the session; the result is replaced.
            self.points.append(point)
            if len(self.draft_points) < min_running:
                return self.live_mode_status(), None
            try:
                result = self._running_result(mode, int(frame))
            except QuickMeasureError:
                self.draft_points.pop()
                self.points.pop()
                raise
            return format_result(result), result
        auto = self._auto_points(mode)
        if auto is not None and len(self.draft_points) >= auto:
            result = self._finalize_draft(result_frame=int(frame))
            return format_result(result), result
        return self.live_mode_status(), None

    def finalize_live_area(self, result_frame: int) -> tuple[str, dict | None]:
        """Close the area polygon (Enter while in area mode).

        In spin / arc mode (open-ended, the result already updates on every click) Enter just
        closes the running result so the next click starts a new one.
        """
        if self.active_mode in LIVE_MODE_RUNNING_MIN:
            had = bool(self.results and self.results[-1].get("running"))
            self._close_running_result()
            self.draft_points.clear()
            return (
                f"{self.active_mode.capitalize()} closed — click again to start a new one.",
                self.results[-1] if had else None,
            )
        if self.active_mode != "area":
            return "Enter closes the polygon only in area mode (press 2).", None
        if len(self.draft_points) < 3:
            return (
                f"Area needs ≥3 vertices, have {len(self.draft_points)} — keep clicking.",
                None,
            )
        self.push_measure_undo()
        result = self._finalize_draft(result_frame=int(result_frame))
        return format_result(result), result

    def _finalize_draft(self, result_frame: int) -> dict:
        if self.active_mode is None:
            raise QuickMeasureError("No active live measure mode.")
        mode = self.active_mode
        kind = self._mode_kind(mode)
        draft = list(self.draft_points)
        if not draft:
            raise QuickMeasureError("No draft points to finalize.")
        if mode == "level" and len(draft) >= 2:
            origin, end = draft[-2], draft[-1]
            sx, sy, _axis = snap_level_endpoint(origin.x, origin.y, end.x, end.y)
            draft[-1] = QuickMeasurePoint(end.frame, sx, sy)
        # Append draft into the session point list, then measure from those pts.
        start_id = len(self.points) + 1
        self.points.extend(draft)
        saved = self.points
        # Temporarily expose only the draft as the measure point set.
        self.points = draft
        try:
            result = self._compute_measure(kind)
        finally:
            self.points = saved
        result = self._decorate_result(result, mode, draft, start_id, result_frame)
        self.results.append(result)
        if kind == "line_plane":
            self.plane_ready = True  # the next clicks are ball positions in this plane
        self.draft_points.clear()
        return result

    def _running_result(self, mode: str, result_frame: int) -> dict:
        """Compute and *replace* the open-ended result (spin / arc) from the current draft."""
        kind = self._mode_kind(mode)
        draft = list(self.draft_points)
        start_id = len(self.points) - len(draft) + 1
        saved = self.points
        self.points = draft
        try:
            result = self._compute_measure(kind)
        finally:
            self.points = saved
        result = self._decorate_result(result, mode, draft, start_id, result_frame)
        result["running"] = True
        if (
            self.results
            and self.results[-1].get("running")
            and self.results[-1].get("type") == result.get("type")
        ):
            self.results[-1] = result
        else:
            self.results.append(result)
        return result

    def _decorate_result(
        self,
        result: dict,
        mode: str,
        draft: list[QuickMeasurePoint],
        start_id: int,
        result_frame: int,
    ) -> dict:
        """Add frames, point ids, pixels, reals and calibration provenance to a measure."""
        n_used = int(result["n_points"])
        used = draft[-n_used:] if n_used else draft
        calib = self.calibration_for_frame(int(result_frame))
        reals = result.pop("reals", None) or [self._to_units(p) for p in used]
        return {
            **result,
            "frames": [p.frame for p in used],
            "point_ids": list(range(start_id, start_id + len(used))),
            "fps": self.fps,
            "calibration": calib.kind if calib else "none",
            "calibration_frame": self._calib_frame_tag(calib),
            "result_frame": int(result_frame),
            "pixels": [(p.x, p.y) for p in used],
            "reals": reals,
            "mode_key": next((k for k, v in LIVE_MODE_KEYS.items() if v == mode), ""),
        }

    def _to_units(self, p: QuickMeasurePoint) -> tuple[float, float]:
        if self.unit_override:
            # Points are already expressed in real-world units.
            return p.x, p.y
        calib = self.calibration_for_frame(p.frame)
        if calib is not None:
            return calib.pixel_to_real_at(p.frame, p.x, p.y)
        return p.x, p.y

    def _camera_track_or_none(self, frame: int) -> CameraTrack | None:
        """Camera track of the ``camera3d`` calibration of ``frame``; ``None`` for any other kind."""
        if self.unit_override:
            return None
        calib = self.calibration_for_frame(int(frame))
        if calib is None or calib.kind != "camera3d":
            return None
        return calib.camera_track

    def world_anchor(self, frame: int, x: float, y: float) -> tuple[float, float] | None:
        """Pitch point ``(X, Y)`` m under the pixel ``(x, y)`` clicked on ``frame``.

        Uses the ``camera3d`` calibration of ``frame`` (ground plane, ``z = 0``: the same point
        ``_to_units`` converts the click to). ``None`` when that calibration is not ``camera3d``
        (the caller keeps drawing at the pixel) or the ray never reaches the grass.
        """
        track = self._camera_track_or_none(frame)
        if track is None:
            return None
        p = track.ground_point(int(frame), float(x), float(y), 0.0)
        if not np.isfinite(p[:2]).all():
            return None
        return float(p[0]), float(p[1])

    def world_to_pixel_at(
        self, frame: int, X: float, Y: float, z: float = 0.0
    ) -> tuple[float, float] | None:
        """Pixel ``(u, v)`` where the pitch point ``(X, Y, z)`` m is seen on ``frame``.

        Uses the camera of ``frame`` (``CameraTrack.project``). ``None`` when the calibration of
        ``frame`` is not ``camera3d``, when the point is behind the camera (sign of the third
        homogeneous coordinate times the sign of ``det(M)``, as in
        ``kick_measure.field_segments_px``) or when the projection is not finite / huge.
        """
        track = self._camera_track_or_none(frame)
        if track is None:
            return None
        pt = np.array([[float(X), float(Y), float(z)]], dtype=float)
        if not np.isfinite(pt).all():
            return None
        P = np.asarray(track.matrix(int(frame)), dtype=float)
        sign = 1.0 if np.linalg.det(P[:, :3]) > 0 else -1.0
        w = sign * float((P @ np.append(pt[0], 1.0))[2])
        uv = track.project(int(frame), pt)[0]
        if not (w > 0.0 and np.isfinite(uv).all() and (np.abs(uv) < 1e6).all()):
            return None
        return float(uv[0]), float(uv[1])

    def _require_fps(self) -> float:
        if not self.fps or self.fps <= 0:
            raise QuickMeasureError(
                "Velocity / acceleration / event / spin need video FPS — press I to set FPS, then retry."
            )
        return float(self.fps)

    def measure_distance(self) -> dict:
        if len(self.points) < 2:
            raise QuickMeasureError("Distance needs at least 2 clicked points.")
        p1, p2 = self.points[-2], self.points[-1]
        x1, y1 = self._to_units(p1)
        x2, y2 = self._to_units(p2)
        value = float(np.hypot(x2 - x1, y2 - y1))
        return {"type": "distance", "value": value, "unit": self.unit_label, "n_points": 2}

    def measure_level(self) -> dict:
        """Axis-snapped tape length (image H/V through the origin click)."""
        if len(self.points) < 2:
            raise QuickMeasureError("Level needs 2 points (origin + tape end).")
        p1, p2 = self.points[-2], self.points[-1]
        sx, sy, axis = snap_level_endpoint(p1.x, p1.y, p2.x, p2.y)
        # Prefer geometry already snapped in ``_finalize_draft``.
        if abs(p2.x - sx) > 1e-9 or abs(p2.y - sy) > 1e-9:
            p2 = QuickMeasurePoint(p2.frame, sx, sy)
            self.points[-1] = p2
        if abs(p2.y - p1.y) <= 1e-9:
            axis = "H"
        elif abs(p2.x - p1.x) <= 1e-9:
            axis = "V"
        x1, y1 = self._to_units(p1)
        x2, y2 = self._to_units(p2)
        value = float(np.hypot(x2 - x1, y2 - y1))
        return {
            "type": "level",
            "value": value,
            "unit": self.unit_label,
            "n_points": 2,
            "axis": axis,
        }

    def measure_area(self) -> dict:
        if len(self.points) < 3:
            raise QuickMeasureError("Area needs at least 3 clicked points (polygon vertices).")
        pts = [self._to_units(p) for p in self.points]
        xs = np.array([p[0] for p in pts], dtype=float)
        ys = np.array([p[1] for p in pts], dtype=float)
        # Shoelace formula.
        value = 0.5 * abs(float(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))))
        return {
            "type": "area",
            "value": value,
            "unit": f"{self.unit_label}^2",
            "n_points": len(pts),
        }

    def measure_velocity(self) -> dict:
        if len(self.points) < 2:
            raise QuickMeasureError("Velocity needs at least 2 clicked points on different frames.")
        fps = self._require_fps()
        p1, p2 = self.points[-2], self.points[-1]
        if p1.frame == p2.frame:
            raise QuickMeasureError("Velocity needs 2 points clicked on different frames.")
        x1, y1 = self._to_units(p1)
        x2, y2 = self._to_units(p2)
        dt = (p2.frame - p1.frame) / fps
        distance = float(np.hypot(x2 - x1, y2 - y1))
        value = distance / dt if dt != 0 else float("nan")
        return {
            "type": "velocity",
            "value": value,
            "unit": f"{self.unit_label}/s",
            "n_points": 2,
            "dt": dt,
        }

    def measure_acceleration(self) -> dict:
        if len(self.points) < 3:
            raise QuickMeasureError(
                "Acceleration needs at least 3 clicked points on 3 distinct frames."
            )
        fps = self._require_fps()
        p1, p2, p3 = self.points[-3], self.points[-2], self.points[-1]
        if len({p1.frame, p2.frame, p3.frame}) < 3:
            raise QuickMeasureError("Acceleration needs 3 points on 3 distinct frames.")
        x1, y1 = self._to_units(p1)
        x2, y2 = self._to_units(p2)
        x3, y3 = self._to_units(p3)
        dt1 = (p2.frame - p1.frame) / fps
        dt2 = (p3.frame - p2.frame) / fps
        v1 = np.hypot(x2 - x1, y2 - y1) / dt1 if dt1 != 0 else float("nan")
        v2 = np.hypot(x3 - x2, y3 - y2) / dt2 if dt2 != 0 else float("nan")
        dt_avg = (dt1 + dt2) / 2.0
        value = (v2 - v1) / dt_avg if dt_avg != 0 else float("nan")
        return {
            "type": "acceleration",
            "value": float(value),
            "unit": f"{self.unit_label}/s^2",
            "n_points": 3,
        }

    def measure_angle(self) -> dict:
        """Angle in degrees.

        - 3 points: angle at the middle point (p[-2] is the vertex).
        - 4+ points: angle between line(p[-4],p[-3]) and line(p[-2],p[-1]).
        """
        if len(self.points) < 3:
            raise QuickMeasureError(
                "Angle needs 3 points (vertex in the middle) or 4 points (two lines)."
            )
        if len(self.points) == 3:
            a, b, c = (self._to_units(p) for p in self.points[-3:])
            v1 = np.array([a[0] - b[0], a[1] - b[1]], dtype=float)
            v2 = np.array([c[0] - b[0], c[1] - b[1]], dtype=float)
            n_points = 3
        else:
            p1, p2, p3, p4 = (self._to_units(p) for p in self.points[-4:])
            v1 = np.array([p2[0] - p1[0], p2[1] - p1[1]], dtype=float)
            v2 = np.array([p4[0] - p3[0], p4[1] - p3[1]], dtype=float)
            n_points = 4
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 <= 0 or n2 <= 0:
            raise QuickMeasureError("Angle needs two non-zero length segments.")
        cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        value = float(np.degrees(np.arccos(cos_a)))
        return {"type": "angle", "value": value, "unit": "deg", "n_points": n_points}

    # ------------------------------------------------------------------
    # Kick Measure modes (7 height, 8 line-plane, 9 event, 0 spin, "," arc, "." height line).
    # They use ``vaila.kick_measure`` and, for 7/8/".", the ``camera3d`` calibration.
    # Each result carries ``extra`` (scalars exported as columns, RESULT_EXTRA_COLUMNS).
    # ------------------------------------------------------------------

    def _has_camera3d(self) -> bool:
        return any(c.kind == "camera3d" for _f, c in self.iter_calibrations())

    def _camera_track_at(self, frame: int) -> CameraTrack:
        calib = self.calibration_for_frame(int(frame))
        if calib is None or calib.kind != "camera3d" or calib.camera_track is None:
            raise QuickMeasureError(
                "This measure needs a camera3d calibration for the frame "
                "(open a kick_analysis run: --kick-run)."
            )
        return calib.camera_track

    def _camera_extra(self, track: CameraTrack, frame: int) -> dict:
        approx = bool(track.is_approximate(int(frame)))
        return {
            "camera_source": track.source(int(frame)),
            "approximate": int(approx),
            "length_unit": self.unit_label,
            "note": "approximate camera (copied from the nearest good frame)" if approx else "",
        }

    def measure_height(self) -> dict:
        """Height of a pole / person: 2 clicks in one frame, base on the grass then top.

        Plane: vertical, through the base point, perpendicular to the camera ray of the base
        (``kick_measure.height_base_top``). ``uncertainty`` = the largest change of the height
        when any of the 2 clicks moves 1 px up or down.
        """
        if len(self.points) < 2:
            raise QuickMeasureError("Height needs 2 clicks: base on the grass, then top.")
        base, top = self.points[-2], self.points[-1]
        if base.frame != top.frame:
            raise QuickMeasureError("Height needs base and top clicked on the same frame.")
        km = _kick_measure()
        track = self._camera_track_at(base.frame)
        P = track.matrix(base.frame)
        b, t = (base.x, base.y), (top.x, top.y)
        value = float(km.height_base_top(P, b, t))
        if not np.isfinite(value):
            raise QuickMeasureError(
                "Height: a click does not reach the grass / the vertical plane."
            )
        shifted = []
        for db in (-1.0, 0.0, 1.0):
            for dt in (-1.0, 0.0, 1.0):
                if db == 0.0 and dt == 0.0:
                    continue
                h = km.height_base_top(P, (b[0], b[1] + db), (t[0], t[1] + dt))
                if np.isfinite(h):
                    shifted.append(abs(float(h) - value))
        return {
            "type": "height",
            "value": value,
            "unit": self.unit_label,
            "n_points": 2,
            "extra": {
                **self._camera_extra(track, base.frame),
                "uncertainty": max(shifted) if shifted else float("nan"),
                "plane": "vertical plane through the base, perpendicular to its camera ray",
            },
        }

    def measure_line_plane(self) -> dict:
        """Mode 8, step 1: the line kick -> arrival on the grass (2 clicks, same frame).

        The vertical plane through that line is where every following click is placed
        (``kick_measure.LinePlane``). ``value`` = length of the line.
        """
        if len(self.points) < 2:
            raise QuickMeasureError("The line needs 2 clicks on the grass (kick, arrival).")
        a, b = self.points[-2], self.points[-1]
        if a.frame != b.frame:
            raise QuickMeasureError("Both clicks of the line must be on the same frame.")
        km = _kick_measure()
        track = self._camera_track_at(a.frame)
        try:
            plane = km.LinePlane.from_pixels(track, a.frame, (a.x, a.y), (b.x, b.y))
        except ValueError as exc:
            raise QuickMeasureError(f"Line: {exc}") from exc
        ga, gb = plane.ground_a, plane.ground_b
        return {
            "type": "line_plane",
            "value": float(plane.length),
            "unit": self.unit_label,
            "n_points": 2,
            "extra": {
                **self._camera_extra(track, a.frame),
                "uncertainty": float("nan"),
                "plane": (
                    f"vertical plane through ({ga[0]:.2f}, {ga[1]:.2f}) -> "
                    f"({gb[0]:.2f}, {gb[1]:.2f}) m"
                ),
                "s": 0.0,
                "x": float(ga[0]),
                "y": float(ga[1]),
            },
        }

    def _active_line_plane(self) -> LinePlane | None:
        """The ``LinePlane`` of the latest completed line result (rebuilt from its pixels)."""
        for r in reversed(self.results):
            if r.get("type") != "line_plane":
                continue
            try:
                frame = int(r["frames"][0])
                (u0, v0), (u1, v1) = r["pixels"][0], r["pixels"][1]
                track = self._camera_track_at(frame)
                return _kick_measure().LinePlane.from_pixels(track, frame, (u0, v0), (u1, v1))
            except (KeyError, IndexError, ValueError, QuickMeasureError):
                return None
        return None

    def _plane_point_results(self) -> list[dict]:
        """Ball positions marked in the current line plane, in click order."""
        out: list[dict] = []
        for r in reversed(self.results):
            if r.get("type") == "line_plane":
                break
            if r.get("type") == "plane_point":
                out.append(r)
        return out[::-1]

    def measure_plane_point(self) -> dict:
        """Mode 8, step 2: ball position ``(s, z)`` of a click, taken in the plane of the line.

        ``value`` = height ``z`` (m); extras ``s`` (m along the line), ``x``/``y`` (pitch
        position), ``speed`` / ``accel`` (3D, from the previous clicks on distinct frames,
        needs FPS) and ``uncertainty`` = change of ``z`` if the plane were shifted 2 m sideways
        (``LinePlane.lateral_sensitivity``): one camera cannot place the ball across the line.
        """
        if not self.points:
            raise QuickMeasureError("Click the ball.")
        p = self.points[-1]
        plane = self._active_line_plane()
        if plane is None:
            raise QuickMeasureError("Mark the line on the grass first (key 8, 2 clicks).")
        uv = (p.x, p.y)
        X = plane.locate_xyz(p.frame, uv)
        if not np.all(np.isfinite(X)):
            raise QuickMeasureError("The ray of this click does not reach the plane of the line.")
        s, z = plane.locate(p.frame, uv)
        sens = plane.lateral_sensitivity(p.frame, uv, 2.0)
        track = self._camera_track_at(p.frame)
        speed = accel = float("nan")
        prev = self._plane_point_results()
        if self.fps and self.fps > 0:
            fps = float(self.fps)
            cur = (p.frame, np.array([X[0], X[1], X[2]]))
            hist = [
                (int(r["frames"][0]), np.array([r["extra"]["x"], r["extra"]["y"], r["extra"]["z"]]))
                for r in prev
            ]
            if hist and hist[-1][0] != cur[0]:
                dt1 = abs(cur[0] - hist[-1][0]) / fps
                speed = float(np.linalg.norm(cur[1] - hist[-1][1]) / dt1)
                if len(hist) >= 2 and hist[-2][0] != hist[-1][0]:
                    dt0 = abs(hist[-1][0] - hist[-2][0]) / fps
                    v0 = float(np.linalg.norm(hist[-1][1] - hist[-2][1]) / dt0)
                    accel = (speed - v0) / ((dt0 + dt1) / 2.0)
        return {
            "type": "plane_point",
            "value": float(z),
            "unit": self.unit_label,
            "n_points": 1,
            "reals": [(float(X[0]), float(X[1]))],
            "extra": {
                **self._camera_extra(track, p.frame),
                "uncertainty": abs(float(sens)),
                "plane": "ball taken in the vertical plane of the line (uncertainty: 2 m sideways)",
                "s": float(s),
                "x": float(X[0]),
                "y": float(X[1]),
                "z": float(z),
                "speed": speed,
                "accel": accel,
            },
        }

    def add_track_to_plane(
        self,
        track: dict[int, tuple[float, float]],
        *,
        frames: Sequence[int] | None = None,
        skip_approximate: bool = True,
    ) -> dict[str, int]:
        """Mode 8 without a click per frame: put a pixel track (the ball) in the line plane.

        ``track`` is ``{frame: (u, v)}`` (``KickMeasureRun.ball_uv`` or the markers p0); ``frames``
        keeps only those frames. Every position becomes a ``plane_point`` result exactly like a
        click of mode 8 (so ``lineplane_series`` gives s, z, speed and acceleration, the HUD
        shows them and the session saves them). Needs the line of mode 8 (2 clicks on the grass),
        the FPS and a ``camera3d`` calibration. Frames whose camera is ``approximate`` are left
        out when ``skip_approximate`` (a copy of a neighbour: the ray would be wrong); frames
        whose ray does not reach the plane are left out too. One undo step covers everything.
        Returns ``{"added", "approximate", "no_plane", "no_camera"}`` (counts). Running it twice
        on the same line adds the same frames again (the series keeps one row per frame).
        """
        self._require_fps()
        if self._active_line_plane() is None:
            raise QuickMeasureError("Mark the line on the grass first (key 8, 2 clicks).")
        wanted = None if frames is None else {int(f) for f in frames}
        counts = {"added": 0, "approximate": 0, "no_plane": 0, "no_camera": 0}
        self.push_measure_undo()
        self._close_running_result()
        self.active_mode = "lineplane"
        self.plane_ready = True
        self.draft_points.clear()
        for frame in sorted(int(f) for f in track):
            if wanted is not None and frame not in wanted:
                continue
            u, v = track[frame]
            if not (np.isfinite(u) and np.isfinite(v)):
                continue
            try:
                cam = self._camera_track_at(frame)
            except QuickMeasureError:
                counts["no_camera"] += 1
                continue
            if skip_approximate and cam.is_approximate(frame):
                counts["approximate"] += 1
                continue
            n_points = len(self.points)
            self.draft_points = [QuickMeasurePoint(frame, float(u), float(v))]
            try:
                self._finalize_draft(frame)
            except QuickMeasureError:
                del self.points[n_points:]  # _finalize_draft appended the click before measuring
                counts["no_plane"] += 1
                continue
            counts["added"] += 1
        self.draft_points.clear()
        return counts

    def lineplane_series(self, smooth_window: int = 0) -> pd.DataFrame:
        """3D position, velocity and acceleration of the ball clicked in the current line plane.

        One row per frame from the first to the last click (frames between clicks are linearly
        interpolated, ``clicked`` tells which rows are real clicks); velocity and acceleration
        are ``kick_measure.velocity_series`` / ``acceleration_series`` (``smooth_window`` odd
        >= 3 = Savitzky-Golay). Needs FPS and at least 2 clicks on distinct frames.
        """
        fps = self._require_fps()
        by_frame: dict[int, tuple[float, float, float, float]] = {}
        for r in self._plane_point_results():
            e = r["extra"]
            by_frame[int(r["frames"][0])] = (e["x"], e["y"], e["z"], e["s"])
        if len(by_frame) < 2:
            raise QuickMeasureError("The series needs ball clicks on at least 2 distinct frames.")
        km = _kick_measure()
        known = sorted(by_frame)
        frames = np.arange(known[0], known[-1] + 1)
        table = np.array([by_frame[f] for f in known], dtype=float)
        pos = np.column_stack([np.interp(frames, known, table[:, j]) for j in range(4)])
        vel = km.velocity_series(pos[:, :3], fps, smooth_window)
        acc = km.acceleration_series(pos[:, :3], fps, smooth_window)
        return pd.DataFrame(
            {
                "frame": frames,
                "time_s": (frames - frames[0]) / fps,
                "clicked": np.isin(frames, known),
                "x": pos[:, 0],
                "y": pos[:, 1],
                "z": pos[:, 2],
                "s": pos[:, 3],
                "speed": np.linalg.norm(vel, axis=1),
                "accel": np.linalg.norm(acc, axis=1),
                "vx": vel[:, 0],
                "vy": vel[:, 1],
                "vz": vel[:, 2],
                "ax": acc[:, 0],
                "ay": acc[:, 1],
                "az": acc[:, 2],
            }
        )

    def measure_height_line(self) -> dict:
        """Mode ``.``: one click in the line plane sets a horizontal guide at its height."""
        if not self.points:
            raise QuickMeasureError("Click at the wanted height.")
        p = self.points[-1]
        plane = self._active_line_plane()
        if plane is None:
            raise QuickMeasureError("Height lines need the line of mode 8 first.")
        _s, z = plane.locate(p.frame, (p.x, p.y))
        if not np.isfinite(z):
            raise QuickMeasureError("The ray of this click does not reach the plane of the line.")
        track = self._camera_track_at(p.frame)
        return {
            "type": "height_line",
            "value": float(z),
            "unit": self.unit_label,
            "n_points": 1,
            "extra": {
                **self._camera_extra(track, p.frame),
                "uncertainty": abs(float(plane.lateral_sensitivity(p.frame, (p.x, p.y), 2.0))),
                "plane": "horizontal guide at this height over the line (drawn in every frame)",
                "z": float(z),
            },
        }

    def add_height_line(self, z: float, frame: int = 0) -> dict:
        """Add a guide at height ``z`` (m) over the active line, without a click.

        For a typed height ("show me 2.44 m"). Recorded as a ``height_line`` result.
        """
        plane = self._active_line_plane()
        if plane is None:
            raise QuickMeasureError("Height lines need the line of mode 8 first.")
        if not np.isfinite(z):
            raise QuickMeasureError("The height must be a finite number (m).")
        self.push_measure_undo()
        result = {
            "type": "height_line",
            "value": float(z),
            "unit": self.unit_label,
            "n_points": 0,
            "frames": [],
            "point_ids": [],
            "fps": self.fps,
            "calibration": "camera3d",
            "calibration_frame": -1,
            "result_frame": int(frame),
            "pixels": [],
            "reals": [],
            "mode_key": next((k for k, v in LIVE_MODE_KEYS.items() if v == "heightline"), ""),
            "extra": {
                "length_unit": self.unit_label,
                "plane": "horizontal guide at this height over the line (typed)",
                "z": float(z),
            },
        }
        self.results.append(result)
        return result

    def height_line_guides(self, frame: int) -> list[tuple[float, np.ndarray]]:
        """Guides to draw over ``frame``: ``[(z_m, [[u0, v0], [u1, v1]] px), ...]``.

        One per ``height_line`` result, along the active line from kick to arrival
        (``LinePlane.height_line``); empty without a line plane.
        """
        plane = self._active_line_plane()
        if plane is None:
            return []
        out: list[tuple[float, np.ndarray]] = []
        for r in self.results:
            if r.get("type") != "height_line":
                continue
            z = float(r["value"])
            uv = plane.height_line(int(frame), z)
            if np.all(np.isfinite(uv)):
                out.append((z, uv))
        return out

    def measure_event(self) -> dict:
        """Event time: click the point at the START frame, then at the END frame.

        ``value`` = duration (s) = ``kick_measure.event_time``; ``uncertainty`` = one frame
        (``1 / fps``); extra ``speed`` = mean speed between the two clicked ground points
        (``kick_measure.mean_speed``, calibrated units per second).
        """
        if len(self.points) < 2:
            raise QuickMeasureError("Event needs 2 clicks: start frame, end frame.")
        fps = self._require_fps()
        a, b = sorted(self.points[-2:], key=lambda q: q.frame)
        if a.frame == b.frame:
            raise QuickMeasureError("Event needs the start and the end on different frames.")
        km = _kick_measure()
        pa, pb = self._to_units(a), self._to_units(b)
        duration = float(km.event_time(a.frame, b.frame, fps))
        try:
            speed = float(km.mean_speed(pa, pb, a.frame, b.frame, fps))
        except ValueError as exc:
            raise QuickMeasureError(f"Event: {exc}") from exc
        return {
            "type": "event",
            "value": duration,
            "unit": "s",
            "n_points": 2,
            "dt": duration,
            "extra": {
                "uncertainty": float(km.event_time_uncertainty(fps)),
                "length_unit": self.unit_label,
                "frame_start": a.frame,
                "frame_end": b.frame,
                "speed": speed,
                "plane": "ground distance between the two clicked points / duration",
            },
        }

    def measure_spin(self) -> dict:
        """Spin of the ball: every click marks the *same* mark in another frame.

        ``value`` = turns per second; extras ``turns``, ``rps``, ``rpm`` and their +-1 frame
        uncertainty (``kick_measure.spin_rate``). Each click is the mark seen again, so ``k``
        clicks = ``k - 1`` turns between the first and the last frame. At ``fps / 2`` turns per
        second or more the count aliases (flagged in ``note``).
        """
        if len(self.points) < 2:
            raise QuickMeasureError("Spin needs at least 2 clicks of the same mark.")
        fps = self._require_fps()
        frames = [p.frame for p in self.points]
        try:
            sr = _kick_measure().spin_rate(frames, fps)
        except ValueError as exc:
            raise QuickMeasureError(f"Spin: {exc}") from exc
        note = ""
        if sr.rps >= fps / 2.0:
            note = "rps >= fps/2: the mark is seen less than twice per turn, the count aliases"
        return {
            "type": "spin",
            "value": float(sr.rps),
            "unit": "rps",
            "n_points": len(self.points),
            "dt": float(sr.duration_s),
            "extra": {
                "uncertainty": float(sr.rps_uncertainty),
                "length_unit": self.unit_label,
                "frame_start": min(frames),
                "frame_end": max(frames),
                "turns": int(sr.turns),
                "rps": float(sr.rps),
                "rpm": float(sr.rpm),
                "rpm_uncertainty": float(sr.rpm_uncertainty),
                "plane": "k clicks of one mark = k-1 turns over (last-first)/fps",
                "note": note,
            },
        }

    def measure_arc(self) -> dict:
        """Curve through >=3 clicks: polyline length plus the fitted circle.

        Works on the calibrated plane coordinates (``camera3d``: the grass, metres). ``value``
        = length of the clicked polyline; extras ``radius``, ``angle_deg`` (covered from first
        to last click), ``sagitta``, ``arc_length``; ``uncertainty`` = rms distance of the
        clicks to the circle (``kick_measure.fit_arc``).
        """
        if len(self.points) < 3:
            raise QuickMeasureError("An arc needs at least 3 clicks along the curve.")
        km = _kick_measure()
        pts = np.array([self._to_units(p) for p in self.points], dtype=float)
        try:
            fit = km.fit_arc(pts)
        except ValueError as exc:
            raise QuickMeasureError(f"Arc: {exc}") from exc
        return {
            "type": "arc",
            "value": float(km.path_length(pts)),
            "unit": self.unit_label,
            "n_points": len(self.points),
            "extra": {
                "uncertainty": float(fit.rms),
                "length_unit": self.unit_label,
                "radius": float(fit.radius),
                "angle_deg": float(fit.angle_deg),
                "sagitta": float(fit.sagitta),
                "arc_length": float(fit.arc_length),
                "plane": "polyline length; circle fitted in the calibrated plane",
            },
        }

    def _compute_measure(self, kind: str) -> dict:
        kind = kind.strip().lower()
        dispatch = {
            "distance": self.measure_distance,
            "area": self.measure_area,
            "angle": self.measure_angle,
            "velocity": self.measure_velocity,
            "acceleration": self.measure_acceleration,
            "level": self.measure_level,
            "height": self.measure_height,
            "line_plane": self.measure_line_plane,
            "plane_point": self.measure_plane_point,
            "height_line": self.measure_height_line,
            "event": self.measure_event,
            "spin": self.measure_spin,
            "arc": self.measure_arc,
        }
        if kind not in dispatch:
            raise QuickMeasureError(
                f"Unknown measurement type: {kind!r} "
                f"(expected one of {MEASURE_TYPES + KICK_MEASURE_TYPES})"
            )
        return dispatch[kind]()

    def measure(self, kind: str) -> dict:
        result = self._compute_measure(kind)
        n_used = int(result["n_points"])
        used = self.points[-n_used:] if n_used else []
        first_id = len(self.points) - n_used + 1
        result_frame = used[-1].frame if used else 0
        calib = self.calibration_for_frame(int(result_frame))
        reals = result.pop("reals", None) or [self._to_units(p) for p in used]
        result = {
            **result,
            "frames": [p.frame for p in used],
            "point_ids": list(range(first_id, first_id + n_used)),
            "fps": self.fps,
            "calibration": calib.kind if calib else "none",
            "calibration_frame": self._calib_frame_tag(calib),
            "result_frame": used[-1].frame if used else None,
            "pixels": [(p.x, p.y) for p in used],
            "reals": reals,
        }
        self.results.append(result)
        return result

    # ------------------------------------------------------------------
    # Persistence: every clicked point is saved with pixel AND real-world
    # coordinates so the measurements can be recomputed from the file alone.
    # ------------------------------------------------------------------

    def points_dataframe(self) -> pd.DataFrame:
        rows = []
        for i, p in enumerate(self.points, start=1):
            x_real, y_real = self._to_units(p)
            calib = self.calibration_for_frame(p.frame)
            rows.append(
                {
                    "point_id": i,
                    "frame": p.frame,
                    "x_px": p.x,
                    "y_px": p.y,
                    "x_real": x_real,
                    "y_real": y_real,
                    "unit": self.unit_label,
                    "calibration_kind": calib.kind if calib else "none",
                    "calibration_frame": self._calib_frame_tag(calib),
                }
            )
        columns = [
            "point_id",
            "frame",
            "x_px",
            "y_px",
            "x_real",
            "y_real",
            "unit",
            "calibration_kind",
            "calibration_frame",
        ]
        return pd.DataFrame(rows, columns=pd.Index(columns))

    def calibration_dataframe(self) -> pd.DataFrame:
        columns = [
            "frame",
            "kind",
            "unit",
            "measure_name",
            "measure_value",
            "scale_unit_per_px",
            "origin_x_px",
            "origin_y_px",
            "point_index",
            "x_px",
            "y_px",
            "x_real",
            "y_real",
            "dlt_param_index",
            "dlt_param_value",
        ]
        rows: list[dict] = []
        for frame_key, calib in self.iter_calibrations():
            frame_tag = -1 if frame_key is None else int(frame_key)
            base = {
                "frame": frame_tag,
                "kind": calib.kind,
                "unit": calib.unit_label,
                "scale_unit_per_px": calib.scale,
                "origin_x_px": calib.origin_px[0] if calib.origin_px else None,
                "origin_y_px": calib.origin_px[1] if calib.origin_px else None,
            }
            wrote_detail = False
            for name, value in calib.real_measures.items():
                rows.append({**base, "measure_name": name, "measure_value": value})
                wrote_detail = True
            for i, (px, real) in enumerate(
                zip(calib.calibration_pixels, calib.calibration_real, strict=False)
            ):
                rows.append(
                    {
                        **base,
                        "point_index": i + 1,
                        "x_px": px[0],
                        "y_px": px[1],
                        "x_real": real[0],
                        "y_real": real[1],
                    }
                )
                wrote_detail = True
            if calib.dlt_params is not None:
                for i, value in enumerate(np.asarray(calib.dlt_params, dtype=float).tolist()):
                    rows.append({**base, "dlt_param_index": i + 1, "dlt_param_value": value})
                    wrote_detail = True
            if not wrote_detail:
                rows.append(base)
        if not rows:
            return pd.DataFrame(columns=pd.Index(columns))
        return pd.DataFrame(rows, columns=pd.Index(columns))

    def results_dataframe(self, max_points: int | None = None) -> pd.DataFrame:
        """Return one result per row with every source value in its own column.

        Point groups expand as ``point_1_*``, ``point_2_*``, etc. This avoids
        embedding lists, comma pairs, or space-delimited values inside CSV
        cells and keeps exports directly usable as rectangular data tables.
        """
        observed_points = max(
            (
                max(
                    int(result.get("n_points") or 0),
                    len(result.get("frames") or []),
                    len(result.get("point_ids") or []),
                    len(result.get("pixels") or []),
                    len(result.get("reals") or []),
                )
                for result in self.results
            ),
            default=0,
        )
        matrix_points = max(observed_points, int(max_points or 0))
        columns = [
            "result_id",
            "type",
            "value",
            "unit",
            "axis",
            "n_points",
            "result_frame",
            "fps",
            "mode_key",
            "calibration",
            "calibration_frame",
            "elapsed_time_s",
            *RESULT_EXTRA_COLUMNS,
        ]
        point_fields = ("id", "frame", "x_px", "y_px", "x_real", "y_real")
        columns.extend(
            f"point_{point_index}_{field_name}"
            for point_index in range(1, matrix_points + 1)
            for field_name in point_fields
        )
        rows = []
        for i, r in enumerate(self.results, start=1):
            frames = list(r.get("frames") or [])
            point_ids = list(r.get("point_ids") or [])
            pixels = list(r.get("pixels") or [])
            reals = list(r.get("reals") or [])
            row = {
                "result_id": i,
                "type": r.get("type"),
                "value": r.get("value"),
                "unit": r.get("unit"),
                "axis": r.get("axis", ""),
                "n_points": r.get("n_points"),
                "result_frame": r.get("result_frame"),
                "fps": r.get("fps"),
                "mode_key": r.get("mode_key", ""),
                "calibration": r.get("calibration", "none"),
                "calibration_frame": r.get("calibration_frame", -1),
                "elapsed_time_s": r.get("dt"),
            }
            extra = r.get("extra") or {}
            for name in RESULT_EXTRA_COLUMNS:
                row[name] = extra.get(name)
            for point_index in range(matrix_points):
                prefix = f"point_{point_index + 1}"
                pixel = pixels[point_index] if point_index < len(pixels) else (None, None)
                real = reals[point_index] if point_index < len(reals) else (None, None)
                row[f"{prefix}_id"] = (
                    point_ids[point_index] if point_index < len(point_ids) else None
                )
                row[f"{prefix}_frame"] = frames[point_index] if point_index < len(frames) else None
                row[f"{prefix}_x_px"] = pixel[0]
                row[f"{prefix}_y_px"] = pixel[1]
                row[f"{prefix}_x_real"] = real[0]
                row[f"{prefix}_y_real"] = real[1]
            rows.append(row)
        return pd.DataFrame(rows, columns=pd.Index(columns))

    def _resolve_export_dir(self, output_dir: str) -> str:
        """Create this session's export directory once, then keep reusing it."""
        if self.export_dir is not None:
            os.makedirs(self.export_dir, exist_ok=True)
            return self.export_dir

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = os.path.join(output_dir, f"processed_quickmeasure_{timestamp}")
        candidate = base
        suffix = 2
        while os.path.exists(candidate):
            candidate = f"{base}_{suffix}"
            suffix += 1
        os.makedirs(candidate)
        self.export_dir = candidate
        return candidate

    def _write_html_report(
        self,
        report_path: str,
        safe_stem: str,
        paths: dict[str, str],
    ) -> None:
        """Write a didactic HTML guide with SVG figures of calib + measurements."""

        def esc(value: object) -> str:
            return html.escape(str(value), quote=True)

        def fmt_num(value: object, digits: int = 4) -> str:
            try:
                return f"{float(value):.{digits}g}"
            except (TypeError, ValueError):
                return str(value)

        def bounds_for(
            points: Sequence[tuple[float, float]], pad: float = 48.0
        ) -> tuple[float, float, float, float]:
            if not points:
                return 0.0, 0.0, 400.0, 300.0
            xs = [float(p[0]) for p in points]
            ys = [float(p[1]) for p in points]
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            span_x = max(max_x - min_x, 40.0)
            span_y = max(max_y - min_y, 40.0)
            return min_x - pad, min_y - pad, span_x + 2 * pad, span_y + 2 * pad

        def svg_open(points: Sequence[tuple[float, float]], title: str) -> str:
            x0, y0, w, h = bounds_for(points)
            return (
                f'<figure class="fig"><figcaption>{esc(title)}</figcaption>'
                f'<svg viewBox="{x0:.2f} {y0:.2f} {w:.2f} {h:.2f}" '
                f'role="img" aria-label="{esc(title)}">'
                f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{w:.2f}" height="{h:.2f}" '
                f'fill="#fbfcfd" stroke="#d5d8dc"/>'
            )

        def svg_close() -> str:
            return "</svg></figure>"

        def svg_point(
            x: float, y: float, label: str, color: str = "#1a5276", r: float = 5.0
        ) -> str:
            return (
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}" '
                f'stroke="#fff" stroke-width="1.5"/>'
                f'<text x="{x + 8:.2f}" y="{y - 8:.2f}" class="svg-label">{esc(label)}</text>'
            )

        def svg_line(
            x1: float, y1: float, x2: float, y2: float, color: str, width: float = 2.5
        ) -> str:
            return (
                f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                f'stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>'
            )

        def svg_polyline(pts: Sequence[tuple[float, float]], color: str, fill: str = "none") -> str:
            if len(pts) < 2:
                return ""
            d = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
            return (
                f'<polyline points="{d}" fill="{fill}" stroke="{color}" '
                f'stroke-width="2.5" stroke-linejoin="round"/>'
            )

        def mid_label(
            x1: float, y1: float, x2: float, y2: float, text: str, color: str = "#922b21"
        ) -> str:
            mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            return (
                f'<text x="{mx:.2f}" y="{my - 10:.2f}" text-anchor="middle" '
                f'class="svg-value" fill="{color}">{esc(text)}</text>'
            )

        def calibration_svg(calib: QuickMeasureCalibration, scope: str) -> str:
            pixels = list(calib.calibration_pixels or [])
            if not pixels and calib.origin_px is not None:
                pixels = [calib.origin_px]
            if not pixels:
                return (
                    f'<p class="notice">Calibration [{esc(scope)}]: {esc(calib.describe())} '
                    "(no click points stored for drawing).</p>"
                )
            parts = [svg_open(pixels, f"Calibration — {scope}: {calib.kind}")]
            if calib.kind == "line" and len(pixels) >= 2:
                (x1, y1), (x2, y2) = pixels[0], pixels[1]
                parts.append(svg_line(x1, y1, x2, y2, "#2874a6", 3.0))
                length = calib.real_measures.get("length")
                label = (
                    f"{fmt_num(length)} {calib.unit_label}"
                    if length is not None
                    else calib.describe()
                )
                parts.append(mid_label(x1, y1, x2, y2, label))
                parts.append(svg_point(x1, y1, "C1", "#1a5276"))
                parts.append(svg_point(x2, y2, "C2", "#1a5276"))
            elif calib.kind in {"plane", "ref3d", "dlt2d"} and len(pixels) >= 2:
                closed = list(pixels) + [pixels[0]] if len(pixels) >= 3 else list(pixels)
                parts.append(svg_polyline(closed, "#1e8449", fill="rgba(30,132,73,0.12)"))
                width = calib.real_measures.get("width")
                height = calib.real_measures.get("height")
                if width is not None and height is not None:
                    cx = sum(p[0] for p in pixels) / len(pixels)
                    cy = sum(p[1] for p in pixels) / len(pixels)
                    parts.append(
                        f'<text x="{cx:.2f}" y="{cy:.2f}" text-anchor="middle" '
                        f'class="svg-value" fill="#145a32">'
                        f"{esc(fmt_num(width))} × {esc(fmt_num(height))} "
                        f"{esc(calib.unit_label)}</text>"
                    )
                for i, (x, y) in enumerate(pixels, start=1):
                    parts.append(svg_point(x, y, f"C{i}", "#145a32"))
            else:
                for i, (x, y) in enumerate(pixels, start=1):
                    parts.append(svg_point(x, y, f"C{i}"))
            parts.append(svg_close())
            parts.append(f"<p><strong>{esc(calib.describe())}</strong></p>")
            return "".join(parts)

        result_colors = {
            "distance": "#c0392b",
            "area": "#8e44ad",
            "angle": "#d68910",
            "velocity": "#2471a3",
            "acceleration": "#117a65",
            "level": "#27ae60",
            "height": "#b03a2e",
            "line_plane": "#1f618d",
            "plane_point": "#148f77",
            "height_line": "#00a5d8",
            "event": "#af601a",
            "spin": "#7d3c98",
            "arc": "#2e4053",
        }

        def result_svg(result: dict, index: int) -> str:
            pixels = [(float(x), float(y)) for x, y in (result.get("pixels") or [])]
            rtype = str(result.get("type") or "measure")
            color = result_colors.get(rtype, "#34495e")
            value = result.get("value")
            unit = result.get("unit") or ""
            value_txt = f"{fmt_num(value)} {unit}".strip()
            title = f"Result #{index}: {rtype} = {value_txt}"
            if not pixels:
                return f'<p class="notice">{esc(title)} — no pixel geometry stored.</p>'
            parts = [svg_open(pixels, title)]
            if rtype in {"distance", "velocity", "level"} and len(pixels) >= 2:
                (x1, y1), (x2, y2) = pixels[0], pixels[1]
                parts.append(svg_line(x1, y1, x2, y2, color, 3.0))
                axis = result.get("axis")
                label = f"{value_txt}" + (f" ({axis})" if axis else "")
                parts.append(mid_label(x1, y1, x2, y2, label, color))
            elif rtype == "area" and len(pixels) >= 3:
                closed = list(pixels) + [pixels[0]]
                parts.append(svg_polyline(closed, color, fill="#8e44ad33"))
                cx = sum(p[0] for p in pixels) / len(pixels)
                cy = sum(p[1] for p in pixels) / len(pixels)
                parts.append(
                    f'<text x="{cx:.2f}" y="{cy:.2f}" text-anchor="middle" '
                    f'class="svg-value" fill="{color}">{esc(value_txt)}</text>'
                )
            elif rtype == "angle" and len(pixels) >= 3:
                (x1, y1), (vx, vy), (x2, y2) = pixels[0], pixels[1], pixels[2]
                parts.append(svg_line(vx, vy, x1, y1, color, 2.5))
                parts.append(svg_line(vx, vy, x2, y2, color, 2.5))
                parts.append(
                    f'<text x="{vx + 12:.2f}" y="{vy - 12:.2f}" class="svg-value" '
                    f'fill="{color}">{esc(value_txt)}</text>'
                )
            elif rtype == "acceleration" and len(pixels) >= 3:
                parts.append(svg_polyline(pixels, color))
                (x1, y1), (x2, y2) = pixels[0], pixels[-1]
                parts.append(mid_label(x1, y1, x2, y2, value_txt, color))
            else:
                parts.append(svg_polyline(pixels, color))
                parts.append(
                    f'<text x="{pixels[0][0]:.2f}" y="{pixels[0][1] - 14:.2f}" '
                    f'class="svg-value" fill="{color}">{esc(value_txt)}</text>'
                )
            ids = list(result.get("point_ids") or range(1, len(pixels) + 1))
            for (x, y), pid in zip(pixels, ids, strict=False):
                parts.append(svg_point(x, y, f"p{pid}", color))
            frames = list(result.get("frames") or [])
            if frames:
                parts.append(
                    f'<text x="{pixels[0][0]:.2f}" y="{pixels[0][1] + 22:.2f}" '
                    f'class="svg-label">frames: {esc(", ".join(str(f) for f in frames))}</text>'
                )
            parts.append(svg_close())
            how = {
                "distance": "Straight-line length between two clicks (calibrated units when available).",
                "area": "Polygon area via the shoelace formula; Enter closes the polygon.",
                "angle": "Smaller angle at the middle (vertex) click between the two rays.",
                "velocity": "Displacement / elapsed time between two frames (needs FPS).",
                "acceleration": "Change of segment speed / average Δt across three frames (needs FPS).",
                "level": (
                    "Laser-style level tape: origin click draws image-space H+V guides; "
                    "second click snaps to the nearer axis and reports that length."
                ),
                "height": (
                    "Base on the grass, top above it, same frame: the top ray is cut by the "
                    "vertical plane through the base. +- = 1 px on either click."
                ),
                "line_plane": "Two grass clicks (kick, arrival) fix the vertical plane of mode 8.",
                "plane_point": (
                    "Ball click taken in that plane: value = height z, s = distance along the "
                    "line; +- = height change if the plane were 2 m off sideways."
                ),
                "height_line": "Guide at this height over the line, drawn in every frame.",
                "event": "Duration between two clicked frames (+- 1/fps) and mean speed.",
                "spin": "Same ball mark seen again: k clicks = k-1 turns over (last-first)/fps.",
                "arc": "Clicked curve: polyline length plus the fitted circle (R, angle, sagitta).",
            }.get(rtype, "Completed Quick Measure result.")
            parts.append(f"<p>{esc(how)}</p>")
            return "".join(parts)

        def overview_svg() -> str:
            pts: list[tuple[float, float]] = []
            for calib in (c for _, c in self.iter_calibrations()):
                pts.extend(calib.calibration_pixels or [])
            for result in self.results:
                pts.extend((float(x), float(y)) for x, y in (result.get("pixels") or []))
            pts.extend((p.x, p.y) for p in self.points)
            if not pts:
                return '<p class="notice">No geometry to draw yet.</p>'
            parts = [svg_open(pts, "Overview — calibration + all measurements (image pixels)")]
            for result in self.results:
                pixels = [(float(x), float(y)) for x, y in (result.get("pixels") or [])]
                color = result_colors.get(str(result.get("type")), "#7f8c8d")
                if len(pixels) >= 2:
                    parts.append(svg_polyline(pixels, color))
            for i, p in enumerate(self.points, start=1):
                parts.append(svg_point(p.x, p.y, str(i), "#2c3e50", r=4.0))
            parts.append(svg_close())
            parts.append(
                "<p>Image coordinates: origin top-left, <em>+x</em> right, <em>+y</em> down "
                "(same as the video frame). Labels <code>pN</code> match the points CSV.</p>"
            )
            return "".join(parts)

        measurement_rows = [
            (
                "Distance",
                "1",
                "2 points",
                "Straight-line length between the points.",
                "sqrt((x2-x1)^2 + (y2-y1)^2)",
                self.unit_label,
            ),
            (
                "Area",
                "2",
                "3 or more polygon vertices; Enter closes",
                "Area enclosed by the clicked polygon.",
                "Shoelace polygon formula",
                f"{self.unit_label}^2",
            ),
            (
                "Angle",
                "3",
                "3 points; middle point is the vertex",
                "Smaller angle between the two rays.",
                "arccos of normalized vector dot product",
                "degrees (deg)",
            ),
            (
                "Velocity",
                "4",
                "2 points on different frames",
                "Displacement magnitude divided by elapsed time.",
                "distance / ((frame2-frame1)/fps)",
                f"{self.unit_label}/s",
            ),
            (
                "Acceleration",
                "5",
                "3 points on distinct frames",
                "Change in segment speed divided by average elapsed time.",
                "(velocity2-velocity1) / average(dt1,dt2)",
                f"{self.unit_label}/s^2",
            ),
            (
                "Height (base + top)",
                "7",
                "2 clicks, same frame: base on the grass, top (camera3d)",
                "Height of a pole or person from one camera.",
                "top ray cut by the vertical plane through the base; +- = 1 px",
                self.unit_label,
            ),
            (
                "Line plane (s, z)",
                "8",
                "2 grass clicks (kick, arrival), then one click per ball position (camera3d)",
                "Distance along the line s and height z of the ball, plus 3D speed / acceleration.",
                "ray cut by the vertical plane of the line; +- = z change for 2 m sideways",
                f"{self.unit_label}, {self.unit_label}/s, {self.unit_label}/s^2",
            ),
            (
                "Event time",
                "9",
                "2 clicks on different frames (start, end)",
                "Duration of an event and mean speed between the clicked points.",
                "(end-start)/fps; ground distance / duration; +- = 1/fps",
                "s, " + self.unit_label + "/s",
            ),
            (
                "Spin",
                "0",
                "2 or more clicks of the same ball mark on different frames",
                "Turns, rps and rpm of the ball.",
                "(k-1) turns / ((last-first)/fps); +- = 1 frame; aliases above fps/2",
                "rps, rpm",
            ),
            (
                "Arc / curve",
                ",",
                "3 or more clicks along a curve",
                "Curve length and fitted circle (radius, angle, sagitta).",
                "polyline length; least-squares circle; +- = rms to the circle",
                f"{self.unit_label}, deg",
            ),
            (
                "Height line",
                ".",
                "1 click in the plane of mode 8",
                "Horizontal guide at that height over the line, drawn in every frame.",
                "z of the click in the line plane",
                self.unit_label,
            ),
            (
                "Level (tape)",
                "6",
                "2 points: origin then tape end (snaps to H or V)",
                "Axis-constrained length with green H+V laser guide at the origin.",
                "snap to nearer image axis, then sqrt((x2-x1)^2 + (y2-y1)^2)",
                self.unit_label,
            ),
        ]
        file_descriptions = {
            "points": "Every clicked point in image pixels and calibrated coordinates.",
            "calibration": "Calibration mode, known dimensions, clicked references, and parameters.",
            "dlt2d": "Eight DLT2D coefficients used for pixel-to-plane reconstruction.",
            "ref2d": "Planar reference coordinates produced from the selected REF3D plane.",
            "ref3d_meta": "REF3D source, format, dropped axis, retained points, and units.",
            "results": "All completed measurements as one rectangular row per result.",
            "results_distance": "Distance results only.",
            "results_area": "Area results only.",
            "results_angle": "Angle results only.",
            "results_velocity": "Velocity results only.",
            "results_acceleration": "Acceleration results only.",
            "results_level": "Level (axis-snapped tape) results only.",
            "results_height": "Height (base + top) results only.",
            "results_line_plane": "Line of mode 8 (kick -> arrival on the grass) only.",
            "results_plane_point": "Ball positions (s, z) in the line plane, with speed / accel.",
            "results_height_line": "Height-line guides only.",
            "results_event": "Event time results only.",
            "results_spin": "Spin (turns, rps, rpm) results only.",
            "results_arc": "Arc / curve results only.",
            "camera3d": "Camera of every video frame (3x4 matrix, source, approximate flag).",
            "lineplane_series": "3D position, velocity and acceleration of the ball per frame.",
            "report": "This guide with SVG figures of calibration and measurements.",
            "readme": "Compact plain-text file list and recomputation command.",
        }
        result_columns = [
            ("result_id", "Sequential result number in this session."),
            (
                "type",
                "distance, area, angle, velocity, acceleration, level, height, line_plane, "
                "plane_point, height_line, event, spin or arc.",
            ),
            ("value", "Computed numeric metric."),
            ("unit", "Unit attached to value; calibrated unit, pixels, degrees, or rate."),
            ("axis", "For level results: H (horizontal) or V (vertical); empty otherwise."),
            ("n_points", "Number of points used by this result."),
            ("result_frame", "Frame where the completed result is drawn."),
            ("fps", "Video frames per second used for time-based metrics."),
            ("mode_key", "Quick Measure digit key that selected this type."),
            ("calibration", "Calibration model used by this result."),
            (
                "elapsed_time_s",
                "Elapsed seconds for velocity / event; spin duration; blank for other types.",
            ),
            ("uncertainty", "+- in the unit of value (definition per type in the section above)."),
            ("length_unit", "Length unit of speed / accel / s / x / y / z / radius columns."),
            (
                "camera_source",
                "dlt3d, solved, approximate or given: where the frame's camera came from.",
            ),
            ("approximate", "1 when the frame's camera is a copy of a neighbour (less reliable)."),
            ("plane", "Text: the plane or rule used by the result."),
            ("frame_start / frame_end", "First and last frame used by event / spin."),
            ("s, x, y, z", "plane_point: distance along the line and pitch position (m)."),
            (
                "speed / accel",
                "3D speed (unit/s) and acceleration (unit/s^2) of plane_point; "
                "mean speed of event.",
            ),
            ("turns / rps / rpm / rpm_uncertainty", "Spin count and rate."),
            ("radius / angle_deg / sagitta / arc_length", "Fitted circle of an arc."),
            ("note", "Warnings: approximate camera, spin aliasing."),
            ("point_N_id", "Source point identifier N."),
            ("point_N_frame", "Source video frame for point N."),
            ("point_N_x_px / point_N_y_px", "Separate image coordinates for point N."),
            (
                "point_N_x_real / point_N_y_real",
                "Separate calibrated plane coordinates for point N.",
            ),
        ]
        point_columns = [
            ("point_id", "Sequential clicked-point identifier."),
            ("frame", "Zero-based video frame containing the click."),
            ("x_px / y_px", "Horizontal / vertical image coordinate in pixels."),
            ("x_real / y_real", "Coordinates after calibration; equal to pixels if uncalibrated."),
            ("unit", "Coordinate unit."),
            ("calibration_kind", "none, line, plane, ref2d, dlt2d, ref3d, or camera3d."),
        ]

        def table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
            head = "".join(f"<th>{esc(item)}</th>" for item in headers)
            body = "".join(
                "<tr>" + "".join(f"<td>{esc(item)}</td>" for item in row) + "</tr>" for row in rows
            )
            return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

        file_rows = [
            (role, os.path.basename(path), file_descriptions.get(role, "Session export file."))
            for role, path in paths.items()
            if role != "dir"
        ]
        result_rows = [
            (
                index,
                result.get("type", ""),
                f"{float(result.get('value', float('nan'))):.6g}",
                result.get("unit", ""),
                result.get("result_frame", ""),
                ", ".join(str(frame) for frame in result.get("frames", [])),
                ", ".join(str(point_id) for point_id in result.get("point_ids", [])),
            )
            for index, result in enumerate(self.results, start=1)
        ]
        if self.has_any_calibration():
            calib_parts = []
            for frame_key, calib in self.iter_calibrations():
                scope = "default" if frame_key is None else f"frame {frame_key}"
                calib_parts.append(f"[{scope}] {calib.describe()}")
            calibration = " | ".join(calib_parts)
        else:
            calibration = "None; pixel units"

        calib_figures = []
        if self.has_any_calibration():
            for frame_key, calib in self.iter_calibrations():
                scope = "default (all frames)" if frame_key is None else f"frame {frame_key}"
                calib_figures.append(calibration_svg(calib, scope))
        else:
            calib_figures.append(
                '<p class="notice">No calibration — values stay in image pixels (px).</p>'
            )

        result_figures = (
            "".join(result_svg(result, i) for i, result in enumerate(self.results, start=1))
            if self.results
            else '<p class="notice">No completed measurement yet. This report will update on the next save.</p>'
        )
        results_section = (
            table(
                ("ID", "Type", "Value", "Unit", "Result frame", "Source frames", "Point IDs"),
                result_rows,
            )
            if result_rows
            else '<p class="notice">No completed measurement yet. This report will update on the next save.</p>'
        )
        generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Quick Measure report — {esc(safe_stem)}</title>
<style>
body{{font-family:Georgia,"Times New Roman",serif;line-height:1.55;color:#1c2833;background:#e8eef2;margin:0}}
main{{max-width:1080px;margin:24px auto;background:#fff;padding:32px 36px;box-shadow:0 8px 28px rgba(28,40,51,.08)}}
h1{{font-size:1.85rem;margin:0 0 8px;color:#0e4d64}}
h2{{margin-top:2rem;border-bottom:2px solid #a9cce3;padding-bottom:6px;color:#1a5276}}
h3{{margin-top:1.4rem;color:#21618c}}
table{{border-collapse:collapse;width:100%;margin:12px 0;display:block;overflow-x:auto}}
th,td{{border:1px solid #ccd1d1;padding:8px 10px;text-align:left;vertical-align:top}}
th{{background:#d4e6f1}} code{{background:#eef2f3;padding:2px 5px;border-radius:3px;font-family:ui-monospace,Consolas,monospace}}
.summary,.notice{{background:#eaf2f8;padding:14px 16px;border-left:5px solid #2e86c1;margin:12px 0}}
.warning{{background:#fef9e7;padding:14px 16px;border-left:5px solid #f1c40f;margin:12px 0}}
.howto{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:16px 0}}
.howto div{{background:#f7f9f9;border:1px solid #d5d8dc;padding:12px}}
.howto strong{{display:block;color:#1a5276;margin-bottom:4px}}
.fig{{margin:18px 0;padding:12px;background:#f8fafb;border:1px solid #d5d8dc}}
.fig figcaption{{font-weight:700;margin-bottom:8px;color:#1a5276}}
.fig svg{{width:100%;max-height:360px;background:#fff}}
.svg-label{{font-size:11px;fill:#1c2833;font-family:Arial,sans-serif}}
.svg-value{{font-size:13px;font-weight:700;font-family:Arial,sans-serif}}
.legend span{{display:inline-block;margin-right:14px}}
.swatch{{display:inline-block;width:12px;height:12px;margin-right:4px;vertical-align:middle;border-radius:2px}}
</style>
</head>
<body><main>
<h1><i>vailá</i> Quick Measure report</h1>
<p>Didactic summary of this export: what was calibrated, what was measured, and how to read the CSVs. Regenerated on every save.</p>
<div class="summary">
<strong>Media stem:</strong> {esc(safe_stem)}<br>
<strong>Generated:</strong> {esc(generated)}<br>
<strong>Calibration:</strong> {esc(calibration)}<br>
<strong>Coordinate unit:</strong> {esc(self.unit_label)} &nbsp;
<strong>FPS:</strong> {esc(self.fps if self.fps is not None else "not set")}<br>
<strong>Saved points:</strong> {len(self.points)} &nbsp;
<strong>Completed results:</strong> {len(self.results)}
</div>
<div class="howto">
<div><strong>1 · CALIB</strong>Shift+Q / CALIB button — build line, plane, or REF3D scale.</div>
<div><strong>2 · MEASURE</strong>Q — press 1–6, 7 height, 8 line-plane, 9 event, 0 spin, "," arc, "." height line; click the required points; values draw on the image.</div>
<div><strong>3 · Save</strong>Enter then S (or Save hub) writes this folder + report.</div>
<div><strong>4 · Read</strong>Open this HTML first; CSVs hold the exact numbers.</div>
</div>
<h2>Picture of this session</h2>
{overview_svg()}
<p class="legend">
<span><i class="swatch" style="background:#c0392b"></i>distance</span>
<span><i class="swatch" style="background:#8e44ad"></i>area</span>
<span><i class="swatch" style="background:#d68910"></i>angle</span>
<span><i class="swatch" style="background:#2471a3"></i>velocity</span>
<span><i class="swatch" style="background:#117a65"></i>acceleration</span>
<span><i class="swatch" style="background:#27ae60"></i>level</span>
<span><i class="swatch" style="background:#b03a2e"></i>height</span>
<span><i class="swatch" style="background:#148f77"></i>plane point</span>
<span><i class="swatch" style="background:#af601a"></i>event</span>
<span><i class="swatch" style="background:#7d3c98"></i>spin</span>
<span><i class="swatch" style="background:#2e4053"></i>arc</span>
</p>
<h2>Calibration figures</h2>
<p>The known real-world segment or rectangle you clicked, drawn in image-pixel space.</p>
{"".join(calib_figures)}
<h2>Measurement figures</h2>
<p>Each completed result with its click geometry and numeric label (same points as on the video).</p>
{result_figures}
<h2>Results table</h2>
{results_section}
<h2>What each measurement means</h2>
{table(("Measurement", "Key", "Required input", "Meaning", "Calculation", "Output unit"), measurement_rows)}
<div class="warning"><strong>Interpretation:</strong> Pixel values are image measurements, not physical measurements. Physical distance, area, velocity, and acceleration require a valid calibration. Velocity and acceleration also require the correct video FPS.</div>
<h2>Files in this directory</h2>
{table(("Role", "File", "Purpose"), file_rows)}
<h2>Results CSV column dictionary</h2>
{table(("Column", "Meaning"), result_columns)}
<p>Matrix layout: one completed measurement per row and one scalar per cell. Point columns repeat from <code>point_1_*</code> through the largest point set in the session. No list, coordinate pair, or space-delimited sequence is stored inside one CSV cell.</p>
<h2>Points CSV column dictionary</h2>
{table(("Column", "Meaning"), point_columns)}
<h2>Calibration data</h2>
<p>The calibration CSV records the known real dimensions, clicked image/reference points, scale, origin, and DLT parameters when applicable. REF3D exports may also include a planar <code>.ref2d</code>, DLT coefficients, and source metadata. The SVG figures above show the same click geometry.</p>
<h2>Recompute without the video</h2>
<p>Because the points file stores both image and calibrated coordinates, metrics can be recomputed later:</p>
<p><code>uv run python -m vaila.quickmeasure --points-csv {esc(os.path.basename(paths["points"]))} --measure distance</code></p>
</main></body></html>
"""
        with open(report_path, "w", encoding="utf-8") as handle:
            handle.write(document)

    def save_session(self, output_dir: str, stem: str = "quickmeasure") -> dict[str, str]:
        """Write or refresh this session's files in one timestamped directory."""
        if not self.points and not self.results and not self.has_any_calibration():
            raise QuickMeasureError("Nothing to save — no calibration, points or results yet.")
        run_dir = self._resolve_export_dir(output_dir)
        safe_stem = os.path.splitext(os.path.basename(stem))[0] or "quickmeasure"

        paths: dict[str, str] = {"dir": run_dir}
        points_path = os.path.join(run_dir, f"{safe_stem}_quickmeasure_points.csv")
        self.points_dataframe().to_csv(points_path, index=False)
        paths["points"] = points_path

        if self.has_any_calibration():
            calib_path = os.path.join(run_dir, f"{safe_stem}_quickmeasure_calibration.csv")
            self.calibration_dataframe().to_csv(calib_path, index=False)
            paths["calibration"] = calib_path

            dlt_rows: list[dict] = []
            for frame_key, calib in self.iter_calibrations():
                if calib.dlt_params is None:
                    continue
                params = np.asarray(calib.dlt_params, dtype=float).tolist()
                # Export frame: 0 = default (whole video); else 1-based video frame.
                export_frame = 0 if frame_key is None else int(frame_key) + 1
                dlt_rows.append(
                    {
                        "frame": export_frame,
                        **{f"dlt_param_{i + 1}": v for i, v in enumerate(params)},
                    }
                )
            if dlt_rows:
                dlt_path = os.path.join(run_dir, f"{safe_stem}_quickmeasure.dlt2d")
                pd.DataFrame(dlt_rows).to_csv(dlt_path, index=False)
                paths["dlt2d"] = dlt_path

            # camera3d export: one row per video frame with its 3x4 matrix (shared track once).
            cam_tracks = []
            for _fk, calib in self.iter_calibrations():
                if (
                    calib.kind == "camera3d"
                    and calib.camera_track is not None
                    and all(calib.camera_track is not t for t in cam_tracks)
                ):
                    cam_tracks.append(calib.camera_track)
            if cam_tracks:
                cam_path = os.path.join(run_dir, f"{safe_stem}_quickmeasure_camera3d.csv")
                cam_rows = []
                for track in cam_tracks:
                    for f in range(track.n_frames):
                        fc = track.info(f)
                        cam_rows.append(
                            {
                                "frame": f,
                                "source": fc.source,
                                "approximate": int(fc.approximate),
                                "rms_px": None if np.isnan(fc.rms_px) else fc.rms_px,
                                "n_points": fc.n_points,
                                **{
                                    f"P{r + 1}{c + 1}": float(fc.matrix[r, c])
                                    for r in range(3)
                                    for c in range(4)
                                },
                            }
                        )
                pd.DataFrame(cam_rows).to_csv(cam_path, index=False)
                paths["camera3d"] = cam_path

            # REF3D planar export: prefer default, else first per-frame ref3d.
            ref3d_calib = None
            for _fk, calib in self.iter_calibrations():
                if calib.kind == "ref3d" and calib.calibration_real:
                    ref3d_calib = calib
                    break
            if ref3d_calib is not None:
                keep = PLANE_KEEP_AXES.get(ref3d_calib.drop_axis or "z", ("x", "y"))
                ref2d_path = os.path.join(
                    run_dir,
                    f"{safe_stem}_quickmeasure_drop{(ref3d_calib.drop_axis or 'z').upper()}.ref2d",
                )
                data: dict[str, list[float | int]] = {"frame": [0]}
                labels = ref3d_calib.kept_point_indices or list(
                    range(1, len(ref3d_calib.calibration_real) + 1)
                )
                for label, (u, v) in zip(labels, ref3d_calib.calibration_real, strict=False):
                    data[f"p{label}_x"] = [u]
                    data[f"p{label}_y"] = [v]
                pd.DataFrame(data).to_csv(ref2d_path, index=False)
                paths["ref2d"] = ref2d_path
                meta_path = os.path.join(run_dir, f"{safe_stem}_quickmeasure_ref3d_meta.csv")
                pd.DataFrame(
                    [
                        {
                            "ref3d_path": ref3d_calib.ref3d_path,
                            "ref3d_format": ref3d_calib.ref3d_format,
                            "drop_axis": ref3d_calib.drop_axis,
                            "kept_axes": "".join(keep),
                            "pixel_csv_path": ref3d_calib.pixel_csv_path,
                            "kept_point_indices": " ".join(str(i) for i in labels),
                            "unit": ref3d_calib.unit_label,
                            "source_frame": (
                                -1 if ref3d_calib.source_frame is None else ref3d_calib.source_frame
                            ),
                        }
                    ]
                ).to_csv(meta_path, index=False)
                paths["ref3d_meta"] = meta_path

        if self.results:
            results_path = os.path.join(run_dir, f"{safe_stem}_quickmeasure_results.csv")
            matrix_points = max(int(result.get("n_points") or 0) for result in self.results)
            self.results_dataframe(max_points=matrix_points).to_csv(results_path, index=False)
            paths["results"] = results_path
            by_type: dict[str, list[dict]] = {}
            for r in self.results:
                by_type.setdefault(str(r.get("type")), []).append(r)
            for kind, items in by_type.items():
                type_path = os.path.join(run_dir, f"{safe_stem}_quickmeasure_results_{kind}.csv")
                tmp = QuickMeasureSession(fps=self.fps, calibration=self.calibration)
                tmp.calibrations_by_frame = dict(self.calibrations_by_frame)
                tmp.results = items
                tmp.results_dataframe(max_points=matrix_points).to_csv(type_path, index=False)
                paths[f"results_{kind}"] = type_path

        if self._plane_point_results() and self.fps:
            try:
                series = self.lineplane_series()
            except QuickMeasureError:
                series = None
            if series is not None:
                series_path = os.path.join(
                    run_dir, f"{safe_stem}_quickmeasure_lineplane_series.csv"
                )
                series.to_csv(series_path, index=False)
                paths["lineplane_series"] = series_path

        report = os.path.join(run_dir, "quickmeasure_report.html")
        readme = os.path.join(run_dir, "README_quickmeasure.txt")
        paths["report"] = report
        paths["readme"] = readme
        self._write_html_report(report, safe_stem, paths)
        with open(readme, "w", encoding="utf-8") as handle:
            handle.write("vailá Quick Measure export\n")
            handle.write(f"stem: {safe_stem}\n")
            handle.write(f"unit: {self.unit_label}\n")
            if self.has_any_calibration():
                handle.write("calibrations:\n")
                for frame_key, calib in self.iter_calibrations():
                    scope = "default (all frames)" if frame_key is None else f"frame {frame_key}"
                    handle.write(f"  - [{scope}] {calib.describe()}\n")
                handle.write("calibration_frame column: -1 = default; else 0-based video frame\n")
                handle.write("dlt2d frame column: 0 = default; else 1-based video frame\n")
            handle.write(
                "results_schema: one result per row; point_N_* scalar columns; no packed lists\n"
            )
            handle.write("files:\n")
            for role, path in paths.items():
                if role != "dir":
                    handle.write(f"  - {role}: {os.path.basename(path)}\n")
            handle.write(
                "\nRecompute: uv run python -m vaila.quickmeasure "
                f"--points-csv {os.path.basename(points_path)} --measure distance\n"
            )
        return paths


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


# Display-only speed conversion (stored / exported values stay in m/s).
MPS_TO_KMH = 3.6
SPEED_DISPLAY_UNITS: tuple[str, ...] = ("m/s", "km/h")
# Three display states (FROZEN API, shared with kick_panel.py / getpixelvideo.py):
# ``both`` = ``11.2 m/s (40.3 km/h)``; any unknown value behaves like ``both``.
SPEED_UNIT_CYCLE: tuple[str, ...] = ("both", "m/s", "km/h")


def _norm_speed_unit(unit: object) -> str:
    """``"m/s"`` / ``"km/h"`` as given; every other value (unknown, None) is ``"both"``."""
    if unit == "m/s":
        return "m/s"
    return "km/h" if unit == "km/h" else "both"


def next_speed_unit(unit: str) -> str:
    """Next state of the speed-unit toggle: ``both`` -> ``m/s`` -> ``km/h`` -> ``both``.

    Any unknown value returns ``"both"``.
    """
    if unit in SPEED_UNIT_CYCLE:
        return SPEED_UNIT_CYCLE[(SPEED_UNIT_CYCLE.index(unit) + 1) % len(SPEED_UNIT_CYCLE)]
    return "both"


def speed_unit_title(unit: str) -> str:
    """Unit text for titles: ``"m/s · km/h"`` for ``both`` (and unknown), else the unit."""
    norm = _norm_speed_unit(unit)
    return "m/s · km/h" if norm == "both" else norm


def speed_unit_button_label(unit: str, compact: bool = False) -> str:
    """Toolbar button label: ``Spd: m/s · km/h`` / ``Spd: m/s`` / ``Spd: km/h``.

    ``compact`` drops the prefix and the spaces of ``both``: ``m/s·km/h`` / ``m/s`` / ``km/h``.
    """
    title = speed_unit_title(unit)
    if compact:
        return title.replace(" · ", "·")
    return f"Spd: {title}"


def display_speed_parts(value_mps: float, *, unit: str = "m/s") -> tuple[float, str]:
    """``(display_value, unit_label)`` for a speed stored in m/s (``unit`` ``m/s`` or ``km/h``)."""
    if unit == "km/h":
        return float(value_mps) * MPS_TO_KMH, "km/h"
    return float(value_mps), "m/s"


def display_accel_parts(value_mps2: float, *, unit: str = "m/s") -> tuple[float, str]:
    """``(display_value, unit_label)`` for an acceleration stored in m/s²."""
    if unit == "km/h":
        return float(value_mps2) * MPS_TO_KMH, "km/h/s"
    return float(value_mps2), "m/s²"


def format_speed(value_mps: float, *, unit: str = "both", digits: int = 1) -> str:
    """Format a speed stored in m/s for on-screen display.

    ``unit`` ``m/s`` -> ``10.0 m/s``; ``km/h`` -> ``36.0 km/h``; ``both`` (default, and any
    unknown value) -> ``10.0 m/s (36.0 km/h)``. Non-finite -> ``—``.
    """
    if not np.isfinite(value_mps):
        return "—"
    value, label = display_speed_parts(float(value_mps), unit=unit)
    text = f"{value:.{digits}f} {label}"
    if _norm_speed_unit(unit) == "both":
        text += f" ({float(value_mps) * MPS_TO_KMH:.{digits}f} km/h)"
    return text


def format_accel(value_mps2: float, *, unit: str = "both", digits: int = 1) -> str:
    """Format an acceleration stored in m/s² for on-screen display (same states as speed).

    ``both`` -> ``1.0 m/s² (3.6 km/h/s)``.
    """
    if not np.isfinite(value_mps2):
        return "—"
    value, label = display_accel_parts(float(value_mps2), unit=unit)
    text = f"{value:.{digits}f} {label}"
    if _norm_speed_unit(unit) == "both":
        text += f" ({float(value_mps2) * MPS_TO_KMH:.{digits}f} km/h/s)"
    return text


def _display_rate_unit(stored_unit: str, *, speed_unit: str) -> tuple[float, str] | None:
    """Scale factor and display unit when ``stored_unit`` is SI speed/accel; else None.

    ``m/s`` shows the stored value as is (None); ``km/h`` replaces it by the km/h value;
    ``both`` (and unknown) is handled by ``_secondary_rate_unit`` (the km/h value in parentheses).
    """
    if speed_unit != "km/h":
        return None
    return _si_rate_to_kmh(stored_unit)


def _si_rate_to_kmh(stored_unit: str) -> tuple[float, str] | None:
    if stored_unit == "m/s":
        return MPS_TO_KMH, "km/h"
    if stored_unit in ("m/s^2", "m/s²"):
        return MPS_TO_KMH, "km/h/s"
    return None


def _secondary_rate_unit(stored_unit: str, *, speed_unit: str) -> tuple[float, str] | None:
    """For the ``both`` state: scale and unit of the km/h value shown in parentheses."""
    if _norm_speed_unit(speed_unit) != "both":
        return None
    return _si_rate_to_kmh(stored_unit)


def badge_value_text(unit: object, raw_value: object, *, speed_unit: str = "both") -> str:
    """``"<value> <unit>"`` of an on-video result badge (3 decimals).

    Velocity / acceleration stored in SI follow ``speed_unit``: ``both`` gives
    ``1.000 m/s (3.600 km/h)``. A non-numeric value is shown as is; pixel units are unchanged.
    """
    unit_s = str(unit or "").strip()
    try:
        value = float(raw_value)  # ty: ignore[invalid-argument-type]
    except (TypeError, ValueError):
        return f"{raw_value} {unit_s}".rstrip()
    if not np.isfinite(value):
        return f"{raw_value} {unit_s}".rstrip()
    scale = _display_rate_unit(unit_s, speed_unit=speed_unit)
    if scale is not None:
        value, unit_s = value * scale[0], scale[1]
    text = f"{value:.3f} {unit_s}".rstrip()
    second = _secondary_rate_unit(unit_s, speed_unit=speed_unit)
    if second is not None:
        text += f" ({value * second[0]:.3f} {second[1]})"
    return text


def format_result(result: dict, *, speed_unit: str = "both") -> str:
    """One-line text of a result; Kick Measure types add their own detail and ``±`` bound.

    ``speed_unit`` is display-only: ``m/s``, ``km/h`` or ``both`` (default; any unknown value
    behaves like ``both``). Velocity / acceleration values stored as ``m/s`` / ``m/s^2`` (and
    plane_point / event speed extras in metres) are scaled by 3.6 when ``speed_unit`` is
    ``km/h``; with ``both`` the m/s value stays first and the km/h value follows in
    parentheses (``Velocity: 1.0000 m/s (3.6000 km/h) ± 0.2 (0.72 km/h)``). Pixel units and
    non-speed types are unchanged. Stored values and exports never change.
    """
    rtype = str(result["type"])
    label = rtype.replace("_", " ").capitalize()
    stored_unit = str(result.get("unit") or "")
    raw_value = result["value"]
    try:
        value_f = float(raw_value)
    except (TypeError, ValueError):
        value_f = float("nan")
    scale = _display_rate_unit(stored_unit, speed_unit=speed_unit)
    if scale is not None and np.isfinite(value_f):
        value_f, stored_unit = value_f * scale[0], scale[1]
        value_txt = f"{value_f:.4f}"
    elif np.isfinite(value_f):
        value_txt = f"{value_f:.4f}"
        second = _secondary_rate_unit(stored_unit, speed_unit=speed_unit)
        if second is not None:
            # "both": the stored m/s value first, the km/h value in parentheses.
            stored_unit = f"{stored_unit} ({value_f * second[0]:.4f} {second[1]})"
    else:
        value_txt = str(raw_value)
    axis = result.get("axis")
    if axis:
        return f"{label} ({axis}): {value_txt} {stored_unit}"
    text = f"{label}: {value_txt} {stored_unit}"
    extra = result.get("extra") or {}
    if not extra:
        return text
    unc = _finite(extra.get("uncertainty"))
    if unc is not None:
        # Uncertainty of a velocity/accel result follows the same display scale.
        if scale is not None:
            text += f" ± {unc * scale[0]:.3g}"
        else:
            text += f" ± {unc:.3g}"
            second = _secondary_rate_unit(str(result.get("unit") or ""), speed_unit=speed_unit)
            if second is not None:
                text += f" ({unc * second[0]:.3g} {second[1]})"
    unit = str(extra.get("length_unit") or "")
    details: list[str] = []
    if rtype == "plane_point":
        s = _finite(extra.get("s"))
        if s is not None:
            details.append(f"s {s:.3f} {unit}")
        speed, accel = _finite(extra.get("speed")), _finite(extra.get("accel"))
        both = _norm_speed_unit(speed_unit) == "both"
        if speed is not None:
            if unit == "m" and speed_unit == "km/h":
                details.append(f"speed {format_speed(speed, unit='km/h', digits=3)}")
            elif unit == "m" and both:
                details.append(f"speed {format_speed(speed, unit='both', digits=3)}")
            else:
                details.append(f"speed {speed:.3f} {unit}/s")
        if accel is not None:
            if unit == "m" and speed_unit == "km/h":
                details.append(f"accel {format_accel(accel, unit='km/h', digits=3)}")
            elif unit == "m" and both:
                details.append(f"accel {accel:.3f} m/s^2 ({accel * MPS_TO_KMH:.3f} km/h/s)")
            else:
                details.append(f"accel {accel:.3f} {unit}/s^2")
    elif rtype == "event":
        speed = _finite(extra.get("speed"))
        if speed is not None:
            if unit == "m" and speed_unit == "km/h":
                details.append(f"mean speed {format_speed(speed, unit='km/h', digits=3)}")
            elif unit == "m" and _norm_speed_unit(speed_unit) == "both":
                details.append(f"mean speed {format_speed(speed, unit='both', digits=3)}")
            else:
                details.append(f"mean speed {speed:.3f} {unit}/s")
    elif rtype == "spin":
        turns, rpm = extra.get("turns"), _finite(extra.get("rpm"))
        details.append(f"{turns} turn(s)")
        if rpm is not None:
            details.append(f"{rpm:.1f} rpm")
    elif rtype == "arc":
        radius, angle = _finite(extra.get("radius")), _finite(extra.get("angle_deg"))
        sag = _finite(extra.get("sagitta"))
        if radius is not None:
            details.append(f"R {radius:.3f} {unit}")
        if angle is not None:
            details.append(f"{angle:.1f} deg")
        if sag is not None:
            details.append(f"sagitta {sag:.3f} {unit}")
    if extra.get("approximate"):
        details.append("approximate camera")
    if extra.get("note") and rtype == "spin":
        details.append(str(extra["note"]))
    if details:
        text += " (" + ", ".join(details) + ")"
    return text


def format_hover_coords(
    session: QuickMeasureSession | None,
    x_px: float,
    y_px: float,
    frame: int | None = None,
) -> str:
    """Status-bar text for mouse hover: pixels always; real when calibrated.

    Appends ``Real: (X, Y) <unit>`` when a calibration resolves for ``frame``
    (per-frame override, else default). On conversion failure, falls back to
    the pixel-only string.
    """
    pix = f"Pix: ({int(round(x_px))}, {int(round(y_px))})"
    if session is None:
        return pix
    calib = session.calibration_for_frame(int(frame)) if frame is not None else session.calibration
    if calib is None:
        return pix
    try:
        if frame is not None:
            rx, ry = calib.pixel_to_real_at(int(frame), float(x_px), float(y_px))
        else:
            rx, ry = calib.pixel_to_real(float(x_px), float(y_px))
    except QuickMeasureError:
        return pix
    if not (np.isfinite(rx) and np.isfinite(ry)):
        return pix  # camera3d: the ray never reaches the grass (above the horizon)
    unit = calib.unit_label
    text = f"{pix}  Real: ({rx:.3f}, {ry:.3f}) {unit}"
    if (
        frame is not None
        and calib.kind == "camera3d"
        and calib.camera_track is not None
        and calib.camera_track.is_approximate(int(frame))
    ):
        text += "  [approx. camera]"
    return text


def needs_calibration(session: QuickMeasureSession | None) -> bool:
    """True when the session has no usable calibration yet.

    Kept for callers / tests. MEASURE no longer gates on this — CALIB is a
    separate mode. Returns True for a brand-new session without default or
    per-frame calibrations (skipping still counts as "no calib").
    """
    if session is None:
        return True
    return not session.has_any_calibration()


# -----------------------------------------------------------------------
# Recompute measurements from a saved calibrated points CSV (no video).
# -----------------------------------------------------------------------


def session_from_points_csv(points_csv: str, fps: float | None = None) -> QuickMeasureSession:
    """Rebuild a session from a CSV written by `QuickMeasureSession.save_session()`.

    Real-world columns are used when present (calibrated file); otherwise the
    pixel columns are used and the session stays in ``px``.
    """
    if not os.path.isfile(points_csv):
        raise QuickMeasureError(f"Points CSV not found: {points_csv}")
    df = pd.read_csv(points_csv)
    if df.empty:
        raise QuickMeasureError(f"Points CSV has no rows: {points_csv}")
    if "frame" not in df.columns:
        raise QuickMeasureError(f"Points CSV is missing the 'frame' column: {points_csv}")

    has_real = {"x_real", "y_real"}.issubset(df.columns) and not df["x_real"].isna().all()
    if has_real:
        x_col, y_col = "x_real", "y_real"
    elif {"x_px", "y_px"}.issubset(df.columns):
        x_col, y_col = "x_px", "y_px"
    else:
        raise QuickMeasureError(
            f"Points CSV needs x_real/y_real or x_px/y_px columns: {points_csv}"
        )

    unit = "px"
    if "unit" in df.columns and df["unit"].notna().any():
        unit = str(df["unit"].dropna().iloc[0])
    session = QuickMeasureSession(fps=fps)
    if has_real and unit != "px":
        session.unit_override = unit
    for _, row in df.iterrows():
        session.add_point(int(row["frame"]), float(row[x_col]), float(row[y_col]))
    return session


def measure_from_points_csv(
    points_csv: str, kind: str, fps: float | None = None, point_ids: Sequence[int] | None = None
) -> dict:
    """Compute one measurement from a saved calibrated points CSV.

    ``point_ids`` (1-based, as written in the CSV) selects a subset; by
    default the whole file is used with the documented point-set convention
    (last 2 for distance/velocity, last 3 for acceleration, all for area).
    """
    session = session_from_points_csv(points_csv, fps=fps)
    if point_ids:
        wanted = [int(i) for i in point_ids]
        total = len(session.points)
        for i in wanted:
            if i < 1 or i > total:
                raise QuickMeasureError(f"point_id {i} out of range (file has {total} points).")
        session.points = [session.points[i - 1] for i in wanted]
    return session.measure(kind)


def _build_cli_parser():
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m vaila.quickmeasure",
        description=(
            "Recompute Kinovea-style measurements from a calibrated quick-measure points CSV."
        ),
    )
    parser.add_argument("--points-csv", required=True, help="CSV written by Quick Measure save.")
    parser.add_argument(
        "--measure",
        default="distance",
        choices=list(MEASURE_TYPES),
        help="Measurement to compute (default: distance).",
    )
    parser.add_argument("--fps", type=float, default=None, help="Frame rate (velocity/accel).")
    parser.add_argument(
        "--point-ids",
        default=None,
        help="Optional 1-based point ids to use, comma separated (e.g. 1,4,5).",
    )
    parser.add_argument("--out", default=None, help="Optional CSV path to append the result to.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: measure from a saved points CSV, no video needed."""
    args = _build_cli_parser().parse_args(argv)
    ids = [int(v) for v in args.point_ids.split(",") if v.strip()] if args.point_ids else None
    try:
        result = measure_from_points_csv(args.points_csv, args.measure, fps=args.fps, point_ids=ids)
    except QuickMeasureError as exc:
        print(f">> vaila/quickmeasure: error: {exc}")
        return 2
    print(f">> vaila/quickmeasure: {format_result(result, speed_unit='m/s')}")
    if args.out:
        row = pd.DataFrame(
            [
                {
                    "points_csv": args.points_csv,
                    "type": result["type"],
                    "value": result["value"],
                    "unit": result["unit"],
                    "n_points": result["n_points"],
                    "fps": args.fps,
                }
            ]
        )
        header = not os.path.isfile(args.out)
        row.to_csv(args.out, mode="a", header=header, index=False)
        print(f">> vaila/quickmeasure: appended result to {args.out}")
    return 0


# -----------------------------------------------------------------------
# pygame UI helpers (imported lazily so the math/state above stays usable,
# and unit-testable, without a display or pygame installed).
# -----------------------------------------------------------------------


# Result type names on the video badges when the window speaks Portuguese.
RESULT_TYPE_LABELS_PT: dict[str, str] = {
    "distance": "distância",
    "area": "área",
    "angle": "ângulo",
    "velocity": "velocidade",
    "acceleration": "aceleração",
    "level": "nível",
    "height": "altura",
    "line_plane": "plano linha",
    "plane_point": "ponto no plano",
    "height_line": "linha de altura",
    "event": "evento",
    "spin": "giro",
    "arc": "arco",
    "measure": "medida",
}


def result_type_label(rtype: str, lang: str = "en") -> str:
    """Name of a result type on the video: ``rtype`` itself, or its Portuguese name."""
    return RESULT_TYPE_LABELS_PT.get(rtype, rtype) if lang == "pt" else rtype


# Result types whose points are spots of the pitch (z = 0): with a moving ``camera3d`` they are
# drawn where that spot is seen on the CURRENT frame (``height`` = base on the grass + top above
# it). ``level`` (image axes), ``line_plane`` / ``plane_point`` / ``height_line`` (a vertical
# plane of the image), ``spin`` (a mark on the ball), ``event`` and the generic ``measure`` keep
# the clicked pixel, as before.
ANCHORED_RESULT_TYPES: frozenset[str] = frozenset(
    {"distance", "area", "angle", "velocity", "acceleration", "arc", "height"}
)
# Live modes whose draft points are anchored the same way (``height``: only its base click).
ANCHORED_DRAFT_MODES: frozenset[str] = frozenset(
    {"distance", "area", "angle", "velocity", "acceleration", "arc", "height"}
)
EDGE_MARKER_MARGIN_PX = 14


def anchored_edge_marker(
    xy: Sequence[float], rect: Sequence[float], margin: float = EDGE_MARKER_MARGIN_PX
) -> tuple[float, float, float, float] | None:
    """Edge marker of a screen point ``xy`` that lies outside ``rect = (x, y, w, h)``.

    Returns ``(ex, ey, dx, dy)``: ``(ex, ey)`` is where the segment from the centre of ``rect`` to
    ``xy`` meets the rectangle shrunk by ``margin`` (the marker sits just inside the edge) and
    ``(dx, dy)`` the unit vector from the centre towards ``xy`` (where the arrow points).
    ``None`` when ``xy`` is inside ``rect`` or not finite.
    """
    x0, y0, w, h = (float(v) for v in rect)
    px, py = float(xy[0]), float(xy[1])
    if not (np.isfinite(px) and np.isfinite(py)):
        return None
    if x0 <= px <= x0 + w and y0 <= py <= y0 + h:
        return None
    cx, cy = x0 + w / 2.0, y0 + h / 2.0
    vx, vy = px - cx, py - cy
    norm = float(np.hypot(vx, vy))
    if norm == 0.0:
        return None
    half_w = max(w / 2.0 - float(margin), 0.0)
    half_h = max(h / 2.0 - float(margin), 0.0)
    ts = []
    if vx != 0.0:
        ts.append(half_w / abs(vx))
    if vy != 0.0:
        ts.append(half_h / abs(vy))
    t = min(ts)
    return cx + t * vx, cy + t * vy, vx / norm, vy / norm


def anchored_screen_uv(
    session: QuickMeasureSession,
    cur_frame: int,
    frames: Sequence[int],
    pixels: Sequence[Sequence[float]],
    *,
    heights: Sequence[float] | None = None,
    ground_from: Sequence[int] | None = None,
) -> list[tuple[float, float] | None] | None:
    """Video pixels, on ``cur_frame``, of the pitch spots clicked at ``pixels`` on ``frames``.

    Each click becomes the pitch point under it on ITS frame (``world_anchor``) and is projected
    with the camera of ``cur_frame`` (``world_to_pixel_at``). A click made on ``cur_frame`` keeps
    its own pixel exactly. ``heights[i]`` lifts point ``i`` to ``z = heights[i]`` m and
    ``ground_from[i]`` takes its ``(X, Y)`` from the click of that index (``height``: the top is
    above the base). An entry is ``None`` for a spot behind the camera. The whole result is
    ``None`` (keep drawing at the clicked pixels) unless every click of ``frames`` and the
    current frame have a ``camera3d`` calibration whose ray reaches the grass.
    """
    if not frames or len(frames) != len(pixels):
        return None
    if session._camera_track_or_none(int(cur_frame)) is None:
        return None
    grounds: list[tuple[float, float]] = []
    for f, (x, y) in zip(frames, pixels, strict=True):
        g = session.world_anchor(int(f), float(x), float(y))
        if g is None:
            return None
        grounds.append(g)
    out: list[tuple[float, float] | None] = []
    for i, (f, (x, y)) in enumerate(zip(frames, pixels, strict=True)):
        if int(f) == int(cur_frame):
            out.append((float(x), float(y)))
            continue
        gx, gy = grounds[ground_from[i] if ground_from is not None else i]
        z = float(heights[i]) if heights is not None else 0.0
        out.append(session.world_to_pixel_at(int(cur_frame), gx, gy, z))
    return out


def _result_anchored_uv(
    session: QuickMeasureSession, result: dict, cur_frame: int
) -> list[tuple[float, float] | None] | None:
    """``anchored_screen_uv`` of a finished result (``None``: draw it at the clicked pixels)."""
    rtype = str(result.get("type", "") or "measure")
    if rtype not in ANCHORED_RESULT_TYPES:
        return None
    pixels = result.get("pixels") or []
    frames = result.get("frames") or []
    if rtype == "height":
        if len(pixels) != 2 or len(frames) != 2:
            return None
        try:
            h = float(result["value"])
        except (KeyError, TypeError, ValueError):
            return None
        if not np.isfinite(h):
            return None
        return anchored_screen_uv(
            session, cur_frame, frames, pixels, heights=[0.0, h], ground_from=[0, 0]
        )
    return anchored_screen_uv(session, cur_frame, frames, pixels)


def _draft_anchored_uv(
    session: QuickMeasureSession, cur_frame: int
) -> list[tuple[float, float] | None] | None:
    """``anchored_screen_uv`` of the draft clicks (``None``: draw them at the clicked pixels)."""
    mode = session.active_mode
    pts = session.draft_points
    if mode not in ANCHORED_DRAFT_MODES or not pts:
        return None
    if mode == "height" and len(pts) != 1:
        return None
    return anchored_screen_uv(session, cur_frame, [p.frame for p in pts], [(p.x, p.y) for p in pts])


def draw_quickmeasure_overlay(
    screen,
    session: QuickMeasureSession,
    zoom_level,
    crop_x,
    crop_y,
    font,
    pad_x=0,
    pad_y=0,
    *,
    show_results: bool = True,
    frame: int | None = None,
    lang: str = "en",
    view_rect: Sequence[int] | None = None,
    speed_unit: str = "both",
):
    """Draw completed measurements (with value badges) + in-progress draft.

    ``show_results`` gates completed geometry/labels (MEASURE checkbox). Draft
    points and the live-mode banner stay visible so measuring still works.
    ``frame`` (current video frame) enables the horizontal height-line guides of mode ``.``.
    ``lang`` ``"pt"`` writes the badge names in Portuguese (``altura``, ``distância``...).
    ``view_rect`` ``(x, y, w, h)`` is the part of the window that shows the video image (the host
    removes the black bars and the side panel); anchored lines are clipped to it and an anchored
    point outside it gets the edge marker. Default: the whole window. Pixel-anchored drawing
    ignores it.
    ``speed_unit`` (``both`` default, ``m/s`` or ``km/h``) is display-only for velocity /
    acceleration badges; ``both`` reads ``1.000 m/s (3.600 km/h)``.

    With a per-frame ``camera3d`` calibration (moving camera) and ``frame`` given, the points of
    ``ANCHORED_RESULT_TYPES`` results and of the draft are drawn where the pitch spot they were
    clicked on is seen on the CURRENT frame (``anchored_screen_uv``); segments and polygons are
    drawn in the world and clipped to the window; a spot outside the window gets an edge marker
    ``P<n> · q<frame>`` with an arrow. Any other calibration draws at the clicked pixels.
    """
    import pygame

    view = screen.get_rect()
    if view_rect is not None:
        clipped_view = pygame.Rect(view_rect).clip(view)
        if clipped_view.width > 2 * EDGE_MARKER_MARGIN_PX and clipped_view.height > 2 * (
            EDGE_MARKER_MARGIN_PX
        ):
            view = clipped_view

    def _to_screen(x: float, y: float) -> tuple[int, int]:
        return int((x * zoom_level) - crop_x + pad_x), int((y * zoom_level) - crop_y + pad_y)

    def _to_screen_f(u: float, v: float) -> tuple[int, int]:
        # Anchored points can be thousands of pixels away (near the horizon): keep ints small.
        sx = (u * zoom_level) - crop_x + pad_x
        sy = (v * zoom_level) - crop_y + pad_y
        return int(round(max(-1e7, min(1e7, sx)))), int(round(max(-1e7, min(1e7, sy))))

    def _badge(text: str, anchor: tuple[int, int], *, border=(255, 0, 255), bounds=None) -> None:
        rendered = font.render(text, True, (255, 255, 220))
        box = pygame.Surface(
            (rendered.get_width() + 10, rendered.get_height() + 6), pygame.SRCALPHA
        )
        box.fill((40, 10, 50, 220))
        pygame.draw.rect(box, border, box.get_rect(), 1)
        box.blit(rendered, (5, 3))
        rect = box.get_rect(midleft=(anchor[0] + 10, anchor[1] - 14))
        rect.clamp_ip(screen.get_rect() if bounds is None else bounds)
        screen.blit(box, rect)

    def _draw_level_crosshair(ox: int, oy: int, color: tuple[int, int, int]) -> None:
        w, h = screen.get_size()
        pygame.draw.line(screen, color, (0, oy), (w, oy), 1)
        pygame.draw.line(screen, color, (ox, 0), (ox, h), 1)

    def _tag(
        text: str,
        centre: tuple[float, float],
        color: tuple[int, int, int],
        inward: tuple[float, float] | None = None,
    ) -> None:
        """Small label box at ``centre``; ``inward=(dx, dy)`` pushes it away from an edge marker."""
        rendered = font.render(text, True, (255, 255, 220))
        box = pygame.Surface((rendered.get_width() + 8, rendered.get_height() + 4), pygame.SRCALPHA)
        box.fill((40, 10, 50, 220))
        pygame.draw.rect(box, color, box.get_rect(), 1)
        box.blit(rendered, (4, 2))
        cx, cy = centre
        if inward is not None:
            cx -= inward[0] * (box.get_width() / 2 + 14)
            cy -= inward[1] * 14
        rect = box.get_rect(center=(int(cx), int(cy)))
        rect.clamp_ip(view)
        screen.blit(box, rect)

    def _draw_anchored(
        uv_list,
        frames,
        ids,
        stroke: tuple[int, int, int],
        *,
        width: int,
        closed: bool,
        result_style: bool,
        vertex: int | None = None,
    ) -> tuple[int, int] | None:
        """Draw anchored points + the segments between them; return the badge anchor.

        ``uv_list`` holds the video pixels of the points on this frame (``None`` = behind the
        camera). Segments are clipped to the window (``Rect.clipline``); a point outside the
        window is an edge marker with an arrow and the label ``P<id> · q<click frame>``.
        """
        win = view
        scr = [None if uv is None else _to_screen_f(uv[0], uv[1]) for uv in uv_list]
        n = len(scr)
        edges = [(i, i + 1) for i in range(n - 1)]
        if closed and n >= 3:
            edges.append((n - 1, 0))
        pieces: list[tuple[tuple[int, int], tuple[int, int]]] = []
        for i, j in edges:
            seg_a, seg_b = scr[i], scr[j]
            if seg_a is None or seg_b is None:
                continue
            clipped = win.clipline(seg_a, seg_b)
            if clipped:
                pygame.draw.line(screen, stroke, clipped[0], clipped[1], width)
                pieces.append((clipped[0], clipped[1]))
        behind_k = 0
        placed: list[tuple[float, float]] = []
        first_marker: tuple[int, int, float, float] | None = None
        for i, pt in enumerate(scr):
            label = f"P{ids[i]} · q{int(frames[i])}"
            if pt is None:
                label += " · " + ("atrás da câmera" if lang == "pt" else "behind camera")
                cx = win.left + EDGE_MARKER_MARGIN_PX + 90 + 190 * behind_k
                cy = win.bottom - EDGE_MARKER_MARGIN_PX - 8
                behind_k += 1
                pygame.draw.circle(screen, (40, 10, 50), (cx - 82, cy), 6)
                pygame.draw.circle(screen, stroke, (cx - 82, cy), 5, 2)
                _tag(label, (cx + 20, cy), stroke)
                first_marker = first_marker or (cx - 82, cy, 0.0, 1.0)
                continue
            if win.collidepoint(pt):
                if result_style:
                    pygame.draw.circle(screen, (40, 10, 50), pt, 6)
                    pygame.draw.circle(screen, stroke, pt, 5, 2)
                else:
                    pygame.draw.circle(screen, stroke, pt, 5, 2)
                    screen.blit(font.render(str(ids[i]), True, stroke), (pt[0] + 6, pt[1] - 14))
                continue
            marker = anchored_edge_marker(pt, tuple(win), EDGE_MARKER_MARGIN_PX)
            if marker is None:
                continue
            ex, ey, dx, dy = marker
            # Spots far away all land on nearly the same border point: slide along the border.
            for step in (0, 1, -1, 2, -2, 3, -3):
                cx = min(max(ex - dy * 24 * step, win.left + 6), win.right - 6)
                cy = min(max(ey + dx * 24 * step, win.top + 6), win.bottom - 6)
                if all(np.hypot(cx - px, cy - py) >= 22 for px, py in placed):
                    ex, ey = cx, cy
                    break
            placed.append((ex, ey))
            pygame.draw.circle(screen, (40, 10, 50), (int(ex), int(ey)), 6)
            pygame.draw.circle(screen, stroke, (int(ex), int(ey)), 5, 2)
            tip = (ex + dx * 12, ey + dy * 12)
            base = (ex + dx * 7, ey + dy * 7)
            left = (base[0] - dy * 5, base[1] + dx * 5)
            right = (base[0] + dy * 5, base[1] - dx * 5)
            pygame.draw.polygon(screen, stroke, [tip, left, right])
            _tag(label, (ex, ey), stroke, inward=(dx, dy))
            first_marker = first_marker or (int(ex), int(ey), dx, dy)
        # Badge: the vertex of an angle, else the middle of the visible part of the line.
        vertex_pt = scr[vertex] if vertex is not None and vertex < n else None
        if vertex_pt is not None and win.collidepoint(vertex_pt):
            return vertex_pt
        total = sum(float(np.hypot(b[0] - a[0], b[1] - a[1])) for a, b in pieces)
        if pieces and total > 0.0:
            remaining = total / 2.0
            for a, b in pieces:
                seg = float(np.hypot(b[0] - a[0], b[1] - a[1]))
                if remaining <= seg:
                    t = remaining / seg if seg > 0.0 else 0.0
                    return int(a[0] + t * (b[0] - a[0])), int(a[1] + t * (b[1] - a[1]))
                remaining -= seg
        for pt in scr:
            if pt is not None and win.collidepoint(pt):
                return pt
        if first_marker is None:
            return None
        # Nothing of the measure is on the image: put the badge into the image, clear of the tags.
        mx, my, mdx, mdy = first_marker
        if abs(mdx) >= abs(mdy):
            return (mx - 300 if mdx > 0 else mx + 80), my
        return mx - 100, (my - 70 if mdy > 0 else my + 70)

    color_done = (255, 0, 255)
    color_draft = (255, 180, 0)
    color_level = (0, 255, 80)
    color_guide = (0, 200, 255)
    # Point-only types: their clicks are not a path to join with a line.
    point_only = {"spin", "plane_point", "height_line"}

    if show_results and frame is not None:
        for z_m, uv in session.height_line_guides(int(frame)):
            p0, p1 = _to_screen(uv[0, 0], uv[0, 1]), _to_screen(uv[1, 0], uv[1, 1])
            pygame.draw.line(screen, color_guide, p0, p1, 2)
            _badge(f"{result_type_label('height', lang)} {z_m:.2f} m", p1, border=color_guide)

    def _result_label(idx: int, r: dict, rtype: str) -> str:
        # ``value_txt`` is "<value> <unit>"; velocity / acceleration follow ``speed_unit``.
        value_txt = badge_value_text(r.get("unit", ""), r.get("value", "?"), speed_unit=speed_unit)
        axis = str(r.get("axis") or "").strip()
        name = result_type_label(rtype, lang)
        if rtype == "level" and axis:
            return f"#{idx} · {name} · {axis} · {value_txt}"
        return f"#{idx} · {name} · {value_txt}"

    if show_results:
        for idx, r in enumerate(session.results, start=1):
            pixels = r.get("pixels") or []
            if not pixels:
                continue
            rtype = str(r.get("type", "") or "measure")
            anchored = _result_anchored_uv(session, r, int(frame)) if frame is not None else None
            if anchored is not None:
                ids = r.get("point_ids") or []
                if len(ids) != len(anchored):
                    ids = list(range(1, len(anchored) + 1))
                badge_at = _draw_anchored(
                    anchored,
                    r.get("frames") or [],
                    ids,
                    color_done,
                    width=2 if rtype == "area" else 3,
                    closed=rtype == "area",
                    result_style=True,
                    vertex=1 if rtype == "angle" and len(anchored) == 3 else None,
                )
                if badge_at is not None:
                    _badge(_result_label(idx, r, rtype), badge_at, border=color_done, bounds=view)
                continue
            screen_pts = [_to_screen(px, py) for px, py in pixels]
            stroke = color_level if rtype == "level" else color_done
            if rtype == "level" and screen_pts:
                _draw_level_crosshair(screen_pts[0][0], screen_pts[0][1], color_level)
            if rtype == "area" and len(screen_pts) >= 3:
                pygame.draw.polygon(screen, stroke, screen_pts, 2)
            elif len(screen_pts) >= 2 and rtype not in point_only:
                pygame.draw.lines(screen, stroke, False, screen_pts, 3)
            for sx, sy in screen_pts:
                pygame.draw.circle(screen, (40, 10, 50), (sx, sy), 6)
                pygame.draw.circle(screen, stroke, (sx, sy), 5, 2)
            # Label near the geometric mid / vertex.
            if rtype == "angle" and len(screen_pts) >= 3:
                lx, ly = screen_pts[1] if len(screen_pts) == 3 else screen_pts[0]
            elif screen_pts:
                lx = sum(p[0] for p in screen_pts) // len(screen_pts)
                ly = sum(p[1] for p in screen_pts) // len(screen_pts)
            else:
                continue
            _badge(_result_label(idx, r, rtype), (lx, ly), border=stroke)

    # In-progress draft for the active live mode.
    draft_anchored = (
        _draft_anchored_uv(session, int(frame))
        if frame is not None and session.draft_points
        else None
    )
    if draft_anchored is not None:
        _draw_anchored(
            draft_anchored,
            [p.frame for p in session.draft_points],
            list(range(1, len(draft_anchored) + 1)),
            color_draft,
            width=2,
            closed=session.active_mode == "area" and len(draft_anchored) >= 3,
            result_style=False,
        )
    elif session.draft_points:
        draft_pts = [_to_screen(p.x, p.y) for p in session.draft_points]
        if session.active_mode == "level" and draft_pts:
            _draw_level_crosshair(draft_pts[0][0], draft_pts[0][1], color_level)
            draft_color = color_level
        else:
            draft_color = color_draft
        if len(draft_pts) >= 2:
            closed = session.active_mode == "area" and len(draft_pts) >= 3
            if session.active_mode == "spin":
                pass  # marks of the same spot: no connecting line
            elif session.active_mode == "level":
                # Preview snapped tape toward the second click.
                o = session.draft_points[0]
                e = session.draft_points[1]
                sx, sy, _ = snap_level_endpoint(o.x, o.y, e.x, e.y)
                snapped = [_to_screen(o.x, o.y), _to_screen(sx, sy)]
                pygame.draw.lines(screen, draft_color, False, snapped, 2)
            else:
                pygame.draw.lines(screen, draft_color, closed, draft_pts, 2)
        for i, (sx, sy) in enumerate(draft_pts):
            pygame.draw.circle(screen, draft_color, (sx, sy), 5, 2)
            screen.blit(font.render(str(i + 1), True, draft_color), (sx + 6, sy - 14))

    # Mode banner (only while measuring / drafting).
    if session.active_mode is not None or session.draft_points:
        banner_txt = session.live_mode_status()
        banner = font.render(banner_txt, True, (0, 0, 0))
        pad = 6
        box = pygame.Surface((banner.get_width() + 2 * pad, banner.get_height() + 2 * pad))
        box.fill((255, 180, 0) if session.active_mode else (200, 200, 200))
        box.blit(banner, (pad, pad))
        screen.blit(box, (10, screen.get_height() - box.get_height() - 10))


def draw_calibration_overlay(
    screen,
    draft: CalibrationDraft | Ref3dCalibrationDraft,
    zoom_level,
    crop_x,
    crop_y,
    font,
    pad_x=0,
    pad_y=0,
    cursor_pos: tuple[int, int] | None = None,
) -> None:
    """Draw calibration points, dimension edges, cursor preview, and guidance."""
    import pygame

    color = (0, 255, 255)  # Cyan: distinct from magenta measure points.
    text_color = (235, 255, 255)
    panel_bg = (12, 35, 42)
    screen_pts = []
    points = draft.pixel_points if isinstance(draft, Ref3dCalibrationDraft) else draft.points
    for px, py in points:
        screen_pts.append(
            (int((px * zoom_level) - crop_x + pad_x), int((py * zoom_level) - crop_y + pad_y))
        )

    def _badge(text: str, center: tuple[int, int]) -> None:
        rendered = font.render(text, True, text_color)
        box = pygame.Surface((rendered.get_width() + 8, rendered.get_height() + 4), pygame.SRCALPHA)
        box.fill((*panel_bg, 220))
        box.blit(rendered, (4, 2))
        rect = box.get_rect(center=center)
        rect.clamp_ip(screen.get_rect())
        screen.blit(box, rect)

    if isinstance(draft, CalibrationDraft):
        # Draw committed edges and identify the real-world dimension each one represents.
        for start_i, end_i, meaning in draft.edge_semantics:
            if start_i >= len(screen_pts) or end_i >= len(screen_pts):
                continue
            # The final plane edge (point 4 back to point 1) exists only after completion.
            if draft.mode == "plane" and start_i == 3 and not draft.is_complete:
                continue
            start = screen_pts[start_i]
            end = screen_pts[end_i]
            pygame.draw.line(screen, color, start, end, 3)
            midpoint = ((start[0] + end[0]) // 2, (start[1] + end[1]) // 2)
            _badge(meaning, midpoint)

        # Preview the next edge before the next point is committed.
        if cursor_pos is not None and not draft.is_complete:
            if screen_pts:
                pygame.draw.line(screen, (120, 220, 220), screen_pts[-1], cursor_pos, 1)
            pygame.draw.circle(screen, (120, 220, 220), cursor_pos, 5, 1)
            next_i = len(screen_pts)
            _badge(
                f"{next_i + 1} {draft.point_roles[next_i]}",
                (cursor_pos[0] + 42, cursor_pos[1] - 14),
            )
    elif len(screen_pts) >= 2:
        pygame.draw.lines(screen, color, False, screen_pts, 2)

    for i, (sx, sy) in enumerate(screen_pts):
        pygame.draw.circle(screen, panel_bg, (sx, sy), 8)
        pygame.draw.circle(screen, color, (sx, sy), 7, 3)
        if isinstance(draft, Ref3dCalibrationDraft) and i < len(draft.kept_labels):
            label = f"p{draft.kept_labels[i]}"
        elif isinstance(draft, CalibrationDraft):
            label = f"{i + 1} {draft.point_roles[i]}"
        else:
            label = f"C{i + 1}"
        label_x = sx + max(30, font.size(label)[0] // 2 + 10)
        _badge(label, (label_x, sy - 16))

    if isinstance(draft, Ref3dCalibrationDraft):
        draw_ref3d_scheme_panel(screen, draft, font)

    guide_lines = (
        draft.guide_lines()
        if isinstance(draft, CalibrationDraft)
        else (draft.instructions(), "Left click: add | Right click: undo | Middle click: pan")
    )
    rendered_lines = [font.render(line, True, text_color) for line in guide_lines]
    line_h = font.get_linesize()
    panel_w = max(line.get_width() for line in rendered_lines) + 20
    panel_h = len(rendered_lines) * line_h + 16
    panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
    panel.fill((*panel_bg, 225))
    pygame.draw.rect(panel, color, panel.get_rect(), 2)
    for i, rendered in enumerate(rendered_lines):
        panel.blit(rendered, (10, 8 + i * line_h))
    screen.blit(panel, (10, 10))


def draw_ref3d_scheme_panel(
    screen, draft: Ref3dCalibrationDraft, font, *, margin: int = 12
) -> None:
    """Draw a small orthographic scheme of the REF3D points (kept plane axes)."""
    import pygame

    keep = PLANE_KEEP_AXES[draft.drop_axis]
    axis_i = {"x": 1, "y": 2, "z": 3}  # offset into (label,x,y,z)
    pts = []
    for label in draft.kept_labels:
        for p in draft.points_xyz:
            if p[0] == label:
                pts.append((label, float(p[axis_i[keep[0]]]), float(p[axis_i[keep[1]]])))
                break
    if not pts:
        return

    us = [p[1] for p in pts]
    vs = [p[2] for p in pts]
    u_min, u_max = min(us), max(us)
    v_min, v_max = min(vs), max(vs)
    span_u = max(u_max - u_min, 1e-9)
    span_v = max(v_max - v_min, 1e-9)

    panel_w, panel_h = 220, 180
    screen_w, screen_h = screen.get_size()
    ox = screen_w - panel_w - margin
    oy = margin
    panel = pygame.Surface((panel_w, panel_h))
    panel.fill((20, 20, 30))
    pygame.draw.rect(panel, (0, 255, 255), panel.get_rect(), 1)
    title = font.render(f"REF3D scheme ({''.join(a.upper() for a in keep)})", True, (0, 255, 255))
    panel.blit(title, (8, 6))

    plot_x0, plot_y0 = 24, 28
    plot_w, plot_h = panel_w - 40, panel_h - 48
    next_label = draft.next_label
    for label, u, v in pts:
        sx = plot_x0 + int((u - u_min) / span_u * plot_w)
        # Screen y grows down; keep world +v upward on the panel.
        sy = plot_y0 + plot_h - int((v - v_min) / span_v * plot_h)
        color = (255, 255, 0) if label == next_label else (180, 220, 255)
        pygame.draw.circle(panel, color, (sx, sy), 5 if label == next_label else 3)
        panel.blit(font.render(str(label), True, color), (sx + 6, sy - 8))
    screen.blit(panel, (ox, oy))


def finish_calibration_draft(
    draft: CalibrationDraft, ask_text
) -> tuple[QuickMeasureCalibration | None, str]:
    """Ask the user for the real measurement(s) and build the calibration.

    ``ask_text(prompt, default) -> str | None`` is injected by the caller
    (`getpixelvideo.py` passes its pygame ``show_input_dialog``), so this
    flow stays testable without a display. Returning ``None`` from
    ``ask_text`` cancels.
    """
    if not draft.is_complete:
        return None, (
            f"Calibration needs {draft.remaining} more click(s) before entering measurements."
        )
    values: list[float] = []
    for name in draft.required_measures:
        if draft.mode == "line":
            prompt = f"Real LENGTH of segment 1 START -> 2 END (in {draft.unit_label})"
        elif name == "width":
            prompt = (
                f"Real WIDTH of edges 1-2 and 4-3 (in {draft.unit_label})\n"
                "These are the edges marked WIDTH on the image"
            )
        else:
            prompt = (
                f"Real HEIGHT of edges 2-3 and 1-4 (in {draft.unit_label})\n"
                "These are the edges marked HEIGHT on the image"
            )
        answer = ask_text(prompt, "")
        if answer is None or not str(answer).strip():
            return None, "Calibration cancelled."
        try:
            values.append(float(str(answer).strip().replace(",", ".")))
        except ValueError:
            return None, f"Invalid {name}: {answer!r} is not a number."
    try:
        calib = draft.build(values)
    except QuickMeasureError as exc:
        return None, f"Calibration error: {exc}"
    return calib, calib.describe()


def finish_ref3d_calibration_draft(
    draft: Ref3dCalibrationDraft,
) -> tuple[QuickMeasureCalibration | None, str]:
    """Solve DLT2D once every guided REF3D image click is collected."""
    if not draft.is_complete:
        return None, draft.instructions()
    try:
        calib = draft.build()
    except QuickMeasureError as exc:
        return None, f"Calibration error: {exc}"
    return calib, calib.describe()


def _ask_drop_axis_via_dialog(parent=None) -> str | None:
    """Ask which world axis to drop for planar DLT2D. Returns ``x``/``y``/``z`` or None."""
    import tkinter as tk
    from tkinter import simpledialog

    root = parent
    owns_root = False
    if root is None:
        root = tk.Tk()
        root.withdraw()
        owns_root = True
    try:
        answer = simpledialog.askstring(
            "Quick Measure — REF3D plane",
            "Drop which world axis for rec2d / DLT2D?\n"
            "  z = keep XY (floor / top-down)\n"
            "  y = keep XZ\n"
            "  x = keep YZ\n"
            "Default: z",
            initialvalue="z",
            parent=root,
        )
    finally:
        if owns_root:
            root.destroy()
    if answer is None:
        return None
    axis = str(answer).strip().lower()
    if axis not in PLANE_DROP_AXES:
        return None
    return axis


FRAMES_CAMERA_SOURCES_APPROX = "approximate"


def frames_cameras_csv_for(path: str | os.PathLike) -> str:
    """The ``<stem>_frames_cameras.csv`` that sits next to ``<stem>_frames.dlt3d`` / ``.dlt2d``."""
    base, _ext = os.path.splitext(os.fspath(path))
    return base + "_cameras.csv"


def read_frame_sources(path: str | os.PathLike) -> dict[int, str]:
    """``{frame: source}`` from the cameras csv next to a per-frame calibration file.

    ``source`` is ``dlt3d`` | ``solved`` | ``tracked`` | ``approximate``. A missing or unreadable
    csv gives ``{}`` (the calibration still works; only the approximate-frame warning is lost).
    """
    csv_path = frames_cameras_csv_for(path)
    try:
        df = pd.read_csv(csv_path)
        return {int(f): str(s).strip() for f, s in zip(df["frame"], df["source"], strict=True)}
    except (OSError, ValueError, KeyError, pd.errors.ParserError):
        return {}


def approximate_frame_warning(source: str | None, lang: str = "en") -> str:
    """Short HUD warning for a frame whose camera is ``approximate`` (empty for any other)."""
    if source != FRAMES_CAMERA_SOURCES_APPROX:
        return ""
    if str(lang).lower().startswith("pt"):
        return "Camera APROXIMADA neste quadro (copiada de outro): meça com cautela"
    return "APPROXIMATE camera on this frame (copied from another): measure with care"


def _kick_work_dir(path: str, stem: str) -> Path | None:
    """The ``work/<stem>`` folder of a ``kick_analysis_*`` run that holds ``path``, or None."""
    for parent in Path(path).resolve().parents:
        if parent.name == stem and parent.parent.name == "work":
            return parent
        cand = parent / "work" / stem
        if cand.is_dir():
            return cand
    return None


def _sparse_frames_substitute(path: str, *, is_3d: bool, total_frames: int | None) -> str | None:
    """Per-frame file to load instead of a sparse FreeKiki ``<stem>.dlt3d`` / ``.dlt2d``.

    The FreeKiki detect run writes one row per video frame but only the frames it calibrated
    hold numbers; the others are NaN, so a camera3d / per-frame DLT2D built from it answers
    ``(nan, nan)`` there. Returns ``None`` when the file has no NaN row (or cannot be read here:
    the normal loader then reports it). Otherwise returns the ``<stem>_frames.dlt3d`` /
    ``.dlt2d`` of the same kick folder (``kick_measure.find_frame_calibration``) when it has a
    finite camera on every frame, after printing one line; else raises ``QuickMeasureError``.
    """
    try:
        df = pd.read_csv(path)
    except (OSError, ValueError, pd.errors.ParserError):
        return None
    ncols = 12 if is_3d else 9
    if df.shape[1] != ncols or len(df) < 2:
        return None
    try:
        params = df.iloc[:, 1:].to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError):
        return None  # not numbers: the normal loader reports it
    bad = ~np.isfinite(params).all(axis=1)
    n_bad = int(bad.sum())
    if n_bad == 0:
        return None
    n_rows = len(df)
    n_expected = int(total_frames) if total_frames is not None else n_rows
    frame_ids = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy()
    first = [int(f) if np.isfinite(f) else int(i) for i, f in enumerate(frame_ids) if bad[i]][:5]
    name = os.path.basename(path)
    stem = Path(path).stem
    work = _kick_work_dir(path, stem)
    kick_dir = work.parent.parent if work is not None else None
    km = _kick_measure()
    found = km.find_frame_calibration(work, stem) if work is not None else None
    if found is not None and not is_3d:
        found = found.with_suffix(".dlt2d")
    if found is not None and found.is_file() and found.resolve() != Path(path).resolve():
        try:
            good = pd.read_csv(found)
            ok = (
                len(good) == n_expected
                and good.shape[1] == ncols
                and bool(np.isfinite(good.iloc[:, 1:].to_numpy(dtype=float)).all())
            )
        except (OSError, ValueError, pd.errors.ParserError):
            ok = False
        if ok:
            print(
                f">> vaila/quickmeasure: {name} has no camera on {n_bad} of {n_rows} frames "
                f"(sparse FreeKiki file); loaded the per-frame calibration {found} instead"
            )
            return str(found)
    where = str(kick_dir) if kick_dir is not None else "<kick folder>"
    raise QuickMeasureError(
        f"{name} has no camera on {n_bad} of {n_rows} frames (first: "
        f"{', '.join(str(f) for f in first)}): it is the sparse FreeKiki file. A per-frame "
        "calibration needs a camera on every frame and no complete *_frames."
        f"{'dlt3d' if is_3d else 'dlt2d'} was found in this kick folder. Make one with "
        f"`uv run --no-sync vaila/freekiki.py kick-cameras {where}` (or the FreeKiki button "
        "'Calibration per frame'), or open the video with --kick-run so every frame gets its "
        "camera."
    )


def _fixed_camera_calibration(
    df: pd.DataFrame, path: str, total_frames: int | None, unit_label: str
) -> QuickMeasureCalibration:
    """``camera3d`` of a fixed camera: the one DLT3D row (``frame,L1..L11``) for every frame.

    The world axes are the ones of the file (the reference points of its DLT3D): keys ``1``-``6``
    give the ``(x, y)`` of the plane ``z = 0`` of that frame of reference, and the modes 7, 8 and
    ``.`` cut rays with vertical planes of the same frame of reference.
    """
    row = df.iloc[0, 1:].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(row).all():
        raise QuickMeasureError("DLT3D parameters must be finite (no NaN or infinity).")
    P = np.array([row[0:4], row[4:8], [row[8], row[9], row[10], 1.0]])
    n = int(total_frames) if total_frames else 1
    km = _kick_measure()
    track = km.CameraTrack.from_matrices(dict.fromkeys(range(n), P), n_frames=n)
    return QuickMeasureCalibration.from_camera_track(track, unit_label=unit_label, source=path)


def load_frames_calibration(
    path: str | os.PathLike,
    *,
    total_frames: int | None = None,
    unit_label: str = "m",
) -> QuickMeasureCalibration | list[QuickMeasureCalibration]:
    """Load a per-frame calibration file written next to the SAM 3 outputs.

    * ``<stem>_frames.dlt3d`` (``frame,L1..L11``, one row per video frame) becomes ONE
      ``camera3d`` calibration (``from_camera_track``): every click uses the camera of its own
      frame (ground point and heights, in metres of the FreeKiki pitch). A ``.dlt3d`` with a
      single row is a fixed camera: the same camera for every frame (``_fixed_camera_calibration``).
    * ``<stem>_frames.dlt2d`` (``frame,L1..L8``) becomes the list of per-frame DLT2D
      calibrations (``from_dlt2d_sequence``); install them with ``set_calibration(c, frame=i)``.
      One row is a fixed camera (a list of one calibration).

    ``total_frames`` makes a ``.dlt3d`` with a different number of rows than the video an error
    (a camera per frame is the whole point: a short file would silently reuse the wrong camera).
    """
    path = os.fspath(path)
    lower = path.lower()
    is_3d = lower.endswith(".dlt3d")  # else .dlt2d, or any CSV with frame + 8 coefficients
    substitute = _sparse_frames_substitute(path, is_3d=is_3d, total_frames=total_frames)
    if substitute is not None:
        return load_frames_calibration(substitute, total_frames=total_frames, unit_label=unit_label)
    if not is_3d:
        return QuickMeasureCalibration.from_dlt2d_sequence(
            path, total_frames=total_frames, unit_label=unit_label
        )
    try:
        df = pd.read_csv(path)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        raise QuickMeasureError(f"Cannot load DLT3D file: {exc}") from exc
    if df.empty or df.shape[1] != 12:
        raise QuickMeasureError(
            "A per-frame DLT3D has a frame column and 11 parameters (frame,L1..L11)."
        )
    if len(df) == 1:
        return _fixed_camera_calibration(df, path, total_frames, unit_label)
    if total_frames is not None and len(df) != int(total_frames):
        raise QuickMeasureError(
            f"DLT3D has {len(df)} rows; the video has {total_frames} frames. Use one row (a fixed "
            "camera) or exactly one row per video frame (the *_frames.dlt3d written next to the "
            "SAM 3 outputs, not the sparse FreeKiki .dlt3d)."
        )
    reader = getattr(_kick_measure(), "read_frame_calibration", None)
    if reader is None:
        raise QuickMeasureError("This vailá build cannot read per-frame DLT3D files.")
    try:
        track = reader(path)
    except (OSError, ValueError, KeyError) as exc:
        raise QuickMeasureError(f"Cannot load DLT3D file: {exc}") from exc
    return QuickMeasureCalibration.from_camera_track(track, unit_label=unit_label, source=path)


def _ask_calibration_via_dialog(
    video_path: str | None = None,
    *,
    total_frames: int | None = None,
) -> tuple[QuickMeasureCalibration | list[QuickMeasureCalibration] | None, str]:
    """Tkinter file-picker flow for DLT2D / REF2D / REF3D calibration."""
    import tkinter as tk
    from tkinter import filedialog, messagebox

    root = tk.Tk()
    root.withdraw()
    try:
        choice = messagebox.askyesnocancel(
            "Quick Measure — Calibration",
            "Yes: load an existing .dlt2d file or a per-frame *_frames.dlt3d.\n"
            "No: load pixel CSV + reference (.ref2d or .ref3d).\n"
            "Cancel: abort.",
        )
        if choice is None:
            return None, "Calibration cancelled."
        if choice:
            dlt2d_file = filedialog.askopenfilename(
                title="Select .dlt2d or per-frame *_frames.dlt3d file",
                filetypes=[
                    ("DLT2D / per-frame DLT3D", "*.dlt2d *.dlt3d"),
                    ("DLT2D files", "*.dlt2d"),
                    ("DLT3D frames files", "*.dlt3d"),
                    ("CSV files", "*.csv"),
                ],
            )
            if not dlt2d_file:
                return None, "Calibration cancelled."
            loaded = load_frames_calibration(dlt2d_file, total_frames=total_frames)
            first = loaded if not isinstance(loaded, list) else loaded[0]
            swapped = ""
            if os.path.abspath(first.source) != os.path.abspath(dlt2d_file):
                # sparse FreeKiki file replaced by its per-frame calibration (see load_frames_calibration)
                swapped = (
                    f" (the file you chose has no camera on some frames; "
                    f"used {os.path.basename(first.source)} instead)"
                )
            if not isinstance(loaded, list):
                return loaded, f"Per-frame DLT3D loaded: {os.path.basename(first.source)}{swapped}"
            calibrations = loaded
            if len(calibrations) > 1:
                return (
                    calibrations,
                    f"Loaded {len(calibrations)} frame calibrations (row order){swapped}.",
                )
            return calibrations[0], f"Calibration loaded: {os.path.basename(first.source)}{swapped}"

        pixel_file = filedialog.askopenfilename(
            title="Select PIXEL calibration CSV (getpixelvideo markers)",
            filetypes=[("CSV files", "*.csv")],
        )
        if not pixel_file:
            return None, "Calibration cancelled."
        ref_file = filedialog.askopenfilename(
            title="Select REF2D or REF3D real-world coordinates",
            filetypes=[
                ("REF3D / REF2D", "*.ref3d *.ref2d"),
                ("REF3D files", "*.ref3d"),
                ("REF2D files", "*.ref2d"),
                ("CSV files", "*.csv"),
            ],
        )
        if not ref_file:
            return None, "Calibration cancelled."

        lower = ref_file.lower()
        if lower.endswith(".ref3d"):
            drop = _ask_drop_axis_via_dialog(parent=root)
            if drop is None:
                return None, "Calibration cancelled."
            calib = QuickMeasureCalibration.from_ref3d_and_pixel_csv(
                ref_file, pixel_file, drop_axis=drop, unit_label="m"
            )
            return calib, calib.describe()

        calib = QuickMeasureCalibration.from_calibration_points(pixel_file, ref_file)
        return calib, f"Calibration computed from: {os.path.basename(pixel_file)}"
    except QuickMeasureError as e:
        messagebox.showerror("Quick Measure — Calibration error", str(e))
        return None, f"Calibration error: {e}"
    finally:
        root.destroy()


def ask_ref3d_calibration_files(
    video_path: str | None = None,
    unit_label: str = "m",
) -> tuple[QuickMeasureCalibration | Ref3dCalibrationDraft | None, str]:
    """Pick a ``.ref3d``, choose drop axis, then load pixel CSV or return a guide draft.

    Returns either a ready ``QuickMeasureCalibration`` (CSV found/chosen) or a
    ``Ref3dCalibrationDraft`` the host must fill by guided clicks.
    """
    import tkinter as tk
    from tkinter import filedialog, messagebox

    root = tk.Tk()
    root.withdraw()
    try:
        ref_file = filedialog.askopenfilename(
            title="Select REF3D file (mode1 / mode2 / mode3)",
            filetypes=[("REF3D files", "*.ref3d"), ("CSV files", "*.csv"), ("All", "*.*")],
        )
        if not ref_file:
            return None, "REF3D calibration cancelled."
        drop = _ask_drop_axis_via_dialog(parent=root)
        if drop is None:
            return None, "REF3D calibration cancelled."

        suggested = suggest_pixel_csv_for_ref3d(ref_file, video_path)
        use_csv = messagebox.askyesno(
            "Quick Measure — pixel coordinates",
            "Load a getpixelvideo pixel CSV for these REF3D points?\n\n"
            f"Suggested: {os.path.basename(suggested) if suggested else '(none found)'}\n\n"
            "Yes: pick / confirm the CSV and solve DLT2D now.\n"
            "No: guide — click each REF3D point on the video (scheme shown).",
        )
        if use_csv:
            initial = suggested or ""
            pixel_file = filedialog.askopenfilename(
                title="Select PIXEL calibration CSV",
                initialdir=os.path.dirname(initial) if initial else None,
                initialfile=os.path.basename(initial) if initial else None,
                filetypes=[("CSV files", "*.csv")],
            )
            if not pixel_file:
                return None, "REF3D calibration cancelled."
            calib = QuickMeasureCalibration.from_ref3d_and_pixel_csv(
                ref_file, pixel_file, drop_axis=drop, unit_label=unit_label
            )
            return calib, calib.describe()

        draft = Ref3dCalibrationDraft.from_ref3d_file(
            ref_file, drop_axis=drop, unit_label=unit_label
        )
        return draft, draft.instructions()
    except QuickMeasureError as e:
        messagebox.showerror("Quick Measure — REF3D error", str(e))
        return None, f"Calibration error: {e}"
    finally:
        root.destroy()


def show_quickmeasure_menu(
    screen,
    session: QuickMeasureSession,
    window_width,
    window_height,
    save_dir: str | None = None,
    save_stem: str = "quickmeasure",
) -> str:
    """Blocking modal submenu (own pygame event loop, mirrors
    `show_help_dialog`'s pattern so it never touches the host file's main
    loop state machine). Returns a one-line status message for the caller to
    show via its existing `save_message_text` mechanism.
    """
    import pygame

    font = pygame.font.Font(None, 26)
    small_font = pygame.font.Font(None, 20)

    n = len(session.points)
    if session.has_any_calibration():
        calib_bits = []
        for frame_key, calib in session.iter_calibrations():
            scope = "default" if frame_key is None else f"f{frame_key}"
            calib_bits.append(f"{scope}:{calib.kind}")
        calib_line = ", ".join(calib_bits)
    else:
        calib_line = "no calibration — values are in pixels"
    lines = [
        "MEASURE — save / classify",
        "",
        f"Points: {n}   Results: {len(session.results)}   Unit: {session.unit_label}",
        f"Live mode: {session.active_mode or '(press 1-0 , . on video)'}   FPS: {session.fps}",
        f"Calibration: {calib_line}",
        "",
        "On the VIDEO (MEASURE / Q):",
        "  1 distance  2 area  3 angle  4 velocity  5 accel  6 level",
        "  7 height  8 line-plane (s,z)  9 event  0 spin  , arc  . height-line",
        "  (7, 8, . need a camera3d calibration; 9, 0 need FPS)",
        "  Enter closes area; Clear/Backspace wipe feedback; Ctrl+Z/Y undo/redo",
        "",
        "In this menu:",
        "1-5: classify current free points (legacy)",
        "S: Save points / calibration / results CSV",
        "X: Clear all points (+ draft + results)",
        "",
        "Use CALIB (Shift+Q) to build or load calibrations.",
        "Esc: Close menu",
    ]

    overlay = pygame.Surface((window_width, window_height))
    result_message: str | None = None
    waiting = True
    while waiting:
        overlay.fill((0, 0, 0))
        for i, line in enumerate(lines):
            f = font if i == 0 else small_font
            color = (255, 255, 0) if i == 0 else (255, 255, 255)
            overlay.blit(f.render(line, True, color), (20, 20 + i * 26))
        if result_message:
            overlay.blit(
                small_font.render(result_message, True, (0, 255, 0)),
                (20, 20 + len(lines) * 26 + 10),
            )
        overlay.set_alpha(235)
        screen.blit(overlay, (0, 0))
        pygame.display.flip()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                waiting = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    waiting = False
                elif event.key in (pygame.K_1, pygame.K_KP1):
                    try:
                        result_message = format_result(session.measure("distance"))
                    except QuickMeasureError as e:
                        result_message = f"Error: {e}"
                elif event.key in (pygame.K_2, pygame.K_KP2):
                    try:
                        result_message = format_result(session.measure("area"))
                    except QuickMeasureError as e:
                        result_message = f"Error: {e}"
                elif event.key in (pygame.K_3, pygame.K_KP3):
                    try:
                        result_message = format_result(session.measure("angle"))
                    except QuickMeasureError as e:
                        result_message = f"Error: {e}"
                elif event.key in (pygame.K_4, pygame.K_KP4):
                    try:
                        result_message = format_result(session.measure("velocity"))
                    except QuickMeasureError as e:
                        result_message = f"Error: {e}"
                elif event.key in (pygame.K_5, pygame.K_KP5):
                    try:
                        result_message = format_result(session.measure("acceleration"))
                    except QuickMeasureError as e:
                        result_message = f"Error: {e}"
                elif event.key == pygame.K_c:
                    result_message = "Use CALIB (Shift+Q) to load or build calibrations."
                elif event.key == pygame.K_r:
                    result_message = "Use CALIB (Shift+Q) for REF3D / plane / line calibration."
                elif event.key == pygame.K_s:
                    try:
                        paths = session.save_session(save_dir or os.getcwd(), save_stem)
                        result_message = f"Saved: {os.path.basename(paths['dir'])}"
                        print(f">> vaila/quickmeasure: saved CSVs in {paths['dir']}")
                        for role, path in paths.items():
                            if role != "dir":
                                print(f">> vaila/quickmeasure:   {role}: {path}")
                        print(
                            ">> vaila/quickmeasure: Equivalent CLI\n"
                            f"uv run python -m vaila.quickmeasure "
                            f"--points-csv {paths['points']} --measure distance"
                        )
                    except QuickMeasureError as e:
                        result_message = f"Error: {e}"
                elif event.key == pygame.K_x:
                    result_message = session.clear_measure_feedback()

    return result_message or "Measure menu closed (no measurement taken)."


if __name__ == "__main__":
    raise SystemExit(main())
