"""
===============================================================================
cmj_calibration.py
===============================================================================
Author: Prof. Paulo R. P. Santiago
Email: paulosantiago@usp.br
GitHub: https://github.com/vaila-multimodaltoolbox/vaila
Creation Date: 01 December 2026
Update Date: 01 December 2026
Version: 0.4.19
Python Version: 3.12

Description:
------------
Vertical-reference calibration for countermovement-jump (CMJ) videos recorded by a
fixed camera. A short calibration video shows a striped range pole held vertically
at the jump spot. The user picks one frame, clicks two or more marks on the pole and
types the real distance (metres) between them. The metres-per-pixel scale found this
way is applied to every jump video of the same camera: the jump videos are cropped to
the same geometry as the calibration video (``CropInfo.ffmpeg_filter()``) before the
pose estimation, so the analysis happens in calibration-video pixel coordinates.

What is in this module:
-----------------------
- ``fit_vertical_scale``: metres per pixel from 2 marks (euclidean length, so a
  slanted pole is handled) or from >= 3 marks (principal axis + robust line fit, bad
  marks are rejected) with the residual in mm and the pole angle.
- ``CropInfo``: the crop rectangle of a video inside the full frame, with the mapping
  between calibration pixels and full-frame pixels and the matching ffmpeg filter.
  It is read from ``<stem>_metadata.json`` or from the ``_crop_X_Y_W_H_Sx`` file name.
- ``VerticalCalibration``: the result, saved/loaded as the TOML
  ``vaila_cmj_calibration.toml`` (table ``[vertical_reference]``).
- ``run_calibration_gui``: Tkinter window (frame slider, wheel zoom, pan, numbered
  marks, undo) and a non-interactive command line.

Coordinate convention: the image plane is continuous, pixel ``i`` covers
``[i, i + 1)``; marks are float pixel positions with y growing downward. Metric
coordinates (``pixels_to_metric``) have y growing UP.

Usage:
------
    # GUI
    uv run --no-sync python -m vaila.cmj_calibration -i calib_cmj_bastao_crop_687_3_637_1072_1x.mp4

    # Non-interactive: two marks and the real distance between them
    uv run --no-sync python -m vaila.cmj_calibration -i calib.mp4 \
        --points "320.5,1010;322,160" --distance 1,0 -o vaila_cmj_calibration.toml

    # Non-interactive: several marks with the height of each above P1 (P1 = 0)
    uv run --no-sync python -m vaila.cmj_calibration -i calib.mp4 \
        --points "320,1010;321,760;322,510;323,260" --heights "0,0.25,0.5,0.75" --frame 20

    # Print a saved calibration
    uv run --no-sync python -m vaila.cmj_calibration --show vaila_cmj_calibration.toml

License:
--------
This program is free software: you can redistribute it and/or modify it under the
terms of the GNU Affero General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later version.
===============================================================================
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import re
import sys
import tomllib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

CALIB_TOML_NAME = "vaila_cmj_calibration.toml"

_CROP_NAME_RE = re.compile(r"_crop_(\d+)_(\d+)_(\d+)_(\d+)_(\d+(?:\.\d+)?)x")

MIN_PIXEL_SPAN = 20.0
MIN_HEIGHT_SPAN_M = 0.05
ANGLE_WARN_DEG = 5.0
RESIDUAL_WARN_MM = 5.0


# ----------------------------------------------------------------------------
# Small parsing helpers
# ----------------------------------------------------------------------------
def _parse_locale_float(text: str) -> float:
    """Parse "1,0" or "1.0" (comma or dot decimal) into a finite float."""
    if text is None:
        raise ValueError("empty value")
    s = str(text).strip().replace(" ", "")
    if not s:
        raise ValueError("empty value")
    if "," in s and "." in s:
        raise ValueError(f"ambiguous number: {text!r}")
    value = float(s.replace(",", "."))
    if not math.isfinite(value):
        raise ValueError(f"not a finite number: {text!r}")
    return value


def default_toml_path(video_path: str | Path) -> Path:
    """Default place of the calibration TOML: next to the calibration video."""
    return Path(video_path).resolve().parent / CALIB_TOML_NAME


# ----------------------------------------------------------------------------
# Crop geometry
# ----------------------------------------------------------------------------
@dataclass
class CropInfo:
    """Crop rectangle (full-frame pixels) and size of the cropped, possibly resized video."""

    x: float
    y: float
    w: float
    h: float
    out_w: int
    out_h: int
    full_w: int | None = None
    full_h: int | None = None

    def calib_to_full(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """Cropped-video pixels -> full-frame pixels (scalars or arrays)."""
        xf = self.x + np.asarray(x, dtype=float) * (self.w / self.out_w)
        yf = self.y + np.asarray(y, dtype=float) * (self.h / self.out_h)
        return xf, yf

    def full_to_calib(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """Full-frame pixels -> cropped-video pixels (scalars or arrays)."""
        xc = (np.asarray(x, dtype=float) - self.x) * (self.out_w / self.w)
        yc = (np.asarray(y, dtype=float) - self.y) * (self.out_h / self.h)
        return xc, yc

    def ffmpeg_filter(self) -> str:
        """ffmpeg ``-vf`` filter that turns a full frame into the calibration geometry."""
        cw, ch = int(round(self.w)), int(round(self.h))
        flt = f"crop={cw}:{ch}:{int(round(self.x))}:{int(round(self.y))}"
        if int(self.out_w) != cw or int(self.out_h) != ch:
            flt += f",scale={int(self.out_w)}:{int(self.out_h)}"
        return flt

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "x": float(self.x),
            "y": float(self.y),
            "w": float(self.w),
            "h": float(self.h),
            "out_w": int(self.out_w),
            "out_h": int(self.out_h),
        }
        if self.full_w is not None:
            d["full_w"] = int(self.full_w)
        if self.full_h is not None:
            d["full_h"] = int(self.full_h)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CropInfo:
        try:
            return cls(
                x=float(d["x"]),
                y=float(d["y"]),
                w=float(d["w"]),
                h=float(d["h"]),
                out_w=int(d["out_w"]),
                out_h=int(d["out_h"]),
                full_w=int(d["full_w"]) if d.get("full_w") is not None else None,
                full_h=int(d["full_h"]) if d.get("full_h") is not None else None,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid crop table: {exc}") from exc


def parse_crop_from_name(name: str) -> tuple[int, int, int, int, float] | None:
    """Read ``(x, y, w, h, scale)`` from a ``..._crop_X_Y_W_H_Sx...`` file name."""
    m = _CROP_NAME_RE.search(str(name))
    if not m:
        return None
    x, y, w, h = (int(m.group(i)) for i in range(1, 5))
    return x, y, w, h, float(m.group(5))


def load_crop_metadata(json_path) -> CropInfo | None:
    """Read the crop of a ``*_metadata.json`` written by the vailá cut/resize tools."""
    try:
        with open(json_path, encoding="utf-8") as fh:
            meta = json.load(fh)
        crop = meta.get("crop")
        if not isinstance(crop, dict) or not meta.get("crop_applied", True):
            return None
        w = float(crop["width"])
        h = float(crop["height"])
        out_w = int(meta.get("output_width") or round(w))
        out_h = int(meta.get("output_height") or round(h))
        full_w = meta.get("original_width")
        full_h = meta.get("original_height")
        return CropInfo(
            x=float(crop["x"]),
            y=float(crop["y"]),
            w=w,
            h=h,
            out_w=out_w,
            out_h=out_h,
            full_w=int(full_w) if full_w else None,
            full_h=int(full_h) if full_h else None,
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def crop_info_for_video(video_path, video_w: int, video_h: int) -> CropInfo | None:
    """Crop geometry of ``video_path``: sidecar metadata JSON first, then the file name."""
    p = Path(video_path)
    candidates = [
        p.with_name(f"{p.stem}_metadata.json"),
        p.parent.parent / f"{p.stem}_metadata.json",
    ]
    for cand in candidates:
        if cand.is_file():
            info = load_crop_metadata(cand)
            if info is not None:
                if video_w > 0 and video_h > 0:
                    info.out_w, info.out_h = int(video_w), int(video_h)
                return info
    parsed = parse_crop_from_name(p.name)
    if parsed is None:
        return None
    x, y, w, h, _scale = parsed
    if w <= 0 or h <= 0:
        return None
    return CropInfo(
        x=float(x),
        y=float(y),
        w=float(w),
        h=float(h),
        out_w=int(video_w) if video_w > 0 else int(w),
        out_h=int(video_h) if video_h > 0 else int(h),
    )


# ----------------------------------------------------------------------------
# Scale from the marks on the pole
# ----------------------------------------------------------------------------
@dataclass
class VerticalFit:
    meters_per_pixel: float
    residual_mm: float | None
    rod_angle_deg: float
    inliers: list[bool]
    axis_unit: tuple[float, float]


def _orient_up(axis: np.ndarray, heights_dir: float = 0.0) -> np.ndarray:
    """Orient the unit vector so that it points up in the image (y decreasing)."""
    if abs(axis[1]) > 1e-9:
        return axis if axis[1] < 0 else -axis
    if heights_dir < 0:
        return -axis
    return axis


def _principal_axis(pts: np.ndarray) -> np.ndarray:
    centered = pts - pts.mean(axis=0)
    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
    axis = vt[0]
    return axis / np.linalg.norm(axis)


def _angle_deg(axis_up: np.ndarray) -> float:
    """Angle vs image vertical; positive when the top of the pole leans right."""
    return float(math.degrees(math.atan2(axis_up[0], -axis_up[1])))


def _robust_line(s: np.ndarray, h: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Fit ``h = a + b*s`` rejecting outliers; returns ``(a, b, inlier_mask)``."""
    n = len(s)
    slopes = [
        (h[j] - h[i]) / (s[j] - s[i])
        for i in range(n)
        for j in range(i + 1, n)
        if abs(s[j] - s[i]) > 1e-9
    ]
    if not slopes:
        raise ValueError("the marks do not spread along the pole")
    b0 = float(np.median(slopes))
    a0 = float(np.median(h - b0 * s))
    res = h - (a0 + b0 * s)
    mad = float(np.median(np.abs(res - np.median(res))))
    thr = max(3.0 * 1.4826 * mad, 0.001)
    inl = np.abs(res) <= thr
    if inl.sum() < 2 or np.ptp(s[inl]) < 1e-9:
        inl = np.ones(n, dtype=bool)
    b, a = np.polyfit(s[inl], h[inl], 1)
    return float(a), float(b), inl


def fit_vertical_scale(points_px, heights_m) -> VerticalFit:
    """Metres per pixel from marks on a vertical pole.

    ``points_px``: ``(x, y)`` pixel positions; ``heights_m``: height of each mark along
    the pole (any origin). Two marks give the euclidean scale; three or more give a
    principal-axis projection with a robust linear fit that rejects bad marks.
    """
    try:
        pts = np.asarray(points_px, dtype=float)
        hts = np.asarray(heights_m, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid marks: {exc}") from exc
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("points_px must be a list of (x, y) pairs")
    if hts.ndim != 1:
        raise ValueError("heights_m must be a flat list")
    n = len(pts)
    if n < 2:
        raise ValueError("at least 2 marks are needed")
    if len(hts) != n:
        raise ValueError(f"{n} marks but {len(hts)} heights")
    if not (np.all(np.isfinite(pts)) and np.all(np.isfinite(hts))):
        raise ValueError("marks and heights must be finite numbers")
    diffs = pts[:, None, :] - pts[None, :, :]
    pixel_span = float(np.sqrt((diffs**2).sum(axis=2)).max())
    if pixel_span < MIN_PIXEL_SPAN:
        raise ValueError(f"marks span only {pixel_span:.1f} px (minimum {MIN_PIXEL_SPAN:.0f} px)")
    height_span = float(np.ptp(hts))
    if height_span < MIN_HEIGHT_SPAN_M:
        raise ValueError(
            f"heights span only {height_span:.3f} m (minimum {MIN_HEIGHT_SPAN_M:.2f} m)"
        )

    if n == 2:
        dist = float(np.hypot(*(pts[1] - pts[0])))
        axis = (pts[1] - pts[0]) / dist
        if hts[1] < hts[0]:
            axis = -axis
        axis = _orient_up(axis, float(hts[1] - hts[0]))
        return VerticalFit(
            meters_per_pixel=abs(float(hts[1] - hts[0])) / dist,
            residual_mm=None,
            rod_angle_deg=_angle_deg(axis),
            inliers=[True, True],
            axis_unit=(float(axis[0]), float(axis[1])),
        )

    axis = _orient_up(_principal_axis(pts))
    s = (pts - pts.mean(axis=0)) @ axis
    a, b, inl = _robust_line(s, hts)
    if not inl.all():
        # the outlier may have tilted the axis: redo the axis with the inliers only
        axis = _orient_up(_principal_axis(pts[inl]))
        s = (pts - pts[inl].mean(axis=0)) @ axis
        a, b, _ = _robust_line_fixed(s, hts, inl)
    if abs(b) < 1e-12:
        raise ValueError("the heights do not change along the pole")
    res = hts - (a + b * s)
    residual_mm = float(np.sqrt(np.mean(res[inl] ** 2)) * 1000.0) if int(inl.sum()) >= 3 else None
    return VerticalFit(
        meters_per_pixel=abs(float(b)),
        residual_mm=residual_mm,
        rod_angle_deg=_angle_deg(axis),
        inliers=[bool(v) for v in inl],
        axis_unit=(float(axis[0]), float(axis[1])),
    )


def _robust_line_fixed(
    s: np.ndarray, h: np.ndarray, inl: np.ndarray
) -> tuple[float, float, np.ndarray]:
    """Least-squares line on a given inlier mask (the mask came from the first pass)."""
    b, a = np.polyfit(s[inl], h[inl], 1)
    return float(a), float(b), inl


# ----------------------------------------------------------------------------
# The calibration record
# ----------------------------------------------------------------------------
@dataclass
class VerticalCalibration:
    calibration_video: str
    frame_index: int
    video_width_px: int
    video_height_px: int
    points_px: list[tuple[float, float]]
    heights_m: list[float]
    meters_per_pixel: float
    fit_residual_mm: float | None
    rod_angle_deg: float
    point0_on_floor: bool
    floor_row_px: float | None
    spot_x_px: float
    crop: CropInfo | None = None
    fps: float | None = None
    created: str = field(default="")

    @classmethod
    def from_points(
        cls,
        video_path,
        frame_index: int,
        video_w: int,
        video_h: int,
        points_px,
        heights_m,
        *,
        point0_on_floor: bool = True,
        fps: float | None = None,
    ) -> VerticalCalibration:
        fit = fit_vertical_scale(points_px, heights_m)
        pts = [(float(px), float(py)) for px, py in points_px]
        lowest = max(pts, key=lambda p: p[1])
        return cls(
            calibration_video=Path(video_path).name,
            frame_index=int(frame_index),
            video_width_px=int(video_w),
            video_height_px=int(video_h),
            points_px=pts,
            heights_m=[float(h) for h in heights_m],
            meters_per_pixel=fit.meters_per_pixel,
            fit_residual_mm=fit.residual_mm,
            rod_angle_deg=fit.rod_angle_deg,
            point0_on_floor=bool(point0_on_floor),
            floor_row_px=pts[0][1] if point0_on_floor else None,
            spot_x_px=lowest[0],
            crop=crop_info_for_video(video_path, int(video_w), int(video_h)),
            fps=float(fps) if fps else None,
            created=datetime.now().isoformat(timespec="seconds"),
        )

    def pixels_to_metric(self, x_px, y_px) -> tuple[np.ndarray, np.ndarray]:
        """Calibration pixels -> metres; x from the pole base, y up from the floor row."""
        ref_row = self.floor_row_px if self.floor_row_px is not None else self.video_height_px
        x_m = (np.asarray(x_px, dtype=float) - self.spot_x_px) * self.meters_per_pixel
        y_m = (ref_row - np.asarray(y_px, dtype=float)) * self.meters_per_pixel
        return x_m, y_m

    def to_scale_dict(self) -> dict[str, Any]:
        """The dict ``vaila_and_jump.process_mediapipe_data`` consumes as pixel scale."""
        return {
            "source": "vertical_reference",
            "meters_per_pixel": float(self.meters_per_pixel),
            "floor_row_px": None if self.floor_row_px is None else float(self.floor_row_px),
            "spot_x_px": None if self.spot_x_px is None else float(self.spot_x_px),
            "video_width_px": int(self.video_width_px),
            "video_height_px": int(self.video_height_px),
            "calibration_video": self.calibration_video,
            "fit_residual_mm": self.fit_residual_mm,
            "rod_angle_deg": self.rod_angle_deg,
            "n_points": len(self.points_px),
        }

    def to_dict(self) -> dict[str, Any]:
        """Plain dict without None values (TOML has no null)."""
        d: dict[str, Any] = {
            "calibration_video": self.calibration_video,
            "frame_index": int(self.frame_index),
            "video_width_px": int(self.video_width_px),
            "video_height_px": int(self.video_height_px),
            "points_px": [[float(x), float(y)] for x, y in self.points_px],
            "heights_m": [float(h) for h in self.heights_m],
            "meters_per_pixel": float(self.meters_per_pixel),
            "rod_angle_deg": float(self.rod_angle_deg),
            "point0_on_floor": bool(self.point0_on_floor),
            "spot_x_px": float(self.spot_x_px),
        }
        if self.fit_residual_mm is not None:
            d["fit_residual_mm"] = float(self.fit_residual_mm)
        if self.floor_row_px is not None:
            d["floor_row_px"] = float(self.floor_row_px)
        if self.fps is not None:
            d["fps"] = float(self.fps)
        if self.created:
            d["created"] = self.created
        if self.crop is not None:
            d["crop"] = self.crop.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> VerticalCalibration:
        if not isinstance(d, dict):
            raise ValueError("calibration data must be a table")
        required = (
            "calibration_video",
            "frame_index",
            "video_width_px",
            "video_height_px",
            "points_px",
            "heights_m",
            "meters_per_pixel",
            "spot_x_px",
        )
        missing = [k for k in required if k not in d]
        if missing:
            raise ValueError(f"missing keys in [vertical_reference]: {', '.join(missing)}")
        try:
            points = [(float(p[0]), float(p[1])) for p in d["points_px"]]
            heights = [float(h) for h in d["heights_m"]]
            if len(points) < 2 or len(points) != len(heights):
                raise ValueError("points_px and heights_m must have the same length (>= 2)")
            mpp = float(d["meters_per_pixel"])
            if not (math.isfinite(mpp) and mpp > 0):
                raise ValueError("meters_per_pixel must be positive")
            crop = CropInfo.from_dict(d["crop"]) if d.get("crop") is not None else None
            return cls(
                calibration_video=str(d["calibration_video"]),
                frame_index=int(d["frame_index"]),
                video_width_px=int(d["video_width_px"]),
                video_height_px=int(d["video_height_px"]),
                points_px=points,
                heights_m=heights,
                meters_per_pixel=mpp,
                fit_residual_mm=(
                    float(d["fit_residual_mm"]) if d.get("fit_residual_mm") is not None else None
                ),
                rod_angle_deg=float(d.get("rod_angle_deg", 0.0)),
                point0_on_floor=bool(d.get("point0_on_floor", True)),
                floor_row_px=float(d["floor_row_px"])
                if d.get("floor_row_px") is not None
                else None,
                spot_x_px=float(d["spot_x_px"]),
                crop=crop,
                fps=float(d["fps"]) if d.get("fps") is not None else None,
                created=str(d.get("created", "")),
            )
        except (TypeError, ValueError, IndexError) as exc:
            raise ValueError(f"invalid vertical-reference calibration: {exc}") from exc

    # -- TOML ---------------------------------------------------------------
    def save_toml(self, path) -> Path:
        """Write the commented, human-readable TOML; returns the path."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        d = self.to_dict()
        crop = d.pop("crop", None)
        lines = [
            "# vailá CMJ vertical-reference calibration",
            "# Metres-per-pixel scale from a vertical striped pole filmed by the same fixed camera",
            "# as the jump videos. The jump videos are cropped to the calibration-video geometry",
            "# (see [vertical_reference.crop]) before the pose estimation.",
            "[vertical_reference]",
        ]
        comments = {
            "calibration_video": "calibration video (file name, relative to this file)",
            "frame_index": "frame used for the marks",
            "video_width_px": "calibration geometry == analysis geometry",
            "points_px": "marks on the pole, [x, y] in calibration pixels (y grows downward)",
            "heights_m": "height of each mark along the pole (m)",
            "meters_per_pixel": "scale: metres per pixel along the pole",
            "fit_residual_mm": "RMS residual of the line fit (mm), only with >= 3 marks",
            "rod_angle_deg": "pole axis vs image vertical (positive = top leans right)",
            "point0_on_floor": "true when mark 1 is the pole tip touching the floor (height 0)",
            "floor_row_px": "image row of the floor (mark 1)",
            "spot_x_px": "x of the pole base = jump spot (calibration pixels)",
            "fps": "frames per second of the calibration video",
            "created": "when the calibration was made",
        }
        for key, value in d.items():
            if key in comments:
                lines.append(f"# {comments[key]}")
            lines.append(f"{key} = {_toml_value(value)}")
        if crop is not None:
            lines += [
                "",
                "# Crop of the calibration video inside the full frame (full-frame pixels).",
                "# x, y, w, h = crop rectangle; out_w, out_h = size of the cropped video.",
                "[vertical_reference.crop]",
            ]
            lines += [f"{k} = {_toml_value(v)}" for k, v in crop.items()]
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load_toml(cls, path) -> VerticalCalibration:
        p = Path(path)
        try:
            with open(p, "rb") as fh:
                data = tomllib.load(fh)
        except OSError as exc:
            raise ValueError(f"cannot read calibration file {p}: {exc}") from exc
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"{p} is not valid TOML: {exc}") from exc
        table = data.get("vertical_reference")
        if not isinstance(table, dict):
            raise ValueError(f"{p} has no [vertical_reference] table")
        return cls.from_dict(table)


def _toml_value(value: Any) -> str:
    """Render a simple Python value (str, bool, int, float, nested lists) as TOML."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)  # JSON string escapes are valid TOML basic strings
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    raise TypeError(f"cannot write {type(value).__name__} to TOML")


# ----------------------------------------------------------------------------
# Video helpers
# ----------------------------------------------------------------------------
def video_geometry(video_path) -> tuple[int, int, float, int]:
    """Return ``(width, height, fps, n_frames)`` of a video."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video: {video_path}")
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()
    return w, h, fps, n


def read_video_frame(video_path, index: int) -> np.ndarray:
    """Read frame ``index`` as a BGR array; raises ``RuntimeError`` on failure."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video: {video_path}")
        index = max(0, int(index))
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok or frame is None:
            # some containers cannot seek: read sequentially
            cap.release()
            cap = cv2.VideoCapture(str(video_path))
            frame = None
            for _ in range(index + 1):
                ok, frame = cap.read()
                if not ok:
                    break
            if not ok or frame is None:
                raise RuntimeError(f"cannot read frame {index} of {video_path}")
        return frame
    finally:
        cap.release()


# ----------------------------------------------------------------------------
# Result text shared by the GUI and the CLI
# ----------------------------------------------------------------------------
def describe_calibration(calib: VerticalCalibration) -> tuple[list[str], list[str]]:
    """Return ``(info_lines, warning_lines)`` for a calibration."""
    pts = np.asarray(calib.points_px, dtype=float)
    hts = np.asarray(calib.heights_m, dtype=float)
    lo, hi = int(np.argmin(hts)), int(np.argmax(hts))
    pixel_len = float(np.hypot(*(pts[hi] - pts[lo])))
    info = [
        f"Scale: {calib.meters_per_pixel:.6f} m/px ({calib.meters_per_pixel * 1000.0:.4f} mm/px)",
        f"Pole length measured: {pixel_len:.1f} px = {abs(hts[hi] - hts[lo]):.3f} m",
    ]
    if calib.fit_residual_mm is not None:
        info.append(f"Fit residual: {calib.fit_residual_mm:.2f} mm ({len(pts)} marks)")
    info.append(f"Pole angle vs vertical: {calib.rod_angle_deg:+.2f} deg")
    warns = []
    if abs(calib.rod_angle_deg) > ANGLE_WARN_DEG:
        warns.append(
            f"Warning: |angle| = {abs(calib.rod_angle_deg):.1f} deg > {ANGLE_WARN_DEG:.0f} deg "
            "(pole not plumb or camera rolled)"
        )
    if calib.fit_residual_mm is not None and calib.fit_residual_mm > RESIDUAL_WARN_MM:
        warns.append(
            f"Warning: residual {calib.fit_residual_mm:.1f} mm > {RESIDUAL_WARN_MM:.0f} mm "
            "(check the marks and the heights)"
        )
    return info, warns


# ----------------------------------------------------------------------------
# GUI geometry (pure, testable)
# ----------------------------------------------------------------------------
class ViewTransform:
    """Image <-> canvas coordinates for a zoomable, pannable view.

    ``zoom`` is canvas pixels per image pixel; ``(off_x, off_y)`` is the image point shown
    at the canvas origin. Image coordinates are floats (sub-pixel clicks).
    """

    ZOOM_MAX = 60.0

    def __init__(self, img_w: int, img_h: int, canvas_w: int, canvas_h: int):
        self.img_w = int(img_w)
        self.img_h = int(img_h)
        self.canvas_w = max(1, int(canvas_w))
        self.canvas_h = max(1, int(canvas_h))
        self.zoom = 1.0
        self.off_x = 0.0
        self.off_y = 0.0
        self.fit()

    @property
    def fit_zoom(self) -> float:
        return min(self.canvas_w / self.img_w, self.canvas_h / self.img_h)

    def fit(self) -> None:
        """Show the whole image, centred."""
        self.zoom = self.fit_zoom
        self.off_x = (self.img_w - self.canvas_w / self.zoom) / 2.0
        self.off_y = (self.img_h - self.canvas_h / self.zoom) / 2.0

    def resize_canvas(self, canvas_w: int, canvas_h: int) -> None:
        self.canvas_w = max(1, int(canvas_w))
        self.canvas_h = max(1, int(canvas_h))

    def canvas_to_image(self, cx: float, cy: float) -> tuple[float, float]:
        return cx / self.zoom + self.off_x, cy / self.zoom + self.off_y

    def image_to_canvas(self, ix: float, iy: float) -> tuple[float, float]:
        return (ix - self.off_x) * self.zoom, (iy - self.off_y) * self.zoom

    def zoom_at(self, cx: float, cy: float, factor: float) -> None:
        """Zoom keeping the image point under the canvas position ``(cx, cy)`` fixed."""
        ix, iy = self.canvas_to_image(cx, cy)
        new_zoom = min(max(self.zoom * factor, self.fit_zoom * 0.5), self.ZOOM_MAX)
        self.zoom = new_zoom
        self.off_x = ix - cx / new_zoom
        self.off_y = iy - cy / new_zoom

    def pan(self, dx_canvas: float, dy_canvas: float) -> None:
        """Move the image with the pointer by ``(dx, dy)`` canvas pixels."""
        self.off_x -= dx_canvas / self.zoom
        self.off_y -= dy_canvas / self.zoom

    def visible_rect(self) -> tuple[float, float, float, float]:
        """Visible part of the image as ``(x0, y0, x1, y1)``, clipped to the image."""
        x0 = max(0.0, self.off_x)
        y0 = max(0.0, self.off_y)
        x1 = min(float(self.img_w), self.off_x + self.canvas_w / self.zoom)
        y1 = min(float(self.img_h), self.off_y + self.canvas_h / self.zoom)
        return x0, y0, x1, y1


def ask_float_dialog(parent, title: str, prompt: str, initial: str = "") -> float | None:
    """Ask for a number (comma or dot decimal); re-ask on bad input; ``None`` on Cancel."""
    from tkinter import messagebox, simpledialog

    while True:
        text = simpledialog.askstring(title, prompt, parent=parent, initialvalue=initial)
        if text is None:
            return None
        try:
            return _parse_locale_float(text)
        except ValueError:
            messagebox.showerror(
                "Invalid number", f"Cannot read {text!r} as a number.", parent=parent
            )
            initial = text


# ----------------------------------------------------------------------------
# GUI
# ----------------------------------------------------------------------------
INSTRUCTIONS = (
    "1) Pick the sharpest frame with the slider.  2) Left-click marks on the pole, P1 first "
    "(its tip on the floor).  3) Wheel = zoom at the cursor, right/middle drag = pan, "
    "Backspace/Ctrl+Z = undo.  4) Compute, type the real distances, then Save."
)


class _CalibrationWindow:
    """Tkinter window that collects the marks and computes the calibration."""

    def __init__(self, video_path, parent=None, output_path=None, ask_float=None):
        import tkinter as tk
        from tkinter import ttk

        self.tk = tk
        self.video_path = Path(video_path)
        self.output_path = Path(output_path) if output_path else default_toml_path(video_path)
        self.ask_float = ask_float or (
            lambda title, prompt, initial="": ask_float_dialog(self.win, title, prompt, initial)
        )
        self.width, self.height, self.fps, self.n_frames = video_geometry(self.video_path)
        if self.width <= 0 or self.height <= 0:
            raise RuntimeError(f"invalid video geometry for {video_path}")
        self.n_frames = max(1, self.n_frames)
        self.frame_index = self.n_frames // 2
        self.points: list[tuple[float, float]] = []
        self.result: VerticalCalibration | None = None
        self._pending: VerticalCalibration | None = None
        self._pil_image = None
        self._photo = None
        self._pan_last: tuple[int, int] | None = None
        self._frame_job = None

        self._own_root = parent is None
        self._parent = parent
        self.win = tk.Tk() if parent is None else tk.Toplevel(parent)
        self.win.title("vailá - CMJ vertical reference calibration")
        sw, sh = self.win.winfo_screenwidth(), self.win.winfo_screenheight()
        panel_w = 330
        canvas_w = int(max(300, min(self.width * 2, 0.85 * sw - panel_w)))
        canvas_h = int(max(300, min(self.height * 2, 0.85 * sh - 140)))
        scale = min(canvas_w / self.width, canvas_h / self.height)
        canvas_w, canvas_h = int(self.width * scale), int(self.height * scale)
        self.view = ViewTransform(self.width, self.height, canvas_w, canvas_h)

        ttk.Label(self.win, text=INSTRUCTIONS, wraplength=canvas_w + panel_w - 20).pack(
            side=tk.TOP, anchor="w", padx=8, pady=4
        )
        body = ttk.Frame(self.win)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        left = ttk.Frame(body)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(left, width=canvas_w, height=canvas_h, bg="#202020", cursor="cross")
        self.canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.frame_var = tk.IntVar(value=self.frame_index)
        self.slider = tk.Scale(
            left,
            from_=0,
            to=self.n_frames - 1,
            orient=tk.HORIZONTAL,
            variable=self.frame_var,
            label="Frame",
            command=self._on_slider,
        )
        self.slider.pack(side=tk.TOP, fill=tk.X)

        right = ttk.Frame(body, width=panel_w)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=6)
        self.floor_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            right,
            text="P1 is the pole tip on the floor (height 0 m)",
            variable=self.floor_var,
            command=self._invalidate,
        ).pack(anchor="w", pady=4)
        self.points_var = tk.StringVar(value="Marks: 0")
        ttk.Label(right, textvariable=self.points_var).pack(anchor="w")
        btns = ttk.Frame(right)
        btns.pack(anchor="w", pady=6)
        ttk.Button(btns, text="Undo", command=self.undo).pack(side=tk.LEFT, padx=2)
        ttk.Button(btns, text="Clear", command=self.clear).pack(side=tk.LEFT, padx=2)
        ttk.Button(btns, text="Fit view", command=self.fit_view).pack(side=tk.LEFT, padx=2)
        ttk.Button(right, text="Compute", command=self.compute).pack(anchor="w", pady=4)
        self.result_var = tk.StringVar(value="No result yet.")
        ttk.Label(
            right, textvariable=self.result_var, wraplength=panel_w - 20, justify="left"
        ).pack(anchor="w", pady=6)
        self.save_btn = ttk.Button(right, text="Save", command=self.save, state=tk.DISABLED)
        self.save_btn.pack(anchor="w", pady=4)
        ttk.Button(right, text="Cancel", command=self.cancel).pack(anchor="w", pady=4)
        ttk.Label(
            right,
            text=f"Output: {self.output_path.name}",
            wraplength=panel_w - 20,
            foreground="gray",
        ).pack(anchor="w", pady=8)

        c = self.canvas
        c.bind("<Button-1>", self._on_click)
        c.bind("<MouseWheel>", self._on_wheel)
        c.bind("<Button-4>", lambda e: self._zoom(e.x, e.y, 1.25))
        c.bind("<Button-5>", lambda e: self._zoom(e.x, e.y, 1 / 1.25))
        for b in (2, 3):
            c.bind(f"<ButtonPress-{b}>", self._pan_start)
            c.bind(f"<B{b}-Motion>", self._pan_move)
            c.bind(f"<ButtonRelease-{b}>", self._pan_end)
        c.bind("<Configure>", self._on_configure)
        self.win.bind("<BackSpace>", lambda e: self.undo())
        self.win.bind("<Control-z>", lambda e: self.undo())
        self.win.protocol("WM_DELETE_WINDOW", self.cancel)

        self.load_frame(self.frame_index)

    # -- frames ----------------------------------------------------------
    def load_frame(self, index: int) -> None:
        import cv2
        from PIL import Image

        frame = read_video_frame(self.video_path, index)
        self.frame_index = int(index)
        self._pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        self.redraw()

    def _on_slider(self, value) -> None:
        if self._frame_job is not None:
            self.win.after_cancel(self._frame_job)
        idx = int(float(value))
        self._frame_job = self.win.after(80, lambda: self._slider_apply(idx))

    def _slider_apply(self, idx: int) -> None:
        self._frame_job = None
        try:
            self.load_frame(idx)
        except RuntimeError as exc:
            self.result_var.set(str(exc))
        self._invalidate()

    # -- drawing -----------------------------------------------------------
    def redraw(self) -> None:
        from PIL import Image, ImageTk

        c = self.canvas
        c.delete("all")
        if self._pil_image is None:
            return
        v = self.view
        x0, y0, x1, y1 = v.visible_rect()
        if x1 > x0 and y1 > y0:
            dw = max(1, round((x1 - x0) * v.zoom))
            dh = max(1, round((y1 - y0) * v.zoom))
            resample = Image.Resampling.NEAREST if v.zoom >= 3 else Image.Resampling.BILINEAR
            tile = self._pil_image.resize((dw, dh), resample, box=(x0, y0, x1, y1))
            self._photo = ImageTk.PhotoImage(tile)
            cx, cy = v.image_to_canvas(x0, y0)
            c.create_image(cx, cy, image=self._photo, anchor="nw")
        canvas_pts = [v.image_to_canvas(px, py) for px, py in self.points]
        for a, b in zip(canvas_pts, canvas_pts[1:], strict=False):
            c.create_line(*a, *b, fill="#ffd400", width=1)
        for i, (cx, cy) in enumerate(canvas_pts, start=1):
            r = 9
            c.create_line(cx - r, cy, cx + r, cy, fill="#ff2d2d", width=1)
            c.create_line(cx, cy - r, cx, cy + r, fill="#ff2d2d", width=1)
            c.create_oval(cx - 2, cy - 2, cx + 2, cy + 2, outline="#ff2d2d")
            c.create_text(cx + 12, cy - 10, text=f"P{i}", fill="#00ff66", anchor="w")
        self.points_var.set(f"Marks: {len(self.points)}   (frame {self.frame_index})")

    def _on_configure(self, event) -> None:
        self.view.resize_canvas(event.width, event.height)
        self.redraw()

    # -- mouse -------------------------------------------------------------
    def add_point_canvas(self, cx: float, cy: float) -> None:
        ix, iy = self.view.canvas_to_image(cx, cy)
        if 0 <= ix <= self.width and 0 <= iy <= self.height:
            self.points.append((float(ix), float(iy)))
            self._invalidate()
            self.redraw()

    def _on_click(self, event) -> None:
        self.add_point_canvas(event.x, event.y)

    def _zoom(self, cx: float, cy: float, factor: float) -> None:
        self.view.zoom_at(cx, cy, factor)
        self.redraw()

    def _on_wheel(self, event) -> None:
        self._zoom(event.x, event.y, 1.25 if event.delta > 0 else 1 / 1.25)

    def _pan_start(self, event) -> None:
        self._pan_last = (event.x, event.y)

    def _pan_move(self, event) -> None:
        if self._pan_last is None:
            return
        self.view.pan(event.x - self._pan_last[0], event.y - self._pan_last[1])
        self._pan_last = (event.x, event.y)
        self.redraw()

    def _pan_end(self, _event) -> None:
        self._pan_last = None

    # -- actions -----------------------------------------------------------
    def fit_view(self) -> None:
        self.view.fit()
        self.redraw()

    def undo(self) -> None:
        if self.points:
            self.points.pop()
            self._invalidate()
            self.redraw()

    def clear(self) -> None:
        self.points.clear()
        self._invalidate()
        self.redraw()

    def _invalidate(self) -> None:
        self._pending = None
        self.save_btn.config(state=self.tk.DISABLED)

    def compute(self) -> VerticalCalibration | None:
        n = len(self.points)
        if n < 2:
            self.result_var.set("Click at least 2 marks on the pole first.")
            return None
        if n == 2:
            dist = self.ask_float("Real distance", "Real distance P1 -> P2 (m):", "1.0")
            if dist is None:
                return None
            heights = [0.0, float(dist)]
        else:
            heights = [0.0]
            for i in range(2, n + 1):
                h = self.ask_float(
                    "Height of mark", f"Height of P{i} above P1 (m), P1 = 0:", f"{(i - 1) * 0.25:g}"
                )
                if h is None:
                    return None
                heights.append(float(h))
        try:
            calib = VerticalCalibration.from_points(
                self.video_path,
                self.frame_index,
                self.width,
                self.height,
                self.points,
                heights,
                point0_on_floor=bool(self.floor_var.get()),
                fps=self.fps or None,
            )
        except ValueError as exc:
            self.result_var.set(f"Cannot compute: {exc}")
            return None
        info, warns = describe_calibration(calib)
        self.result_var.set("\n".join(info + warns))
        self._pending = calib
        self.save_btn.config(state=self.tk.NORMAL)
        return calib

    def save(self) -> None:
        if self._pending is None:
            return
        self._pending.save_toml(self.output_path)
        self.result = self._pending
        self.close()

    def cancel(self) -> None:
        self.result = None
        self.close()

    def close(self) -> None:
        if self._frame_job is not None:
            with contextlib.suppress(Exception):  # the window may already be gone
                self.win.after_cancel(self._frame_job)
        self.win.destroy()

    def run(self) -> VerticalCalibration | None:
        if self._own_root:
            self.win.mainloop()
        else:
            self.win.transient(self._parent)
            self.win.grab_set()
            self.win.wait_window(self.win)
        return self.result


def run_calibration_gui(video_path, parent=None, *, output_path=None) -> VerticalCalibration | None:
    """Open the calibration window; returns the saved calibration or ``None`` on Cancel."""
    app = _CalibrationWindow(video_path, parent=parent, output_path=output_path)
    return app.run()


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def _parse_points(text: str) -> list[tuple[float, float]]:
    pts = []
    for chunk in text.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = chunk.split(",")
        if len(parts) != 2:
            raise ValueError(f"mark {chunk!r} must be 'x,y' (use a dot for decimals)")
        pts.append((float(parts[0]), float(parts[1])))
    return pts


def _parse_heights(text: str) -> list[float]:
    parts = text.split(";") if ";" in text else text.split(",")
    return [_parse_locale_float(p) for p in parts if p.strip()]


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m vaila.cmj_calibration",
        description="CMJ vertical-reference calibration (striped pole -> metres per pixel).",
    )
    p.add_argument("-i", "--input", help="calibration video")
    p.add_argument("-o", "--output", help=f"output TOML (default: <video dir>/{CALIB_TOML_NAME})")
    p.add_argument("--points", help='marks "x1,y1;x2,y2[;...]" in video pixels (non-interactive)')
    p.add_argument("--distance", help="real distance P1->P2 in metres (2 marks)")
    p.add_argument("--heights", help='height of each mark above P1, e.g. "0,0.5,1.0"')
    p.add_argument("--frame", type=int, help="frame index (default: middle frame)")
    p.add_argument("--no-floor", action="store_true", help="P1 is not the pole tip on the floor")
    p.add_argument("--fps", type=float, help="override the frame rate stored in the TOML")
    p.add_argument("--show", metavar="TOML", help="print a saved calibration and exit")
    return p


def _print_calibration(calib: VerticalCalibration) -> None:
    info, warns = describe_calibration(calib)
    for line in info + warns:
        print(line)
    if calib.crop is not None:
        print(f"Crop filter: {calib.crop.ffmpeg_filter()}")


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.show:
            calib = VerticalCalibration.load_toml(args.show)
            print(f"Calibration video: {calib.calibration_video} (frame {calib.frame_index})")
            _print_calibration(calib)
            return 0
        if not args.input:
            print("error: -i/--input is required", file=sys.stderr)
            return 1
        video = Path(args.input)
        if not video.is_file():
            print(f"error: video not found: {video}", file=sys.stderr)
            return 1
        out = Path(args.output) if args.output else default_toml_path(video)

        if not args.points:
            calib = run_calibration_gui(video, output_path=out)
            if calib is None:
                print("Calibration cancelled.")
                return 1
            print(f"Saved: {out}")
            _print_calibration(calib)
            return 0

        points = _parse_points(args.points)
        if args.heights:
            heights = _parse_heights(args.heights)
        elif args.distance:
            if len(points) != 2:
                raise ValueError("--distance needs exactly 2 marks; use --heights for more")
            heights = [0.0, _parse_locale_float(args.distance)]
        else:
            raise ValueError("give --distance (2 marks) or --heights (one per mark)")
        width, height, fps, n_frames = video_geometry(video)
        if width <= 0 or height <= 0:
            raise ValueError(f"cannot read the geometry of {video}")
        frame = args.frame if args.frame is not None else max(0, n_frames // 2)
        calib = VerticalCalibration.from_points(
            video,
            frame,
            width,
            height,
            points,
            heights,
            point0_on_floor=not args.no_floor,
            fps=args.fps or fps or None,
        )
        calib.save_toml(out)
        print(f"Saved: {out}")
        _print_calibration(calib)
        return 0
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
