"""
===============================================================================
lens_distortion.py
===============================================================================
Author: Paulo R. P. Santiago
Creation Date: 23 December 2026
Update Date: 23 December 2026
Version: 0.4.19

Lens distortion: estimate it from lines that are straight in the real world
("plumb-line" method), and remove it from videos and from pixel coordinates.

Videos and CSV files go through the same output camera matrix, so a point
corrected in a CSV lands on the same pixel as in the corrected video.

CLI:
    python vaila/lens_distortion.py                     # window (click lines)
    python vaila/lens_distortion.py fit   -i video.mp4 --auto -o lens.toml
    python vaila/lens_distortion.py fit   -i video.mp4 --lines lines.json -o lens.toml
    python vaila/lens_distortion.py video -i video_or_dir -p lens.toml [-o outdir]
    python vaila/lens_distortion.py csv   -i file_or_dir  -p lens.toml [-o outdir]

Camera presets (GoPro HERO9/10/11, ``vaila/models/camlens``) hold measured
fisheye profiles, including the SuperView stretch:
    python vaila/lens_distortion.py detect -i original.MP4
    python vaila/lens_distortion.py video -i video.mp4 --preset gopro_hero10_superview
    python vaila/lens_distortion.py video -i original.MP4 --preset auto

A lens fitted from lines alone has an ASSUMED focal length: straightness cannot
measure it. Use such a file to undistort, not as a camera calibration for 3D.
===============================================================================
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import re
import subprocess
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

try:
    from .camera_metadata import describe, read_camera_info
except ImportError:
    from camera_metadata import describe, read_camera_info  # ty: ignore[unresolved-import]

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")
TABLE_EXTENSIONS = (".csv", ".dat")
_KEYS = ("fx", "fy", "cx", "cy", "k1", "k2", "k3", "p1", "p2")
PRESET_DIR = Path(__file__).resolve().parent / "models" / "camlens"


# --------------------------------------------------------------------------- lens


@dataclass(frozen=True)
class Lens:
    """OpenCV lens: ``opencv`` (k1, k2, p1, p2, k3) or ``fisheye`` (k1..k4) model.

    ``stretch="gopro_superview"`` undoes the in-camera SuperView stretch first.
    """

    fx: float
    fy: float
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0
    k3: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    width: int | None = None
    height: int | None = None
    alpha: float = 1.0  # getOptimalNewCameraMatrix: 1 keeps every source pixel
    focal_source: str = "unknown"  # "assumed" (plumb-line) or "preset"
    k4: float = 0.0
    model: str = "opencv"
    stretch: str = "none"
    zoom: float = 1.0  # fisheye only: focal of the corrected image
    preset: str = ""

    @property
    def matrix(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], np.float64)

    @property
    def dist(self) -> np.ndarray:
        return np.array([self.k1, self.k2, self.p1, self.p2, self.k3], np.float64)

    @property
    def fisheye_dist(self) -> np.ndarray:
        return np.array([self.k1, self.k2, self.k3, self.k4], np.float64)

    @property
    def size(self) -> tuple[int, int] | None:
        return (self.width, self.height) if self.width and self.height else None

    def params(self) -> dict[str, float]:
        return {k: float(getattr(self, k)) for k in _KEYS}


def nominal_lens(size: tuple[int, int], focal: float | None = None) -> Lens:
    """Undistorted lens with an assumed focal (default: 90 degree horizontal FOV)."""
    w, h = size
    f = float(focal) if focal else w / 2.0
    return Lens(f, f, w / 2.0, h / 2.0, width=w, height=h, focal_source="assumed")


def list_presets() -> list[str]:
    return sorted(p.stem for p in PRESET_DIR.glob("*.json"))


def preset_lens(name: str, size: tuple[int, int]) -> Lens:
    """The camera preset ``name`` at ``size``."""
    path = PRESET_DIR / f"{name}.json"
    if not path.is_file():
        raise ValueError(f"Unknown preset {name!r}. Presets: {', '.join(list_presets())}")
    data = json.loads(path.read_text(encoding="utf-8"))
    w, h = size
    wide, tall = (int(v) for v in data["aspect"].split(":"))
    if abs(w / h - wide / tall) > 0.01 * wide / tall:
        raise ValueError(f"Preset {name} is for {data['aspect']} images, this one is {w}x{h}.")
    k = data["k"]
    return Lens(
        fx=data["fx_h"] * h,
        fy=data["fy_h"] * h,
        cx=w / 2 + data["cx_h"] * h,
        cy=h / 2 + data["cy_h"] * h,
        k1=k[0],
        k2=k[1],
        k3=k[2],
        k4=k[3],
        width=w,
        height=h,
        focal_source="preset",
        model=data["model"],
        stretch=data["stretch"],
        preset=name,
    )


def suggest_preset(info: dict[str, Any], size: tuple[int, int]) -> str | None:
    """Preset for the camera metadata of a video, or None."""
    model = str(info.get("model", "")).replace(" Black", "").replace(" ", "").lower()
    lens = info.get("lens")
    if not model or not lens or info.get("digital_zoom"):
        return None
    if lens == "superview":
        name = f"gopro_{model}_superview"
    else:
        ratio = size[0] / size[1]
        aspect = min(
            ("16x9", 16 / 9), ("4x3", 4 / 3), ("8x7", 8 / 7), key=lambda a: abs(a[1] - ratio)
        )
        name = f"gopro_{model}_{lens}_{aspect[0]}"
    return name if name in list_presets() else None


def resolve_preset(name: str, video: str | Path, size: tuple[int, int]) -> Lens:
    """``preset_lens`` with ``name="auto"`` taken from the video metadata."""
    if name != "auto":
        return preset_lens(name, size)
    info = read_camera_info(video)
    found = suggest_preset(info, size)
    if not found:
        raise ValueError(
            f"Camera not recognised in {Path(video).name} ({describe(info)}); "
            "pass --preset NAME (see 'presets')."
        )
    if info.get("hypersmooth"):
        print("NOTE: HyperSmooth was on (it crops the image): check a straight line, then FIT.")
    return preset_lens(found, size)


def load_lens(path: str | Path) -> Lens:
    """Read a lens TOML (also the Chessboard Calib ``<camera>_intrinsics.toml``)."""
    text = Path(path).read_text(encoding="utf-8")
    data: dict[str, Any] = {}
    for key, value in tomllib.loads(text).items():
        if isinstance(value, dict):
            data.update(value)
        else:
            data[key] = value
    missing = [k for k in ("fx", "fy", "cx", "cy") if k not in data]
    if missing:
        raise ValueError(f"{path}: missing {', '.join(missing)}")
    width, height = data.get("image_width"), data.get("image_height")
    if not (width and height):
        found = re.search(r"image_size\s*=\s*(\d+)\s*x\s*(\d+)", text)
        if found:
            width, height = found.groups()
    return Lens(
        **{k: float(data.get(k, 0.0)) for k in _KEYS},
        width=int(width) if width else None,
        height=int(height) if height else None,
        alpha=float(data.get("output_alpha", 1.0)),
        focal_source=str(data.get("focal_source", "unknown")),
        k4=float(data.get("k4", 0.0)),
        model=str(data.get("model", "opencv")),
        stretch=str(data.get("stretch", "none")),
        zoom=float(data.get("output_zoom", 1.0)),
        preset=str(data.get("preset", "")),
    )


def save_lens(path: str | Path, lens: Lens, note: str = "") -> Path:
    path = Path(path)
    lines = ["# vaila lens distortion parameters (OpenCV model)"]
    if note:
        lines += [f"# {row}" for row in note.splitlines()]
    if lens.focal_source == "assumed":
        lines.append("# fx, fy are ASSUMED (not measured): do not use them as a 3D camera focal.")
    lines += [f"{k} = {v:.12g}" for k, v in lens.params().items()]
    if lens.size:
        lines += [f"image_width = {lens.width}", f"image_height = {lens.height}"]
    lines += [f"output_alpha = {lens.alpha:g}", f'focal_source = "{lens.focal_source}"']
    if lens.model != "opencv":
        lines += [f'model = "{lens.model}"', f"k4 = {lens.k4:.12g}", f"output_zoom = {lens.zoom:g}"]
    if lens.stretch != "none":
        lines.append(f'stretch = "{lens.stretch}"')
    if lens.preset:
        lines.append(f'preset = "{lens.preset}"')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def lens_for_size(lens: Lens, size: tuple[int, int] | None) -> Lens:
    """The lens at ``size``; scales when only the resolution differs."""
    if size is None:
        if lens.size is None:
            raise ValueError("Image size unknown: pass --size WxH or --video FILE.")
        return lens
    if lens.size is None or lens.size == size:
        return replace(lens, width=size[0], height=size[1])
    sx, sy = size[0] / lens.size[0], size[1] / lens.size[1]
    if abs(sx - sy) > 0.01 * sx:
        raise ValueError(
            f"Lens was made for {lens.size[0]}x{lens.size[1]}, data is {size[0]}x{size[1]} "
            "(different aspect ratio)."
        )
    return replace(
        lens,
        fx=lens.fx * sx,
        fy=lens.fy * sy,
        cx=lens.cx * sx,
        cy=lens.cy * sy,
        width=size[0],
        height=size[1],
    )


# -------------------------------------------------------------------------- maths


def _distort_norm(xy: np.ndarray, dist: np.ndarray) -> np.ndarray:
    k1, k2, p1, p2, k3 = dist
    x, y = xy[:, 0], xy[:, 1]
    r2 = x * x + y * y
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    return np.column_stack(
        (
            x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
            y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y,
        )
    )


def _undistort_norm(xy_d: np.ndarray, dist: np.ndarray, iterations: int = 30) -> np.ndarray:
    """Invert ``_distort_norm`` with Newton steps (converges for wide-angle lenses)."""
    xy = xy_d.copy()
    eps = 1e-6
    for _ in range(iterations):
        f = _distort_norm(xy, dist) - xy_d
        if not f.size or np.nanmax(np.abs(f)) < 1e-12:
            break
        jx = (_distort_norm(xy + [eps, 0], dist) - xy_d - f) / eps
        jy = (_distort_norm(xy + [0, eps], dist) - xy_d - f) / eps
        det = jx[:, 0] * jy[:, 1] - jy[:, 0] * jx[:, 1]
        det = np.where(np.abs(det) < 1e-9, np.nan, det)
        step = np.column_stack(
            (
                (f[:, 0] * jy[:, 1] - jy[:, 0] * f[:, 1]) / det,
                (jx[:, 0] * f[:, 1] - f[:, 0] * jx[:, 1]) / det,
            )
        )
        xy = xy - np.clip(step, -0.5, 0.5)
    return xy


# GoPro SuperView stretch: polynomial fit from Gyroflow
# (src/core/stabilization/distortion_models/gopro_superview.rs),
# SPDX-License-Identifier: GPL-3.0-or-later, Copyright (c) 2022 Adrian <adrian.eddy at gmail>.
def _superview_poly(uv: np.ndarray) -> np.ndarray:
    """Recorded SuperView position to 4:3 lens position, both in [-0.5, 0.5] units."""
    clipped = np.clip(uv, -0.5, 0.5)  # continue with slope 1 outside the fitted frame
    x, y = clipped[:, 0], clipped[:, 1]
    x2, y2 = x * x, y * y
    out = np.column_stack(
        (
            x * (1.2100393 + x2 * (-1.2758402 + x2 * 1.7751845)),
            y
            * (
                0.9364505
                + (0.4465308 - 0.7683315 * y2) * y2
                + (-0.3574087 + 1.1584653 * y2 + 0.3529348 * x2) * x2
            ),
        )
    )
    return out + (uv - clipped)


def _unstretch(points: np.ndarray, lens: Lens) -> np.ndarray:
    """Recorded pixels to the pixels of the lens (before any in-camera stretch)."""
    if lens.stretch == "none":
        return points
    if lens.stretch != "gopro_superview" or lens.size is None:
        raise ValueError(f"Cannot apply stretch {lens.stretch!r}")
    size = np.array(lens.size, np.float64)
    xy = _superview_poly(points / size - 0.5) / [4 / 3, 1.0]
    return (xy + 0.5) * size


def _stretch(points: np.ndarray, lens: Lens) -> np.ndarray:
    """Inverse of ``_unstretch``."""
    if lens.stretch == "none":
        return points
    size = np.array(lens.size, np.float64)
    norm = points / size - 0.5
    target = norm * [4 / 3, 1.0]
    uv = norm.copy()
    for _ in range(30):
        step = _superview_poly(uv) - target
        uv -= step
        if not step.size or np.abs(step).max() < 1e-9:
            break
    return (uv + 0.5) * size


def _to_ideal(points: np.ndarray, lens: Lens) -> np.ndarray:
    """Recorded pixels to normalised pinhole coordinates."""
    lens_points = _unstretch(points, lens)
    if lens.model == "fisheye":
        if not len(lens_points):
            return lens_points
        return cv2.fisheye.undistortPoints(
            lens_points.reshape(-1, 1, 2), lens.matrix, lens.fisheye_dist
        ).reshape(-1, 2)
    return _undistort_norm(_to_norm(lens_points, lens.matrix), lens.dist)


def _from_ideal(xy: np.ndarray, lens: Lens) -> np.ndarray:
    """Inverse of ``_to_ideal``."""
    if lens.model == "fisheye":
        lens_points = cv2.fisheye.distortPoints(
            np.asarray(xy, np.float64).reshape(-1, 1, 2), lens.matrix, lens.fisheye_dist
        ).reshape(-1, 2)
    else:
        lens_points = _to_pixels(_distort_norm(xy, lens.dist), lens.matrix)
    return _stretch(lens_points, lens)


def output_matrix(lens: Lens) -> np.ndarray:
    """Camera matrix of the corrected image (shared by video and CSV)."""
    if lens.size is None:
        raise ValueError("Lens without image size.")
    if lens.model == "fisheye":
        # Pinhole centred in the frame; the middle of the left/right edges stays inside.
        w, h = lens.size
        edges = _to_ideal(np.array([[0, h / 2], [w, h / 2]], np.float64), lens)
        f = lens.zoom * (w / 2) / float(np.abs(edges[:, 0]).max())
        return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float64)
    new_matrix, _ = cv2.getOptimalNewCameraMatrix(
        lens.matrix, lens.dist, lens.size, lens.alpha, lens.size
    )
    return np.asarray(new_matrix, np.float64)


def _to_norm(points: np.ndarray, m: np.ndarray) -> np.ndarray:
    return (points - [m[0, 2], m[1, 2]]) / [m[0, 0], m[1, 1]]


def _to_pixels(xy: np.ndarray, m: np.ndarray) -> np.ndarray:
    return xy * [m[0, 0], m[1, 1]] + [m[0, 2], m[1, 2]]


def undistort_points(points: np.ndarray, lens: Lens) -> np.ndarray:
    """Distorted pixels (N, 2) to pixels of the corrected image; NaN stays NaN."""
    pts = np.asarray(points, np.float64).reshape(-1, 2)
    out = np.full_like(pts, np.nan)
    ok = np.isfinite(pts).all(axis=1)
    if ok.any():
        out[ok] = _to_pixels(_to_ideal(pts[ok], lens), output_matrix(lens))
    return out


def distort_points(points: np.ndarray, lens: Lens) -> np.ndarray:
    """Pixels of the corrected image back to recorded pixels (inverse of ``undistort_points``)."""
    pts = np.asarray(points, np.float64).reshape(-1, 2)
    return _from_ideal(_to_norm(pts, output_matrix(lens)), lens)


def _missing_reach(lens: Lens) -> float:
    """How far (normalised radius) the radial mapping falls short of the corners.

    0 means it grows all the way to the farthest image corner, so it is invertible.
    """
    if lens.size is None or lens.model != "opencv":
        return 0.0
    w, h = lens.size
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], np.float64)
    r_max = float(np.linalg.norm(_to_norm(corners, lens.matrix), axis=1).max())
    r = np.linspace(0, 6, 3000)
    rd = r * (1 + lens.k1 * r**2 + lens.k2 * r**4 + lens.k3 * r**6)
    falling = np.nonzero(np.diff(rd) <= 0)[0]
    top = rd[: falling[0] + 1].max() if falling.size else rd.max()
    return max(0.0, r_max - float(top))


def is_invertible(lens: Lens) -> bool:
    return _missing_reach(lens) == 0.0


def _straight_residuals(points: np.ndarray, lens: Lens) -> np.ndarray:
    """Signed distance (original pixels) of a clicked line from the best straight line.

    The line is fitted in undistorted space and its points are mapped back, so a
    model cannot lower the error just by shrinking the image.
    """
    xy = _to_ideal(points, lens)
    if not np.isfinite(xy).all():
        return np.full(len(points), 1e3)
    mean = xy.mean(axis=0)
    direction = np.linalg.svd(xy - mean, full_matrices=False)[2][0]
    foot = mean + np.outer((xy - mean) @ direction, direction)
    delta = points - _from_ideal(foot, lens)
    side = np.sign((xy - mean) @ np.array([-direction[1], direction[0]]))
    return np.linalg.norm(delta, axis=1) * np.where(side == 0, 1, side)


def line_rms(points: np.ndarray, lens: Lens) -> float:
    return float(np.sqrt(np.mean(_straight_residuals(points, lens) ** 2)))


@dataclass
class FitResult:
    lens: Lens
    rms_before: float
    rms_after: float
    per_line: list[tuple[float, float]]  # (rms before, rms after) in pixels
    model: str
    warnings: list[str]

    def summary(self) -> str:
        rows = [
            f"model {self.model}: k1={self.lens.k1:.5f} k2={self.lens.k2:.5f}",
            f"straightness RMS: {self.rms_before:.2f} px -> {self.rms_after:.2f} px",
        ]
        rows += [f"  line {i + 1}: {a:.2f} -> {b:.2f} px" for i, (a, b) in enumerate(self.per_line)]
        rows += [f"WARNING: {w}" for w in self.warnings]
        return "\n".join(rows)


def _solve(lines: list[np.ndarray], base: Lens, names: list[str]) -> tuple[Lens, float]:
    w, h = base.size or (1, 1)
    lower = {"k1": -0.6, "k2": -0.4, "cx": 0.4 * w, "cy": 0.4 * h}
    upper = {"k1": 0.6, "k2": 0.4, "cx": 0.6 * w, "cy": 0.6 * h}

    def build(p: np.ndarray) -> Lens:
        return replace(base, **{n: float(v) for n, v in zip(names, p, strict=True)})

    def residuals(p: np.ndarray) -> np.ndarray:
        lens = build(p)
        missing = _missing_reach(lens)
        if missing:  # graded, so the optimiser can walk back into the valid region
            return np.full(sum(len(line) for line in lines), 30.0 + 300.0 * missing)
        return np.concatenate([_straight_residuals(line, lens) for line in lines])

    best: tuple[float, np.ndarray] | None = None
    # Wide-angle lenses need k1 < 0 together with k2 > 0 to stay invertible.
    starts = [(-0.1, 0.0), (0.0, 0.0)]
    if "k2" in names:
        starts += [(-0.22, 0.05), (-0.32, 0.1)]
    for k1, k2 in starts:
        x0 = np.array([{"k1": k1, "k2": k2, "cx": base.cx, "cy": base.cy}[n] for n in names])
        sol = least_squares(
            residuals,
            x0,
            bounds=([lower[n] for n in names], [upper[n] for n in names]),
            loss="soft_l1",
            f_scale=1.5,
            x_scale=[w / 10 if n[0] == "c" else 0.1 for n in names],
        )
        if best is None or sol.cost < best[0]:
            best = (float(sol.cost), sol.x)
    assert best is not None
    lens = build(best[1])
    rms = float(np.sqrt(np.mean(residuals(best[1]) ** 2)))
    return lens, rms


def _fit_preset(lines: list[np.ndarray], lens: Lens) -> tuple[Lens, float]:
    """Refine a preset on the lines: focal scale (stabiliser crop) and, with 4+ lines, centre."""
    assert lens.size is not None
    w, h = lens.size
    names = ["scale"] + (["dx", "dy"] if len(lines) >= 4 else [])

    def build(p: np.ndarray) -> Lens:
        value = dict(zip(names, p, strict=True))
        return replace(
            lens,
            fx=lens.fx * value["scale"],
            fy=lens.fy * value["scale"],
            cx=lens.cx + value.get("dx", 0.0) * w,
            cy=lens.cy + value.get("dy", 0.0) * h,
        )

    def residuals(p: np.ndarray) -> np.ndarray:
        return np.concatenate([_straight_residuals(line, build(p)) for line in lines])

    sol = least_squares(
        residuals,
        np.array([1.0, 0.0, 0.0][: len(names)]),
        bounds=([0.8, -0.03, -0.03][: len(names)], [1.25, 0.03, 0.03][: len(names)]),
        loss="soft_l1",
        f_scale=1.5,
        x_scale=[0.05, 0.01, 0.01][: len(names)],
    )
    return build(sol.x), float(np.sqrt(np.mean(residuals(sol.x) ** 2)))


def fit_lines(
    lines: Sequence[np.ndarray],
    size: tuple[int, int],
    *,
    focal: float | None = None,
    model: str = "auto",
    fit_center: bool = False,
    preset: Lens | None = None,
) -> FitResult:
    """Find the distortion that makes every clicked line straight.

    ``model``: "k1", "k1k2" or "auto" (k2 only when it helps clearly).
    """
    pts = [np.asarray(line, np.float64).reshape(-1, 2) for line in lines]
    pts = [p for p in pts if len(p) >= 3]
    if not pts:
        raise ValueError("Need at least one line with 3 or more points.")
    if preset is not None:
        lens, rms = _fit_preset(pts, preset)
        before_lens = nominal_lens(size)
        per_line = [(line_rms(p, before_lens), line_rms(p, lens)) for p in pts]
        scale = lens.fx / preset.fx
        warnings = []
        if scale < 0.81 or scale > 1.24:
            warnings.append("The focal scale hit its limit: wrong preset or bent lines.")
        if rms > 2.0:
            warnings.append("Some line is still bent; remove lines that are curved in reality.")
        total = sum(len(p) for p in pts)
        before = math.sqrt(
            sum(a * a * len(p) for (a, _), p in zip(per_line, pts, strict=True)) / total
        )
        return FitResult(lens, before, rms, per_line, f"preset scale {scale:.3f}", warnings)
    base = nominal_lens(size, focal)
    center_names = ["cx", "cy"] if fit_center and len(pts) >= 4 else []
    warnings: list[str] = []

    chosen = "k1" if model == "auto" else model
    names = ["k1"] + (["k2"] if chosen == "k1k2" else []) + center_names
    lens, rms = _solve(pts, base, names)
    if model == "auto" and (len(pts) >= 2 or lens.k1 < -0.1):
        lens2, rms2 = _solve(pts, base, ["k1", "k2", *center_names])
        if rms2 < 0.85 * rms and rms - rms2 > 0.1:
            lens, rms, chosen = lens2, rms2, "k1k2"

    w, h = size
    center = np.array([w / 2, h / 2])
    half_diag = math.hypot(w, h) / 2
    reach = max(float(np.linalg.norm(p - center, axis=1).max()) for p in pts) / half_diag
    if reach < 0.6:
        warnings.append("Lines stay near the centre; add one close to the image border.")
    radial_only = True
    for p in pts:
        direction = np.linalg.svd(p - p.mean(axis=0), full_matrices=False)[2][0]
        offset = center - p.mean(axis=0)
        if abs(offset[0] * direction[1] - offset[1] * direction[0]) > 0.12 * half_diag:
            radial_only = False
    if radial_only:
        warnings.append("All lines point at the image centre: they carry no information.")
    if len(pts) == 1:
        warnings.append("Only one line: k1/k2 are poorly determined; add more lines.")
    if min(len(p) for p in pts) < 5:
        warnings.append("Use 5 or more points per line.")
    if abs(lens.k1) > 0.59 or abs(lens.k2) > 0.39:
        warnings.append("A coefficient hit its limit; check the clicked lines.")
    if rms > 2.0:
        warnings.append("Some line is still bent; remove lines that are curved in reality.")

    zero = replace(base, k1=0.0, k2=0.0)
    per_line = [(line_rms(p, zero), line_rms(p, lens)) for p in pts]
    total = sum(len(p) for p in pts)
    before = math.sqrt(sum(a * a * len(p) for (a, _), p in zip(per_line, pts, strict=True)) / total)
    return FitResult(lens, before, rms, per_line, chosen, warnings)


# ------------------------------------------------------------------ auto lines


AUTO_WARNING = (
    "Automatic guess: check one long line you know is straight; "
    "the error shown only covers the lines used."
)


def detect_lines(image: np.ndarray, *, min_length: float | None = None) -> list[np.ndarray]:
    """Candidate long edges (possibly bent), built by chaining LSD segments."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape
    min_length = min_length or 0.25 * h
    found = cv2.createLineSegmentDetector().detect(gray)[0]
    if found is None:
        return []
    segs = found.reshape(-1, 2, 2).astype(np.float64)
    lengths = np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1)
    keep = lengths > max(12.0, 0.012 * w)
    segs, lengths = segs[keep], lengths[keep]
    used = np.zeros(len(segs), bool)
    max_gap = 0.03 * w
    chains: list[np.ndarray] = []

    for seed in np.argsort(-lengths):
        if used[seed]:
            continue
        used[seed] = True
        chain = [segs[seed][0], segs[seed][1]]
        for _ in range(2):  # grow the far end, then the other one
            while True:
                end, prev = chain[-1], chain[-2]
                heading = (end - prev) / np.linalg.norm(end - prev)
                free = np.nonzero(~used)[0]
                if not free.size:
                    break
                ends = segs[free]
                along = (ends - end) @ heading
                near_first = along[:, 0] <= along[:, 1]
                a = np.where(near_first[:, None], ends[:, 0], ends[:, 1])
                b = np.where(near_first[:, None], ends[:, 1], ends[:, 0])
                gap = (a - end) @ heading
                side = np.abs((a - end) @ np.array([-heading[1], heading[0]]))
                vec = (b - a) / np.linalg.norm(b - a, axis=1)[:, None]
                turn = vec @ heading
                ok = (
                    (gap > -4)
                    & (gap < max_gap)
                    & (side < 3 + 0.08 * np.maximum(gap, 0))
                    & (turn > math.cos(math.radians(7)))
                )
                if not ok.any():
                    break
                best = np.nonzero(ok)[0][np.argmin((np.abs(gap) + 4 * side)[ok])]
                used[free[best]] = True
                chain += [a[best], b[best]]
            chain.reverse()
        poly = np.array(chain)
        step = np.linalg.norm(np.diff(poly, axis=0), axis=1)
        arc = np.concatenate(([0], np.cumsum(step)))
        if arc[-1] < min_length:
            continue
        unique = np.concatenate(([True], step > 1e-6))
        s = np.linspace(0, arc[-1], max(6, int(arc[-1] // 20)))
        chains.append(np.column_stack([np.interp(s, arc[unique], poly[unique, i]) for i in (0, 1)]))
    chains.sort(key=lambda c: -float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum()))
    return chains[:120]


def suggest_lines(
    candidates: list[np.ndarray],
    size: tuple[int, int],
    *,
    threshold: float = 1.5,
    preset: Lens | None = None,
) -> list[bool]:
    """Mark the candidates that one common lens makes straight (consensus search).

    Painted arcs and circles stay bent for every lens, so they are left out.
    """
    if not candidates:
        return []
    if preset is not None:
        return [line_rms(c, preset) < threshold for c in candidates]
    base = nominal_lens(size)
    lengths = np.array([np.linalg.norm(np.diff(c, axis=0), axis=1).sum() for c in candidates])
    best: tuple[float, np.ndarray] | None = None
    for k1 in np.linspace(-0.4, 0.2, 61):
        # k2 = k1**2 follows real wide-angle lenses and stays invertible.
        lens = replace(base, k1=float(k1), k2=float(k1 * k1) if k1 < 0 else 0.0)
        if not is_invertible(lens):
            continue
        rms = np.array([line_rms(c, lens) for c in candidates])
        score = float(np.sum(lengths**2 * np.clip(1 - (rms / threshold) ** 2, 0, None)))
        if best is None or score > best[0]:
            best = (score, rms)
    assert best is not None
    return [bool(v < threshold) for v in best[1]]


# --------------------------------------------------------------------- files


def read_frame(video: str | Path, index: int = 0) -> np.ndarray:
    path = Path(video)
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read {path}")
        return image
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"Cannot read frame {index} of {path}")
    return frame


def median_frame(video: str | Path, samples: int = 25) -> np.ndarray:
    """Median of frames spread over the video: moving people vanish (static camera)."""
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if total < 3:
        return read_frame(video)
    frames = []
    for index in np.linspace(0, total - 2, min(samples, total - 1)):
        # Cut copies may announce more frames than they can decode.
        with contextlib.suppress(ValueError):
            frames.append(read_frame(video, int(index)))
    if not frames:
        return read_frame(video)
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def save_lines(path: str | Path, lines: Sequence[np.ndarray], size: tuple[int, int]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"image_size": list(size), "lines": [np.round(line, 2).tolist() for line in lines]}
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def load_lines(path: str | Path) -> tuple[list[np.ndarray], tuple[int, int]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    w, h = data["image_size"]
    return [np.array(line, np.float64) for line in data["lines"]], (int(w), int(h))


def remap_tables(lens: Lens) -> tuple[np.ndarray, np.ndarray]:
    """For each pixel of the corrected image, where to sample the recorded one."""
    assert lens.size is not None
    m = output_matrix(lens)
    if lens.model == "opencv" and lens.stretch == "none":
        maps = cv2.initUndistortRectifyMap(lens.matrix, lens.dist, None, m, lens.size, cv2.CV_32FC1)
        return maps[0], maps[1]
    w, h = lens.size
    grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=-1).reshape(-1, 2)
    source = _from_ideal(_to_norm(grid.astype(np.float64), m), lens).reshape(h, w, 2)
    return source[..., 0].astype(np.float32), source[..., 1].astype(np.float32)


def correct_image(image: np.ndarray, lens: Lens) -> np.ndarray:
    lens = lens_for_size(lens, (image.shape[1], image.shape[0]))
    map_x, map_y = remap_tables(lens)
    return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR)


def _frame_rate(video: Path) -> str:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries"]
        + ["stream=avg_frame_rate,r_frame_rate", "-of", "json", str(video)],
        capture_output=True,
        text=True,
        check=True,
    )
    stream = json.loads(out.stdout)["streams"][0]
    for key in ("avg_frame_rate", "r_frame_rate"):
        num, _, den = str(stream.get(key, "0/0")).partition("/")
        if float(num) > 0 and float(den or 1) > 0:
            return f"{num}/{den or 1}"
    raise ValueError(f"No frame rate in {video}")


def corrected_lens(lens: Lens) -> Lens:
    """Camera of the corrected image: the output matrix and no distortion."""
    m = output_matrix(lens)
    return replace(
        lens,
        fx=m[0, 0],
        fy=m[1, 1],
        cx=m[0, 2],
        cy=m[1, 2],
        k1=0,
        k2=0,
        k3=0,
        k4=0,
        p1=0,
        p2=0,
        model="opencv",
        stretch="none",
        zoom=1.0,
    )


def correct_video(
    source: str | Path,
    target: str | Path,
    lens: Lens,
    progress: Callable[[int, int], None] | None = None,
) -> int:
    """Write the corrected video (same frame count and rate, audio kept).

    Also writes ``<target stem>_intrinsics.toml`` for the corrected image.
    Returns the number of frames.
    """
    source, target = Path(source), Path(target)
    if target.resolve() == source.resolve():
        raise ValueError("The corrected video cannot overwrite the source.")
    cap = cv2.VideoCapture(str(source))
    ok, frame = cap.read()
    if not ok:
        cap.release()
        raise ValueError(f"Cannot read {source}")
    h, w = frame.shape[:2]
    lens = lens_for_size(lens, (w, h))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    maps = remap_tables(lens)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f"{target.stem}.part.mp4")
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24"]
    command += ["-s", f"{w}x{h}", "-framerate", _frame_rate(source), "-i", "-"]
    command += ["-i", str(source), "-map", "0:v:0", "-map", "1:a?", "-c:a", "aac"]
    command += ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]
    command += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(partial)]
    count = 0
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        assert process.stdin is not None
        while ok:
            process.stdin.write(cv2.remap(frame, maps[0], maps[1], cv2.INTER_LINEAR).tobytes())
            count += 1
            if progress:
                progress(count, max(total, count))
            ok, frame = cap.read()
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError(f"ffmpeg failed on {source.name}")
        partial.replace(target)
    finally:
        cap.release()
        if process.poll() is None:
            process.kill()
        partial.unlink(missing_ok=True)
    save_lens(
        target.with_name(f"{target.stem}_intrinsics.toml"),
        corrected_lens(lens),
        note=f"Camera of the corrected video {target.name} (distortion already removed)",
    )
    return count


def correct_table(source: str | Path, target: str | Path, lens: Lens) -> int:
    """Correct every ``<name>_x`` / ``<name>_y`` pair of a pixel CSV/DAT file.

    Other columns are copied as written. Returns the number of corrected points.
    """
    source, target = Path(source), Path(target)
    with open(source, encoding="utf-8", errors="replace") as handle:
        header = handle.readline()
    sep = ";" if header.count(";") > header.count(",") else ","
    table = pd.read_csv(source, sep=sep, dtype=str, keep_default_na=False)
    pairs = [
        (c, f"{c[:-2]}_y") for c in table.columns if c.endswith("_x") and f"{c[:-2]}_y" in table
    ]
    if not pairs:
        raise ValueError(f"{source.name}: no <name>_x / <name>_y columns")
    lens = lens_for_size(lens, None)
    count = 0
    for x_name, y_name in pairs:
        xy = np.column_stack(
            [pd.to_numeric(table[c], errors="coerce").to_numpy(float) for c in (x_name, y_name)]
        )
        valid = np.isfinite(xy).all(axis=1) & ~(xy == 0).all(axis=1)  # 0,0 = not marked
        if not valid.any():
            continue
        fixed = undistort_points(xy[valid], lens)
        table.loc[valid, x_name] = [f"{v:.3f}" for v in fixed[:, 0]]
        table.loc[valid, y_name] = [f"{v:.3f}" for v in fixed[:, 1]]
        count += int(valid.sum())
    target.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(target, sep=sep, index=False)
    return count


def list_inputs(path: str | Path, extensions: tuple[str, ...]) -> list[Path]:
    path = Path(path)
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in extensions)
    if not path.is_file():
        raise FileNotFoundError(path)
    return [path]


def correct_videos(
    videos: Sequence[Path],
    out_dir: Path,
    lens_for: Callable[[Path], Lens],
    progress: Callable[[Path, int, int], None] | None = None,
) -> list[str]:
    """Correct every video; a bad file is reported and the others still run.

    Writes ``<stem>_lens_used.toml`` next to each result (use it for the CSV files).
    Returns one message per failed video.
    """
    failures: list[str] = []
    for video in videos:

        def report(done: int, total: int, name: Path = video) -> None:
            if progress:
                progress(name, done, total)

        try:
            lens = lens_for(video)
            target = out_dir / f"{video.stem}_undistorted.mp4"
            correct_video(video, target, lens, report)
            save_lens(out_dir / f"{video.stem}_lens_used.toml", lens)
        except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
            if str(error) == "cancelled":
                raise
            failures.append(f"{video.name}: {error}")
    return failures


def default_output_dir(source: str | Path, prefix: str) -> Path:
    source = Path(source)
    parent = source if source.is_dir() else source.parent
    return parent / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}"


def parse_size(text: str) -> tuple[int, int]:
    found = re.fullmatch(r"\s*(\d+)\s*[xX]\s*(\d+)\s*", text)
    if not found:
        raise argparse.ArgumentTypeError(f"size must be WIDTHxHEIGHT, got {text!r}")
    return int(found[1]), int(found[2])


def print_progress(done: int, total: int) -> None:
    if done % 100 == 0 or done == total:
        print(f"  {done}/{total} frames")


# ----------------------------------------------------------------------- CLI


def _cmd_fit(args: argparse.Namespace) -> None:
    if args.lines:
        lines, size = load_lines(args.lines)
    else:
        if not args.input:
            raise SystemExit("--auto needs -i VIDEO")
        image = median_frame(args.input) if args.input.suffix.lower() in VIDEO_EXTENSIONS else None
        image = image if image is not None else read_frame(args.input)
        size = (image.shape[1], image.shape[0])
        candidates = detect_lines(image)
        preset = resolve_preset(args.preset, args.input, size) if args.preset else None
        chosen = suggest_lines(candidates, size, preset=preset)
        lines = [c for c, keep in zip(candidates, chosen, strict=True) if keep]
        print(f"auto: {len(lines)} of {len(candidates)} candidate lines used (check the preview)")
    preset = resolve_preset(args.preset, args.input, size) if args.preset else None
    result = fit_lines(
        lines, size, focal=args.focal, model=args.model, fit_center=args.center, preset=preset
    )
    if args.auto:
        result.warnings.append(AUTO_WARNING)
    print(result.summary())
    out = save_lens(args.output, result.lens, note=f"plumb-line fit, {len(lines)} lines")
    save_lines(out.with_name(f"{out.stem}_lines.json"), lines, size)
    print(f"saved {out}")
    if args.input:
        image = read_frame(args.input)
        preview = out.with_name(f"{out.stem}_preview.jpg")
        drawn = image.copy()
        for line in lines:
            cv2.polylines(drawn, [line.astype(np.int32)], False, (0, 255, 0), 2)
        cv2.imwrite(str(preview), np.hstack((drawn, correct_image(image, result.lens))))
        print(f"preview (left: lines used, right: corrected): {preview}")


def _lens_from_args(args: argparse.Namespace, video: Path | None, size: Any = None) -> Lens:
    if args.params:
        return load_lens(args.params)
    if video is not None:
        frame = read_frame(video)
        size = (frame.shape[1], frame.shape[0])
    if size is None:
        raise ValueError("A preset needs the image size: pass --video or --size.")
    if args.preset == "auto" and video is None:
        raise ValueError("--preset auto needs the original video (--video).")
    lens = resolve_preset(args.preset, video or "", size)
    return replace(lens, zoom=args.zoom)


def _cmd_presets(args: argparse.Namespace) -> None:
    print("\n".join(list_presets()))


def _cmd_detect(args: argparse.Namespace) -> None:
    info = read_camera_info(args.input)
    print(describe(info))
    for key, value in info.items():
        print(f"  {key}: {value}")
    frame = read_frame(args.input)
    print(f"suggested preset: {suggest_preset(info, (frame.shape[1], frame.shape[0])) or 'none'}")


def _cmd_video(args: argparse.Namespace) -> None:
    videos = list_inputs(args.input, VIDEO_EXTENSIONS)
    out_dir = args.output or default_output_dir(args.input, "vaila_lensdistort")

    def lens_for(video: Path) -> Lens:
        lens = _lens_from_args(args, video)
        return replace(lens, zoom=args.zoom) if args.zoom != 1.0 else lens

    def report(video: Path, done: int, total: int) -> None:
        if done == 1:
            print(f"{video.name}:")
        print_progress(done, total)

    failures = correct_videos(videos, out_dir, lens_for, report)
    print(f"output: {out_dir}")
    if failures:
        raise RuntimeError(f"{len(failures)} of {len(videos)} failed:\n  " + "\n  ".join(failures))


def _cmd_csv(args: argparse.Namespace) -> None:
    size = args.size
    if args.video:
        frame = read_frame(args.video)
        size = (frame.shape[1], frame.shape[0])
    lens = _lens_from_args(args, args.video, size)
    if args.zoom != 1.0:
        lens = replace(lens, zoom=args.zoom)
    lens = lens_for_size(lens, size)
    out_dir = args.output or default_output_dir(args.input, "undistorted")
    for table in list_inputs(args.input, TABLE_EXTENSIONS):
        count = correct_table(table, out_dir / f"{table.stem}_undistorted.csv", lens)
        print(f"{table.name}: {count} points corrected")
    print(f"output: {out_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Lens distortion: fit from lines and remove it.")
    sub = parser.add_subparsers(dest="command")
    gui = sub.add_parser("gui", help="window to click lines (default)")
    gui.add_argument("-i", "--input", type=Path)
    fit = sub.add_parser("fit", help="estimate the lens from straight lines")
    fit.add_argument("-i", "--input", type=Path, help="video or image (also used for the preview)")
    source = fit.add_mutually_exclusive_group(required=True)
    source.add_argument("--lines", type=Path, help="lines JSON saved by the window")
    source.add_argument("--auto", action="store_true", help="detect the lines automatically")
    fit.add_argument("-o", "--output", type=Path, required=True, help="lens TOML to write")
    fit.add_argument("--model", choices=("auto", "k1", "k1k2"), default="auto")
    fit.add_argument("--focal", type=float, help="assumed focal in pixels (default width/2)")
    fit.add_argument("--center", action="store_true", help="also fit the optical centre")
    fit.add_argument("--preset", help="camera preset to refine (focal scale), or 'auto'")
    sub.add_parser("presets", help="list the camera presets")
    detect = sub.add_parser("detect", help="camera and lens mode of an original video")
    detect.add_argument("-i", "--input", type=Path, required=True)
    video = sub.add_parser("video", help="correct a video or a folder of videos")
    csv = sub.add_parser("csv", help="correct pixel CSV/DAT files")
    for command in (video, csv):
        command.add_argument("-i", "--input", type=Path, required=True)
        lens = command.add_mutually_exclusive_group(required=True)
        lens.add_argument("-p", "--params", type=Path, help="lens TOML")
        lens.add_argument("--preset", help="camera preset name, or 'auto' (from the metadata)")
        command.add_argument("--zoom", type=float, default=1.0, help="fisheye output zoom")
        command.add_argument("-o", "--output", type=Path, help="output folder")
    csv.add_argument("--size", type=parse_size, help="image size of the coordinates, WxH")
    csv.add_argument("--video", type=Path, help="video the coordinates came from (for its size)")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    handlers = {
        "fit": _cmd_fit,
        "video": _cmd_video,
        "csv": _cmd_csv,
        "presets": _cmd_presets,
        "detect": _cmd_detect,
    }
    if args.command in handlers:
        try:
            handlers[args.command](args)
        except (ValueError, FileNotFoundError, RuntimeError) as error:
            raise SystemExit(f"ERROR: {error}") from error
        return
    try:
        from .lens_distortion_gui import run_lens_distortion_gui
    except ImportError:
        from lens_distortion_gui import run_lens_distortion_gui  # ty: ignore[unresolved-import]
    run_lens_distortion_gui(getattr(args, "input", None))


if __name__ == "__main__":
    main()
