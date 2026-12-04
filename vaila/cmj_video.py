"""
===============================================================================
cmj_video.py
===============================================================================
Author: Prof. Paulo R. P. Santiago
Email: paulosantiago@usp.br
GitHub: https://github.com/vaila-multimodaltoolbox/vaila
Creation Date: 01 December 2026
Update Date: 02 December 2026
Version: 0.4.19
Python Version: 3.12

Description:
------------
Countermovement-jump (CMJ) analysis straight from the jump videos of a fixed camera,
with the metric scale given by a vertical reference (a striped range pole held at the jump
spot, see ``cmj_calibration.py``) instead of the shank length.

Per video (one "trial"):

1. ROI: the jump video is cropped to the geometry of the calibration video
   (``VerticalCalibration.crop`` -> OpenCV ``frame[y:y+h, x:x+w]`` + ``cv2.resize`` with
   INTER_LINEAR, exactly as ``resize_video`` does, stored with libx264 crf 10; identity when the
   video already has the size of the calibration video), so every pixel coordinate below is a
   calibration-video pixel and the calibration scale applies directly. Frame count and timing
   are kept.
2. Pose in ROI pixels: MediaPipe (heavy model, CPU, own process, ONE INDEPENDENT DETECTION PER
   FRAME: the temporal smoothing of the video mode flattens the flight parabola, see
   ``MEDIAPIPE_CONFIG_TOML``; ``--mp-config`` swaps in a markerless-batch TOML instead), or
   Sapiens2 / SAM 3D Body through ``cmj_ai.py`` (the last one also gives a body-model centre of
   mass). Poses are cached per backend AND configuration (a pose made with another
   configuration is never reused).
3. Optional take-off/landing from the SAM 3 silhouette (``--contacts sam3``) instead of the
   foot keypoints, and an optional floor-depth check (``--depth-check report``) of the
   athlete's sole row against the pole base row (YOLO26 depth). ``--depth-check apply`` (an
   explicit opt-in, never the default) multiplies the pole scale by that depth ratio.
4. The jump engine ``vaila_and_jump.process_mediapipe_data`` (``coords="pixel"``): the height
   (centre of mass from take-off, scaled by the pole), the flight-time height as a CHECK of it,
   power, and a gravity QC (the measured g of the flight against the FIXED 9.81 m/s^2; QC
   only, g is never changed and nothing is rescaled from it) and the HTML report of each jump.
5. ``cmj_video_report.html`` (one row per athlete: height, flight-time check, difference in cm,
   gravity QC), the team report of the folder (``vaila_and_jump.generate_team_report``) and
   ``cmj_video_results.csv``.

The pole is THE calibration reference and the METHOD (pose backend) is chosen by the user:
nothing here picks a method for you. ``compare`` is an expert diagnostic that only tabulates,
per method, the CoM height, the flight-time height (foot keypoints and SAM 3 silhouette when
present), their difference, the gravity QC and the runtime, in ``cmj_backend_comparison.csv/.html``.

Athlete data: body mass (needed by the engine for power), stature and frame rate are read from
``fichas_atletas.csv`` / ``athletes.csv``, ``fichas_atletas.json`` and ``<video stem>.json`` in the
video folder. ONLY these fields are read (key, mass, stature, fps, calibration video name); no
other field of the sheets is copied to any output. A missing mass needs ``--default-mass``
(the heights themselves do not depend on it, the engine requires it).

Usage:
------
    # 1) calibration (GUI; or non-interactive, see cmj_calibration.py)
    uv run --no-sync python -m vaila.cmj_video calibrate -i calib_cmj_bastao_crop_687_3_637_1072_1x.mp4

    # 2) analyse every jump video of the folder (calibration TOML next to the videos)
    uv run --no-sync python -m vaila.cmj_video run -i /data/jumps
    uv run --no-sync python -m vaila.cmj_video run -i /data/jumps --calib vaila_cmj_calibration.toml \
        -o /data/out --backend sapiens2 --contacts sam3 --depth-check report --default-mass 30

    # 3) expert diagnostic: tabulate methods side by side (it never picks one for you)
    uv run --no-sync python -m vaila.cmj_video compare -i /data/jumps \
        --backends mediapipe,yolo26depth,sapiens2 --contacts keypoints,sam3 \
        --scales shank,vertical_reference,vertical_reference+depth

    # monocular 3D (no pole scale): a focal length is required; --full-size gives the uncropped
    # video size for the principal point when the jump videos are already cropped
    uv run --no-sync python -m vaila.cmj_video run -i /data/jumps --backend yolo3d_mono \
        --focal-px 1314 --full-size 1920x1080

    # override the MediaPipe configuration (markerless batch TOML, video mode)
    uv run --no-sync python -m vaila.cmj_video run -i /data/jumps --mp-config my_markerless.toml

    # GUI (folder -> calibration -> options -> run)
    uv run --no-sync python vaila/vaila_and_jump.py   # data type 5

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
import csv
import hashlib
import html
import inspect
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import tomllib
import webbrowser
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from .cmj_calibration import (
        _CROP_NAME_RE as CROP_NAME_RE,
    )
    from .cmj_calibration import (
        CALIB_TOML_NAME,
        CropInfo,
        VerticalCalibration,
        read_video_frame,
        run_calibration_gui,
        video_geometry,
    )
    from .cmj_calibration import main as calibration_main
except ImportError:
    from cmj_calibration import (  # ty: ignore[unresolved-import]
        _CROP_NAME_RE as CROP_NAME_RE,
    )
    from cmj_calibration import (  # ty: ignore[unresolved-import]
        CALIB_TOML_NAME,
        CropInfo,
        VerticalCalibration,
        read_video_frame,
        run_calibration_gui,
        video_geometry,
    )
    from cmj_calibration import main as calibration_main  # ty: ignore[unresolved-import]

MODULE_VERSION = "0.4.19"
REPO_ROOT = Path(__file__).resolve().parent.parent

VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi")
BACKENDS = ("mediapipe", "yolo26depth", "sam3d", "sapiens2", "yolo3d_mono")  # cheapest first
POLE_BACKENDS = BACKENDS[:4]  # backends whose pixels are scaled by the pole
MONOCULAR_SCALE = "monocular_3d"  # scale label of yolo3d_mono (metric units, no pole)
CONTACT_SOURCES = ("keypoints", "sam3")
# Where the take-off/landing of a metric (monocular 3D) pose come from with keypoint contacts:
# the 3D feet carry the depth noise of the model, so the events are read on the 2D MediaPipe
# feet of the same ROI that feed the monocular 3D (same engine, same refined foot logic).
MONO_PIXEL_EVENTS_SOURCE = "keypoints (2D MediaPipe feet of the monocular input)"
# yolo26depth maps COCO-17 to MediaPipe-33 with heel and foot_index = ankle (no toe point).
ANKLE_EVENTS_SOURCE = (
    "keypoints (ankle: COCO-17 has no toe point; take-off early, heights biased up)"
)
ANKLE_EVENTS_NOTE = (
    "REVIEW: yolo26depth with keypoint contacts reads the ankle (COCO-17 has no toe point); the "
    "ankle lifts with the heel before toe-off, so take-off is early and heights are biased up "
    "(the flight check uses the same events, so it agrees with them). "
    "Use --contacts sam3 for this method."
)
ANKLE_EVENTS_WARNING = (
    "WARNING: yolo26depth + --contacts keypoints reads the ankle (COCO-17 has no toe point): "
    "take-off early, heights biased up; trials are labelled manual_review. Use --contacts sam3."
)
PLAUSIBLE_STATUSES = ("plausible", "very_high_plausible")
DEPTH_CHECKS = ("off", "report", "apply")
SCALE_COMBOS = ("shank", "vertical_reference", "vertical_reference+depth")
DEFAULT_COMPARE_SCALES = ("vertical_reference",)
DEFAULT_SHANK_LENGTH_M = 0.40
G_FIXED_M_S2 = 9.81  # g is fixed; the gravity fit of the flight is a QC only
GRAVITY_QC_LABEL = "QC only \u2014 g fixed at 9.81 m/s\u00b2"
MEDIAPIPE_DEVICE = os.environ.get("VAILA_CMJ_MEDIAPIPE_DEVICE", "cpu")
# Default MediaPipe configuration of the CMJ analysis: ONE INDEPENDENT DETECTION PER FRAME
# (PoseLandmarker IMAGE mode, heavy model). The vailá markerless batch (VIDEO mode) runs
# MediaPipe's temporal landmark smoothing, which flattens the flight parabola of a jump:
# on the 4 test videos with the real calibration the gravity check gave g = 0.76-0.79 x 9.81
# there and 0.91-0.97 x 9.81 with per-frame detection (take-off/landing frames within 3
# frames). The batch flags apply_filtering, static_image_mode and the [scientific_robustness]
# tracker are not read by its process_video, and estimate_occluded changed nothing here.
ROI_METHOD = "opencv-crop-linear-v2"  # version of the ROI cache (v1 = ffmpeg crop, 2 px off)
MEDIAPIPE_CONFIG_KEY = "mediapipe-image-v2"
MEDIAPIPE_CONFIG_TOML = """\
# vailá CMJ video: default MediaPipe configuration (cmj_video.py)
[cmj_mediapipe]
version = 2
# one independent detection per frame, no temporal tracking/smoothing between frames
running_mode = "image"
model = "pose_landmarker_heavy"
model_complexity = 2
min_pose_detection_confidence = 0.1
min_pose_presence_confidence = 0.1
# up to 3 people per frame; the pose kept is the one whose foot midpoint (ankles, heels and
# toes) is nearest the calibration spot (spot_x_px, floor_row_px); without a spot, the first
num_poses = 3
delegate = "cpu"
# columns: frame_index + <landmark>_x/_y (pixels of the ROI video) + <landmark>_z (raw)
"""
MP33_NAMES: tuple[str, ...] = (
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
)
DEPTH_FRAME_INDEX = 15
DEPTH_BASELINE_FRAMES = (10, 20)  # foot-index fallback window
DEPTH_SOLE_FRAMES = (10, 40)  # silhouette sole-row window
IMPORT_BACKEND_FILE = "{backend}_mp33.csv"
IMPORT_SILHOUETTE_FILE = "silhouette.csv"
RESULT_MARKER = "RESULT_HTML:"

# Fields read from the athlete sheets (nothing else is ever read).
_MASS_KEYS = ("mass_kg", "massa_corporal_kg", "massa_kg")
_STATURE_KEYS = ("stature_cm", "estatura_total_cm")
_FPS_KEYS = ("fps", "video_fps")
_FULL_W_KEYS = ("video_largura_px",)  # technical fields: size of the uncropped video
_FULL_H_KEYS = ("video_altura_px",)
_VIDEO_KEYS = ("video_mp4",)
_ID_KEYS = ("sample_id",)
_CALIB_KEYS = ("video_calibracao_mp4", "video_calibracao")
_SHEET_CSV_NAMES = ("fichas_atletas.csv", "athletes.csv")
_SHEET_JSON_NAMES = ("fichas_atletas.json", "athletes.json")


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def _to_float(value: Any) -> float | None:
    """Float from a number or text ("34,05", "919001/7666"); ``None`` for empty/invalid."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        out = float(value)
        return out if math.isfinite(out) else None
    text = str(value).strip().replace(" ", "")
    if not text:
        return None
    try:
        if "/" in text:
            num, den = text.split("/", 1)
            out = float(num.replace(",", ".")) / float(den.replace(",", "."))
        else:
            out = float(text.replace(",", ".") if "." not in text else text.replace(",", ""))
    except (ValueError, ZeroDivisionError):
        return None
    return out if math.isfinite(out) else None


def _fnum(value: Any) -> float:
    """Float or NaN (for table columns)."""
    out = _to_float(value)
    return float("nan") if out is None else out


def _stem_of(name: Any) -> str:
    return Path(str(name).strip()).stem


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _toml_literal(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    return json.dumps(str(value))


# ----------------------------------------------------------------------------
# Athlete sheets (whitelisted fields only)
# ----------------------------------------------------------------------------
@dataclass
class AthleteInfo:
    """What the analysis needs about one athlete; everything is optional."""

    key: str
    mass_kg: float | None = None
    stature_cm: float | None = None
    fps: float | None = None
    full_w_px: float | None = None
    full_h_px: float | None = None

    def fill_from(self, other: AthleteInfo) -> None:
        """Take the fields still missing here from ``other`` (earlier sources win)."""
        for name in ("mass_kg", "stature_cm", "fps", "full_w_px", "full_h_px"):
            if getattr(self, name) is None and getattr(other, name) is not None:
                setattr(self, name, getattr(other, name))


def _find_first(obj: Any, keys: Sequence[str]) -> Any:
    """First non-empty scalar stored under one of ``keys`` (depth first); calibration
    sub-trees are skipped so their fps/size are never mistaken for the athlete's."""
    if isinstance(obj, Mapping):
        for key in keys:
            value = obj.get(key)
            if value is not None and not isinstance(value, (Mapping, list)) and value != "":
                return value
        for name, value in obj.items():
            if name in _CALIB_KEYS:
                continue
            found = _find_first(value, keys)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _find_first(item, keys)
            if found is not None:
                return found
    return None


def _find_calibration_names(obj: Any) -> set[str]:
    """Names of the calibration videos referenced in a sheet (``video_calibracao*`` keys)."""
    names: set[str] = set()
    if isinstance(obj, Mapping):
        for name, value in obj.items():
            if name in _CALIB_KEYS:
                if isinstance(value, str) and value.strip():
                    names.add(Path(value.strip()).name)
                elif isinstance(value, Mapping):
                    arq = value.get("arquivo")
                    if isinstance(arq, str) and arq.strip():
                        names.add(Path(arq.strip()).name)
            elif isinstance(value, (Mapping, list)):
                names |= _find_calibration_names(value)
    elif isinstance(obj, list):
        for item in obj:
            names |= _find_calibration_names(item)
    return names


def _athlete_from_obj(obj: Mapping[str, Any], default_key: str | None) -> AthleteInfo | None:
    video = _find_first(obj, _VIDEO_KEYS)
    sample = _find_first(obj, _ID_KEYS)
    key = _stem_of(video) if video else (str(sample).strip() if sample else default_key)
    if not key:
        return None
    return AthleteInfo(
        key=key,
        mass_kg=_to_float(_find_first(obj, _MASS_KEYS)),
        stature_cm=_to_float(_find_first(obj, _STATURE_KEYS)),
        fps=_to_float(_find_first(obj, _FPS_KEYS)),
        full_w_px=_to_float(_find_first(obj, _FULL_W_KEYS)),
        full_h_px=_to_float(_find_first(obj, _FULL_H_KEYS)),
    )


def _read_csv_sheet(path: Path) -> tuple[list[AthleteInfo], set[str]]:
    """Whitelisted columns of a sheet CSV (other columns are dropped at read time)."""
    wanted = set(
        _MASS_KEYS
        + _STATURE_KEYS
        + _FPS_KEYS
        + _FULL_W_KEYS
        + _FULL_H_KEYS
        + _VIDEO_KEYS
        + _ID_KEYS
        + _CALIB_KEYS
    )
    out: list[AthleteInfo] = []
    calib: set[str] = set()
    with open(path, encoding="utf-8-sig", newline="") as fh:
        head = fh.readline()
        fh.seek(0)
        delimiter = ";" if head.count(";") > head.count(",") else ","
        reader = csv.DictReader(fh, delimiter=delimiter)
        for raw in reader:
            row = {k: v for k, v in raw.items() if k in wanted}
            for name in _CALIB_KEYS:
                if row.get(name):
                    calib.add(Path(str(row[name]).strip()).name)
            info = _athlete_from_obj(row, None)
            if info is not None:
                out.append(info)
    return out, calib


def _load_json_file(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _sheet_sources(folder: Path) -> tuple[list[AthleteInfo], set[str]]:
    """All athletes of the CSV then JSON sheets, in priority order, plus calibration names."""
    infos: list[AthleteInfo] = []
    calib: set[str] = set()
    for name in _SHEET_CSV_NAMES:
        path = folder / name
        if path.is_file():
            try:
                rows, names = _read_csv_sheet(path)
            except (OSError, csv.Error, UnicodeDecodeError) as exc:
                print(f"Warning: cannot read {name}: {exc}")
                continue
            infos += rows
            calib |= names
    for name in _SHEET_JSON_NAMES:
        path = folder / name
        if not path.is_file():
            continue
        data = _load_json_file(path)
        if data is None:
            print(f"Warning: cannot read {name}")
            continue
        calib |= _find_calibration_names(data)
        entries = data.get("atletas") if isinstance(data, Mapping) else None
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, Mapping):
                    info = _athlete_from_obj(entry, None)
                    if info is not None:
                        infos.append(info)
        elif isinstance(data, Mapping):
            info = _athlete_from_obj(data, None)
            if info is not None:
                infos.append(info)
    return infos, calib


def find_calibration_names(folder) -> set[str]:
    """Calibration video names referenced by the sheets of ``folder`` (may be empty)."""
    return _sheet_sources(Path(folder))[1]


def load_athletes_table(folder) -> dict[str, AthleteInfo]:
    """Athletes of ``folder`` by key (video stem): mass, stature, fps.

    Sources in priority order: ``fichas_atletas.csv`` / ``athletes.csv``, then
    ``fichas_atletas.json``, then one sidecar ``<stem>.json`` per video. A value found in an
    earlier source is never replaced. Only the whitelisted fields are read.
    """
    folder = Path(folder)
    table: dict[str, AthleteInfo] = {}

    def _merge(info: AthleteInfo) -> None:
        if info.key in table:
            table[info.key].fill_from(info)
        else:
            table[info.key] = info

    infos, _ = _sheet_sources(folder)
    for info in infos:
        _merge(info)
    sheet_json = {n.lower() for n in _SHEET_JSON_NAMES}
    for path in sorted(folder.glob("*.json")):
        if path.name.lower() in sheet_json or path.name.startswith("."):
            continue
        data = _load_json_file(path)
        if not isinstance(data, Mapping):
            continue
        info = _athlete_from_obj(data, path.stem)
        if info is not None:
            if info.key != path.stem and path.stem in table:
                _merge(
                    AthleteInfo(
                        path.stem,
                        info.mass_kg,
                        info.stature_cm,
                        info.fps,
                        info.full_w_px,
                        info.full_h_px,
                    )
                )
            _merge(info)
    return table


# ----------------------------------------------------------------------------
# Trials
# ----------------------------------------------------------------------------
@dataclass
class Trial:
    """One jump video with the athlete data the analysis needs."""

    video: Path
    stem: str
    mass_kg: float | None
    fps: float | None
    stature_cm: float | None = None
    fps_source: str = "none"
    mass_source: str = "none"
    athlete_key: str | None = None  # key of the matched sheet row (the athlete's name in reports)
    full_w_px: float | None = None  # size of the uncropped video, from the sheet
    full_h_px: float | None = None

    @property
    def athlete(self) -> str:
        """Name used in the reports: the sheet key when matched, else the file stem."""
        return self.athlete_key or self.stem


def _is_calibration_name(name: str, calib_names: Iterable[str]) -> bool:
    low = name.lower()
    return "calib" in low or name in set(calib_names)


_ROI_SUFFIX_RE = re.compile(r"_roi$", re.IGNORECASE)


def strip_vaila_suffixes(stem: str) -> str:
    """Stem without the suffixes the vailá tools add: ``_crop_X_Y_W_H_Sx...`` (and whatever
    follows it) and ``_roi``."""
    out = stem
    for _ in range(4):
        before = out
        m = CROP_NAME_RE.search(out)
        if m:
            out = out[: m.start()]
        out = _ROI_SUFFIX_RE.sub("", out)
        if out == before:
            break
    return out


def match_athlete(
    stem: str, table: Mapping[str, AthleteInfo]
) -> tuple[AthleteInfo | None, str, str | None]:
    """Sheet row of a video: ``(info, how, warning)``.

    In order: (a) the exact stem; (b) the stem with the vailá suffixes stripped
    (``strip_vaila_suffixes``); (c) the unique sheet key that is a prefix of the stem (or of the
    stripped stem). Several prefix keys are ambiguous: no match and a warning.
    """
    if stem in table:
        return table[stem], "exact", None
    stripped = strip_vaila_suffixes(stem)
    if stripped and stripped in table:
        return table[stripped], "stripped", None
    candidates = sorted({k for k in table if k and (stripped.startswith(k) or stem.startswith(k))})
    if len(candidates) == 1:
        return table[candidates[0]], "prefix", None
    if len(candidates) > 1:
        return (
            None,
            "none",
            f"{stem}: ambiguous sheet match ({', '.join(candidates)}); no athlete data used",
        )
    return None, "none", None


def discover_trials(
    folder,
    calib: VerticalCalibration,
    *,
    athletes: Mapping[str, AthleteInfo] | None = None,
    default_mass_kg: float | None = None,
) -> list[Trial]:
    """Jump videos (not recursive) of ``folder`` with mass/fps resolved.

    Excluded: the calibration video (``calib.calibration_video``, any video referenced as
    calibration in the sheets, names containing "calib"), files ending in ``_roi``, hidden
    files and anything inside ``processed_*`` folders. fps priority: sheet > calibration TOML
    > container; ``fps_source`` records which one was used. Mass: sheet (``mass_source`` =
    ``"sheet:exact|stripped|prefix"``, see ``match_athlete``), else ``default_mass_kg``, else
    ``None``. ``Trial.athlete_key`` is the matched sheet key.
    """
    folder = Path(folder)
    table = dict(athletes) if athletes is not None else load_athletes_table(folder)
    excluded = set(find_calibration_names(folder))
    excluded.add(Path(calib.calibration_video).name)
    trials: list[Trial] = []
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        if path.name.startswith(".") or path.stem.lower().endswith("_roi"):
            continue
        if any(part.startswith("processed_") for part in path.relative_to(folder).parts[:-1]):
            continue
        if _is_calibration_name(path.name, excluded):
            continue
        info, how, warning = match_athlete(path.stem, table)
        if warning:
            print(f"Warning: {warning}")
        fps, fps_source = None, "none"
        if info is not None and info.fps and info.fps > 0:
            fps, fps_source = info.fps, "sheet"
        elif calib.fps and calib.fps > 0:
            fps, fps_source = float(calib.fps), "calibration"
        else:
            try:
                _w, _h, container_fps, _n = video_geometry(path)
            except RuntimeError:
                container_fps = 0.0
            if container_fps > 0:
                fps, fps_source = container_fps, "container"
        mass, mass_source = None, "none"
        if info is not None and info.mass_kg and info.mass_kg > 0:
            mass, mass_source = info.mass_kg, f"sheet:{how}"
        elif default_mass_kg and default_mass_kg > 0:
            mass, mass_source = float(default_mass_kg), "default"
        trials.append(
            Trial(
                video=path,
                stem=path.stem,
                mass_kg=mass,
                fps=fps,
                stature_cm=info.stature_cm if info else None,
                fps_source=fps_source,
                mass_source=mass_source,
                athlete_key=info.key if info else None,
                full_w_px=info.full_w_px if info else None,
                full_h_px=info.full_h_px if info else None,
            )
        )
    return trials


# ----------------------------------------------------------------------------
# ROI video
# ----------------------------------------------------------------------------
def prepare_roi_video(video, calib: VerticalCalibration, workdir) -> tuple[Path, str]:
    """Video in the geometry of the calibration video.

    Returns ``(path, method)``: ``"identity"`` (the video already has the calibration size),
    ``"crop"`` (made now) or ``"crop-cached"`` (existing ROI file reused). The ROI is made like
    ``resize_video`` does: OpenCV ``frame[y:y+h, x:x+w]`` + ``cv2.resize(INTER_LINEAR)`` (zero
    shift against the tool that made the calibration video), encoded by ffmpeg at crf 10. The
    cache is keyed by ``ROI_METHOD`` and the crop. Raises ``ValueError`` when the video can be
    neither used as is nor cropped, and ``RuntimeError`` when the result has a different size or
    frame count.
    """
    video = Path(video)
    workdir = Path(workdir)
    cal_w, cal_h = int(calib.video_width_px), int(calib.video_height_px)
    w, h, _fps, n_frames = video_geometry(video)
    if w <= 0 or h <= 0:
        raise ValueError(f"cannot read the geometry of {video.name}")
    if (w, h) == (cal_w, cal_h):
        return video, "identity"
    crop = calib.crop
    if crop is None:
        raise ValueError(
            f"{video.name} is {w}x{h} but the calibration video is {cal_w}x{cal_h} and the "
            "calibration has no crop geometry: use jump videos with the size of the calibration "
            "video, or a calibration video named ..._crop_X_Y_W_H_Sx or with a "
            "<stem>_metadata.json next to it, then calibrate again."
        )
    if crop.full_w and crop.full_h and (w, h) != (int(crop.full_w), int(crop.full_h)):
        raise ValueError(
            f"{video.name} is {w}x{h}, not the full frame {crop.full_w}x{crop.full_h} the "
            f"calibration crop was made from, and not the calibration size {cal_w}x{cal_h}."
        )
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found: install ffmpeg to write the ROI videos")
    workdir.mkdir(parents=True, exist_ok=True)
    out = workdir / f"{video.stem}_roi.mp4"
    marker = workdir / f"{video.stem}_roi.json"
    key = {"method": ROI_METHOD, "crop": crop.to_dict(), "size": [cal_w, cal_h]}

    def _matches(path: Path) -> bool:
        try:
            ow, oh, _f, on = video_geometry(path)
        except RuntimeError:
            return False
        return (ow, oh) == (cal_w, cal_h) and on == n_frames

    if (
        out.is_file()
        and out.stat().st_mtime >= video.stat().st_mtime
        and _load_json_file(marker) == key  # an ROI made by another method is never reused
        and _matches(out)
    ):
        return out, "crop-cached"
    _write_roi_opencv(video, out, crop, (cal_w, cal_h), ffmpeg)
    ow, oh, _f, on = video_geometry(out)
    if (ow, oh) != (cal_w, cal_h):
        raise RuntimeError(f"ROI of {video.name} is {ow}x{oh}, expected {cal_w}x{cal_h}")
    if on != n_frames:
        raise RuntimeError(
            f"ROI of {video.name} has {on} frames, the source has {n_frames}: timing would be wrong"
        )
    marker.write_text(json.dumps(key, indent=2), encoding="utf-8")
    return out, "crop"


def crop_rect(crop: CropInfo, width: int, height: int) -> tuple[int, int, int, int]:
    """Integer ``(x, y, w, h)`` of the crop in a ``width`` x ``height`` frame, with the clamping
    of ``resize_video.resize_with_opencv`` (``int()`` truncation, inside the frame)."""
    x = max(0, min(int(crop.x), width - 1))
    y = max(0, min(int(crop.y), height - 1))
    w = max(1, min(int(crop.w), width - x))
    h = max(1, min(int(crop.h), height - y))
    return x, y, w, h


def _write_roi_opencv(video: Path, out: Path, crop: CropInfo, size: tuple[int, int], ffmpeg: str):
    """ROI video made exactly like ``resize_video``: ``frame[y:y+h, x:x+w]`` then
    ``cv2.resize(..., size, interpolation=cv2.INTER_LINEAR)``, every frame, no frame dropped.
    The frames are piped to ffmpeg (libx264, crf 10) so the video is stored at high quality."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
    x, y, w, h = crop_rect(crop, width, height)
    ow, oh = size
    pix_fmt = "yuv420p" if ow % 2 == 0 and oh % 2 == 0 else "yuv444p"
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{ow}x{oh}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "10",
        "-preset",
        "fast",
        "-pix_fmt",
        pix_fmt,
        "-an",
        str(out),
    ]
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    assert proc.stdin is not None and proc.stderr is not None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            roi = frame[y : y + h, x : x + w]
            if (roi.shape[1], roi.shape[0]) != (ow, oh):
                roi = cv2.resize(roi, (ow, oh), interpolation=cv2.INTER_LINEAR)
            proc.stdin.write(roi.tobytes())
    except BrokenPipeError:
        pass
    finally:
        cap.release()
        with contextlib.suppress(BrokenPipeError, OSError):
            proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace")
    proc.stderr.close()
    if proc.wait() != 0 or not out.is_file():
        raise RuntimeError(f"ffmpeg failed writing the ROI of {video.name}: {err.strip()[-400:]}")


# ----------------------------------------------------------------------------
# Pose backends
# ----------------------------------------------------------------------------
@dataclass
class PoseOutput:
    """Pose table (ROI pixels, ``frame_index`` + ``<mp33>_x/_y/_z`` [+ cg_x, cg_y]) and meta."""

    df: pd.DataFrame
    source: str
    runtime_s: float
    person_id: int | None = None
    sam_dir: Path | None = None
    notes: list[str] = field(default_factory=list)
    cached: bool = False
    provenance: str = "computed"  # "computed" | "imported"
    units: str = "px"  # "px" (ROI pixels, scaled by the pole) | "m" (metric, no pole)
    meta: dict[str, Any] = field(default_factory=dict)  # scale provenance of a metric pose


@dataclass
class FocalSpec:
    """Where the focal length of the monocular 3D method comes from (one of three)."""

    focal_px: float | None = None
    intrinsics_toml: Path | None = None
    from_pole: bool = False
    full_size: tuple[int, int] | None = None  # (width, height) of the uncropped video

    def is_set(self) -> bool:
        return bool(self.focal_px) or self.intrinsics_toml is not None or self.from_pole


FOCAL_REQUIRED_MESSAGE = (
    "the monocular 3D method needs a focal length (a guess from the image size makes heights "
    "40-47 % low): give --focal-px, --intrinsics-toml (Chessboard Calib TOML) or "
    "--focal-from-pole (derived from the pole, not independent)"
)


def parse_full_size(text) -> tuple[int, int]:
    """``"1920x1080"`` (or ``"1920,1080"``, or a pair) -> ``(1920, 1080)``."""
    if isinstance(text, (tuple, list)) and len(text) == 2:
        w, h = text
    else:
        parts = re.split(r"[xX,]", str(text).strip())
        if len(parts) != 2:
            raise ValueError(f"--full-size must look like 1920x1080, got {text!r}")
        w, h = parts
    wf, hf = _to_float(w), _to_float(h)
    if wf is None or hf is None or wf < 2 or hf < 2:
        raise ValueError(f"--full-size must look like 1920x1080, got {text!r}")
    return int(round(wf)), int(round(hf))


def make_focal_spec(
    focal_px=None, intrinsics_toml=None, focal_from_pole=False, full_size=None
) -> FocalSpec | None:
    """``FocalSpec`` from the CLI/GUI values (``None`` when none was given)."""
    value = _to_float(focal_px) if focal_px not in (None, "") else None
    if focal_px not in (None, "") and (value is None or value <= 0):
        raise ValueError(f"--focal-px must be a positive number of pixels, got {focal_px!r}")
    toml_path = None
    if intrinsics_toml:
        toml_path = Path(intrinsics_toml)
        if not toml_path.is_file():
            raise FileNotFoundError(f"--intrinsics-toml not found: {toml_path}")
    size = parse_full_size(full_size) if full_size not in (None, "") else None
    spec = FocalSpec(value, toml_path, bool(focal_from_pole), size)
    return spec if spec.is_set() else None


def read_intrinsics_fx(path) -> float:
    """``fx`` of a Chessboard Calib intrinsics TOML (same format as
    ``chessboard_calib.load_intrinsics_toml``: keys at the top or in one table)."""
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    flat: dict[str, Any] = {}
    for key, value in data.items():
        if isinstance(value, dict):
            flat.update(value)
        else:
            flat[key] = value
    fx = _to_float(flat.get("fx"))
    if fx is None or fx <= 0:
        raise ValueError(f"{path}: no positive fx in the intrinsics TOML")
    return fx


def _cmj_ai():
    """Lazy import of the optional AI backends with a clear error when missing."""
    try:
        try:
            from . import cmj_ai
        except ImportError:
            import cmj_ai  # ty: ignore[unresolved-import]
    except ImportError as exc:
        raise RuntimeError(
            f"the AI backends need vaila/cmj_ai.py and its dependencies ({exc}); "
            "use --backend mediapipe or install the optional stacks (uv sync --extra sam ...)"
        ) from exc
    return cmj_ai


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def _mediapipe_model_path() -> str:
    model = Path(__file__).resolve().parent / "models" / "pose_landmarker_heavy.task"
    if model.is_file():
        return str(model)
    try:
        from .markerless_2d_analysis import get_model_path
    except ImportError:
        from markerless_2d_analysis import get_model_path  # ty: ignore[unresolved-import]
    return str(get_model_path(2))


def _pick_pose_nearest_spot(
    poses: Sequence[Any], width: int, height: int, spot_xy: tuple[float, float] | None
) -> int:
    """Index of the pose whose foot midpoint (ankles, heels, toes) is nearest the spot."""
    if spot_xy is None or len(poses) <= 1:
        return 0
    best, best_d = 0, float("inf")
    for i, pose in enumerate(poses):
        pts = np.array([[pose[k].x * width, pose[k].y * height] for k in range(27, 33)])
        d = float(np.hypot(pts[:, 0].mean() - spot_xy[0], pts[:, 1].mean() - spot_xy[1]))
        if d < best_d:
            best, best_d = i, d
    return best


def mediapipe_image_pose(
    roi_video, out_csv, spot_xy: tuple[float, float] | None = None
) -> dict[str, Any]:
    """MediaPipe pose, one independent detection per frame (see ``MEDIAPIPE_CONFIG_TOML``).

    Up to 3 people are detected per frame and the one whose foot midpoint is nearest
    ``spot_xy`` is kept. Writes ``frame_index`` + ``<landmark>_x/_y`` (ROI pixels) +
    ``<landmark>_z`` (raw MediaPipe) to ``out_csv``; frames without a detection are NaN.
    Returns the frame counts (``frames_without_pose``, ``frames_multi_pose``).
    """
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=_mediapipe_model_path(), delegate=BaseOptions.Delegate.CPU
        ),
        running_mode=RunningMode.IMAGE,
        min_pose_detection_confidence=0.1,
        min_pose_presence_confidence=0.1,
        min_tracking_confidence=0.1,
        num_poses=3,
    )
    cap = cv2.VideoCapture(str(roi_video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {roi_video}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_cols = 3 * len(MP33_NAMES)
    rows: list[list[float]] = []
    missing = 0
    multi = 0
    try:
        with PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                )
                result = landmarker.detect(image)
                row: list[float] = [float(len(rows))]
                poses = result.pose_landmarks
                if poses:
                    if len(poses) > 1:
                        multi += 1
                    chosen = poses[_pick_pose_nearest_spot(poses, width, height, spot_xy)]
                    for lm in chosen:
                        row += [lm.x * width, lm.y * height, lm.z]
                else:
                    row += [float("nan")] * n_cols
                    missing += 1
                rows.append(row)
    finally:
        cap.release()
    columns = ["frame_index"] + [f"{n}_{a}" for n in MP33_NAMES for a in "xyz"]
    df = pd.DataFrame(rows, columns=pd.Index(columns))
    df["frame_index"] = df["frame_index"].astype(int)
    df.to_csv(out_csv, index=False, float_format="%.6f")
    info = {"frames": len(rows), "frames_without_pose": missing, "frames_multi_pose": multi}
    Path(str(out_csv) + ".json").write_text(json.dumps(info), encoding="utf-8")
    return info


def mediapipe_config_key(mp_config: Path | None = None) -> str:
    """Identity of the MediaPipe configuration: part of the pose cache key."""
    if mp_config is None:
        return MEDIAPIPE_CONFIG_KEY
    digest = hashlib.sha1(Path(mp_config).read_bytes()).hexdigest()[:10]
    return f"mediapipe-batch-{digest}"


def _run_mediapipe(
    roi_video: Path,
    workdir: Path,
    mp_config: Path | None = None,
    spot_xy: tuple[float, float] | None = None,
) -> PoseOutput:
    """MediaPipe pose of the ROI video, in its own process.

    Default: per-frame detection (``mediapipe_image_pose``, ``MEDIAPIPE_CONFIG_TOML``).
    With ``mp_config`` (a TOML of the markerless 2D module): that module's batch CLI
    (VIDEO mode) with ``-c mp_config``, on a folder that holds only the ROI video.
    The configuration used is kept next to the pose as ``mediapipe_configuration_used.toml``.
    """
    workdir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("MPLBACKEND", "Agg")  # headless subprocess: no Qt/Tk window
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    log = workdir / "mediapipe_batch.log"
    if mp_config is None:
        out_csv = workdir / "mediapipe_image_raw.csv"
        cmd = [
            sys.executable,
            "-m",
            "vaila.cmj_video",
            "mp-image",
            "-i",
            str(roi_video),
            "-o",
            str(out_csv),
        ]
        if spot_xy is not None:
            cmd += ["--spot", f"{spot_xy[0]:.3f}", f"{spot_xy[1]:.3f}"]
        t0 = time.perf_counter()
        with log.open("w", encoding="utf-8") as fh:
            fh.write("$ " + " ".join(cmd) + "\n")
            fh.flush()
            proc = subprocess.run(
                cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(REPO_ROOT), check=False
            )
        runtime = time.perf_counter() - t0
        if proc.returncode != 0 or not out_csv.is_file():
            raise RuntimeError(f"MediaPipe per-frame pose failed for {roi_video.name} (see {log})")
        df = pd.read_csv(out_csv)
        stats = _load_json_file(Path(str(out_csv) + ".json")) or {}
        out_csv.unlink()
        with contextlib.suppress(OSError):
            Path(str(out_csv) + ".json").unlink()
        (workdir / "mediapipe_configuration_used.toml").write_text(
            MEDIAPIPE_CONFIG_TOML, encoding="utf-8"
        )
        notes = ["MediaPipe heavy model, one detection per frame (no temporal smoothing)"]
        multi = int(stats.get("frames_multi_pose", 0))
        if len(df):
            notes.append(
                f"more than one pose in {multi}/{len(df)} frames ({100 * multi / len(df):.1f} %);"
                " the pose nearest the calibration spot was kept"
            )
        y_cols = [c for c in df.columns if str(c).endswith("_y")]
        frac = float(df[y_cols].isna().all(axis=1).mean()) if len(df) and y_cols else 0.0
        if frac > 0:
            notes.append(f"no pose detected in {frac * 100:.1f} % of the frames")
        return PoseOutput(df=df, source="mediapipe", runtime_s=runtime, notes=notes)

    in_dir = workdir / "mp_in"
    out_dir = workdir / "mp_out"
    for d in (in_dir, out_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    _link_or_copy(roi_video, in_dir / roi_video.name)
    script = Path(__file__).resolve().parent / "markerless_2d_analysis.py"
    cmd = [
        sys.executable,
        str(script),
        "batch",
        "-i",
        str(in_dir),
        "-o",
        str(out_dir),
        "-c",
        str(mp_config),
        "--device",
        MEDIAPIPE_DEVICE,
        "--no-sleep-between-videos",
        "--no-export-world-landmarks",
    ]
    t0 = time.perf_counter()
    with log.open("w", encoding="utf-8") as fh:
        fh.write("$ " + " ".join(cmd) + "\n")
        fh.flush()
        proc = subprocess.run(
            cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(REPO_ROOT), check=False
        )
    runtime = time.perf_counter() - t0
    csvs = sorted(out_dir.glob(f"mediapipe_cli_*/*/{roi_video.stem}_mp_pixel.csv"))
    if proc.returncode != 0 or not csvs:
        raise RuntimeError(f"MediaPipe batch failed for {roi_video.name} (see {log})")
    raw = pd.read_csv(csvs[-1])
    keep = ["frame_index"] + [c for c in raw.columns if re.search(r"_[xyz]$", c)]
    df = raw[[c for c in keep if c in raw.columns]].copy()
    shutil.copy2(mp_config, workdir / "mediapipe_configuration_used.toml")
    notes = [f"MediaPipe batch (VIDEO mode) with the configuration {Path(mp_config).name}"]
    return PoseOutput(df=df, source="mediapipe", runtime_s=runtime, notes=notes)


def _find_sam_run_in(workdir: Path) -> Path | None:
    """Newest finished SAM 3 run (a folder with ``sam_tracks.csv``) anywhere under ``workdir``."""
    runs = sorted(Path(workdir).rglob("sam_tracks.csv"), key=lambda p: p.stat().st_mtime)
    return runs[-1].parent if runs else None


def _find_sam_dir(workdir: Path) -> Path | None:
    marker = workdir / "sam_dir.txt"
    if marker.is_file():
        path = Path(marker.read_text(encoding="utf-8").strip())
        if path.is_dir():
            return path
    return None


def _remember_sam_dir(workdir: Path, sam_dir: Path | None) -> None:
    if sam_dir is not None and Path(sam_dir).is_dir():
        (workdir / "sam_dir.txt").write_text(str(Path(sam_dir).resolve()), encoding="utf-8")


def run_pose(
    roi_video,
    backend: str,
    workdir,
    *,
    spot_xy: tuple[float, float] | None = None,
    mp_config: Path | None = None,
    calib: VerticalCalibration | None = None,
    focal_px: float | None = None,
    full_video=None,
    pose_csv_px=None,
    principal_px: tuple[float, float] | None = None,
) -> PoseOutput:
    """Run one pose backend on the ROI video (no cache; see ``get_pose``).

    ``mp_config`` only applies to the mediapipe backend (override of the default per-frame
    configuration with a markerless-batch TOML)."""
    roi_video = Path(roi_video)
    workdir = Path(workdir)
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; use one of {', '.join(BACKENDS)}")
    if backend == "mediapipe":
        return _run_mediapipe(roi_video, workdir, mp_config, spot_xy)
    ai = _cmj_ai()
    if backend == "yolo3d_mono":
        fn = getattr(ai, "yolo3d_mono_pose", None)
        if fn is None:
            raise RuntimeError(
                "the monocular 3D backend needs cmj_ai.yolo3d_mono_pose, which is not available "
                "in this vailá version; use another backend"
            )
        if calib is None:
            raise ValueError("yolo3d_mono needs the calibration (calib=)")
        if not focal_px or focal_px <= 0:
            raise ValueError(FOCAL_REQUIRED_MESSAGE)
        kwargs: dict[str, Any] = {
            "calib": calib,
            "spot_xy": spot_xy,
            "focal_px": float(focal_px),
            "full_video": full_video,
            "pose_csv_px": pose_csv_px,
        }
        extra_notes: list[str] = []
        if principal_px is not None:
            if "principal_px" in inspect.signature(fn).parameters:
                kwargs["principal_px"] = (float(principal_px[0]), float(principal_px[1]))
            else:
                extra_notes.append("principal point not passed: cmj_ai has no principal_px yet")
        res = fn(roi_video, workdir, **kwargs)
        return PoseOutput(
            df=res.df,
            source=res.source,
            runtime_s=float(res.runtime_s),
            person_id=res.person_id,
            sam_dir=res.sam_dir,
            notes=list(res.notes) + extra_notes,
            units=str(getattr(res, "units", "m")),
            meta=dict(getattr(res, "meta", {}) or {}),
        )
    sam_dir = _find_sam_dir(workdir)
    if backend == "yolo26depth":
        res = ai.yolo26depth_pose(roi_video, workdir, spot_xy=spot_xy)
    elif backend == "sapiens2":
        res = ai.sapiens2_pose(roi_video, workdir, spot_xy=spot_xy, sam_dir=sam_dir)
    else:
        res = ai.sam3d_pose(roi_video, workdir, spot_xy=spot_xy, sam_dir=sam_dir)
    _remember_sam_dir(workdir, res.sam_dir)
    return PoseOutput(
        df=res.df,
        source=res.source,
        runtime_s=float(res.runtime_s),
        person_id=res.person_id,
        sam_dir=res.sam_dir,
        notes=list(res.notes),
    )


def _pose_paths(workdir: Path, backend: str) -> tuple[Path, Path]:
    return workdir / f"pose_{backend}.csv", workdir / f"pose_{backend}.json"


def clear_cache(workdir) -> None:
    """Remove the cached pose / silhouette / depth results of one work folder."""
    workdir = Path(workdir)
    patterns = (
        "pose_*.csv",
        "pose_*.json",
        "silhouette.csv",
        "silhouette_source.txt",
        "depth_*.json",
    )
    for pattern in patterns:
        for path in workdir.glob(pattern):
            with contextlib.suppress(OSError):
                path.unlink()


def pose_cache_keys(stem: str) -> list[str]:
    """Folder names of an imported pose cache that match a video stem, in priority order.

    The stem itself (``henriquezSalto``), then the part before ``"Salto"`` (``henriquez``).
    """
    keys = [stem]
    if "Salto" in stem:
        prefix = stem.split("Salto", 1)[0]
        if prefix and prefix not in keys:
            keys.append(prefix)
    return keys


def find_in_pose_cache(cache_dir, stem: str, filename: str) -> Path | None:
    """``<cache_dir>/<key>/<filename>`` for the first key of ``pose_cache_keys(stem)`` that has it."""
    if cache_dir is None:
        return None
    for key in pose_cache_keys(stem):
        path = Path(cache_dir) / key / filename
        if path.is_file():
            return path
    return None


def _trial_stem(roi_video: Path, stem: str | None) -> str:
    if stem:
        return stem
    name = roi_video.stem
    return name[: -len("_roi")] if name.endswith("_roi") else name


def _import_hint_sam_dir(cache_dir, stem: str, workdir: Path) -> None:
    """Remember the SAM 3 folder named in ``record.json`` of the imported key folder (only the
    ``sam_dir`` field is read), so a later backend or the silhouette does not rerun SAM."""
    record = find_in_pose_cache(cache_dir, stem, "record.json")
    if record is None:
        return
    data = _load_json_file(record)
    sam = data.get("sam_dir") if isinstance(data, dict) else None
    if isinstance(sam, str) and Path(sam).is_dir():
        _remember_sam_dir(workdir, Path(sam))


def _imported_runtime(csv_path: Path, backend: str) -> float:
    """Runtime recorded next to an imported pose (NaN when unknown)."""
    record = _load_json_file(csv_path.parent / "record.json")
    names = {"sapiens2": "sap_runtime_s", "sam3d": "sam3d_runtime_s"}
    if isinstance(record, dict) and backend in names:
        value = _to_float(record.get(names[backend]))
        if value is not None:
            return value
    meta = _load_json_file(csv_path.parent / f"{backend}.json")
    if isinstance(meta, dict):
        value = _to_float(meta.get("runtime_s"))
        if value is not None:
            return value
    return float("nan")


def import_pose(cache_dir, backend: str, stem: str, n_frames: int) -> PoseOutput | None:
    """Precomputed pose table ``<cache_dir>/<key>/<backend>_mp33.csv`` (``None`` when absent).

    Raises ``ValueError`` when the table does not have one row per ROI frame (it belongs to
    another video or crop) or lacks the pose columns.
    """
    path = find_in_pose_cache(cache_dir, stem, IMPORT_BACKEND_FILE.format(backend=backend))
    if path is None:
        return None
    df = pd.read_csv(path)
    if "frame_index" not in df.columns or "left_heel_y" not in df.columns:
        raise ValueError(f"imported pose {path} has no frame_index / MediaPipe-33 columns")
    if len(df) != n_frames:
        raise ValueError(
            f"imported pose {path} has {len(df)} rows but the ROI video of {stem} has "
            f"{n_frames} frames: refusing to use it"
        )
    return PoseOutput(
        df=df,
        source=backend,
        runtime_s=_imported_runtime(path, backend),
        notes=[f"pose imported from {path.parent.name}/{path.name}"],
        provenance="imported",
    )


def get_pose(
    roi_video,
    backend: str,
    workdir,
    *,
    spot_xy: tuple[float, float] | None = None,
    use_cache: bool = True,
    mp_config: Path | None = None,
    import_dir=None,
    stem: str | None = None,
    calib: VerticalCalibration | None = None,
    focal: tuple[float, str] | None = None,
    full_video=None,
    pose_csv_px=None,
    principal: tuple[float | None, float | None, str] | None = None,
) -> PoseOutput:
    """Pose of the ROI video: work cache, else imported table, else ``run_pose``.

    The work cache is ``<workdir>/pose_<backend>.csv`` (+ ``.json`` meta) keyed by the backend
    and its configuration (``mediapipe_config_key``) and by the spot used to pick the person: a
    pose made with another MediaPipe configuration or spot is never reused. ``import_dir`` is
    a pose cache folder (``<dir>/<key>/<backend>_mp33.csv``, see ``pose_cache_keys``); an
    imported table gets ``provenance = "imported"`` and is copied into the work cache.
    """
    roi_video = Path(roi_video)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    stem = _trial_stem(roi_video, stem)
    csv_path, meta_path = _pose_paths(workdir, backend)
    if backend == "mediapipe":
        config_key = mediapipe_config_key(mp_config)
    elif backend == "yolo3d_mono":
        config_key = f"mono-f{focal[0]:.2f}" if focal else "mono-nofocal"
        if principal and principal[0] is not None:
            config_key += f"-pp{principal[0]:.1f}x{principal[1]:.1f}"
    else:
        config_key = "default"
    spot_list = [round(float(spot_xy[0]), 2), round(float(spot_xy[1]), 2)] if spot_xy else None
    _w, _h, _f, n_frames = video_geometry(roi_video)
    if import_dir is not None:
        _import_hint_sam_dir(import_dir, stem, workdir)
    if use_cache and csv_path.is_file():
        try:
            df = pd.read_csv(csv_path)
            meta = _load_json_file(meta_path) or {}
            old_spot = meta.get("spot_xy")
            spot_same = (
                spot_list is None
                or old_spot is None
                or max(abs(a - b) for a, b in zip(old_spot, spot_list, strict=True)) <= 1.0
            )
            if (
                len(df) == n_frames
                and "frame_index" in df.columns
                and meta.get("config_key") == config_key
                and spot_same
            ):
                sam = meta.get("sam_dir")
                return PoseOutput(
                    df=df,
                    source=str(meta.get("source", backend)),
                    runtime_s=float(meta.get("runtime_s", float("nan"))),
                    person_id=meta.get("person_id"),
                    sam_dir=Path(sam) if sam else None,
                    notes=list(meta.get("notes", [])) + ["pose reused from cache"],
                    cached=True,
                    provenance=str(meta.get("provenance", "computed")),
                    units=str(meta.get("units", "m" if backend == "yolo3d_mono" else "px")),
                    meta=dict(meta.get("scale_meta") or {}),
                )
        except (OSError, ValueError, RuntimeError):
            pass
    out = import_pose(import_dir, backend, stem, n_frames) if import_dir is not None else None
    if out is not None and backend == "yolo3d_mono":
        out.units = "m"
    if out is None:
        if backend == "yolo3d_mono" and (focal is None or focal[0] <= 0):
            raise ValueError(FOCAL_REQUIRED_MESSAGE)
        out = run_pose(
            roi_video,
            backend,
            workdir,
            spot_xy=spot_xy,
            mp_config=mp_config,
            calib=calib,
            focal_px=focal[0] if focal else None,
            full_video=full_video,
            pose_csv_px=pose_csv_px,
            principal_px=(principal[0], principal[1])
            if principal and principal[0] is not None and principal[1] is not None
            else None,
        )
        if backend == "yolo3d_mono" and focal:
            out.meta["focal_px"] = float(focal[0])
            out.meta["focal_source"] = focal[1]
        if backend == "yolo3d_mono" and principal:
            out.meta["principal_px"] = (
                [float(principal[0]), float(principal[1] or 0.0)]
                if principal[0] is not None
                else None
            )
            out.meta["principal_source"] = principal[2]
    out.df.to_csv(csv_path, index=False, float_format="%.6f")
    with contextlib.suppress(OSError):  # the depth check depends on the rows of the pose
        (workdir / f"depth_{backend}.json").unlink()
    meta_path.write_text(
        json.dumps(
            {
                "source": out.source,
                "config_key": config_key,
                "spot_xy": spot_list,
                "provenance": out.provenance,
                "units": out.units,
                "scale_meta": out.meta or None,
                "runtime_s": out.runtime_s,
                "person_id": out.person_id,
                "sam_dir": str(out.sam_dir) if out.sam_dir else None,
                "notes": out.notes,
            },
            indent=2,
            default=float,
        ),
        encoding="utf-8",
    )
    return out


def focal_from_pole(
    roi_video,
    calib: VerticalCalibration,
    workdir,
    *,
    spot_xy: tuple[float, float] | None = None,
    use_cache: bool = True,
    import_dir=None,
    stem: str | None = None,
) -> float:
    """Focal length (px) implied by the pole: median hip depth of the quiet stance (frames
    10-40, from the ``yolo26depth`` pose) divided by the pole's metres per pixel. This is NOT an
    independent focal: the monocular height then inherits the pole scale at the athlete's depth."""
    pose = get_pose(
        roi_video,
        "yolo26depth",
        workdir,
        spot_xy=spot_xy,
        use_cache=use_cache,
        import_dir=import_dir,
        stem=stem,
    )
    if "depth_hip_m" not in pose.df.columns:
        raise ValueError("the yolo26depth pose has no depth_hip_m column: cannot derive the focal")
    z = _median_rows(pose.df, ["depth_hip_m"], DEPTH_SOLE_FRAMES)
    if z is None or z <= 0:
        raise ValueError("no hip depth in the quiet-stance frames: cannot derive the focal")
    return float(z) / float(calib.meters_per_pixel)


def resolve_focal(
    spec: FocalSpec | None,
    roi_video,
    calib: VerticalCalibration,
    workdir,
    **kw: Any,
) -> tuple[float, str]:
    """``(focal_px, source)`` by priority: ``--focal-px``, ``--intrinsics-toml`` (its ``fx``),
    ``--focal-from-pole`` (source "pole (not independent)")."""
    if spec is None or not spec.is_set():
        raise ValueError(FOCAL_REQUIRED_MESSAGE)
    if spec.focal_px:
        return float(spec.focal_px), "--focal-px"
    if spec.intrinsics_toml is not None:
        return read_intrinsics_fx(spec.intrinsics_toml), (
            f"intrinsics TOML ({Path(spec.intrinsics_toml).name})"
        )
    return focal_from_pole(roi_video, calib, workdir, **kw), "pole (not independent)"


def resolve_principal(
    trial: Trial,
    roi_video,
    calib: VerticalCalibration,
    spec: FocalSpec | None,
) -> tuple[tuple[float, float] | None, str]:
    """Principal point (ROI pixels) of the camera for the monocular method, and its source.

    A video that is the ROI itself (already cropped to the calibration geometry) needs the
    size of the uncropped frame; priority: ``--full-size``, the calibration crop
    (``full_w``/``full_h``), the sheet (``video_largura_px``/``video_altura_px``); without any,
    ``None`` (the ROI centre is then used, which is not the camera's). Then
    ``principal = ((full_w/2 - crop.x) * out_w / crop.w, (full_h/2 - crop.y) * out_h / crop.h)``.
    A video that was cropped here is mapped from the full video (``full_video``) instead.
    """
    crop = calib.crop
    if crop is None:
        return None, "ROI is the full frame (centre)"
    if Path(roi_video) != trial.video:
        return None, "full video (mapped with the crop)"
    size: tuple[float, float] | None = None
    source = ""
    if spec is not None and spec.full_size:
        size, source = (float(spec.full_size[0]), float(spec.full_size[1])), "--full-size"
    elif crop.full_w and crop.full_h:
        size, source = (float(crop.full_w), float(crop.full_h)), "calibration crop"
    elif trial.full_w_px and trial.full_h_px:
        size, source = (float(trial.full_w_px), float(trial.full_h_px)), "sheet video size"
    if size is None:
        return None, "ROI centre (not the camera's): give --full-size WxH"
    px = (size[0] / 2.0 - crop.x) * crop.out_w / crop.w
    py = (size[1] / 2.0 - crop.y) * crop.out_h / crop.h
    return (float(px), float(py)), f"{source} {int(size[0])}x{int(size[1])}"


def acquire_pose(
    trial: Trial,
    roi_video,
    calib: VerticalCalibration,
    backend: str,
    workdir,
    *,
    spot_xy: tuple[float, float] | None,
    use_cache: bool = True,
    mp_config: Path | None = None,
    import_dir=None,
    focal: FocalSpec | None = None,
) -> PoseOutput:
    """Pose of one trial by ``backend``. The monocular 3D method also gets the focal length
    (``FocalSpec``; refused without one), the uncropped ``trial.video`` and the MediaPipe
    per-frame pose of the same ROI."""
    kwargs: dict[str, Any] = {}
    if backend == "yolo3d_mono":
        resolved = resolve_focal(
            focal,
            roi_video,
            calib,
            workdir,
            spot_xy=spot_xy,
            use_cache=use_cache,
            import_dir=import_dir,
            stem=trial.stem,
        )
        px = get_pose(
            roi_video,
            "mediapipe",
            workdir,
            spot_xy=spot_xy,
            use_cache=use_cache,
            mp_config=mp_config,
            import_dir=import_dir,
            stem=trial.stem,
        )
        principal_xy, principal_source = resolve_principal(trial, roi_video, calib, focal)
        full_video = trial.video if Path(roi_video) != trial.video or calib.crop is None else None
        kwargs = {
            "focal": resolved,
            "full_video": full_video,
            "pose_csv_px": px.df,
            "principal": (principal_xy[0], principal_xy[1], principal_source)
            if principal_xy
            else (None, None, principal_source),
        }
    return get_pose(
        roi_video,
        backend,
        workdir,
        spot_xy=spot_xy,
        use_cache=use_cache,
        mp_config=mp_config,
        import_dir=import_dir,
        stem=trial.stem,
        calib=calib,
        **kwargs,
    )


# ----------------------------------------------------------------------------
# Contacts (SAM 3 silhouette) and depth check
# ----------------------------------------------------------------------------
def load_silhouette_table(
    workdir, *, import_dir=None, stem: str | None = None, n_frames: int | None = None
) -> tuple[pd.DataFrame | None, str]:
    """Silhouette table (``bottom_row_px`` ...) from the work cache or an imported folder,
    without running SAM. Returns ``(table or None, provenance)``; raises ``ValueError`` when an
    imported table does not have ``n_frames`` rows."""
    workdir = Path(workdir)
    cached = workdir / "silhouette.csv"
    if cached.is_file():
        marker = workdir / "silhouette_source.txt"
        prov = marker.read_text(encoding="utf-8").strip() if marker.is_file() else "computed"
        return pd.read_csv(cached), prov
    if import_dir is not None and stem:
        path = find_in_pose_cache(import_dir, stem, IMPORT_SILHOUETTE_FILE)
        if path is not None:
            table = pd.read_csv(path)
            if "bottom_row_px" not in table.columns:
                raise ValueError(f"imported silhouette {path} has no bottom_row_px column")
            if n_frames is not None and len(table) != n_frames:
                raise ValueError(
                    f"imported silhouette {path} has {len(table)} rows but the ROI video has "
                    f"{n_frames} frames: refusing to use it"
                )
            workdir.mkdir(parents=True, exist_ok=True)
            table.to_csv(cached, index=False, float_format="%.4f")
            (workdir / "silhouette_source.txt").write_text("imported", encoding="utf-8")
            return table, "imported"
    return None, "none"


def get_silhouette_events(
    roi_video,
    workdir,
    fps: float,
    *,
    spot_xy: tuple[float, float] | None = None,
    use_cache: bool = True,
    import_dir=None,
    stem: str | None = None,
) -> dict[str, Any]:
    """Take-off/landing from the SAM 3 silhouette, as the engine's ``foot_events`` dict.

    The table comes from the work cache, else from ``import_dir`` (``<key>/silhouette.csv``),
    else SAM 3 runs (reusing a SAM folder hinted by the import or by an earlier backend).
    """
    roi_video = Path(roi_video)
    workdir = Path(workdir)
    stem = _trial_stem(roi_video, stem)
    _w, _h, _f, n_frames = video_geometry(roi_video)
    if import_dir is not None:
        _import_hint_sam_dir(import_dir, stem, workdir)
    table, provenance = load_silhouette_table(
        workdir, import_dir=import_dir, stem=stem, n_frames=n_frames
    )
    if table is None or not use_cache and provenance == "computed":
        ai = _cmj_ai()
        sam_dir = _find_sam_dir(workdir) or _find_sam_run_in(workdir)
        table, sam_dir = ai.sam3_silhouette(roi_video, workdir, spot_xy=spot_xy, sam_dir=sam_dir)
        _remember_sam_dir(workdir, sam_dir)
        table.to_csv(workdir / "silhouette.csv", index=False, float_format="%.4f")
        (workdir / "silhouette_source.txt").write_text("computed", encoding="utf-8")
        provenance = "computed"
    ai = _cmj_ai()
    ev = ai.silhouette_foot_events(table["bottom_row_px"].to_numpy(dtype=float), float(fps))
    takeoff, landing = ev.get("takeoff_frame"), ev.get("landing_frame")
    if takeoff is None or landing is None:
        raise RuntimeError("SAM 3 silhouette: no flight phase found")
    return {
        "takeoff_frame": int(takeoff),
        "landing_frame": int(landing),
        "source": f"sam3_silhouette ({ev.get('source', 'bottom row')}, {provenance})",
        "flight_time_s": ev.get("flight_time_s"),
        "provenance": provenance,
    }


def _median_rows(df: pd.DataFrame, cols: Sequence[str], window: tuple[int, int]) -> float | None:
    lo, hi = window
    frames = df["frame_index"].to_numpy() if "frame_index" in df else np.arange(len(df))
    mask = (frames >= lo) & (frames <= hi)
    cols = [c for c in cols if c in df.columns]
    if not cols or not mask.any():
        return None
    values = df.loc[mask, cols].to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if values.size else None


def baseline_heel_row(
    pose_df: pd.DataFrame,
    silhouette: pd.DataFrame | None = None,
    window=DEPTH_BASELINE_FRAMES,
) -> tuple[float | None, str]:
    """Row (pixels, y down) of the athlete's soles at quiet stance, and where it came from.

    With a SAM 3 silhouette: median ``bottom_row_px`` over frames ``DEPTH_SOLE_FRAMES`` (the
    sole; the heel keypoint sits 30-35 px above it) -> ``"silhouette_sole"``. Otherwise the
    median of the left/right ``foot_index`` rows over ``window`` -> ``"foot_index_median"``.
    """
    if silhouette is not None and "bottom_row_px" in silhouette.columns:
        row = _median_rows(silhouette, ["bottom_row_px"], DEPTH_SOLE_FRAMES)
        if row is not None:
            return row, "silhouette_sole"
    row = _median_rows(pose_df, ["left_foot_index_y", "right_foot_index_y"], window)
    return row, "foot_index_median" if row is not None else "none"


def _person_box_mask(pose_df: pd.DataFrame, frame: int, width: int, height: int, pad: int = 10):
    """Rectangle around the keypoints of one frame (uint8 mask) to keep the person out of the
    floor band of the depth map; ``None`` when the frame has no pose."""
    if frame >= len(pose_df):
        return None
    row = pose_df.iloc[frame]
    xs = np.array([row.get(f"{n}_x", np.nan) for n in MP33_NAMES], dtype=float)
    ys = np.array([row.get(f"{n}_y", np.nan) for n in MP33_NAMES], dtype=float)
    ok = np.isfinite(xs) & np.isfinite(ys)
    if not ok.any():
        return None
    x0, x1 = int(max(xs[ok].min() - pad, 0)), int(min(xs[ok].max() + pad, width - 1))
    y0, y1 = int(max(ys[ok].min() - pad, 0)), int(min(ys[ok].max() + pad, height - 1))
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y0 : y1 + 1, x0 : x1 + 1] = 1
    return mask


def get_depth_check(
    roi_video,
    pose_df: pd.DataFrame,
    calib: VerticalCalibration,
    workdir,
    backend: str,
    *,
    use_cache: bool = True,
    import_dir=None,
    stem: str | None = None,
) -> dict[str, Any]:
    """Floor-depth ratio of the athlete's sole row to the rod base row (frame
    ``DEPTH_FRAME_INDEX`` of the ROI).

    The rod base row is ``calib.floor_row_px``. The sole row comes from the SAM 3 silhouette
    when one is available in the work folder or the import folder (SAM is never run just for
    this), else from the foot-index keypoints (``depth_row_source`` says which). Result keys:
    ``ratio``, ``delta_rows``, ``heel_row_px`` (the sole row used), ``rod_base_row_px``,
    ``row_source``, ``note``.
    """
    roi_video = Path(roi_video)
    workdir = Path(workdir)
    stem = _trial_stem(roi_video, stem)
    cache = workdir / f"depth_{backend}.json"
    _w, _h, _f, n_frames = video_geometry(roi_video)
    silhouette, _prov = load_silhouette_table(
        workdir, import_dir=import_dir, stem=stem, n_frames=n_frames
    )
    heel, source = baseline_heel_row(pose_df, silhouette)
    if source == "foot_index_median" and backend == "yolo26depth":
        source = "ankle (biased)"  # COCO-17 has no toe: foot_index is the ankle
    rod_row = float(calib.floor_row_px if calib.floor_row_px is not None else calib.video_height_px)
    if heel is None:
        return {
            "ratio": float("nan"),
            "row_source": "none",
            "rod_base_row_px": rod_row,
            "note": "no sole row: no silhouette and no foot-index keypoints in frames 10-20",
        }
    if use_cache and cache.is_file():
        data = _load_json_file(cache)
        if (
            isinstance(data, dict)
            and data.get("row_source") == source
            and abs(float(data.get("heel_row_px", -1e9)) - heel) < 0.01
            and abs(float(data.get("rod_base_row_px", -1e9)) - rod_row) < 0.01
        ):
            return data
    ai = _cmj_ai()
    frame = read_video_frame(roi_video, DEPTH_FRAME_INDEX)
    mask = _person_box_mask(pose_df, DEPTH_FRAME_INDEX, frame.shape[1], frame.shape[0])
    res = dict(
        ai.depth_plane_ratio(frame, heel_row_px=heel, rod_base_row_px=rod_row, person_mask=mask)
    )
    res["heel_row_px"] = heel
    res["rod_base_row_px"] = rod_row
    res["row_source"] = source
    if source == "ankle (biased)":
        res["note"] = (
            str(res.get("note", ""))
            + " | sole row from the ankle (COCO-17 has no toe; no silhouette): it sits above"
            " the sole, so the ratio is biased"
        ).strip(" |")
    elif source != "silhouette_sole":
        res["note"] = (
            str(res.get("note", "")) + " | sole row from foot-index keypoints (no silhouette)"
        ).strip(" |")
    workdir.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    return res


# ----------------------------------------------------------------------------
# One trial
# ----------------------------------------------------------------------------
def _vaj():
    """Lazy import of the jump engine; figures are rendered headless (no Qt/Tk window)."""
    with contextlib.suppress(Exception):
        import matplotlib

        matplotlib.use("Agg", force=True)
    try:
        from . import vaila_and_jump as vaj
    except ImportError:
        import vaila_and_jump as vaj  # ty: ignore[unresolved-import]
    return vaj


def pixel_foot_events(
    pixel_pose: pd.DataFrame,
    calib: VerticalCalibration,
    out_dir,
    *,
    stem: str,
    fps: float,
    mass_kg: float,
    phase_options: dict | None,
) -> dict[str, Any]:
    """Take-off/landing from the 2D pixel feet of ``pixel_pose`` (MediaPipe-33, ROI pixels).

    Runs the jump engine once on that pose with the pole scale (``calib.to_scale_dict()``, which
    sets its 5 mm foot-event floor) into ``out_dir`` and reads the foot events it found
    (``takeoff_frame_foot_contact`` / ``landing_frame_foot_contact``: the engine's own refined
    foot logic, no extra rule). Same dict shape as ``get_silhouette_events``. Raises when the
    engine finds no flight."""
    vaj = _vaj()
    out_dir = Path(out_dir)
    engine_dir = out_dir / "engine"
    engine_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{stem}_mediapipe_pixel.csv"
    pixel_pose.to_csv(csv_path, index=False, float_format="%.6f")
    if phase_options is None:
        phase_options = vaj._load_jump_phase_options_from_toml(base_dir=out_dir)
    ok = vaj.process_mediapipe_data(
        str(csv_path),
        str(engine_dir),
        phase_options=phase_options,
        context={"mass_kg": float(mass_kg), "fps": float(fps)},
        scale=dict(calib.to_scale_dict()),
        coords="pixel",
        foot_events=None,
    )
    scalars = vaj._read_latest_results_row(engine_dir) if ok else None
    takeoff = _to_float((scalars or {}).get("takeoff_frame_foot_contact"))
    landing = _to_float((scalars or {}).get("landing_frame_foot_contact"))
    if takeoff is None or landing is None or landing <= takeoff:
        raise RuntimeError(
            f"{stem}: no flight found on the 2D MediaPipe feet of the monocular input; "
            "use --contacts sam3 for this video"
        )
    return {
        "takeoff_frame": int(takeoff),
        "landing_frame": int(landing),
        "source": MONO_PIXEL_EVENTS_SOURCE,
        "flight_time_s": (int(landing) - int(takeoff)) / float(fps),
        "provenance": "computed",
    }


def apply_ankle_contacts_review(row: dict[str, Any]) -> None:
    """yolo26depth with keypoint contacts: the verdict of the engine cannot read ``plausible``.

    A plausible status becomes ``manual_review`` (the module's own review label, same for the
    recommended status) and the note recommends ``--contacts sam3``; worse statuses stay."""
    for key in ("height_qc_status", "height_qc_recommended_status"):
        if str(row.get(key, "")) in PLAUSIBLE_STATUSES:
            row[key] = "manual_review"
    note = str(row.get("height_qc_note", "") or "")
    row["height_qc_note"] = (note + " " + ANKLE_EVENTS_NOTE).strip()
    row["contacts_warning"] = ANKLE_EVENTS_NOTE


def _principal(pose: PoseOutput, axis: int) -> float:
    pp = pose.meta.get("principal_px")
    if isinstance(pp, (list, tuple)) and len(pp) == 2:
        return _fnum(pp[axis])
    return float("nan")


def report_fields(row: Mapping[str, Any]) -> dict[str, Any]:
    """Columns of the per-athlete report: the height of the chosen method (centre of mass from
    take-off, scaled by the pole), the flight-time height as a CHECK of it, the difference in
    cm and the gravity QC (measured g of the flight against the fixed 9.81 m/s^2; QC only)."""
    com = _pick(row, "height_com_takeoff_ref_m", "height_cg_method_m")
    check = _pick(row, "height_foot_contact_method_m")
    g = _pick(row, "gravity_check_g_measured_m_s2")
    return {
        "height_method_m": com,
        "height_flight_check_m": check,
        "check_diff_cm": (com - check) * 100.0
        if math.isfinite(com) and math.isfinite(check)
        else float("nan"),
        "gravity_qc_g_measured_m_s2": g,
        "gravity_qc_ratio": g / G_FIXED_M_S2 if math.isfinite(g) else float("nan"),
        "gravity_qc_label": GRAVITY_QC_LABEL,
    }


def run_trial(
    trial: Trial,
    calib: VerticalCalibration,
    *,
    backend: str = "mediapipe",
    contacts: str = "keypoints",
    depth_check: str = "off",
    out_dir,
    phase_options: dict | None = None,
    scale_mode: str = "vertical_reference",
    workdir=None,
    use_cache: bool = True,
    shank_length_m: float = DEFAULT_SHANK_LENGTH_M,
    default_mass_kg: float | None = None,
    pose: PoseOutput | None = None,
    mp_config: Path | None = None,
    import_dir=None,
    focal: FocalSpec | None = None,
) -> dict[str, Any]:
    """Analyse one jump video; returns the result row (meta columns + engine scalars).

    ROI video -> pose (cached in ``workdir``, default ``out_dir/work``) -> optional SAM 3
    contacts -> optional depth check -> ``process_mediapipe_data`` with ``coords="pixel"``.
    ``scale_mode="shank"`` ignores the calibration (comparison only: shank length
    ``shank_length_m`` measured in pixels). A missing mass uses ``default_mass_kg``; with
    neither a ``ValueError`` is raised (the heights do not depend on the mass, the engine
    requires it). ``pose`` lets the caller inject an already computed pose; ``focal`` is the focal-length
    source of the monocular 3D method; ``import_dir`` is a
    pose cache folder (``get_pose``, ``get_silhouette_events``).
    """
    if contacts not in CONTACT_SOURCES:
        raise ValueError(f"unknown contacts {contacts!r}; use one of {', '.join(CONTACT_SOURCES)}")
    if depth_check not in DEPTH_CHECKS:
        raise ValueError(f"unknown depth check {depth_check!r}; use {', '.join(DEPTH_CHECKS)}")
    if scale_mode not in ("vertical_reference", "shank"):
        raise ValueError("scale_mode must be 'vertical_reference' or 'shank'")
    mass = trial.mass_kg if trial.mass_kg and trial.mass_kg > 0 else default_mass_kg
    if not mass or mass <= 0:
        raise ValueError(
            f"{trial.stem}: no body mass in the sheets and no default mass (the engine needs it; "
            "heights do not depend on it): give --default-mass KG"
        )
    if not trial.fps or trial.fps <= 0:
        raise ValueError(f"{trial.stem}: no frame rate (sheet, calibration TOML or container)")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    workdir = Path(workdir) if workdir is not None else out_dir / "work"
    workdir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    if not use_cache:
        clear_cache(workdir)

    roi, roi_method = prepare_roi_video(trial.video, calib, workdir)
    spot = (
        float(calib.spot_x_px),
        float(calib.floor_row_px if calib.floor_row_px is not None else calib.video_height_px),
    )
    if pose is None:
        pose = acquire_pose(
            trial,
            roi,
            calib,
            backend,
            workdir,
            spot_xy=spot,
            use_cache=use_cache,
            mp_config=mp_config,
            import_dir=import_dir,
            focal=focal,
        )
    metric = pose.units == "m"  # metric pose (monocular 3D): no pole scale
    ankle_contacts = backend == "yolo26depth" and contacts == "keypoints" and not metric
    if metric:
        scale_mode = "monocular_3d"

    vaj = _vaj()
    if phase_options is None:
        phase_options = vaj._load_jump_phase_options_from_toml(base_dir=trial.video.parent)
    foot_events: dict[str, Any] | None = None
    if contacts == "sam3":
        foot_events = get_silhouette_events(
            roi,
            workdir,
            trial.fps,
            spot_xy=spot,
            use_cache=use_cache,
            import_dir=import_dir,
            stem=trial.stem,
        )
    elif metric:
        # keypoint contacts of a metric pose: the 3D feet are noisy in depth, so the events
        # are read on the 2D MediaPipe feet that feed the monocular 3D (same engine logic)
        px_pose = get_pose(
            roi,
            "mediapipe",
            workdir,
            spot_xy=spot,
            use_cache=use_cache,
            mp_config=mp_config,
            import_dir=import_dir,
            stem=trial.stem,
        )
        foot_events = pixel_foot_events(
            px_pose.df,
            calib,
            workdir / "contacts_2d",
            stem=trial.stem,
            fps=trial.fps,
            mass_kg=float(mass),
            phase_options=phase_options,
        )

    scale: dict[str, Any] | None = None
    depth: dict[str, Any] = {}
    depth_applied = False
    notes: list[str] = list(pose.notes)
    context: dict[str, Any] = {"mass_kg": float(mass), "fps": float(trial.fps)}
    if metric:
        scale = dict(pose.meta) if pose.meta else None  # provenance only (focal, depth model)
        if depth_check != "off":
            notes.append("depth check ignored: the monocular 3D pose is already metric")
    elif scale_mode == "vertical_reference":
        scale = dict(calib.to_scale_dict())
        if depth_check != "off":
            depth = get_depth_check(
                roi,
                pose.df,
                calib,
                workdir,
                backend,
                use_cache=use_cache,
                import_dir=import_dir,
                stem=trial.stem,
            )
            ratio = _to_float(depth.get("ratio"))
            if depth_check == "apply" and ratio is not None and ratio > 0:
                scale["meters_per_pixel"] = float(scale["meters_per_pixel"]) * ratio
                depth_applied = True
            elif depth_check == "apply":
                notes.append("depth ratio unavailable: scale not corrected")
    else:
        w, h, _f, _n = video_geometry(roi)
        context.update(
            {
                "shank_length_m": float(shank_length_m),
                "image_width_px": float(w),
                "image_height_px": float(h),
            }
        )
        if depth_check != "off":
            notes.append("depth check ignored with the shank scale")

    engine_csv = out_dir / f"{trial.stem}_{backend}_pixel.csv"
    pose.df.to_csv(engine_csv, index=False, float_format="%.6f")
    engine_dir = out_dir / "engine"
    engine_dir.mkdir(parents=True, exist_ok=True)
    ok = vaj.process_mediapipe_data(
        str(engine_csv),
        str(engine_dir),
        phase_options=phase_options,
        context=context,
        scale=scale,
        coords="metric" if metric else "pixel",
        foot_events=foot_events,
    )
    scalars = vaj._read_latest_results_row(engine_dir)
    if not ok or scalars is None:
        raise RuntimeError(f"{trial.stem}: the jump engine produced no results ({backend})")

    row: dict[str, Any] = {
        "athlete": trial.athlete,
        "athlete_key": trial.athlete_key or "",
        "trial": trial.stem,
        "backend": backend,
        "contacts": contacts,
        "depth_check": depth_check,
        "scale_mode": scale_mode,
        "fps": float(trial.fps),
        "fps_source": trial.fps_source,
        "mass_kg": float(mass),
        "mass_source": trial.mass_source if trial.mass_kg else "default",
        "roi_method": roi_method,
        "focal_px": _fnum(pose.meta.get("focal_px")) if metric else float("nan"),
        "focal_source": str(pose.meta.get("focal_source", "")) if metric else "",
        "height_label": "monocular estimate" if metric else "pole-calibrated",
        "principal_x_px": _principal(pose, 0) if metric else float("nan"),
        "principal_y_px": _principal(pose, 1) if metric else float("nan"),
        "principal_source": str(pose.meta.get("principal_source", "")) if metric else "",
        "depth_ratio": _fnum(depth.get("ratio")) if depth else float("nan"),
        "depth_delta_rows": _fnum(depth.get("delta_rows")) if depth else float("nan"),
        "depth_heel_row_px": _fnum(depth.get("heel_row_px")) if depth else float("nan"),
        "depth_rod_base_row_px": _fnum(depth.get("rod_base_row_px")) if depth else float("nan"),
        "depth_row_source": str(depth.get("row_source", "")) if depth else "",
        "depth_applied": depth_applied,
        "depth_note": str(depth.get("note", "")) if depth else "",
        "foot_events_source": (foot_events or {}).get(
            "source", ANKLE_EVENTS_SOURCE if ankle_contacts else "keypoints"
        ),
        "pose_config": mediapipe_config_key(mp_config) if backend == "mediapipe" else "default",
        "pose_runtime_s": pose.runtime_s,
        "pose_cached": pose.cached,
        "pose_provenance": pose.provenance,
        "runtime_s": time.perf_counter() - t_start,
        "notes": " | ".join(notes),
    }
    for key, value in scalars.items():
        row.setdefault(key, value)
    if ankle_contacts:
        apply_ankle_contacts_review(row)
    row.update(report_fields(row))
    return row


# ----------------------------------------------------------------------------
# Batch
# ----------------------------------------------------------------------------
def load_calibration(folder, calib_path=None) -> tuple[VerticalCalibration, Path]:
    """Calibration from ``calib_path`` or ``<folder>/vaila_cmj_calibration.toml``."""
    path = Path(calib_path) if calib_path else Path(folder) / CALIB_TOML_NAME
    if not path.is_file():
        raise FileNotFoundError(
            f"calibration not found: {path}. Calibrate first with\n"
            f"  uv run --no-sync python -m vaila.cmj_video calibrate -i <calibration video>\n"
            f"and save the TOML as {CALIB_TOML_NAME} in the video folder (or pass --calib)."
        )
    return VerticalCalibration.load_toml(path), path


def _write_settings(path: Path, values: Mapping[str, Any]) -> None:
    lines = [
        "# vailá CMJ video analysis: settings of this run (read back for reproducibility)",
        "[cmj_video]",
    ]
    lines += [f"{k} = {_toml_literal(v)}" for k, v in values.items() if v is not None]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _mediapipe_settings(out_root: Path, mp_config: Path | None) -> dict[str, Any]:
    """Settings entries of the MediaPipe configuration; the TOML used is copied to ``out_root``."""
    if mp_config is None:
        (out_root / "mediapipe_configuration.toml").write_text(
            MEDIAPIPE_CONFIG_TOML, encoding="utf-8"
        )
        mode = "image_per_frame"
    else:
        shutil.copy2(mp_config, out_root / "mediapipe_configuration.toml")
        mode = "batch_video_mode_override"
    return {
        "mediapipe_mode": mode,
        "mediapipe_config_key": mediapipe_config_key(mp_config),
        "mediapipe_config_file": "mediapipe_configuration.toml",
        "mediapipe_override": str(mp_config) if mp_config is not None else None,
    }


def _focal_settings(focal: FocalSpec | None) -> dict[str, Any]:
    if focal is None:
        return {}
    return {
        "focal_px_given": focal.focal_px,
        "intrinsics_toml": focal.intrinsics_toml.name if focal.intrinsics_toml else None,
        "focal_from_pole": focal.from_pole or None,
        "full_size_given": f"{focal.full_size[0]}x{focal.full_size[1]}"
        if focal.full_size
        else None,
    }


def _check_pose_cache_dir(pose_cache_dir) -> Path | None:
    if pose_cache_dir is None:
        return None
    path = Path(pose_cache_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"--pose-cache-dir is not a folder: {path}")
    return path


def _check_mp_config(mp_config) -> Path | None:
    if mp_config is None:
        return None
    path = Path(mp_config)
    if not path.is_file():
        raise FileNotFoundError(f"--mp-config file not found: {path}")
    return path


def _make_output_dir(output, folder: Path) -> Path:
    parent = Path(output) if output else folder
    out = parent / f"processed_cmj_video_{_timestamp()}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _pick(row: Mapping[str, Any], *names: str) -> float:
    for name in names:
        value = _to_float(row.get(name))
        if value is not None:
            return value
    return float("nan")


def format_trial_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Per-athlete summary printed at the end of a run: the height of the chosen method, the
    flight-time height as a check, the difference and the gravity QC (g fixed at 9.81)."""
    mono = [r for r in rows if r.get("height_label") == "monocular estimate"]
    head_h = "height* [m]" if mono else "height [m]"
    header = (
        f"{'athlete':<20}{head_h:>11}{'flight check [m]':>18}{'diff [cm]':>11}"
        f"{'g meas. [m/s2]':>16}  status"
    )
    lines = [header, "-" * len(header)]
    for r in rows:
        status = str(r.get("height_qc_status", r.get("status", "")))
        if str(r.get("status", "")).startswith("error"):
            status = str(r["status"])[:60]
        com = _pick(r, "height_method_m", "height_com_takeoff_ref_m", "height_cg_method_m")
        check = _pick(r, "height_flight_check_m", "height_foot_contact_method_m")
        diff = _pick(r, "check_diff_cm")
        if not math.isfinite(diff) and math.isfinite(com) and math.isfinite(check):
            diff = (com - check) * 100.0
        g = _pick(r, "gravity_qc_g_measured_m_s2", "gravity_check_g_measured_m_s2")
        lines.append(
            f"{str(r.get('athlete', ''))[:19]:<20}{com:>11.3f}{check:>18.3f}{diff:>+11.1f}"
            f"{g:>16.2f}  {status}"
        )
    if mono:
        lines.append(
            _focal_line(mono[0], prefix=f"* Height = {mono_label(rows)} (no pole scale). ")
        )
    else:
        lines.append("Height = centre of mass from take-off, scaled by the pole.")
    lines.append(f"Flight-time height = check only. g column: {GRAVITY_QC_LABEL}.")
    if any(r.get("contacts_warning") for r in rows):
        lines.append(ANKLE_EVENTS_WARNING)
    return "\n".join(lines)


def mono_label(rows: Sequence[Mapping[str, Any]]) -> str:
    """Label of the height column of a monocular run (focal source included when from the pole)."""
    mono = [r for r in rows if r.get("height_label") == "monocular estimate"]
    if not mono:
        return ""
    if any("not independent" in str(r.get("focal_source", "")) for r in mono):
        return "monocular estimate, focal from pole (not independent)"
    return "monocular estimate"


def _focal_line(row: Mapping[str, Any], prefix: str = "") -> str:
    focal = _to_float(row.get("focal_px"))
    source = str(row.get("focal_source", ""))
    text = f"{prefix}Focal length {focal:.0f} px" if focal else f"{prefix}Focal length unknown"
    text += f" (source: {source})." if source else "."
    if "not independent" in source:
        text += " The focal comes from the pole, so this estimate is not independent of it."
    return text


def write_run_report(
    path: Path, rows: Sequence[Mapping[str, Any]], meta: Mapping[str, Any]
) -> None:
    """``cmj_video_report.html``: one row per athlete with the height of the chosen method, the
    flight-time height as a check (difference in cm) and the gravity QC."""
    esc = html.escape
    mono = [r for r in rows if r.get("height_label") == "monocular estimate"]
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<title>CMJ video: report</title>",
        "<style>body{font-family:sans-serif;margin:24px;color:#1b1b1b;background:#fff}"
        "table{border-collapse:collapse;margin:12px 0;font-size:14px}"
        "th,td{border:1px solid #bbb;padding:5px 10px;text-align:right}"
        "th{background:#eef2f6}td.l,th.l{text-align:left}.err{color:#a02020}"
        ".box{background:#f4f7fb;border-left:4px solid #3a6ea5;padding:8px 14px;margin:12px 0}"
        "</style></head><body>",
        "<h1>CMJ from video: jump height per athlete</h1>",
        f"<p>Method: <b>{esc(str(meta.get('method', '')))}</b>; take-off/landing from "
        f"<b>{esc(str(meta.get('contacts', '')))}</b>; pole scale "
        f"{_fmt(meta.get('meters_per_pixel'), 6)} m/px; <i>vailá</i> {MODULE_VERSION}.</p>",
        (
            f"<div class='box'><b>Height ({esc(mono_label(rows))})</b> = rise of the centre of mass "
            "from take-off from a monocular depth network, with no pole scale. "
            f"{esc(_focal_line(mono[0]))}</div>"
            if mono
            else "<div class='box'><b>Height</b> = rise of the centre of mass from take-off, "
            "scaled by the pole (the calibration reference).</div>"
        ),
        "<div class='box'><b>Flight-time height</b> is only a check of that height. "
        f"<b>Gravity</b>: {esc(GRAVITY_QC_LABEL)}; the measured g is a quality "
        "check of the frame rate and the scale, nothing is changed or rescaled from it.</div>",
        "<table><tr><th class='l'>Athlete</th>"
        f"<th>Height{f' ({mono_label(rows)})' if mono else ''} [m]</th>"
        "<th>Flight-time height, check [m]</th><th>Height &minus; check [cm]</th>"
        f"<th>Measured g [m/s&sup2;]<br><small>{esc(GRAVITY_QC_LABEL)}</small></th>"
        "<th class='l'>Status</th></tr>",
    ]
    for r in rows:
        status = str(r.get("height_qc_status", r.get("status", "")))
        if str(r.get("status", "")).startswith("error"):
            status = str(r["status"])
        cls = " err" if status.startswith("error") else ""
        com = _pick(r, "height_method_m")
        check = _pick(r, "height_flight_check_m")
        diff = _pick(r, "check_diff_cm")
        g = _pick(r, "gravity_qc_g_measured_m_s2")
        parts.append(
            f"<tr><td class='l'>{esc(str(r.get('athlete', '')))}</td>"
            f"<td>{_fmt(com)}</td><td>{_fmt(check)}</td>"
            f"<td>{'' if not math.isfinite(diff) else f'{diff:+.1f}'}</td>"
            f"<td>{_fmt(g, 2)}</td><td class='l{cls}'>{esc(status)}</td></tr>"
        )
    parts.append("</table>")
    if meta.get("team_report"):
        parts.append(
            f"<p>Team report: <a href='{esc(str(meta['team_report']))}'>"
            f"{esc(str(meta['team_report']))}</a></p>"
        )
    parts.append("</body></html>")
    path.write_text("\n".join(parts), encoding="utf-8")


def run_batch(
    folder,
    *,
    calib_path=None,
    backend: str = "mediapipe",
    contacts: str = "keypoints",
    depth_check: str = "off",
    output=None,
    default_mass_kg: float | None = None,
    use_cache: bool = True,
    phase_options: dict | None = None,
    mp_config=None,
    pose_cache_dir=None,
    focal: FocalSpec | None = None,
) -> Path:
    """Analyse every jump video of ``folder`` with the method (``backend``) the user chose;
    returns the path of ``cmj_video_report.html`` (the team report is written next to it).

    ``pose_cache_dir``: folder of precomputed pose tables imported instead of recomputed
    (``<dir>/<key>/<backend>_mp33.csv`` and ``silhouette.csv``; ``pose_cache_keys``).

    ``mp_config``: optional TOML of the markerless 2D module that replaces the default
    per-frame MediaPipe configuration (see ``MEDIAPIPE_CONFIG_TOML``)."""
    mp_path = _check_mp_config(mp_config)
    import_path = _check_pose_cache_dir(pose_cache_dir)
    if backend == "yolo3d_mono" and (focal is None or not focal.is_set()):
        raise ValueError(FOCAL_REQUIRED_MESSAGE)
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"not a folder: {folder}")
    calib, calib_file = load_calibration(folder, calib_path)
    out_root = _make_output_dir(output, folder)
    shutil.copy2(calib_file, out_root / CALIB_TOML_NAME)
    _write_settings(
        out_root / "cmj_video_settings.toml",
        {
            "version": MODULE_VERSION,
            "created": datetime.now().isoformat(timespec="seconds"),
            "mode": "run",
            "folder": folder.name,
            "calibration": calib_file.name,
            "meters_per_pixel": calib.meters_per_pixel,
            "backend": backend,
            "contacts": contacts,
            "depth_check": depth_check,
            "scale_mode": "vertical_reference",
            "default_mass_kg": default_mass_kg,
            **(_mediapipe_settings(out_root, mp_path) if backend == "mediapipe" else {}),
            "pose_cache_dir": str(import_path) if import_path else None,
            "pose_import_provenance": "imported" if import_path else None,
            **(_focal_settings(focal) if backend == "yolo3d_mono" else {}),
            "use_cache": use_cache,
        },
    )
    trials = discover_trials(folder, calib, default_mass_kg=default_mass_kg)
    if not trials:
        raise RuntimeError(f"no jump videos ({', '.join(VIDEO_EXTENSIONS)}) found in {folder}")
    print(f"Output: {out_root}")
    print(f"Calibration: {calib_file.name}  (m/px = {calib.meters_per_pixel:.6f})")
    print(f"{len(trials)} jump video(s): backend={backend} contacts={contacts} depth={depth_check}")
    if backend == "yolo26depth" and contacts == "keypoints":
        print(ANKLE_EVENTS_WARNING)

    rows: list[dict[str, Any]] = []
    team_rows: list[dict[str, Any]] = []
    for i, trial in enumerate(trials, 1):
        print(
            f"\n[{i}/{len(trials)}] {trial.video.name}  (fps {trial.fps} from {trial.fps_source})"
        )
        if not trial.mass_kg:
            msg = "no body mass in the sheets and no --default-mass: skipped"
            print(f"  Skipping {trial.stem}: {msg}")
            rows.append({"athlete": trial.athlete, "trial": trial.stem, "status": f"error: {msg}"})
            continue
        try:
            row = run_trial(
                trial,
                calib,
                backend=backend,
                contacts=contacts,
                depth_check=depth_check,
                out_dir=out_root / trial.stem,
                phase_options=phase_options,
                use_cache=use_cache,
                mp_config=mp_path,
                import_dir=import_path,
                focal=focal,
            )
        except Exception as exc:  # one bad video must not stop the batch
            print(f"  FAILED {trial.stem}: {exc}")
            rows.append({"athlete": trial.athlete, "trial": trial.stem, "status": f"error: {exc}"})
            continue
        row["status"] = "ok"
        rows.append(row)
        team_rows.append(
            {"athlete": trial.athlete, "trial": trial.stem, "data_dir": folder.name, **row}
        )
        print(f"  runtime {row['runtime_s']:.1f} s (pose {row['pose_runtime_s']:.1f} s)")

    results_csv = out_root / "cmj_video_results.csv"
    pd.DataFrame(rows).to_csv(results_csv, index=False, float_format="%.6f")
    print("\n" + format_trial_table(rows))
    print(f"\nResults CSV: {results_csv}")
    if not team_rows:
        raise RuntimeError(f"no trial produced results; see {results_csv}")
    team_report = _vaj().generate_team_report(team_rows, out_root, _timestamp())
    print(f"Team report: {team_report}")
    report = out_root / "cmj_video_report.html"
    write_run_report(
        report,
        rows,
        {
            "method": backend,
            "contacts": contacts,
            "meters_per_pixel": calib.meters_per_pixel,
            "team_report": Path(team_report).name,
        },
    )
    print(f"Report: {report}")
    return report


# ----------------------------------------------------------------------------
# Comparison of backends / contacts / scales
# ----------------------------------------------------------------------------
def _parse_scale_combo(name: str) -> tuple[str, str]:
    """``"vertical_reference+depth"`` -> (scale_mode, depth_check)."""
    if name == "shank":
        return "shank", "off"
    if name == "vertical_reference":
        return "vertical_reference", "off"
    if name == "vertical_reference+depth":
        return "vertical_reference", "apply"
    raise ValueError(f"unknown scale {name!r}; use one of {', '.join(SCALE_COMBOS)}")


def combo_label(backend: str, contacts: str, scale: str) -> str:
    return f"{backend} | {contacts} | {scale}"


@contextlib.contextmanager
def _light_rendering():
    """Skip the per-jump figures and GIFs of the engine (numbers and CSV/HTML still written)."""
    vaj = _vaj()
    saved: dict[str, Any] = {}
    empty_str = {
        "generate_normalized_diagnostic_plot": "",
        "plot_jump_phases_analysis": "",
        "plot_jump_cg_feet_analysis": "",
    }
    empty_list = ("generate_jump_plots", "plot_valgus_event")
    nothing = (
        "generate_jump_animation_gif",
        "plot_jump_stickfigures_subplot",
        "plot_jump_stickfigures_with_cg",
        "plot_valgus_ratio",
        "plot_fppa_time_series",
    )
    for name, value in empty_str.items():
        if hasattr(vaj, name):
            saved[name] = getattr(vaj, name)
            setattr(vaj, name, lambda *a, _v=value, **k: _v)
    for name in empty_list:
        if hasattr(vaj, name):
            saved[name] = getattr(vaj, name)
            setattr(vaj, name, lambda *a, **k: [])
    for name in nothing:
        if hasattr(vaj, name):
            saved[name] = getattr(vaj, name)
            setattr(vaj, name, lambda *a, **k: None)
    try:
        yield
    finally:
        for name, fn in saved.items():
            setattr(vaj, name, fn)


def _comparison_row(
    trial: Trial,
    backend: str,
    contacts: str,
    scale: str,
    row: Mapping[str, Any] | None,
    error: str | None,
    pose_runtime: float,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "video": trial.stem,
        "backend": backend,
        "contacts": contacts,
        "scale": scale,
        "combo": combo_label(backend, contacts, scale),
        "pose_runtime_s": pose_runtime,
    }
    if row is None:
        out.update({"status": f"error: {error}", "ok": False})
        return out
    g_ratio = _pick(row, "gravity_check_ratio")
    com_h = _pick(row, "height_com_takeoff_ref_m")
    foot_h = _pick(row, "height_foot_contact_method_m")
    out.update(
        {
            "ok": True,
            "g_measured": _pick(row, "gravity_check_g_measured_m_s2"),
            "g_ratio": g_ratio,
            "height_com_takeoff_ref_m": com_h,
            "height_foot_contact_method_m": foot_h,
            "height_diff_cm": (
                (com_h - foot_h) * 100.0
                if math.isfinite(com_h) and math.isfinite(foot_h)
                else float("nan")
            ),
            "height_abs_diff_m": (
                abs(com_h - foot_h)
                if math.isfinite(com_h) and math.isfinite(foot_h)
                else float("nan")
            ),
            "height_qc_engine_m": _pick(row, "height_qc_recommended_m"),
            "flight_time_s": _pick(row, "flight_time_s"),
            "flight_time_foot_contact_s": _pick(row, "flight_time_foot_contact_s"),
            "depth_ratio": _pick(row, "depth_ratio"),
            "depth_delta_rows": _pick(row, "depth_delta_rows"),
            "depth_row_source": str(row.get("depth_row_source", "")),
            "pose_provenance": str(row.get("pose_provenance", "")),
            "engine_runtime_s": _pick(row, "runtime_s"),
            "status": str(row.get("height_qc_status", "ok")),
            "notes": str(row.get("notes", "")),
        }
    )
    return out


def summarize_comparison(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """One row per combination (method x contacts x scale): videos ok / total and the medians of
    the CoM height, the flight-time height (check), their difference, the measured g (gravity
    QC against the fixed 9.81 m/s^2) and the runtimes. Nothing is ranked."""
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame()
    out = []
    for combo, grp in df.groupby("combo", sort=False):
        ok = grp[grp["ok"].astype(bool)] if "ok" in grp else grp.iloc[0:0]
        first = grp.iloc[0]
        out.append(
            {
                "combo": combo,
                "backend": first["backend"],
                "contacts": first["contacts"],
                "scale": first["scale"],
                "n_total": len(grp),
                "n_ok": len(ok),
                "median_com_height_m": _median(ok, "height_com_takeoff_ref_m"),
                "median_flight_height_m": _median(ok, "height_foot_contact_method_m"),
                "median_height_diff_cm": _median(ok, "height_diff_cm"),
                "median_abs_height_diff_cm": _median(ok, "height_abs_diff_m") * 100.0,
                "median_g_measured_m_s2": _median(ok, "g_measured"),
                "median_pose_runtime_s": _median(grp, "pose_runtime_s"),
                "median_engine_runtime_s": _median(ok, "engine_runtime_s"),
            }
        )
    return pd.DataFrame(out)


def _median(df: pd.DataFrame, col: str) -> float:
    if col not in df.columns or df.empty:
        return float("nan")
    values = pd.to_numeric(df[col], errors="coerce").dropna()
    return float(values.median()) if len(values) else float("nan")


def _fmt(value: Any, digits: int = 3) -> str:
    num = _to_float(value)
    return "" if num is None else f"{num:.{digits}f}"


def write_comparison_html(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    summary: pd.DataFrame,
    meta: Mapping[str, Any],
) -> None:
    """Per-method table and per-video table of the comparison as a standalone HTML page.

    It only tabulates; the method is chosen by the user.
    """
    esc = html.escape
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<title>CMJ video: methods side by side</title>",
        "<style>body{font-family:sans-serif;margin:24px;color:#1b1b1b;background:#fff}"
        "table{border-collapse:collapse;margin:12px 0;font-size:13px}"
        "th,td{border:1px solid #bbb;padding:4px 8px;text-align:right}"
        "th{background:#eef2f6}td.l,th.l{text-align:left}"
        ".err{color:#a02020}.box{background:#f4f7fb;border-left:4px solid #3a6ea5;"
        "padding:8px 14px;margin:12px 0}</style></head><body>",
        "<h1>CMJ video: methods side by side</h1>",
        f"<p>Folder <b>{esc(str(meta.get('folder', '')))}</b>, calibration "
        f"<b>{esc(str(meta.get('calibration', '')))}</b> (m/px = "
        f"{_fmt(meta.get('meters_per_pixel'), 6)}), generated {esc(str(meta.get('created', '')))}, "
        f"<i>vailá</i> {MODULE_VERSION}.</p>",
        "<div class='box'>The pole is the calibration reference and the method is your choice: "
        "this page only tabulates. Height = centre of mass from take-off; the flight-time height "
        "is a check of it. "
        f"Gravity: {esc(GRAVITY_QC_LABEL)} (measured g shown for quality control only).</div>",
        "<h2>Per method</h2><table><tr>",
    ]
    heads = [
        ("combo", "Method | contacts | scale"),
        ("n", "videos ok"),
        ("median_com_height_m", "CoM height [m]"),
        ("median_flight_height_m", "flight-time height, check [m]"),
        ("median_height_diff_cm", "CoM &minus; check [cm]"),
        ("median_g_measured_m_s2", "measured g [m/s&sup2;] (QC only)"),
        ("median_pose_runtime_s", "pose runtime [s]"),
        ("median_engine_runtime_s", "engine runtime [s]"),
    ]
    parts += [f"<th class='{'l' if k == 'combo' else ''}'>{h}</th>" for k, h in heads]
    parts.append("</tr>")
    for _, r in summary.iterrows():
        diff = _to_float(r["median_height_diff_cm"])
        parts.append(
            f"<tr><td class='l'>{esc(str(r['combo']))}</td>"
            f"<td>{int(r['n_ok'])}/{int(r['n_total'])}</td>"
            f"<td>{_fmt(r['median_com_height_m'])}</td><td>{_fmt(r['median_flight_height_m'])}</td>"
            f"<td>{'' if diff is None else f'{diff:+.1f}'}</td>"
            f"<td>{_fmt(r['median_g_measured_m_s2'], 2)}</td>"
            f"<td>{_fmt(r['median_pose_runtime_s'], 1)}</td>"
            f"<td>{_fmt(r['median_engine_runtime_s'], 1)}</td></tr>"
        )
    parts.append("</table><h2>Every video and combination</h2><table><tr>")
    cols = [
        ("video", "Video"),
        ("combo", "Method | contacts | scale"),
        ("height_com_takeoff_ref_m", "CoM height [m]"),
        ("height_foot_contact_method_m", "flight-time height, check [m]"),
        ("height_diff_cm", "diff [cm]"),
        ("g_measured", "measured g [m/s&sup2;] (QC only)"),
        ("flight_time_s", "flight [s]"),
        ("flight_time_foot_contact_s", "flight foot [s]"),
        ("depth_ratio", "depth ratio"),
        ("pose_runtime_s", "pose [s]"),
        ("status", "status"),
    ]
    parts += [
        f"<th class='{'l' if k in ('video', 'combo', 'status') else ''}'>{h}</th>" for k, h in cols
    ]
    parts.append("</tr>")
    for r in rows:
        parts.append("<tr>")
        for key, _h in cols:
            val = r.get(key, "")
            if key in ("video", "combo", "status"):
                cls = " err" if str(val).startswith("error") else ""
                parts.append(f"<td class='l{cls}'>{esc(str(val))}</td>")
            else:
                digits = 1 if key in ("pose_runtime_s", "height_diff_cm") else 3
                parts.append(f"<td>{_fmt(val, digits)}</td>")
        parts.append("</tr>")
    parts.append("</table></body></html>")
    path.write_text("\n".join(parts), encoding="utf-8")


def compare(
    folder,
    *,
    calib_path=None,
    backends: Sequence[str] = POLE_BACKENDS,
    contacts: Sequence[str] = CONTACT_SOURCES,
    scales: Sequence[str] = DEFAULT_COMPARE_SCALES,
    output=None,
    default_mass_kg: float | None = None,
    use_cache: bool = True,
    phase_options: dict | None = None,
    light: bool = True,
    mp_config=None,
    pose_cache_dir=None,
    focal: FocalSpec | None = None,
) -> Path:
    """Expert diagnostic: run the chosen backend x contacts x scale combinations on the videos
    and tabulate them side by side; returns the HTML path. It never picks a method: the method
    is the user's choice (``run --backend``). ``yolo3d_mono`` (metric, no pole) takes no scale.

    The ROI and the pose run once per (video, backend) and are reused (cache in
    ``work/<stem>/``); the engine runs once per combination in ``runs/<combo>/<stem>/``.
    A failing backend/combination is recorded as an error row and skipped.
    """
    mp_path = _check_mp_config(mp_config)
    import_path = _check_pose_cache_dir(pose_cache_dir)
    if "yolo3d_mono" in backends and (focal is None or not focal.is_set()):
        raise ValueError(FOCAL_REQUIRED_MESSAGE)
    folder = Path(folder)
    for name in backends:
        if name not in BACKENDS:
            raise ValueError(f"unknown backend {name!r}")
    for name in contacts:
        if name not in CONTACT_SOURCES:
            raise ValueError(f"unknown contacts {name!r}")
    scale_modes = {name: _parse_scale_combo(name) for name in scales}
    calib, calib_file = load_calibration(folder, calib_path)
    out_root = _make_output_dir(output, folder)
    shutil.copy2(calib_file, out_root / CALIB_TOML_NAME)
    _write_settings(
        out_root / "cmj_video_settings.toml",
        {
            "version": MODULE_VERSION,
            "created": datetime.now().isoformat(timespec="seconds"),
            "mode": "compare",
            "folder": folder.name,
            "calibration": calib_file.name,
            "meters_per_pixel": calib.meters_per_pixel,
            "backends": ",".join(backends),
            "contacts": ",".join(contacts),
            "scales": ",".join(scales),
            "default_mass_kg": default_mass_kg,
            **(_mediapipe_settings(out_root, mp_path) if "mediapipe" in backends else {}),
            "pose_cache_dir": str(import_path) if import_path else None,
            "pose_import_provenance": "imported" if import_path else None,
            **(_focal_settings(focal) if "yolo3d_mono" in backends else {}),
        },
    )
    trials = discover_trials(folder, calib, default_mass_kg=default_mass_kg)
    if not trials:
        raise RuntimeError(f"no jump videos ({', '.join(VIDEO_EXTENSIONS)}) found in {folder}")
    print(f"Output: {out_root}")
    print(
        f"{len(trials)} video(s), {len(backends)} backend(s) x {len(contacts)} contact(s) x "
        f"{len(scales)} scale(s)"
    )

    rows: list[dict[str, Any]] = []
    renderer = _light_rendering() if light else contextlib.nullcontext()
    with renderer:
        for i, trial in enumerate(trials, 1):
            print(f"\n[{i}/{len(trials)}] {trial.video.name}")
            work = out_root / "work" / trial.stem
            work.mkdir(parents=True, exist_ok=True)
            if not use_cache:
                clear_cache(work)
            if "sam3" in contacts:
                # once per video, before any depth check: the depth check takes the sole row
                # from this silhouette (imported or computed), so every combination agrees
                try:
                    roi0, _m = prepare_roi_video(trial.video, calib, work)
                    spot0 = (
                        float(calib.spot_x_px),
                        float(calib.floor_row_px or calib.video_height_px),
                    )
                    get_silhouette_events(
                        roi0,
                        work,
                        trial.fps or 0.0,
                        spot_xy=spot0,
                        import_dir=import_path,
                        stem=trial.stem,
                    )
                except Exception as exc:
                    print(f"  silhouette FAILED: {exc}")
            for backend in backends:
                pose: PoseOutput | None = None
                pose_error: str | None = None
                try:
                    roi, _method = prepare_roi_video(trial.video, calib, work)
                    spot = (
                        float(calib.spot_x_px),
                        float(calib.floor_row_px or calib.video_height_px),
                    )
                    pose = acquire_pose(
                        trial,
                        roi,
                        calib,
                        backend,
                        work,
                        spot_xy=spot,
                        use_cache=True,
                        mp_config=mp_path,
                        import_dir=import_path,
                        focal=focal,
                    )
                    print(
                        f"  pose {backend}: {pose.runtime_s:.1f} s ({pose.provenance}"
                        f"{', cached' if pose.cached else ''})"
                    )
                except Exception as exc:
                    pose_error = str(exc)
                    print(f"  pose {backend} FAILED: {exc}")
                for contact in contacts:
                    scale_items = (
                        [(MONOCULAR_SCALE, ("vertical_reference", "off"))]
                        if backend == "yolo3d_mono"
                        else list(scale_modes.items())
                    )
                    for scale_name, (scale_mode, depth_check) in scale_items:
                        if pose is None:
                            rows.append(
                                _comparison_row(
                                    trial,
                                    backend,
                                    contact,
                                    scale_name,
                                    None,
                                    pose_error,
                                    float("nan"),
                                )
                            )
                            continue
                        combo_dir = out_root / "runs" / f"{backend}__{contact}__{scale_name}"
                        try:
                            row = run_trial(
                                trial,
                                calib,
                                backend=backend,
                                contacts=contact,
                                depth_check=depth_check,
                                out_dir=combo_dir / trial.stem,
                                workdir=work,
                                phase_options=phase_options,
                                scale_mode=scale_mode,
                                use_cache=True,
                                default_mass_kg=default_mass_kg,
                                pose=pose,
                                mp_config=mp_path,
                                import_dir=import_path,
                                focal=focal,
                            )
                            rows.append(
                                _comparison_row(
                                    trial, backend, contact, scale_name, row, None, pose.runtime_s
                                )
                            )
                        except Exception as exc:
                            print(f"  {combo_label(backend, contact, scale_name)} FAILED: {exc}")
                            rows.append(
                                _comparison_row(
                                    trial,
                                    backend,
                                    contact,
                                    scale_name,
                                    None,
                                    str(exc),
                                    pose.runtime_s,
                                )
                            )

    csv_path = out_root / "cmj_backend_comparison.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False, float_format="%.6f")
    summary = summarize_comparison(rows)
    html_path = out_root / "cmj_backend_comparison.html"
    write_comparison_html(
        html_path,
        rows,
        summary,
        {
            "folder": folder.name,
            "calibration": calib_file.name,
            "meters_per_pixel": calib.meters_per_pixel,
            "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
        },
    )
    summary.to_csv(out_root / "cmj_backend_summary.csv", index=False, float_format="%.6f")
    print("\n" + (summary.to_string(index=False) if not summary.empty else "(no results)"))
    print(f"\nGravity: {GRAVITY_QC_LABEL}. The method is your choice; nothing is ranked.")
    print(f"Comparison CSV: {csv_path}")
    print(f"Comparison HTML: {html_path}")
    return html_path


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def _csv_list(text: str, allowed: Sequence[str], what: str) -> tuple[str, ...]:
    items = tuple(t.strip() for t in text.split(",") if t.strip())
    bad = [t for t in items if t not in allowed]
    if not items or bad:
        raise argparse.ArgumentTypeError(
            f"{what}: {', '.join(bad) or text!r} not valid; choose from {', '.join(allowed)}"
        )
    return items


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m vaila.cmj_video",
        description="CMJ from video with a vertical-reference calibration.",
    )
    sub = p.add_subparsers(dest="command", required=True)
    cal = sub.add_parser("calibrate", help="calibration (arguments of vaila.cmj_calibration)")
    cal.add_argument("rest", nargs=argparse.REMAINDER)
    mpi = sub.add_parser("mp-image", help=argparse.SUPPRESS)  # internal: per-frame pose process
    mpi.add_argument("-i", "--input", required=True)
    mpi.add_argument("-o", "--output", required=True)
    mpi.add_argument("--spot", nargs=2, type=float, metavar=("X", "Y"))

    def _common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("-i", "--input", required=True, help="folder with the jump videos")
        sp.add_argument("--calib", help=f"calibration TOML (default: <folder>/{CALIB_TOML_NAME})")
        sp.add_argument("-o", "--output", help="parent of the processed_cmj_video_* folder")
        sp.add_argument("--default-mass", type=float, help="body mass [kg] when a sheet has none")
        sp.add_argument(
            "--no-cache", action="store_true", help="recompute pose/silhouette/depth results"
        )
        sp.add_argument(
            "--pose-cache-dir",
            metavar="DIR",
            help="import precomputed poses <DIR>/<key>/<backend>_mp33.csv and "
            "<DIR>/<key>/silhouette.csv (key = video stem or the part before 'Salto'; the row "
            "count must equal the ROI frame count) instead of recomputing them",
        )
        sp.add_argument(
            "--focal-px",
            type=float,
            metavar="PX",
            help="focal length of the camera in pixels (monocular 3D method)",
        )
        sp.add_argument(
            "--intrinsics-toml",
            metavar="TOML",
            help="Chessboard Calib intrinsics TOML; its fx is the focal (monocular 3D method)",
        )
        sp.add_argument(
            "--full-size",
            metavar="WxH",
            help="size of the UNCROPPED video (e.g. 1920x1080), for the principal point of the "
            "monocular method when the jump videos are already cropped; default: the calibration "
            "crop, then the sheet (video_largura_px/video_altura_px), then the ROI centre",
        )
        sp.add_argument(
            "--focal-from-pole",
            action="store_true",
            help="derive the focal from the pole (hip depth / pole m per px): NOT independent "
            "of the pole (monocular 3D method)",
        )
        sp.add_argument(
            "--mp-config",
            metavar="PATH",
            help="markerless-2D TOML replacing the default per-frame MediaPipe configuration "
            "(runs the markerless batch in VIDEO mode; see MEDIAPIPE_CONFIG_TOML)",
        )

    run = sub.add_parser("run", help="analyse every jump video of a folder")
    _common(run)
    run.add_argument(
        "--backend",
        choices=BACKENDS,
        default="mediapipe",
        help="pose method; the choice is yours (mediapipe is only what runs when you give none; "
        "no method is recommended over another). yolo3d_mono is metric and needs no pole",
    )
    run.add_argument(
        "--contacts",
        choices=CONTACT_SOURCES,
        default="keypoints",
        help="take-off/landing from the foot keypoints or from the SAM 3 silhouette",
    )
    run.add_argument(
        "--depth-check",
        choices=DEPTH_CHECKS,
        default="off",
        help="off | report (record the floor-depth ratio) | apply (explicit opt-in: multiplies "
        "the pole scale by that ratio; never the default)",
    )

    cmp_ = sub.add_parser(
        "compare",
        help="expert diagnostic: tabulate methods side by side (never picks one for you)",
    )
    _common(cmp_)
    cmp_.add_argument(
        "--backends",
        default=",".join(POLE_BACKENDS),
        help=f"comma list of {', '.join(BACKENDS)} (yolo3d_mono has no pole scale)",
    )
    cmp_.add_argument("--contacts", default=",".join(CONTACT_SOURCES), help="comma list")
    cmp_.add_argument(
        "--scales",
        default=",".join(DEFAULT_COMPARE_SCALES),
        help=f"comma list of {', '.join(SCALE_COMBOS)} (shank is for comparison only; "
        "+depth applies the depth ratio, opt-in)",
    )
    cmp_.add_argument(
        "--full-rendering",
        action="store_true",
        help="keep every figure/GIF of the engine for each combination (slow)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] == "calibrate":
        return calibration_main(args_list[1:])
    args = _build_parser().parse_args(args_list)
    if args.command in ("run", "compare"):  # headless analysis: never open a Qt/Tk window
        os.environ.setdefault("MPLBACKEND", "Agg")
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if args.command == "mp-image":
        try:
            info = mediapipe_image_pose(
                args.input, args.output, tuple(args.spot) if args.spot else None
            )
        except (RuntimeError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(
            f"frames: {info['frames']}  without pose: {info['frames_without_pose']}  "
            f"multi pose: {info['frames_multi_pose']}"
        )
        return 0
    try:
        if args.command == "run":
            report = run_batch(
                args.input,
                calib_path=args.calib,
                backend=args.backend,
                contacts=args.contacts,
                depth_check=args.depth_check,
                output=args.output,
                default_mass_kg=args.default_mass,
                use_cache=not args.no_cache,
                mp_config=args.mp_config,
                pose_cache_dir=args.pose_cache_dir,
                focal=make_focal_spec(
                    args.focal_px, args.intrinsics_toml, args.focal_from_pole, args.full_size
                ),
            )
        else:
            report = compare(
                args.input,
                calib_path=args.calib,
                backends=_csv_list(args.backends, BACKENDS, "--backends"),
                contacts=_csv_list(args.contacts, CONTACT_SOURCES, "--contacts"),
                scales=_csv_list(args.scales, SCALE_COMBOS, "--scales"),
                output=args.output,
                default_mass_kg=args.default_mass,
                use_cache=not args.no_cache,
                light=not args.full_rendering,
                mp_config=args.mp_config,
                pose_cache_dir=args.pose_cache_dir,
                focal=make_focal_spec(
                    args.focal_px, args.intrinsics_toml, args.focal_from_pole, args.full_size
                ),
            )
    except (ValueError, RuntimeError, OSError, argparse.ArgumentTypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"{RESULT_MARKER} {report}")
    return 0


# ----------------------------------------------------------------------------
# GUI
# ----------------------------------------------------------------------------
def find_calibration_video(folder) -> Path | None:
    """Calibration video of a folder: named in the sheets, else a name containing "calib"."""
    folder = Path(folder)
    for name in sorted(find_calibration_names(folder)):
        if (folder / name).is_file():
            return folder / name
    for path in sorted(folder.iterdir()):
        if (
            path.is_file()
            and path.suffix.lower() in VIDEO_EXTENSIONS
            and "calib" in path.name.lower()
            and not path.name.startswith(".")
        ):
            return path
    return None


def build_cli_command(
    folder,
    *,
    mode: str,
    calib_path=None,
    backend: str = "mediapipe",
    contacts: str = "keypoints",
    depth_check: str = "off",
    default_mass_kg: float | None = None,
    focal_px: float | None = None,
    intrinsics_toml=None,
    focal_from_pole: bool = False,
    full_size: str | None = None,
) -> list[str]:
    """The exact command the GUI runs (printed in the terminal first)."""
    cmd = [sys.executable, "-m", "vaila.cmj_video"]
    if mode == "compare":
        cmd += ["compare", "-i", str(folder)]
    else:
        cmd += [
            "run",
            "-i",
            str(folder),
            "--backend",
            backend,
            "--contacts",
            contacts,
            "--depth-check",
            depth_check,
        ]
    if calib_path:
        cmd += ["--calib", str(calib_path)]
    if default_mass_kg:
        cmd += ["--default-mass", f"{default_mass_kg:g}"]
    if focal_px:
        cmd += ["--focal-px", f"{focal_px:g}"]
    if intrinsics_toml:
        cmd += ["--intrinsics-toml", str(intrinsics_toml)]
    if focal_from_pole:
        cmd += ["--focal-from-pole"]
    if full_size:
        cmd += ["--full-size", str(full_size)]
    return cmd


#: Methods offered by the GUI: (backend, title, one-line description, rough cost, hardware).
#: The user chooses; none is presented as the best.
METHOD_CHOICES: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "mediapipe",
        "MediaPipe, one detection per frame",
        "33 body landmarks on every frame, no temporal smoothing; scaled by the pole.",
        "~30 s per video",
        "CPU",
    ),
    (
        "yolo26depth",
        "YOLO26 pose + depth",
        "17 keypoints per frame plus a monocular depth map; scaled by the pole.",
        "~20 s per video",
        "GPU (CUDA)",
    ),
    (
        "sam3d",
        "SAM 3D Body (3D body model)",
        "3D body model of the athlete; the centre of mass comes from the model; pole scale.",
        "~4 min per video",
        "GPU (CUDA)",
    ),
    (
        "sapiens2",
        "Sapiens2, 308 keypoints",
        "SAM 3 person tracking + dense 308-keypoint pose; scaled by the pole.",
        "~8 min per video",
        "GPU (CUDA)",
    ),
    (
        "yolo3d_mono",
        "Monocular 3D (YOLO26 depth, no pole)",
        "Metric 3D from the depth model; the pole is NOT used for the scale.",
        "GPU, about the cost of YOLO26 pose + depth",
        "GPU (CUDA)",
    ),
)

_CUDA_CACHE: list[tuple[bool, str]] = []


def cuda_status() -> tuple[bool, str]:
    """``(available, reason)``: is a CUDA GPU usable by PyTorch (checked once, lazily)."""
    if _CUDA_CACHE:
        return _CUDA_CACHE[0]
    try:
        import torch

        ok = bool(torch.cuda.is_available())
        reason = "" if ok else "PyTorch sees no CUDA GPU (torch.cuda.is_available() is False)"
    except Exception as exc:  # torch missing or broken
        ok, reason = False, f"PyTorch is not usable here ({type(exc).__name__})"
    _CUDA_CACHE.append((ok, reason))
    return ok, reason


def contacts_hint_text(backend: str, contacts: str) -> str:
    """One-line hint of the options window for a method/contacts pair that biases the events."""
    if backend == "yolo26depth" and contacts == "keypoints":
        return (
            "YOLO26 depth + foot keypoints reads the ankle (COCO-17 has no toe): take-off early, "
            "heights biased up (trial labelled manual_review). Prefer the SAM 3 silhouette."
        )
    return ""


def _ask_options(tk, parent, default_mass: str) -> dict[str, Any] | None:
    """Modal options window: ONE method (the user chooses), the take-off/landing source and the
    depth check. GPU-only choices are greyed out, with the reason, when CUDA is unavailable."""
    from tkinter import ttk

    cuda_ok, cuda_reason = cuda_status()
    win = tk.Toplevel(parent)
    win.title("CMJ video: options")
    win.transient(parent)
    win.resizable(False, False)
    backend = tk.StringVar(value="mediapipe")
    contacts = tk.StringVar(value="keypoints")
    depth = tk.StringVar(value="off")
    mass = tk.StringVar(value=default_mass)
    focal_text = tk.StringVar(value="")
    toml_text = tk.StringVar(value="")
    size_text = tk.StringVar(value="")
    from_pole = tk.BooleanVar(value=False)
    result: dict[str, Any] = {}

    box = ttk.LabelFrame(win, text="Pose method (you choose)")
    box.grid(row=0, column=0, sticky="ew", padx=10, pady=4)
    for name, title, desc, cost, hardware in METHOD_CHOICES:
        gpu_only = hardware.startswith("GPU")
        enabled = cuda_ok or not gpu_only
        label = f"{title}   [{hardware}, {cost}]"
        ttk.Radiobutton(
            box,
            text=label,
            value=name,
            variable=backend,
            state="normal" if enabled else "disabled",
        ).pack(anchor="w", padx=8, pady=(4, 0))
        text = desc if enabled else f"Unavailable: {cuda_reason}."
        ttk.Label(box, text=text, wraplength=520, foreground="#555555").pack(anchor="w", padx=30)

    fbox = ttk.LabelFrame(win, text="Monocular 3D: focal length (one of the three is required)")
    fbox.grid(row=1, column=0, sticky="ew", padx=10, pady=4)
    frow = ttk.Frame(fbox)
    frow.pack(fill="x", padx=8, pady=2)
    ttk.Label(frow, text="Focal length [px]:").pack(side="left")
    focal_entry = ttk.Entry(frow, textvariable=focal_text, width=10)
    focal_entry.pack(side="left", padx=6)
    ttk.Label(frow, text="  Uncropped video size WxH:").pack(side="left")
    size_entry = ttk.Entry(frow, textvariable=size_text, width=11)
    size_entry.pack(side="left", padx=6)
    trow = ttk.Frame(fbox)
    trow.pack(fill="x", padx=8, pady=2)

    def _pick_toml() -> None:
        from tkinter import filedialog

        chosen = filedialog.askopenfilename(
            title="Chessboard Calib intrinsics TOML",
            filetypes=[("TOML", "*.toml"), ("All files", "*.*")],
            parent=win,
        )
        if chosen:
            toml_text.set(chosen)

    toml_button = ttk.Button(trow, text="Intrinsics TOML...", command=_pick_toml)
    toml_button.pack(side="left")
    ttk.Label(trow, textvariable=toml_text, foreground="#555555").pack(side="left", padx=6)
    pole_check = ttk.Checkbutton(
        fbox,
        text="Derive from the pole (not independent of the pole)",
        variable=from_pole,
    )
    pole_check.pack(anchor="w", padx=8, pady=(0, 4))

    def _toggle_focal(*_args: Any) -> None:
        state = "normal" if backend.get() == "yolo3d_mono" else "disabled"
        for widget in (focal_entry, size_entry, toml_button, pole_check):
            widget.configure(state=state)

    backend.trace_add("write", _toggle_focal)
    _toggle_focal()

    cbox = ttk.LabelFrame(win, text="Take-off and landing from")
    cbox.grid(row=2, column=0, sticky="ew", padx=10, pady=4)
    ttk.Radiobutton(cbox, text="Foot keypoints", value="keypoints", variable=contacts).pack(
        anchor="w", padx=8
    )
    ttk.Radiobutton(
        cbox,
        text="SAM 3 silhouette [GPU (CUDA)]"
        + ("" if cuda_ok else f" - unavailable: {cuda_reason}"),
        value="sam3",
        variable=contacts,
        state="normal" if cuda_ok else "disabled",
    ).pack(anchor="w", padx=8)
    contacts_hint = tk.StringVar(value="")
    ttk.Label(cbox, textvariable=contacts_hint, wraplength=520, foreground="#b71c1c").pack(
        anchor="w", padx=8
    )

    def _update_contacts_hint(*_args: Any) -> None:
        contacts_hint.set(contacts_hint_text(backend.get(), contacts.get()))

    backend.trace_add("write", _update_contacts_hint)
    contacts.trace_add("write", _update_contacts_hint)
    _update_contacts_hint()

    dbox = ttk.LabelFrame(win, text="Floor depth check (sole row vs pole base)")
    dbox.grid(row=3, column=0, sticky="ew", padx=10, pady=4)
    ttk.Radiobutton(dbox, text="Off", value="off", variable=depth).pack(anchor="w", padx=8)
    ttk.Radiobutton(
        dbox,
        text="Report only (recorded; the scale is not changed)",
        value="report",
        variable=depth,
        state="normal" if cuda_ok else "disabled",
    ).pack(anchor="w", padx=8)

    mrow = ttk.Frame(win)
    mrow.grid(row=4, column=0, sticky="ew", padx=10, pady=4)
    ttk.Label(mrow, text="Default body mass [kg] (when a sheet has none):").pack(side="left")
    ttk.Entry(mrow, textvariable=mass, width=8).pack(side="left", padx=6)
    ttk.Label(
        win,
        text="The height is the centre-of-mass rise from take-off, scaled by the pole. The "
        f"flight-time height is a check. Gravity: {GRAVITY_QC_LABEL}.",
        wraplength=540,
        foreground="#555555",
    ).grid(row=5, column=0, sticky="w", padx=10)

    def _ok() -> None:
        text = mass.get().strip()
        value = _to_float(text) if text else None
        if text and (value is None or value <= 0):
            from tkinter import messagebox

            messagebox.showerror("Default mass", "Enter a positive number (kg).", parent=win)
            return
        focal_value = _to_float(focal_text.get()) if focal_text.get().strip() else None
        if backend.get() == "yolo3d_mono":
            if focal_text.get().strip() and (focal_value is None or focal_value <= 0):
                from tkinter import messagebox

                messagebox.showerror(
                    "Focal length", "Enter a positive focal in pixels.", parent=win
                )
                return
            if not (focal_value or toml_text.get() or from_pole.get()):
                from tkinter import messagebox

                messagebox.showerror(
                    "Focal length required",
                    "The monocular 3D method needs a focal length. Give the focal in pixels, "
                    "pick an intrinsics TOML, or tick 'Derive from the pole' (not independent).",
                    parent=win,
                )
                return
        mono = backend.get() == "yolo3d_mono"
        size_value = None
        if mono and size_text.get().strip():
            try:
                fw, fh = parse_full_size(size_text.get())
                size_value = f"{fw}x{fh}"
            except ValueError as exc:
                from tkinter import messagebox

                messagebox.showerror("Uncropped video size", str(exc), parent=win)
                return
        result.update(
            backend=backend.get(),
            contacts=contacts.get(),
            depth_check=depth.get(),
            default_mass_kg=value,
            focal_px=focal_value if mono else None,
            intrinsics_toml=(toml_text.get() or None) if mono else None,
            focal_from_pole=bool(from_pole.get()) if mono else False,
            full_size=size_value,
        )
        win.destroy()

    buttons = ttk.Frame(win)
    buttons.grid(row=6, column=0, pady=10)
    ttk.Button(buttons, text="Run", command=_ok).pack(side="left", padx=6)
    ttk.Button(buttons, text="Cancel", command=win.destroy).pack(side="left", padx=6)
    win.protocol("WM_DELETE_WINDOW", win.destroy)
    win.grab_set()
    parent.wait_window(win)
    return result or None


def _run_command_window(tk, parent, cmd: list[str]) -> tuple[int, list[str]]:
    """Run ``cmd`` keeping the GUI responsive (Popen + ``after`` polling); returns
    ``(returncode, output lines)``."""
    from tkinter import ttk

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    lines: list[str] = []
    q: queue.Queue[str | None] = queue.Queue()

    def _reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            q.put(line.rstrip("\n"))
        q.put(None)

    threading.Thread(target=_reader, daemon=True).start()

    win = tk.Toplevel(parent)
    win.title("CMJ video: running")
    win.transient(parent)
    label = ttk.Label(win, text="Running... (the full log is in the terminal)", width=70)
    label.pack(padx=12, pady=(12, 4))
    bar = ttk.Progressbar(win, mode="indeterminate", length=420)
    bar.pack(padx=12, pady=4)
    bar.start(15)
    state = {"done": False, "cancelled": False}

    def _cancel() -> None:
        state["cancelled"] = True
        with contextlib.suppress(Exception):
            proc.terminate()

    ttk.Button(win, text="Cancel", command=_cancel).pack(pady=(4, 12))
    win.protocol("WM_DELETE_WINDOW", _cancel)

    def _poll() -> None:
        try:
            while True:
                item = q.get_nowait()
                if item is None:
                    state["done"] = True
                    break
                lines.append(item)
                print(item, flush=True)
                if item.strip():
                    label.config(text=item.strip()[:90])
        except queue.Empty:
            pass
        if state["done"]:
            win.destroy()
        else:
            win.after(200, _poll)

    win.after(200, _poll)
    parent.wait_window(win)
    code = proc.wait()
    if state["cancelled"]:
        return -1, lines
    return code, lines


def run_cmj_video_gui(parent=None) -> None:
    """GUI: folder -> calibration -> options -> run (or compare) in a subprocess -> open HTML.

    Uses ``parent`` when given (no second Tk root). The exact CLI command is printed in the
    terminal before it runs.
    """
    import tkinter as tk
    from tkinter import filedialog, messagebox

    own_root = parent is None
    root = tk.Tk() if own_root else parent
    if own_root:
        root.withdraw()
    try:
        folder_text = filedialog.askdirectory(title="Folder with the jump videos", parent=root)
        if not folder_text:
            return
        folder = Path(folder_text)
        calib_video = find_calibration_video(folder)
        calib_toml = folder / CALIB_TOML_NAME
        calib_path: Path | None = None
        if calib_toml.is_file():
            try:
                existing = VerticalCalibration.load_toml(calib_toml)
                use = messagebox.askyesno(
                    "Calibration",
                    f"Use the existing calibration (m/px = {existing.meters_per_pixel:.6f})?\n"
                    f"{calib_toml.name}\n\nNo = calibrate again.",
                    parent=root,
                )
                if use:
                    calib_path = calib_toml
            except ValueError as exc:
                messagebox.showwarning(
                    "Calibration", f"{calib_toml.name} cannot be read ({exc}).", parent=root
                )
        if calib_path is None:
            if calib_video is None:
                chosen = filedialog.askopenfilename(
                    title="Calibration video (striped pole)",
                    initialdir=str(folder),
                    filetypes=[("Video", "*.mp4 *.mov *.avi"), ("All files", "*.*")],
                    parent=root,
                )
                if not chosen:
                    return
                calib_video = Path(chosen)
            calib = run_calibration_gui(calib_video, root, output_path=calib_toml)
            if calib is None:
                return
            calib_path = calib_toml

        options = _ask_options(tk, root, "")
        if options is None:
            return
        cmd = build_cli_command(
            folder,
            mode="run",
            calib_path=calib_path,
            backend=options["backend"],
            contacts=options["contacts"],
            depth_check=options["depth_check"],
            default_mass_kg=options["default_mass_kg"],
            focal_px=options["focal_px"],
            intrinsics_toml=options["intrinsics_toml"],
            focal_from_pole=options["focal_from_pole"],
            full_size=options["full_size"],
        )
        print("Running:\n  " + " ".join(f'"{c}"' if " " in c else c for c in cmd), flush=True)
        code, lines = _run_command_window(tk, root, cmd)
        if code == -1:
            messagebox.showinfo("CMJ video", "Cancelled.", parent=root)
            return
        marker = [ln for ln in lines if ln.startswith(RESULT_MARKER)]
        if code != 0 or not marker:
            tail = "\n".join(lines[-12:])
            messagebox.showerror(
                "CMJ video failed",
                f"The analysis ended with code {code}.\n\n{tail}",
                parent=root,
            )
            return
        result = Path(marker[-1][len(RESULT_MARKER) :].strip())
        with contextlib.suppress(Exception):
            webbrowser.open(result.resolve().as_uri())
        messagebox.showinfo("CMJ video", f"Done.\n\n{result}", parent=root)
    finally:
        if own_root:
            with contextlib.suppress(Exception):
                root.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
