"""
Project: vailá
Script: cmj_ai.py

Author: Prof. Paulo R. P. Santiago
Email: paulosantiago@usp.br
GitHub: https://github.com/vaila-multimodaltoolbox/vaila
Creation Date: 01 December 2026
Update Date: 02 December 2026
Version: 0.4.19

Description:
    Optional AI backends and checks for the countermovement jump (CMJ) from video
    (``cmj_video.py``). Everything here works on the ROI-cropped jump video (the crop made with
    the geometry of the calibration video) and returns tables in PIXELS of that ROI video, with
    the 33 MediaPipe pose names, so the jump engine
    (``vaila_and_jump.process_mediapipe_data`` with ``coords="pixel"``) can read them as if they
    came from MediaPipe.

    Backends and checks:

    * ``sapiens2_pose``  - SAM 3 person tracking + Sapiens2 308-keypoint pose
      (``sam3sapiens2.py``), mapped to the 33 MediaPipe names.
    * ``sam3d_pose``     - SAM 3D Body (DINOv3) 3D body model (``sam3dinov3.py``): the MHR70 2D
      keypoints mapped to the 33 MediaPipe names, plus the body-model centre of mass (De Leva,
      ``freekiki_com.com_track``) projected to the image with the model's own camera
      (focal length ``focal_length_px``, principal point at the image centre; checked against the
      model's 2D keypoints, the reprojection error is reported in ``notes``).
    * ``sam3_silhouette`` - per-frame mask statistics (lowest/highest foreground row, area) of
      the selected person from SAM 3, and ``silhouette_foot_events`` (take-off / landing from the
      lowest row of the silhouette).
    * ``depth_plane_ratio`` - ratio of the floor depths (YOLO26 depth, ``yolo_depth3d.py``) at
      the athlete's heel row and at the calibration rod base row; the absolute scale of the model
      cancels in the ratio.

    Person selection (``select_person_id``): among the SAM ids present in at least 30 % of the
    frames (all ids when none is), the one with the smallest ``distance / coverage`` where
    distance is the distance (px) from the median bottom-centre of the id to the jump spot and
    coverage the fraction of frames in which the id exists. Without a spot, the id with the
    largest coverage (ties: the lowest in the image).

Usage:
    uv run --no-sync python vaila/cmj_ai.py sapiens2 -i roi.mp4 -o workdir --spot 325 940
    uv run --no-sync python vaila/cmj_ai.py sam3d -i roi.mp4 -o workdir --spot 325 940
    uv run --no-sync python vaila/cmj_ai.py silhouette -i roi.mp4 -o workdir --spot 325 940

    The heavy backends run as subprocesses of the existing vailá CLIs (one GPU job at a time, the
    GPU memory is released when the subprocess ends). A SAM 3 run folder (``sam_dir``) is
    reusable by the next backend and by the silhouette.

License:
    This program is licensed under the GNU Affero General Public License v3.0.
"""

from __future__ import annotations

import argparse
import gzip
import importlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from .freekiki_com import com_track
except ImportError:
    from freekiki_com import com_track  # ty: ignore[unresolved-import]

MODULE_VERSION = "0.4.19"

#: The 33 MediaPipe pose landmark names, in order.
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

_G = 9.80665
MIN_COVERAGE = 0.3  # an id present in less than this share of the frames is a bystander
DEPTH_MODEL_DEFAULT = "yolo26l-depth.pt"


def _sapiens_sources() -> dict[str, tuple[str, ...]]:
    """MediaPipe name -> Sapiens2 (Goliath 308) names tried in order, per frame."""
    src: dict[str, tuple[str, ...]] = {}
    for side, sp in (("left", "l"), ("right", "r")):
        src[f"{side}_eye_inner"] = (f"{sp}_inner_end_of_upper_lash_line", f"{side}_eye")
        src[f"{side}_eye"] = (f"{side}_eye",)
        src[f"{side}_eye_outer"] = (f"{sp}_outer_end_of_upper_lash_line", f"{side}_eye")
        src[f"{side}_ear"] = (f"{side}_ear",)
        src[f"mouth_{side}"] = (f"{sp}_outer_corner_of_mouth",)
        for part in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "heel"):
            src[f"{side}_{part}"] = (f"{side}_{part}",)
        # the hand points of MediaPipe sit at the knuckles (MCP), not at the fingertips
        src[f"{side}_pinky"] = (f"{side}_pinky_finger_third_joint", f"{side}_wrist")
        src[f"{side}_index"] = (f"{side}_forefinger_third_joint", f"{side}_wrist")
        src[f"{side}_thumb"] = (f"{side}_thumb_third_joint", f"{side}_wrist")
        src[f"{side}_foot_index"] = (f"{side}_big_toe",)
    src["nose"] = ("nose",)
    return src


def _mhr70_sources() -> dict[str, tuple[str, ...]]:
    """MediaPipe name -> MHR70 (hyphenated) names tried in order, per frame."""
    src: dict[str, tuple[str, ...]] = {}
    for side in ("left", "right"):
        h = side
        src[f"{side}_eye_inner"] = (f"{h}-eye",)
        src[f"{side}_eye"] = (f"{h}-eye",)
        src[f"{side}_eye_outer"] = (f"{h}-eye",)
        src[f"{side}_ear"] = (f"{h}-ear",)
        for part in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "heel"):
            src[f"{side}_{part}"] = (f"{h}-{part}",)
        src[f"{side}_pinky"] = (f"{h}-pinky-third-joint", f"{h}-wrist")
        src[f"{side}_index"] = (f"{h}-index-third-joint", f"{h}-wrist")
        src[f"{side}_thumb"] = (f"{h}-thumb-third-joint", f"{h}-wrist")
        src[f"{side}_foot_index"] = (f"{h}-big-toe-tip",)
    src["nose"] = ("nose",)
    # MHR70 has no mouth keypoints: mouth_left / mouth_right stay NaN
    return src


SAPIENS2_TO_MP33 = _sapiens_sources()
MHR70_TO_MP33 = _mhr70_sources()


@dataclass
class PoseResult:
    """A pose table in pixels of the ROI video with the MediaPipe-33 column names."""

    df: pd.DataFrame
    source: str  # "sapiens2" | "sam3d"
    person_id: int | None
    sam_dir: Path | None
    runtime_s: float
    notes: list[str] = field(default_factory=list)
    units: str = "px"  # "px" (ROI pixels, y down) or "m" (metres, x right, y up, z forward)
    meta: dict[str, Any] = field(default_factory=dict)  # scale provenance, e.g. for scale=


# --------------------------------------------------------------------------- helpers


def _sibling(name: str) -> Any:
    """Import a sibling module lazily, as a package member or standalone."""
    if __package__:
        return importlib.import_module(f"{__package__}.{name}")
    return importlib.import_module(name)


def _script(name: str) -> Path:
    return Path(__file__).resolve().parent / name


def _video_info(video: Path) -> tuple[int, int, int, float]:
    """(n_frames, width, height, fps) of a video, counted by decoding when the header is off."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"Could not open video: {video}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cap.release()
    return n, w, h, fps


def empty_pose_frame(n_frames: int, *, with_cg: bool = False) -> pd.DataFrame:
    """A table with ``frame_index`` and NaN MediaPipe-33 columns, one row per frame."""
    data: dict[str, Any] = {"frame_index": np.arange(n_frames, dtype=int)}
    for name in MP33_NAMES:
        for axis in "xyz":
            data[f"{name}_{axis}"] = np.full(n_frames, np.nan)
    if with_cg:
        data["cg_x"] = np.full(n_frames, np.nan)
        data["cg_y"] = np.full(n_frames, np.nan)
    return pd.DataFrame(data)


def _fill_from_sources(
    out: pd.DataFrame,
    lookup: dict[str, tuple[np.ndarray, np.ndarray]],
    sources: dict[str, tuple[str, ...]],
) -> None:
    """Fill ``out`` x/y from the first valid source of each name, frame by frame."""
    for mp_name, candidates in sources.items():
        x = np.full(len(out), np.nan)
        y = np.full(len(out), np.nan)
        for cand in candidates:
            if cand not in lookup:
                continue
            cx, cy = lookup[cand]
            take = ~(np.isfinite(x) & np.isfinite(y)) & np.isfinite(cx) & np.isfinite(cy)
            x[take] = cx[take]
            y[take] = cy[take]
        out[f"{mp_name}_x"] = x
        out[f"{mp_name}_y"] = y


def _align(frames: np.ndarray, values: np.ndarray, n_frames: int) -> np.ndarray:
    """Values placed at their frame index in a NaN vector of ``n_frames``."""
    out = np.full(n_frames, np.nan)
    frames = np.asarray(frames, dtype=int)
    ok = (frames >= 0) & (frames < n_frames)
    out[frames[ok]] = np.asarray(values, dtype=float)[ok]
    return out


def sapiens2_to_mp33(wide: pd.DataFrame, n_frames: int) -> pd.DataFrame:
    """Sapiens2 wide table (``frame``, ``<name>_x``, ``<name>_y``) -> MediaPipe-33 table."""
    out = empty_pose_frame(n_frames)
    frames = wide["frame"].to_numpy(dtype=int)
    lookup: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    needed = {c for cands in SAPIENS2_TO_MP33.values() for c in cands}
    for name in needed:
        if f"{name}_x" in wide.columns and f"{name}_y" in wide.columns:
            lookup[name] = (
                _align(frames, wide[f"{name}_x"].to_numpy(dtype=float), n_frames),
                _align(frames, wide[f"{name}_y"].to_numpy(dtype=float), n_frames),
            )
    _fill_from_sources(out, lookup, SAPIENS2_TO_MP33)
    return out


def mhr70_to_mp33(kp2d_long: pd.DataFrame, person_id: int, n_frames: int) -> pd.DataFrame:
    """MHR70 long 2D table (``frame``, ``person_id``, ``kpt_name``, ``x_px``, ``y_px``)."""
    sub = kp2d_long[kp2d_long["person_id"] == person_id]
    out = empty_pose_frame(n_frames)
    lookup: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, grp in sub.groupby("kpt_name"):
        frames = grp["frame"].to_numpy(dtype=int)
        lookup[str(name)] = (
            _align(frames, grp["x_px"].to_numpy(dtype=float), n_frames),
            _align(frames, grp["y_px"].to_numpy(dtype=float), n_frames),
        )
    _fill_from_sources(out, lookup, MHR70_TO_MP33)
    return out


# --------------------------------------------------------------------------- person selection


def _tracks_bottom_centre(tracks: pd.DataFrame) -> pd.DataFrame:
    """Normalise a tracks table to ``frame, person_id, x, y`` (bottom-centre, px).

    Accepts ``x``/``y`` already (bottom-centre) or the SAM bbox columns
    ``x_px, y_px, w_px, h_px`` (top-left + size) with ``obj_id``.
    """
    df = tracks.copy()
    if "person_id" not in df.columns and "obj_id" in df.columns:
        df["person_id"] = df["obj_id"]
    if "x" not in df.columns and {"x_px", "y_px", "w_px", "h_px"} <= set(df.columns):
        df["x"] = df["x_px"] + 0.5 * df["w_px"]
        df["y"] = df["y_px"] + df["h_px"]
    return df[["frame", "person_id", "x", "y"]]


def select_person_id(
    tracks: pd.DataFrame, spot_xy: tuple[float, float] | None, n_frames: int
) -> int | None:
    """The person id of the jumper.

    ``tracks`` has one row per (frame, person id) with the bottom-centre x/y in px (columns
    ``frame``, ``person_id``, ``x``, ``y``; SAM ``obj_id``/``x_px..h_px`` columns also work).
    Rule: ids present in fewer than 30 % of the frames are dropped (all are kept when that would
    drop everything); the winner has the smallest ``distance / coverage`` where distance is
    from the id's median bottom-centre to ``spot_xy`` and coverage the share of ``n_frames`` in
    which the id exists. Without a spot the winner has the largest coverage, ties the lowest
    median y (closest to the camera). None when there are no tracks.
    """
    if tracks is None or len(tracks) == 0:
        return None
    df = _tracks_bottom_centre(tracks).dropna(subset=["x", "y"])
    if df.empty:
        return None
    n = max(int(n_frames), 1)
    rows = []
    for pid, grp in df.groupby("person_id"):
        coverage = grp["frame"].nunique() / n
        rows.append((int(str(pid)), coverage, float(grp["x"].median()), float(grp["y"].median())))
    keep = [r for r in rows if r[1] >= MIN_COVERAGE] or rows
    if spot_xy is None:
        best = max(keep, key=lambda r: (round(r[1], 6), r[3]))
        return best[0]
    sx, sy = float(spot_xy[0]), float(spot_xy[1])

    def score(r: tuple[int, float, float, float]) -> float:
        return float(np.hypot(r[2] - sx, r[3] - sy)) / max(r[1], 1e-6)

    return min(keep, key=score)[0]


def _read_sam_tracks(sam_dir: Path) -> pd.DataFrame:
    for name in ("sam_tracks.csv", "sam_bbox_tracks.csv"):
        path = sam_dir / name
        if path.is_file():
            return pd.read_csv(path)
    raise FileNotFoundError(f"sam_tracks.csv not found under {sam_dir}")


def _pick_person(
    sam_dir: Path, spot_xy: tuple[float, float] | None, n_frames: int
) -> tuple[int | None, pd.DataFrame]:
    tracks = _read_sam_tracks(sam_dir)
    return select_person_id(tracks, spot_xy, n_frames), tracks


# --------------------------------------------------------------------------- subprocess runs


def _run_logged(cmd: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    with log_path.open("w", encoding="utf-8") as fh:
        fh.write("$ " + " ".join(cmd) + "\n")
        fh.flush()
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, check=False)
    return proc.returncode


def _newest_run_dir(workdir: Path, prefix: str, stem: str) -> Path | None:
    """The newest ``<workdir>/<prefix>_*/<stem>`` folder holding a finished run."""
    cands = sorted(workdir.glob(f"{prefix}_*/{stem}"), key=lambda p: p.parent.name)
    for cand in reversed(cands):
        if cand.is_dir():
            return cand
    return None


def _sam_dir_of(run_dir: Path) -> Path | None:
    sam = run_dir / "sam3"
    return sam if (sam / "sam_tracks.csv").is_file() else None


def sapiens2_pose(
    roi_video: Path,
    workdir: Path,
    *,
    spot_xy: tuple[float, float] | None = None,
    model: str = "1b",
    sam_dir: Path | None = None,
) -> PoseResult:
    """SAM 3 + Sapiens2 pose of the jumper, as a MediaPipe-33 table in ROI pixels.

    Runs ``sam3sapiens2.py`` (``-t person --keep-sam-masks``, no overlay) as a subprocess; with
    ``sam_dir`` the SAM 3 stage is skipped (``--sam-results``). The log is
    ``<workdir>/<stem>_sapiens2.log``.
    """
    t0 = time.time()
    roi_video = Path(roi_video).resolve()
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    stem = roi_video.stem
    notes: list[str] = []
    n_frames, _w, _h, _fps = _video_info(roi_video)
    cmd = [
        sys.executable,
        "-u",
        str(_script("sam3sapiens2.py")),
        "-i",
        str(roi_video),
        "-o",
        str(workdir),
        "-t",
        "person",
        "--model",
        model,
        "--keep-sam-masks",
        "--no-overlay",
    ]
    if sam_dir is not None:
        cmd += ["--sam-results", str(Path(sam_dir).resolve())]
    rc = _run_logged(cmd, workdir / f"{stem}_sapiens2.log")
    run_dir = _newest_run_dir(workdir, "processed_sam3sapiens2", stem)
    if rc != 0 or run_dir is None:
        raise RuntimeError(
            f"sam3sapiens2 failed (exit {rc}); see {workdir / (stem + '_sapiens2.log')}"
        )
    used_sam = _sam_dir_of(run_dir) or (Path(sam_dir).resolve() if sam_dir else None)
    if used_sam is None:
        raise RuntimeError(f"SAM 3 folder not found under {run_dir}")
    pid, _tracks = _pick_person(used_sam, spot_xy, n_frames)
    if pid is None:
        raise RuntimeError("no SAM 3 person track found")
    n_ids = _tracks["obj_id"].nunique() if "obj_id" in _tracks.columns else 1
    if n_ids > 1:
        notes.append(f"{n_ids} SAM ids in the ROI; selected id {pid} by the spot rule")
    wide_path = run_dir / f"{stem}_id_{pid:02d}_sapiens_pose.csv"
    if not wide_path.is_file():
        raise FileNotFoundError(f"Sapiens2 pose of id {pid} not found: {wide_path}")
    wide = pd.read_csv(wide_path)
    df = sapiens2_to_mp33(wide, n_frames)
    notes.append(f"sapiens2 {model}; {int(df['left_ankle_x'].notna().sum())}/{n_frames} frames")
    return PoseResult(df, "sapiens2", pid, used_sam, time.time() - t0, notes)


# --------------------------------------------------------------------------- 3D body model (CoM)


def project_pinhole(
    xyz: np.ndarray, focal_px: np.ndarray | float, cx: float, cy: float
) -> tuple[np.ndarray, np.ndarray]:
    """Pinhole projection (camera space, y down) of ``(n, 3)`` points to pixels ``(u, v)``."""
    xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
    f = np.asarray(focal_px, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(xyz[:, 2] > 0, xyz[:, 2], np.nan)
        u = f * xyz[:, 0] / z + cx
        v = f * xyz[:, 1] / z + cy
    return u, v


def _points_by_name(
    kp3d_long: pd.DataFrame, person_id: int, n_frames: int
) -> dict[str, np.ndarray]:
    """``name -> (n_frames, 3)`` camera-space points (m) of one person."""
    sub = kp3d_long[kp3d_long["person_id"] == person_id]
    out: dict[str, np.ndarray] = {}
    for name, grp in sub.groupby("kpt_name"):
        arr = np.full((n_frames, 3), np.nan)
        frames = grp["frame"].to_numpy(dtype=int)
        ok = (frames >= 0) & (frames < n_frames)
        arr[frames[ok]] = grp[["xcam_m", "ycam_m", "zcam_m"]].to_numpy(dtype=float)[ok]
        out[str(name)] = arr
    return out


def _focal_per_frame(camera: pd.DataFrame, person_id: int, n_frames: int) -> np.ndarray:
    sub = camera[camera["person_id"] == person_id]
    return _align(sub["frame"].to_numpy(dtype=int), sub["focal_length_px"].to_numpy(), n_frames)


def sam3d_com_pixels(
    kp3d_long: pd.DataFrame,
    camera: pd.DataFrame,
    person_id: int,
    width: int,
    height: int,
    n_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Body-model centre of mass (De Leva) per frame projected to ROI pixels ``(cg_x, cg_y)``.

    The CoM is computed in camera space from ``xcam/ycam/zcam`` (``freekiki_com.com_track``) and
    projected with the per-frame ``focal_length_px`` and the principal point at the image centre
    ``(width / 2, height / 2)``, the convention of ``sam3dinov3.py`` (checked by
    ``sam3d_reprojection_error_px``).
    """
    pts = _points_by_name(kp3d_long, person_id, n_frames)
    com = com_track(pts)
    if com.shape[0] != n_frames:
        return np.full(n_frames, np.nan), np.full(n_frames, np.nan)
    focal = _focal_per_frame(camera, person_id, n_frames)
    return project_pinhole(com, focal, width / 2.0, height / 2.0)


def sam3d_reprojection_error_px(
    kp3d_long: pd.DataFrame,
    kp2d_long: pd.DataFrame,
    camera: pd.DataFrame,
    person_id: int,
    width: int,
    height: int,
) -> float:
    """Median distance (px) between the 3D keypoints projected with the model camera and the 2D keypoints."""
    m = kp3d_long.merge(kp2d_long, on=["frame", "person_id", "kpt_idx", "kpt_name"])
    m = m.merge(camera[["frame", "person_id", "focal_length_px"]], on=["frame", "person_id"])
    m = m[m["person_id"] == person_id]
    if m.empty:
        return float("nan")
    u, v = project_pinhole(
        m[["xcam_m", "ycam_m", "zcam_m"]].to_numpy(),
        m["focal_length_px"].to_numpy(),
        width / 2.0,
        height / 2.0,
    )
    err = np.hypot(u - m["x_px"].to_numpy(), v - m["y_px"].to_numpy())
    return float(np.nanmedian(err))


def sam3d_pose(
    roi_video: Path,
    workdir: Path,
    *,
    spot_xy: tuple[float, float] | None = None,
    sam_dir: Path | None = None,
    focal_px: float | None = None,
) -> PoseResult:
    """SAM 3D Body (DINOv3) pose of the jumper: MediaPipe-33 table in ROI pixels + body-model CoM.

    Runs ``sam3dinov3.py`` as a subprocess (``--sam-results`` when ``sam_dir`` is given;
    ``--focal-px`` when ``focal_px`` is given, else the model's default field of view). The
    returned table has ``cg_x``/``cg_y`` (px): the De Leva CoM of the 3D body model projected
    with the model camera. ``notes`` carry the median reprojection error in px.
    """
    t0 = time.time()
    roi_video = Path(roi_video).resolve()
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    stem = roi_video.stem
    notes: list[str] = []
    n_frames, width, height, _fps = _video_info(roi_video)
    cmd = [
        sys.executable,
        "-u",
        str(_script("sam3dinov3.py")),
        "-i",
        str(roi_video),
        "-o",
        str(workdir),
        "-t",
        "person",
        "--keep-sam-masks",
        "--no-overlay",
    ]
    if sam_dir is not None:
        cmd += ["--sam-results", str(Path(sam_dir).resolve())]
    if focal_px is not None:
        cmd += ["--focal-px", str(float(focal_px))]
    log = workdir / f"{stem}_sam3d.log"
    rc = _run_logged(cmd, log)
    run_dir = _newest_run_dir(workdir, "processed_sam3dinov3", stem)
    if rc != 0 or run_dir is None:
        raise RuntimeError(f"sam3dinov3 failed (exit {rc}); see {log}")
    used_sam = _sam_dir_of(run_dir) or (Path(sam_dir).resolve() if sam_dir else None)
    if used_sam is None:
        raise RuntimeError(f"SAM 3 folder not found under {run_dir}")
    pid, tracks = _pick_person(used_sam, spot_xy, n_frames)
    if pid is None:
        raise RuntimeError("no SAM 3 person track found")
    n_ids = tracks["obj_id"].nunique() if "obj_id" in tracks.columns else 1
    if n_ids > 1:
        notes.append(f"{n_ids} SAM ids in the ROI; selected id {pid} by the spot rule")
    k2 = pd.read_csv(run_dir / f"{stem}_sam3dinov3_keypoints2d.csv")
    k3 = pd.read_csv(run_dir / f"{stem}_sam3dinov3_keypoints3d.csv")
    cam = pd.read_csv(run_dir / f"{stem}_sam3dinov3_camera.csv")
    df = mhr70_to_mp33(k2, pid, n_frames)
    df["cg_x"], df["cg_y"] = sam3d_com_pixels(k3, cam, pid, width, height, n_frames)
    err = sam3d_reprojection_error_px(k3, k2, cam, pid, width, height)
    focal = cam.loc[cam["person_id"] == pid, "focal_length_px"]
    notes.append(f"reprojection_median_px={err:.4f} (principal point = image centre)")
    if len(focal):
        notes.append(f"focal_length_px median={float(focal.median()):.1f}")
    notes.append("mouth_left/mouth_right are NaN (MHR70 has no mouth keypoints)")
    return PoseResult(df, "sam3d", pid, used_sam, time.time() - t0, notes)


# --------------------------------------------------------------------------- YOLO26 pose + depth

#: COCO-17 keypoint index of each MediaPipe name the YOLO26 pose model provides (others copy one)
_COCO17_TO_MP33: dict[str, int] = {
    "nose": 0,
    "left_eye": 1,
    "right_eye": 2,
    "left_ear": 3,
    "right_ear": 4,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_elbow": 7,
    "right_elbow": 8,
    "left_wrist": 9,
    "right_wrist": 10,
    "left_hip": 11,
    "right_hip": 12,
    "left_knee": 13,
    "right_knee": 14,
    "left_ankle": 15,
    "right_ankle": 16,
}
#: MediaPipe names without a COCO-17 point, copied from the nearest COCO point
_COCO17_COPIES: dict[str, str] = {
    "mouth_left": "nose",
    "mouth_right": "nose",
    "left_eye_inner": "left_eye",
    "left_eye_outer": "left_eye",
    "right_eye_inner": "right_eye",
    "right_eye_outer": "right_eye",
    "left_pinky": "left_wrist",
    "left_index": "left_wrist",
    "left_thumb": "left_wrist",
    "right_pinky": "right_wrist",
    "right_index": "right_wrist",
    "right_thumb": "right_wrist",
    "left_heel": "left_ankle",
    "right_heel": "right_ankle",
    "left_foot_index": "left_ankle",
    "right_foot_index": "right_ankle",
}


def coco17_to_mp33(
    uv: np.ndarray, z: np.ndarray | None = None
) -> tuple[dict[str, tuple[float, float]], dict[str, float]]:
    """One person's COCO-17 ``(17, 2)`` pixels (and optional ``(17,)`` depth) -> MediaPipe-33.

    Returns ``(xy, depth)`` dictionaries keyed by MediaPipe name. Names without a COCO point
    copy the nearest one (``_COCO17_COPIES``): heel and foot_index are the ankle.
    """
    xy: dict[str, tuple[float, float]] = {}
    dz: dict[str, float] = {}
    for name, idx in _COCO17_TO_MP33.items():
        xy[name] = (float(uv[idx, 0]), float(uv[idx, 1]))
        dz[name] = float(z[idx]) if z is not None else float("nan")
    for name, src in _COCO17_COPIES.items():
        xy[name], dz[name] = xy[src], dz[src]
    return xy, dz


def _pick_nearest_person(
    people: dict[int, np.ndarray], spot_xy: tuple[float, float] | None, kp_conf: float
) -> np.ndarray | None:
    """The ``(17, 3)`` keypoints of the person whose feet are nearest the spot (or the most
    confident without a spot)."""
    best, best_score = None, float("inf")
    for kp in people.values():
        ok = kp[:, 2] >= kp_conf
        if int(ok.sum()) < 5:
            continue
        if spot_xy is None:
            score = -float(kp[ok, 2].mean())
        else:
            feet = kp[[15, 16]]
            feet = feet[feet[:, 2] >= kp_conf]
            pts = feet if len(feet) else kp[ok]
            bx, by = float(pts[:, 0].mean()), float(pts[:, 1].max())
            score = float(np.hypot(bx - spot_xy[0], by - spot_xy[1]))
        if score < best_score:
            best, best_score = kp, score
    return best


def yolo26depth_pose(
    roi_video: Path,
    workdir: Path,
    *,
    spot_xy: tuple[float, float] | None = None,
    pose_model: str = "yolo26x-pose.pt",
    depth_model: str = "yolo26l-depth.pt",
    pose_conf: float = 0.25,
    kp_conf: float = 0.3,
    device: str | None = None,
) -> PoseResult:
    """YOLO26 pose + YOLO26 monocular depth of the jumper (``source = "yolo26depth"``).

    Per frame the person nearest ``spot_xy`` is taken from the YOLO26 pose model (COCO-17, mapped
    to the MediaPipe-33 names: heel and foot_index are the ankle; pinky/index/thumb the wrist;
    mouth the nose; eye inner/outer the eye) and the metric depth map of ``depth_model`` is
    sampled at each keypoint (``yolo_depth3d.sample_depth``, the nearest-fifth foreground of a
    small window). ``<name>_z`` is that depth in METRES (not MediaPipe units); ``depth_hip_m``
    is the median depth of the two hips. ``notes`` carry the median/IQR of ``depth_hip_m`` over
    the quiet-stance frames (10-40) and over the flight (events from the ankles).
    Runs in-process (one model pair, released at the end).
    """
    import cv2

    t0 = time.time()
    roi_video = Path(roi_video).resolve()
    Path(workdir).mkdir(parents=True, exist_ok=True)
    n_frames, _w, _h, fps = _video_info(roi_video)
    yd = _sibling("yolo_depth3d")
    from ultralytics import YOLO

    dev = yd._device(device)
    models_dir = Path(__file__).resolve().parent / "models"
    pose = YOLO(str(yd.ensure_weights(pose_model, models_dir)))
    depth_net = YOLO(str(yd.ensure_weights(depth_model, models_dir)))
    out = empty_pose_frame(n_frames)
    out["depth_hip_m"] = np.nan
    cols_xy = {
        n: (out.columns.get_loc(f"{n}_x"), out.columns.get_loc(f"{n}_y")) for n in MP33_NAMES
    }
    cols_z = {n: out.columns.get_loc(f"{n}_z") for n in MP33_NAMES}
    hip_col = out.columns.get_loc("depth_hip_m")
    arr = out.to_numpy(dtype=float).copy()
    cap = cv2.VideoCapture(str(roi_video))
    idx = 0
    n_found = 0
    while True:
        ok, frame = cap.read()
        if not ok or idx >= n_frames:
            break
        kp = _pick_nearest_person(yd.pose_keypoints(pose, frame, dev, pose_conf), spot_xy, kp_conf)
        if kp is not None:
            uv = kp[:, :2].astype(np.float64).copy()
            uv[~(kp[:, 2] >= kp_conf)] = np.nan
            dmap = yd.predict_depth(depth_net, frame, dev)
            z, _n = yd.sample_depth(dmap, uv, radius=yd.window_radius(uv))
            xy, dz = coco17_to_mp33(uv, z)
            for name in MP33_NAMES:
                arr[idx, cols_xy[name][0]], arr[idx, cols_xy[name][1]] = xy[name]
                arr[idx, cols_z[name]] = dz[name]
            hips = np.array([z[11], z[12]])
            if np.isfinite(hips).any():
                arr[idx, hip_col] = float(np.nanmedian(hips))
            n_found += 1
        idx += 1
    cap.release()
    del pose, depth_net
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:  # pragma: no cover - CPU only machines
        pass
    df = pd.DataFrame(arr, columns=out.columns)
    df["frame_index"] = df["frame_index"].astype(int)
    notes = [
        f"yolo26 pose {pose_model} + depth {depth_model}; person found in {n_found}/{n_frames} frames",
        "<name>_z columns are metric depth in METRES (camera depth of the depth model), not "
        "MediaPipe units; depth_hip_m = median depth of the two hips",
        "heel and foot_index are the ankle keypoint (COCO-17 has no foot points)",
    ]
    ev = silhouette_foot_events(df[["left_ankle_y", "right_ankle_y"]].max(axis=1).to_numpy(), fps)
    hip = df["depth_hip_m"].to_numpy()

    def _stats(seg: np.ndarray) -> str:
        seg = seg[np.isfinite(seg)]
        if seg.size == 0:
            return "n/a"
        q1, med, q3 = np.percentile(seg, [25, 50, 75])
        return f"median {med:.3f} m, IQR {q3 - q1:.3f} m (q1 {q1:.3f}, q3 {q3:.3f}, n={seg.size})"

    notes.append("depth_hip_m quiet frames 10-40: " + _stats(hip[10:41]))
    if ev["takeoff_frame"] is not None:
        a, b = int(ev["takeoff_frame"]), int(ev["landing_frame"])
        notes.append(
            f"ankle events: takeoff {a}, landing {b}, flight {ev['flight_time_s']:.3f} s; "
            f"depth_hip_m flight frames {a}-{b - 1}: " + _stats(hip[a:b])
        )
    else:
        notes.append("ankle events: no flight found; " + str(ev["note"]))
    return PoseResult(df, "yolo26depth", None, None, time.time() - t0, notes)


# --------------------------------------------------------------------------- monocular metric 3D

#: MediaPipe name -> MHR70 name used by ``freekiki_com.com_track`` (the De Leva segments)
_MP_TO_MHR_COM: dict[str, str] = {
    "left_ear": "left-ear",
    "right_ear": "right-ear",
    "left_shoulder": "left-shoulder",
    "right_shoulder": "right-shoulder",
    "left_elbow": "left-elbow",
    "right_elbow": "right-elbow",
    "left_wrist": "left-wrist",
    "right_wrist": "right-wrist",
    "left_hip": "left-hip",
    "right_hip": "right-hip",
    "left_knee": "left-knee",
    "right_knee": "right-knee",
    "left_ankle": "left-ankle",
    "right_ankle": "right-ankle",
    "left_foot_index": "left-big-toe-tip",
    "right_foot_index": "right-big-toe-tip",
}
_FOOT_POINTS = ("left_heel", "right_heel", "left_foot_index", "right_foot_index")


def roi_pose_to_full_pixels(pose: pd.DataFrame, crop: Any | None) -> pd.DataFrame:
    """MediaPipe-33 table in ROI pixels -> ``frame, p0_x, p0_y, ...`` in full-frame pixels.

    This is the pixel CSV layout of ``yolo_depth3d --pixels`` (33 markers in MediaPipe order).
    ``crop`` is a ``cmj_calibration.CropInfo`` (None: the video is not cropped).
    """
    out: dict[str, Any] = {"frame": pose["frame_index"].to_numpy(dtype=int)}
    for k, name in enumerate(MP33_NAMES):
        x = pose[f"{name}_x"].to_numpy(dtype=float)
        y = pose[f"{name}_y"].to_numpy(dtype=float)
        if crop is not None:
            x, y = crop.calib_to_full(x, y)
        out[f"p{k}_x"], out[f"p{k}_y"] = x, y
    return pd.DataFrame(out)


def camera_to_metric_pose(
    frames: np.ndarray,
    xyz_cam: np.ndarray,
    n_frames: int,
    *,
    baseline_window: tuple[int, int] = (10, 40),
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Camera-frame points (x right, y DOWN, z forward, m) -> MediaPipe-33 table in metres.

    ``xyz_cam`` is ``(rows, 33, 3)`` or ``(rows, 17, 3)`` (COCO-17, copied to the MediaPipe
    names as in ``coco17_to_mp33``) for the video frames ``frames``. Output axes: x right (zero at
    the median hip x of the quiet stance), y UP (zero at the floor = the median lowest foot point
    of the quiet stance), z forward (camera depth, unchanged). ``cg_x``/``cg_y`` is the De Leva
    CoM (``freekiki_com.com_track``) in the same axes. Also returns ``{"floor_up_cam_m",
    "x0_cam_m", "hip_depth_quiet_m"}``.
    """
    xyz = np.asarray(xyz_cam, dtype=float)
    n_mark = xyz.shape[1]
    full = np.full((n_frames, 33, 3), np.nan)
    frames = np.asarray(frames, dtype=int)
    keep = (frames >= 0) & (frames < n_frames)
    if n_mark == 33:
        full[frames[keep]] = xyz[keep]
    elif n_mark == 17:
        for k, name in enumerate(MP33_NAMES):
            src = _COCO17_TO_MP33.get(name)
            if src is None:
                src = _COCO17_TO_MP33[_COCO17_COPIES[name]]
            full[frames[keep], k] = xyz[keep, src]
    else:
        raise ValueError(f"expected 33 (MediaPipe) or 17 (COCO) markers, got {n_mark}")
    idx = {name: k for k, name in enumerate(MP33_NAMES)}
    up = -full[:, :, 1]
    a, b = baseline_window
    a, b = max(0, a), min(n_frames, b + 1)
    feet = np.stack([up[:, idx[n]] for n in _FOOT_POINTS], axis=1)
    with np.errstate(all="ignore"):
        lowest = np.nanmin(np.where(np.isfinite(feet), feet, np.inf), axis=1)
    lowest[~np.isfinite(lowest)] = np.nan
    floor_up = float(np.nanmedian(lowest[a:b])) if np.isfinite(lowest[a:b]).any() else 0.0
    hips_x = 0.5 * (full[:, idx["left_hip"], 0] + full[:, idx["right_hip"], 0])
    x0 = float(np.nanmedian(hips_x[a:b])) if np.isfinite(hips_x[a:b]).any() else 0.0
    hips_z = 0.5 * (full[:, idx["left_hip"], 2] + full[:, idx["right_hip"], 2])
    z_quiet = float(np.nanmedian(hips_z[a:b])) if np.isfinite(hips_z[a:b]).any() else float("nan")

    df = empty_pose_frame(n_frames, with_cg=True)
    for k, name in enumerate(MP33_NAMES):
        df[f"{name}_x"] = full[:, k, 0] - x0
        df[f"{name}_y"] = up[:, k] - floor_up
        df[f"{name}_z"] = full[:, k, 2]
    pts = {mhr: full[:, idx[mp], :] for mp, mhr in _MP_TO_MHR_COM.items()}
    com = com_track(pts)
    if com.shape[0] == n_frames:
        df["cg_x"] = com[:, 0] - x0
        df["cg_y"] = -com[:, 1] - floor_up
    return df, {"floor_up_cam_m": floor_up, "x0_cam_m": x0, "hip_depth_quiet_m": z_quiet}


def write_pinhole_intrinsics_toml(
    path: Path, focal_px: float, principal_px: tuple[float, float], image_size: tuple[int, int]
) -> Path:
    """Pinhole intrinsics TOML in the format of ``chessboard_calib.load_intrinsics_toml``.

    ``fx = fy = focal_px``, ``(cx, cy) = principal_px`` (pixels of the image the TOML belongs to)
    and zero distortion (``k1 k2 k3 p1 p2``).
    """
    lines = [
        "# Camera intrinsics written by vaila/cmj_ai.py (pinhole, no distortion)",
        f"# image_size = {int(image_size[0])} x {int(image_size[1])}",
        f"fx = {float(focal_px):.10g}",
        f"fy = {float(focal_px):.10g}",
        f"cx = {float(principal_px[0]):.10g}",
        f"cy = {float(principal_px[1]):.10g}",
        "k1 = 0",
        "k2 = 0",
        "k3 = 0",
        "p1 = 0",
        "p2 = 0",
    ]
    path = Path(path)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _read_cam_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    d = pd.read_csv(path)
    frames = d["frame"].to_numpy(dtype=int)
    xyz = d.drop(columns="frame").to_numpy(dtype=float)
    return frames, xyz.reshape(len(d), -1, 3)


def yolo3d_mono_pose(
    roi_video: Path,
    workdir: Path,
    *,
    calib: Any,
    pose_csv_px: Path | pd.DataFrame | None = None,
    spot_xy: tuple[float, float] | None = None,
    focal_px: float | None = None,
    full_video: Path | None = None,
    principal_px: tuple[float, float] | None = None,
    depth_model: str = "yolo26x-depth.pt",
    smooth_hz: float = 2.0,
) -> PoseResult:
    """Fully monocular metric pose: ``yolo_depth3d.py`` (2D keypoints + YOLO26 metric depth).

    The result is in METRES (``PoseResult.units == "m"``): x right, y up (0 at the floor level of
    the quiet stance), z forward; feed it to ``process_mediapipe_data(coords="metric",
    scale=result.meta)``. The scale comes from the depth network and the focal length, NOT from the
    pole: ``calib`` (a ``VerticalCalibration``) only supplies the crop geometry (to map the ROI
    pixels back to the full frame, where the camera's principal point is the image centre) and
    the pole's metres-per-pixel, which is reported in ``notes`` for comparison, never used.

    ``full_video`` is the uncropped video (strongly recommended: the ROI is a crop, so its centre
    is not the camera's principal point). ``depth_model`` defaults to the ``yolo_depth3d`` default (x):
    the absolute depth differs by about 13 % between the l and x weights. Without ``full_video`` the ROI video is used and the geometry is
    approximate. ``pose_csv_px`` is the MediaPipe-33 table (or CSV path) in ROI pixels
    (``frame_index, <name>_x, <name>_y, ...``); without it the YOLO26 pose of ``yolo_depth3d`` is
    used. Without ``full_video``, ``principal_px`` (the camera's principal point in ROI pixels, e.g.
    ``(273.4, 537.0)`` for a 1920x1080 camera cropped at x=687, y=3) is written to an intrinsics
    TOML in the workdir and ``yolo_depth3d`` runs on the ROI video with ``--intrinsics-toml``
    (``fx = fy = focal_px``, no distortion); without it the ROI centre is the principal point.
    ``focal_px`` None means a GUESS (the image diagonal, like ``yolo_depth3d``): metres are
    then proportional to depth / focal and wrong by the ratio of the guess to the true focal. Gravity
    is never used to correct anything.
    """
    t0 = time.time()
    roi_video = Path(roi_video).resolve()
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    notes: list[str] = []
    n_frames, _w, _h, _fps = _video_info(roi_video)
    video = Path(full_video).resolve() if full_video is not None else roi_video
    crop = getattr(calib, "crop", None) if calib is not None else None
    use_toml = full_video is None and principal_px is not None
    if full_video is None:
        crop = None  # the pixels stay in ROI coordinates
        if not use_toml:
            notes.append(
                "ROI video used: principal point = ROI centre (not the camera's), approximate"
            )
    cmd = [
        sys.executable,
        "-u",
        str(_script("yolo_depth3d.py")),
        "-i",
        str(video),
        "-o",
        str(workdir),
        "--depth-model",
        depth_model,
    ]
    if smooth_hz:
        cmd += ["--smooth-hz", str(float(smooth_hz))]
    toml_focal: float | None = None
    toml_focal_source = ""
    if use_toml:
        assert principal_px is not None
        if focal_px is not None:
            toml_focal, toml_focal_source = float(focal_px), "given"
        else:
            fw = getattr(calib.crop, "full_w", None) if calib is not None else None
            fh = getattr(calib.crop, "full_h", None) if calib is not None else None
            toml_focal = float(np.hypot(fw or 1920, fh or 1080))
            toml_focal_source = "GUESS: full-frame image diagonal"
        toml_path = write_pinhole_intrinsics_toml(
            workdir / f"{video.stem}_intrinsics.toml", toml_focal, principal_px, (_w, _h)
        )
        cmd += ["--intrinsics-toml", str(toml_path)]
    elif focal_px is not None:
        cmd += ["--focal-px", str(float(focal_px))]
    if pose_csv_px is not None:
        table = pose_csv_px if isinstance(pose_csv_px, pd.DataFrame) else pd.read_csv(pose_csv_px)
        px_path = workdir / f"{video.stem}_pose_full_px.csv"
        roi_pose_to_full_pixels(table, crop).to_csv(px_path, index=False, float_format="%.3f")
        cmd += ["--pixels", str(px_path)]
    log = workdir / f"{video.stem}_yolo3d_mono.log"
    rc = _run_logged(cmd, log)
    runs = sorted(workdir.glob("yolodepth3d_*"))
    cams = sorted(runs[-1].glob("*_yolodepth3d_cam.csv")) if runs else []
    if rc != 0 or not cams:
        raise RuntimeError(f"yolo_depth3d failed (exit {rc}); see {log}")
    frames, xyz = _read_cam_csv(cams[0])
    df, info = camera_to_metric_pose(frames, xyz, n_frames)
    summary: dict[str, Any] = {}
    sums = sorted(runs[-1].glob("*_yolodepth3d_summary.json"))
    if sums:
        summary = json.loads(sums[0].read_text(encoding="utf-8"))
    person = next(iter((summary.get("people") or {}).values()), {})
    cam = person.get("camera", {})
    focal_used = float(cam["focal_px"][0]) if cam.get("focal_px") else (focal_px or float("nan"))
    focal_source = str(cam.get("source", "--focal-px" if focal_px else "unknown"))
    pp = cam.get("principal_point_px")
    if use_toml and toml_focal is not None:
        focal_used = toml_focal
        focal_source = toml_focal_source
        pp = list(principal_px) if principal_px is not None else pp
        pp_source = "given"
    elif full_video is not None:
        pp_source = "full-frame centre"
    else:
        pp_source = "ROI centre"
    principal = [float(pp[0]), float(pp[1])] if pp else [_w / 2.0, _h / 2.0]
    z_q = info["hip_depth_quiet_m"]
    mpp_implied = z_q / focal_used if focal_used and np.isfinite(z_q) else float("nan")
    meta = {
        "source": "monocular_depth",
        "depth_model": depth_model,
        "focal_px": focal_used,
        "focal_source": focal_source,
        "meters_per_pixel": mpp_implied,
        "hip_depth_quiet_m": z_q,
        "principal_px": principal,
        "principal_source": pp_source,
    }
    notes.append(
        f"yolo_depth3d {depth_model}; focal {focal_used:.0f} px ({focal_source}); hip depth in "
        f"quiet stance {z_q:.2f} m; implied {mpp_implied * 1000:.3f} mm/px at the athlete"
    )
    notes.append(
        f"principal point ({principal[0]:.1f}, {principal[1]:.1f}) px, source: {pp_source}; "
        f"focal source: {focal_source}"
    )
    pole = getattr(calib, "meters_per_pixel", None)
    if pole:
        notes.append(
            f"pole scale {float(pole) * 1000:.3f} mm/px (reference only; implied/pole = "
            f"{mpp_implied / float(pole):.2f})"
        )
        meta["pole_meters_per_pixel_reference"] = float(pole)
    if "GUESS" in focal_source:
        notes.append("focal length is a GUESS: metres scale with true_focal / guessed_focal")
    notes.append("units: metres, x right, y up (0 = floor level of the quiet stance), z forward")
    if spot_xy is not None:
        notes.append("spot_xy is not used (the pose comes from the given keypoints)")
    return PoseResult(df, "yolo3d_mono", None, None, time.time() - t0, notes, units="m", meta=meta)


# --------------------------------------------------------------------------- SAM 3 silhouette


def _contour_mask_stats(obj: dict[str, Any], height: int, width: int) -> tuple[float, float, int]:
    """(bottom_row, top_row, area) from the polygons of a SAM contour record."""
    import cv2

    canvas = np.zeros((height, width), dtype=np.uint8)
    polys = [np.asarray(p, dtype=np.int32) for p in obj.get("polygons") or [] if len(p) >= 3]
    if not polys:
        return float("nan"), float("nan"), 0
    cv2.fillPoly(canvas, polys, 255)
    rows = np.flatnonzero(canvas.any(axis=1))
    if rows.size == 0:
        return float("nan"), float("nan"), 0
    return float(rows[-1]), float(rows[0]), int((canvas > 0).sum())


def _load_contour_frames(sam_dir: Path) -> tuple[dict[str, Any], dict[int, dict[int, Any]]]:
    for name in ("sam_contours.json", "sam_contours.json.gz"):
        path = sam_dir / name
        if path.is_file():
            opener = gzip.open if name.endswith(".gz") else open
            with opener(path, "rt", encoding="utf-8") as fh:  # type: ignore[operator]
                payload = json.load(fh)
            by_frame: dict[int, dict[int, Any]] = {}
            for rec in payload.get("frames") or []:
                by_frame[int(rec["frame"])] = {
                    int(o["obj_id"]): o for o in rec.get("objects") or []
                }
            return payload, by_frame
    return {}, {}


def _sam_run_folder(sam_out: Path, stem: str) -> Path | None:
    """The folder that holds ``sam_tracks.csv`` after a SAM 3 run into ``sam_out``.

    ``vaila_sam.py`` writes the run to ``<sam_out>/<stem>/``; accept ``<sam_out>`` itself too."""
    sam_out = Path(sam_out)
    for cand in (sam_out / stem, sam_out):
        if (cand / "sam_tracks.csv").is_file():
            return cand
    return None


def sam3_silhouette(
    roi_video: Path,
    workdir: Path,
    *,
    spot_xy: tuple[float, float] | None = None,
    sam_dir: Path | None = None,
) -> tuple[pd.DataFrame, Path]:
    """Per-frame mask stats of the jumper from SAM 3: ``frame_index, bottom_row_px, top_row_px,
    area_px, person_id`` (y down, NaN where the person has no mask) and the SAM 3 folder.

    Reuses ``sam_dir`` (masks PNG when present, else the polygons of ``sam_contours.json``);
    without it runs the SAM 3 stage once (``vaila_sam.py``, masks kept) under ``workdir``.
    """
    import cv2

    roi_video = Path(roi_video).resolve()
    workdir = Path(workdir).resolve()
    n_frames, width, height, _fps = _video_info(roi_video)
    if sam_dir is None:
        workdir.mkdir(parents=True, exist_ok=True)
        sam_out = workdir / f"{roi_video.stem}_sam3"
        sam_mod = _sibling("sam3sapiens2")
        cmd = sam_mod.build_sam_command(
            roi_video,
            sam_out,
            prompt="person",
            prompt_frame=0,
            checkpoint=None,
            max_frames=None,
            max_input_long_edge=None,
            keep_masks=True,
        )
        rc = _run_logged(cmd, workdir / f"{roi_video.stem}_sam3.log")
        sam_dir = _sam_run_folder(sam_out, roi_video.stem) if rc == 0 else None
        if sam_dir is None:
            raise RuntimeError(f"SAM 3 stage failed (exit {rc})")
    sam_dir = Path(sam_dir).resolve()
    pid, _tracks = _pick_person(sam_dir, spot_xy, n_frames)
    if pid is None:
        raise RuntimeError("no SAM 3 person track found")

    bottom = np.full(n_frames, np.nan)
    top = np.full(n_frames, np.nan)
    area = np.zeros(n_frames, dtype=int)
    manifest_path = sam_dir / "sam_masks_manifest.csv"
    used_masks = 0
    if manifest_path.is_file():
        man = pd.read_csv(manifest_path)
        man = man[man["obj_id"] == pid]
        for fr, rel in zip(man["frame"].to_numpy(), man["mask_png"].to_numpy(), strict=False):
            fr = int(fr)
            if not (0 <= fr < n_frames):
                continue
            mask = cv2.imread(str(sam_dir / str(rel)), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue
            rows = np.flatnonzero((mask > 0).any(axis=1))
            if rows.size:
                bottom[fr], top[fr] = float(rows[-1]), float(rows[0])
                area[fr] = int((mask > 0).sum())
                used_masks += 1
    if used_masks == 0:
        _hdr, by_frame = _load_contour_frames(sam_dir)
        for fr, objs in by_frame.items():
            if 0 <= fr < n_frames and pid in objs:
                bottom[fr], top[fr], area[fr] = _contour_mask_stats(objs[pid], height, width)
    table = pd.DataFrame(
        {
            "frame_index": np.arange(n_frames, dtype=int),
            "bottom_row_px": bottom,
            "top_row_px": top,
            "area_px": area,
            "person_id": pid,
        }
    )
    return table, sam_dir


def _runs(flag: np.ndarray) -> list[tuple[int, int]]:
    """Runs of True in ``flag`` as ``(start, end_exclusive)``."""
    padded = np.concatenate(([False], np.asarray(flag, dtype=bool), [False]))
    edges = np.flatnonzero(np.diff(padded.astype(int)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=False)]


def _fill_short_gaps(sig: np.ndarray, max_gap: int = 3) -> np.ndarray:
    """Linear interpolation of NaN gaps of at most ``max_gap`` frames (longer gaps stay NaN)."""
    out = sig.copy()
    n = len(out)
    i = 0
    while i < n:
        if np.isfinite(out[i]):
            i += 1
            continue
        j = i
        while j < n and not np.isfinite(out[j]):
            j += 1
        if i > 0 and j < n and (j - i) <= max_gap:
            out[i:j] = np.interp(np.arange(i, j), [i - 1, j], [out[i - 1], out[j]])
        i = j
    return out


def silhouette_foot_events(
    bottom_row_px: Any,
    fps: float,
    *,
    baseline_window: tuple[int, int] = (10, 40),
    min_flight_s: float = 0.15,
) -> dict[str, Any]:
    """Take-off and landing from the lowest foreground row of the silhouette (y down).

    Baseline = median of the rows in ``baseline_window`` (frames, NaN ignored), noise
    sigma = 1.4826 * MAD there, ``tol_px = max(2, 3 * sigma)``; the airborne excursion of a frame
    is ``baseline - bottom_row``. Pass 1: the runs of at least ``min_flight_s`` with excursion
    above ``tol_px`` and a peak of at least ``4 * tol_px``; the flight is the run with the
    LARGEST peak (not the longest: a standing posture a few px above the first baseline after the
    landing makes a long, shallow run). Pass 2 repeats the run search around that apex with
    ``tol_eff = max(tol_px, 8 % of the peak)`` so a landing posture a little above the baseline
    does not extend the flight; each edge is then extended while the excursion is still above
    ``tol_px`` and falling clearly toward the floor. ``takeoff_frame`` is the first airborne frame, ``landing_frame``
    the first frame back in contact; ``flight_time_s = (landing - takeoff) / fps``, the same
    semantics as the jump engine's foot-events override. NaN gaps of up to 3 frames are bridged.
    """
    sig = _fill_short_gaps(np.asarray(bottom_row_px, dtype=float))
    res: dict[str, Any] = {
        "takeoff_frame": None,
        "landing_frame": None,
        "baseline_row_px": float("nan"),
        "tol_px": float("nan"),
        "tol_eff_px": float("nan"),
        "peak_excursion_px": float("nan"),
        "flight_time_s": float("nan"),
        "source": "sam3_silhouette",
        "note": "",
    }
    a, b = int(baseline_window[0]), int(baseline_window[1])
    a = max(0, min(a, len(sig)))
    b = max(a, min(b, len(sig)))
    win = sig[a:b]
    win = win[np.isfinite(win)]
    if win.size < 3:
        res["note"] = "baseline window has fewer than 3 valid frames"
        return res
    base = float(np.median(win))
    sigma = 1.4826 * float(np.median(np.abs(win - base)))
    tol = max(2.0, 3.0 * sigma)
    res["baseline_row_px"] = base
    res["tol_px"] = tol
    exc = base - sig  # > 0 above the floor; NaN stays NaN
    min_len = max(1, int(round(min_flight_s * fps)))
    cands = []
    for s, e in _runs(np.isfinite(exc) & (exc > tol)):
        peak = float(np.nanmax(exc[s:e]))
        if e - s >= min_len and peak >= 4.0 * tol:
            cands.append((peak, s, e))
    if not cands:
        res["note"] = "no flight found (no long enough run clearly above the floor)"
        return res
    peak, s0, e0 = max(cands)
    apex = s0 + int(np.nanargmax(exc[s0:e0]))
    tol_eff = max(tol, 0.08 * peak)
    start = apex
    while start > 0 and np.isfinite(exc[start - 1]) and exc[start - 1] > tol_eff:
        start -= 1
    end = apex + 1
    while end < len(exc) and np.isfinite(exc[end]) and exc[end] > tol_eff:
        end += 1
    # the 8 % threshold can cut the first/last frame of a sub-frame edge: extend outward while the
    # excursion is still above tol_px and clearly falling toward the floor (never along a plateau)
    step = 0.25 * tol
    while start > 0 and np.isfinite(exc[start - 1]) and tol < exc[start - 1] < exc[start] - step:
        start -= 1
    while end < len(exc) and np.isfinite(exc[end]) and tol < exc[end] < exc[end - 1] - step:
        end += 1
    res["tol_eff_px"] = tol_eff
    res["peak_excursion_px"] = peak
    res["takeoff_frame"] = int(start)
    res["landing_frame"] = int(end)
    res["flight_time_s"] = (end - start) / float(fps)
    if end >= len(sig):
        res["note"] = "flight runs to the end of the video; landing_frame is the last frame + 1"
    return res


def flight_height_m(flight_time_s: float) -> float:
    """Jump height (m) from the flight time: g T^2 / 8."""
    return _G * float(flight_time_s) ** 2 / 8.0


# --------------------------------------------------------------------------- depth plane ratio

_DEPTH_MODELS: dict[tuple[str, str], Any] = {}


def _depth_map(frame_bgr: np.ndarray, model_name: str, device: str | None) -> np.ndarray:
    """The YOLO26 depth map ``(H, W)`` of a BGR frame (model cached per name and device)."""
    yd = _sibling("yolo_depth3d")
    from ultralytics import YOLO

    dev = yd._device(device)
    key = (model_name, dev)
    if key not in _DEPTH_MODELS:
        models_dir = Path(__file__).resolve().parent / "models"
        _DEPTH_MODELS[key] = YOLO(str(yd.ensure_weights(model_name, models_dir)))
    return yd.predict_depth(_DEPTH_MODELS[key], frame_bgr, dev)


def _floor_depth_at_row(
    depth: np.ndarray, row: float, exclude: np.ndarray | None, half_band: int = 2
) -> float:
    """Median depth over a horizontal band of rows around ``row`` outside ``exclude``."""
    h = depth.shape[0]
    r = int(round(row))
    r0, r1 = max(r - half_band, 0), min(r + half_band + 1, h)
    if r0 >= r1:
        return float("nan")
    band = depth[r0:r1]
    ok = np.isfinite(band) & (band > 0)
    if exclude is not None:
        ok &= ~exclude[r0:r1]
    if int(ok.sum()) < 20:
        return float("nan")
    return float(np.median(band[ok]))


def depth_plane_ratio(
    frame_bgr: np.ndarray,
    *,
    heel_row_px: float,
    rod_base_row_px: float,
    person_mask: np.ndarray | None = None,
    model_name: str = DEPTH_MODEL_DEFAULT,
    device: str | None = None,
    margin_px: int = 25,
) -> dict[str, Any]:
    """Floor depth ratio between the heel row and the rod base row of one frame.

    The camera is fixed, so equal floor rows mean equal depth: ``delta_rows = heel_row -
    rod_base_row`` is model-free and ``ratio = 1.0`` when it is within 2 px. Otherwise the YOLO26
    depth map of the same frame is sampled over a horizontal band (5 rows) at each row, outside
    the person (``person_mask`` dilated by ``margin_px``); ``ratio = z_heel_floor / z_rod_floor``
    (the absolute scale of the model cancels).
    """
    delta = float(heel_row_px) - float(rod_base_row_px)
    out: dict[str, Any] = {
        "ratio": 1.0,
        "delta_rows": delta,
        "z_heel_floor": float("nan"),
        "z_rod_floor": float("nan"),
        "note": "",
    }
    if abs(delta) <= 2.0:
        out["note"] = "heel row within 2 px of the rod base row: same depth plane, ratio 1.0"
        return out
    exclude = None
    if person_mask is not None:
        import cv2

        pm = (np.asarray(person_mask) > 0).astype(np.uint8)
        k = max(int(margin_px), 0)
        if k:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
            pm = cv2.dilate(pm, kernel)
        exclude = pm.astype(bool)
    depth = _depth_map(frame_bgr, model_name, device)
    z_heel = _floor_depth_at_row(depth, heel_row_px, exclude)
    z_rod = _floor_depth_at_row(depth, rod_base_row_px, exclude)
    out["z_heel_floor"], out["z_rod_floor"] = z_heel, z_rod
    if np.isfinite(z_heel) and np.isfinite(z_rod) and z_rod > 0:
        out["ratio"] = float(z_heel / z_rod)
    else:
        out["ratio"] = float("nan")
        out["note"] = "floor depth not available at one of the rows (too few floor pixels)"
    return out


# --------------------------------------------------------------------------- CLI


def _main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="CMJ AI backends on an ROI-cropped jump video.")
    p.add_argument("backend", choices=("sapiens2", "sam3d", "silhouette"))
    p.add_argument("-i", "--input", type=Path, required=True, help="ROI video")
    p.add_argument("-o", "--output", type=Path, required=True, help="work directory")
    p.add_argument("--spot", type=float, nargs=2, metavar=("X", "Y"), default=None)
    p.add_argument("--sam-dir", type=Path, default=None, help="reuse a SAM 3 run folder")
    p.add_argument("--model", default="1b", help="Sapiens2 size (sapiens2 backend)")
    args = p.parse_args(argv)
    spot = (args.spot[0], args.spot[1]) if args.spot else None
    stem = args.input.stem
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if args.backend == "sapiens2":
        res = sapiens2_pose(args.input, out, spot_xy=spot, model=args.model, sam_dir=args.sam_dir)
    elif args.backend == "sam3d":
        res = sam3d_pose(args.input, out, spot_xy=spot, sam_dir=args.sam_dir)
    else:
        table, sam = sam3_silhouette(args.input, out, spot_xy=spot, sam_dir=args.sam_dir)
        table.to_csv(out / f"{stem}_silhouette.csv", index=False)
        print(f"silhouette: {out / (stem + '_silhouette.csv')} (SAM folder {sam})")
        return 0
    res.df.to_csv(out / f"{stem}_{res.source}_mp33.csv", index=False)
    print(f"{res.source}: person {res.person_id}, {res.runtime_s:.1f} s; " + "; ".join(res.notes))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
