"""
================================================================================
Script: monocular_planar_align.py
================================================================================

vailá - Multimodal Toolbox
© Paulo Santiago, Guilherme Cesar, Ligia Mochida, Bruno Bedo
https://github.com/vaila-multimodaltoolbox/vaila
Please see AUTHORS for contributors.

================================================================================
Author: Paulo Santiago
Version: 0.4.19
Created: 16 September 2026
Last Updated: 17 December 2026

================================================================================
Description
================================================================================

Place a SINGLE-camera monocular 3D reconstruction (``sam3dinov3`` /
``sam3dinov3_visualize``) into a metric **ground-plane** frame using a
per-frame planar homography from ``planar_geometry_tracker``
(``homographies.npz``), when a full ``.dlt3d`` volume calibration is not
available.

Why this exists
---------------
``monocular_dlt_align.py`` needs ``.dlt3d`` (non-coplanar control points).
A tatame / floor calibration only yields DLT2D → ``H`` (world→pixel) and
``H_inv`` (pixel→floor XY at Z=0). This module uses those foot
correspondences to solve a similarity ``(s, R, T)`` that drops the body
onto the tatame frame.

Scale IS free here (unlike DLT3D align): the metric floor from ``H``
breaks the monocular depth/size degeneracy that a pure reprojection fit
cannot resolve when focal length was the network default FOV.

Pipeline
--------
1. Load camera-frame ``*_mhr70_rec3d.csv`` + matching ``*_markers.csv``.
2. Load ``homographies.npz`` (``H``, ``H_inv``, ``frame_ids``).
3. Per frame: map ankle/heel pixels through ``H_inv`` → ``(X, Y, 0)``.
4. Umeyama similarity from camera-frame feet → floor targets (permissive
   planarity guard; upright fallback if degenerate).
5. Apply ``X_w = s R (X_cam - origin) + T`` to all markers (+ optional mesh).
6. Smooth ``(R, T, log s)`` with zero-lag Butterworth (placement only).

Ground plane from ``.dlt2d`` + ``.ref2d`` (no vertical reference)
-----------------------------------------------------------------
A floor DLT2D (4+ control points, metres) is enough:

1. ``.dlt2d`` → H (world X,Y → pixel); ``.ref2d`` checks the reprojection.
2. Camera pose from H + focal (homography-fitted focal by default, because the
   SAM 3D Body default-FOV focal is usually wrong) → the floor normal is the
   vertical, so the camera tilt is corrected (no "camera Y is up" assumption).
3. Only feet in STANCE (low + slow) are mapped through H_inv: a raised foot
   would project further along depth (parallax) and corrupt AP/ML.
4. Rotation is fixed by the camera pose; only one global scale and a per-frame
   translation are free (translation interpolated across swing).

Usage
-----
GUI: Frame B → Markerless 3D → Monocular → Planar world

CLI::

    uv run python -m vaila.monocular_planar_align \\
        --mono3d  id_00_mhr70_rec3d_butterworth.csv \\
        --pixels  id_00_markers_butterworth.csv \\
        --homographies processed_planar_geom_.../homographies.npz \\
        --fps 60 -o ./process_part5

    # floor DLT2D instead of homographies.npz
    uv run --no-sync python -m vaila.monocular_planar_align \\
        --mono3d id_01_mhr70_rec3d.csv --pixels id_01_markers.csv \\
        --dlt2d calib/x_markers_1_line.dlt2d --ref2d calib/x_markers_1_line.ref2d \\
        --fps 59.94 -o ./out

License: AGPL-3.0
"""

from __future__ import annotations

import argparse
import os
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from rich import print
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation

try:
    from .mesh_alignment import umeyama_alignment, write_obj_mesh, write_ply_mesh
    from .monocular_dlt_align import (
        DEFAULT_EXPORT_MESH,
        DEFAULT_PLACEMENT_ORIGIN_MARKERS,
        DEFAULT_SMOOTH_HZ,
        _find_sibling,
        _placement_origin,
        load_mesh_frame_camera,
        load_pixels_from_long_csv,
        load_wide_positional,
        smooth_placement,
        write_calibration_report,
    )
    from .planar_geometry_tracker import load_homographies_npz, project_points
    from .rec3d import (
        find_unreconstructed_markers,
        generate_blender_companion_script,
        save_rec3d_as_bvh,
    )
except ImportError:  # standalone execution
    from mesh_alignment import (  # ty: ignore[unresolved-import]
        umeyama_alignment,
        write_obj_mesh,
        write_ply_mesh,
    )
    from monocular_dlt_align import (  # ty: ignore[unresolved-import]
        DEFAULT_EXPORT_MESH,
        DEFAULT_PLACEMENT_ORIGIN_MARKERS,
        DEFAULT_SMOOTH_HZ,
        _find_sibling,
        _placement_origin,
        load_mesh_frame_camera,
        load_pixels_from_long_csv,
        load_wide_positional,
        smooth_placement,
        write_calibration_report,
    )
    from planar_geometry_tracker import (  # ty: ignore[unresolved-import]
        load_homographies_npz,
        project_points,
    )
    from rec3d import (  # ty: ignore[unresolved-import]
        find_unreconstructed_markers,
        generate_blender_companion_script,
        save_rec3d_as_bvh,
    )

try:
    from .dialogsuser import ask_output_directory
except ImportError:
    from dialogsuser import ask_output_directory  # ty: ignore[unresolved-import]

DEFAULT_FPS = 60.0
#: 0-based MHR70 ankles + heels (toes optional when finite).
DEFAULT_FOOT_MARKERS_0: tuple[int, ...] = (13, 14, 17, 20)
OPTIONAL_TOE_MARKERS_0: tuple[int, ...] = (15, 16, 18, 19)
MIN_FOOT_POINTS = 3
#: Printed only as a stature sanity check (does not drive the fit).
DEFAULT_EXPECTED_HEIGHT_M = 1.86


def pixels_to_floor_xy(h_inv: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Map (N, 2) pixels through H_inv → (N, 2) floor metres (Z=0 plane)."""
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    return project_points(np.asarray(h_inv, dtype=np.float64), uv)


def _rotation_camera_up_to_world_z() -> np.ndarray:
    """OpenCV camera +Y is DOWN; map camera-up (-Y) to world +Z."""
    cam_up = np.array([0.0, -1.0, 0.0])
    world_up = np.array([0.0, 0.0, 1.0])
    v = np.cross(cam_up, world_up)
    c = float(np.dot(cam_up, world_up))
    if float(np.linalg.norm(v)) < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def _similarity_2d(src_xy: np.ndarray, tgt_xy: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Closed-form 2D similarity: tgt ~= s R src + t (R is 2x2 rotation)."""
    src_xy = np.asarray(src_xy, dtype=np.float64).reshape(-1, 2)
    tgt_xy = np.asarray(tgt_xy, dtype=np.float64).reshape(-1, 2)
    mu_s = src_xy.mean(axis=0)
    mu_t = tgt_xy.mean(axis=0)
    src_c = src_xy - mu_s
    tgt_c = tgt_xy - mu_t
    # Kabsch in 2D via complex / SVD.
    cov = tgt_c.T @ src_c / len(src_xy)
    u, _, vt = np.linalg.svd(cov)
    r2 = u @ vt
    if np.linalg.det(r2) < 0:
        u[:, -1] *= -1.0
        r2 = u @ vt
    var_s = float((src_c**2).sum() / len(src_xy))
    if var_s <= 1e-18:
        s = 1.0
    else:
        s = float(np.trace(r2.T @ cov) / var_s)
        if s <= 1e-12:
            s = 1.0
    t2 = mu_t - s * (r2 @ mu_s)
    return s, r2, t2


def _similarity_2d_fixed_scale(
    src_xy: np.ndarray, tgt_xy: np.ndarray, scale: float
) -> tuple[float, np.ndarray, np.ndarray]:
    """2D rigid+scale with ``scale`` held fixed: tgt ~= s R src + t."""
    src_xy = np.asarray(src_xy, dtype=np.float64).reshape(-1, 2)
    tgt_xy = np.asarray(tgt_xy, dtype=np.float64).reshape(-1, 2)
    s = float(scale)
    mu_s = src_xy.mean(axis=0)
    mu_t = tgt_xy.mean(axis=0)
    src_c = src_xy - mu_s
    tgt_c = tgt_xy - mu_t
    cov = tgt_c.T @ src_c / len(src_xy)
    u, _, vt = np.linalg.svd(cov)
    r2 = u @ vt
    if np.linalg.det(r2) < 0:
        u[:, -1] *= -1.0
        r2 = u @ vt
    t2 = mu_t - s * (r2 @ mu_s)
    return s, r2, t2


#: Floor ankle/heel pair must span at least this (m) to vote on global scale.
MIN_FLOOR_SPAN_M_FOR_SCALE = 0.30
MIN_CAM_SPAN_M_FOR_SCALE = 0.15
SCALE_ACCEPT_RANGE = (0.4, 2.5)


def solve_planar_similarity(
    source_cam: np.ndarray,
    target_floor: np.ndarray,
    *,
    min_points: int = MIN_FOOT_POINTS,
    fixed_scale: float | None = None,
) -> tuple[np.ndarray, float, np.ndarray] | None:
    """Similarity ``target ~= s R source + t`` for foot correspondences.

    Floor targets are coplanar (Z=0), so full 3D Umeyama is ill-conditioned.
    Primary path: map camera-up → world +Z, then 2D similarity in XY, and set
    ``t_z`` so mean foot height lands on the floor. When ``fixed_scale`` is
    set, only yaw+translation are free (stops per-frame collapse when H maps
    both feet to nearly the same floor point).
    """
    source_cam = np.asarray(source_cam, dtype=np.float64).reshape(-1, 3)
    target_floor = np.asarray(target_floor, dtype=np.float64).reshape(-1, 3)
    ok = np.isfinite(source_cam).all(axis=1) & np.isfinite(target_floor).all(axis=1)
    src, tgt = source_cam[ok], target_floor[ok]
    if len(src) < min_points:
        return None

    tgt_z_std = float(np.nanstd(tgt[:, 2]))
    if tgt_z_std < 1e-3:
        r_up = _rotation_camera_up_to_world_z()
        src_up = (r_up @ src.T).T
        if fixed_scale is not None and fixed_scale > 1e-9:
            s, r2, t2 = _similarity_2d_fixed_scale(src_up[:, :2], tgt[:, :2], fixed_scale)
        else:
            s, r2, t2 = _similarity_2d(src_up[:, :2], tgt[:, :2])
        r_yaw = np.eye(3)
        r_yaw[:2, :2] = r2
        r_mat = r_yaw @ r_up
        src_aligned_z = s * src_up[:, 2]
        t = np.array(
            [t2[0], t2[1], float(np.nanmean(tgt[:, 2]) - np.nanmean(src_aligned_z))],
            dtype=np.float64,
        )
        return r_mat, float(s), t

    if fixed_scale is not None and fixed_scale > 1e-9:
        # Planar targets expected; non-planar branch with fixed scale still uses upright+2D.
        r_up = _rotation_camera_up_to_world_z()
        src_up = (r_up @ src.T).T
        s, r2, t2 = _similarity_2d_fixed_scale(src_up[:, :2], tgt[:, :2], fixed_scale)
        r_yaw = np.eye(3)
        r_yaw[:2, :2] = r2
        r_mat = r_yaw @ r_up
        src_aligned_z = s * src_up[:, 2]
        t = np.array(
            [t2[0], t2[1], float(np.nanmean(tgt[:, 2]) - np.nanmean(src_aligned_z))],
            dtype=np.float64,
        )
        return r_mat, float(s), t

    result = umeyama_alignment(src, tgt, min_points=min_points, planarity_ratio_threshold=1e-8)
    if (
        not result.degenerate
        and result.R is not None
        and result.t is not None
        and result.s is not None
        and result.s > 1e-9
    ):
        return result.R, float(result.s), result.t

    # Last resort: scale from distances + upright + centroid translation.
    r_up = _rotation_camera_up_to_world_z()
    d_src = np.linalg.norm(src[1:] - src[0], axis=1)
    d_tgt = np.linalg.norm(tgt[1:] - tgt[0], axis=1)
    valid = (d_src > 1e-6) & (d_tgt > 1e-6)
    if not np.any(valid):
        return None
    s = (
        float(fixed_scale)
        if fixed_scale is not None and fixed_scale > 1e-9
        else float(np.median(d_tgt[valid] / d_src[valid]))
    )
    mu_src = src.mean(axis=0)
    mu_tgt = tgt.mean(axis=0)
    t = mu_tgt - s * (r_up @ mu_src)
    return r_up, s, t


def estimate_robust_global_scale(
    per_frame_s: np.ndarray,
    span_h: np.ndarray,
    span_cam: np.ndarray,
    *,
    expected_height_m: float | None = None,
    mono_stature_m: float | None = None,
) -> tuple[float, dict]:
    """Median scale from frames where floor foot span is trustworthy.

    Collapsed H projections (feet mapped nearly on top of each other) produce
    s→0 and shrink the whole body; those frames are excluded from the vote.
    """
    per_frame_s = np.asarray(per_frame_s, dtype=np.float64)
    span_h = np.asarray(span_h, dtype=np.float64)
    span_cam = np.asarray(span_cam, dtype=np.float64)
    lo, hi = SCALE_ACCEPT_RANGE
    good = (
        np.isfinite(per_frame_s)
        & np.isfinite(span_h)
        & np.isfinite(span_cam)
        & (span_h >= MIN_FLOOR_SPAN_M_FOR_SCALE)
        & (span_cam >= MIN_CAM_SPAN_M_FOR_SCALE)
        & (per_frame_s >= lo)
        & (per_frame_s <= hi)
    )
    info: dict = {
        "n_candidates": int(len(per_frame_s)),
        "n_good": int(good.sum()),
        "span_h_threshold_m": MIN_FLOOR_SPAN_M_FOR_SCALE,
    }
    if int(good.sum()) >= 5:
        s_global = float(np.median(per_frame_s[good]))
        info["source"] = "median_good_h_spans"
        info["s_global"] = s_global
        return s_global, info
    if (
        expected_height_m is not None
        and mono_stature_m is not None
        and mono_stature_m > 0.2
        and expected_height_m > 0.5
    ):
        s_global = float(expected_height_m / mono_stature_m)
        info["source"] = "expected_height_over_mono_stature"
        info["s_global"] = s_global
        info["expected_height_m"] = float(expected_height_m)
        info["mono_stature_m"] = float(mono_stature_m)
        return s_global, info
    finite = per_frame_s[np.isfinite(per_frame_s)]
    s_global = float(np.median(finite)) if finite.size else 1.0
    info["source"] = "median_all_fallback"
    info["s_global"] = s_global
    return s_global, info


def smooth_scales(scales: np.ndarray, cutoff_hz: float, fps: float, order: int = 2) -> np.ndarray:
    """Zero-lag Butterworth on log(s) so scale stays positive."""
    n = len(scales)
    nyquist = fps / 2.0
    if n <= 3 * (order + 1) or not (0 < cutoff_hz < nyquist):
        return scales
    b, a = butter(order, cutoff_hz / nyquist, btype="low")
    log_s = np.log(np.clip(scales, 1e-9, None))
    return np.exp(filtfilt(b, a, log_s))


def _collect_foot_indices(n_markers: int, use_toes: bool = True) -> list[int]:
    idx = [i for i in DEFAULT_FOOT_MARKERS_0 if i < n_markers]
    if use_toes:
        idx.extend(i for i in OPTIONAL_TOE_MARKERS_0 if i < n_markers)
    return idx


def align_monocular_to_planar_world(
    mono3d_path,
    homographies_path,
    output_directory,
    pixels_path=None,
    ref3d_path=None,
    point_rate=DEFAULT_FPS,
    smooth_hz=DEFAULT_SMOOTH_HZ,
    origin_markers=DEFAULT_PLACEMENT_ORIGIN_MARKERS,
    skeleton_json_path=None,
    mesh_source_dir=None,
    export_mesh=DEFAULT_EXPORT_MESH,
    expected_height_m=DEFAULT_EXPECTED_HEIGHT_M,
    smooth_config_path=None,
    gui=False,
    ground_options: dict | None = None,
):
    """Align camera-frame mono3D onto the planar (tatame) world frame.

    ``homographies_path`` may be a Planar Geo ``homographies.npz`` or a floor
    ``.dlt2d`` (then ``ground_options`` feeds ``align_monocular_to_ground_plane``).

    Returns:
        (output_dir, file_base) on success, or None on failure.
    """
    if Path(homographies_path).suffix.lower() == ".dlt2d":
        return align_monocular_to_ground_plane(
            mono3d_path,
            homographies_path,
            output_directory,
            pixels_path=pixels_path,
            ref3d_path=ref3d_path,
            point_rate=point_rate,
            smooth_hz=smooth_hz,
            origin_markers=origin_markers,
            skeleton_json_path=skeleton_json_path,
            mesh_source_dir=mesh_source_dir,
            export_mesh=export_mesh,
            expected_height_m=expected_height_m,
            smooth_config_path=smooth_config_path,
            gui=gui,
            **(ground_options or {}),
        )
    mono3d_path = Path(mono3d_path).expanduser().resolve()
    homographies_path = Path(homographies_path).expanduser().resolve()
    run_dir = mono3d_path.parent

    print(f"Running script: {Path(__file__).name}")
    print(f"Monocular 3D (camera frame): {mono3d_path}")
    print(f"Homographies (planar)      : {homographies_path}")

    frames_3d, cam_xyz = load_wide_positional(mono3d_path, 3)
    n_markers = cam_xyz.shape[1]
    print(f"Loaded {len(frames_3d)} frames x {n_markers} markers (camera frame, metres)")

    if pixels_path is None:
        auto = _find_sibling(run_dir, "*_markers*.csv")
        # Prefer exact *_markers.csv / *_markers_butterworth.csv over other matches.
        if auto is not None:
            pixels_path = auto
            print(f"Pixels auto-detected: {Path(auto).name}")
    if pixels_path is not None:
        frames_2d, uv_arr = load_wide_positional(pixels_path, 2)
        if uv_arr.shape[1] != n_markers:
            return _fail(
                f"Marker count mismatch: {mono3d_path.name} has {n_markers}, "
                f"{Path(pixels_path).name} has {uv_arr.shape[1]}",
                gui,
            )
        pixels_by_frame = {int(f): uv_arr[i] for i, f in enumerate(frames_2d)}
    else:
        long_csv = _find_sibling(run_dir, "*_keypoints2d.csv")
        if long_csv is None:
            return _fail(
                "No 2D pixel source found. Pass --pixels with the same person's *_markers.csv.",
                gui,
            )
        print(f"Pixels from long table: {long_csv.name}")
        pixels_by_frame = load_pixels_from_long_csv(long_csv)

    h_by_frame = load_homographies_npz(homographies_path)
    # Prefer H_inv from the npz when present (exact inverse used at write time).
    with np.load(homographies_path) as data:
        frame_ids = np.asarray(data["frame_ids"], dtype=np.int64)
        if "H_inv" in data.files:
            h_inv_stack = np.asarray(data["H_inv"], dtype=np.float64)
            h_inv_by_frame = {int(fid): h_inv_stack[i] for i, fid in enumerate(frame_ids)}
        else:
            h_inv_by_frame = {fid: np.linalg.inv(h) for fid, h in h_by_frame.items()}

    # Ankles+heels only for placement/scale (toes make H spans noisier when collapsed).
    foot_idx = _collect_foot_indices(n_markers, use_toes=False)
    print(f"Foot markers (0-based, ankles+heels): {foot_idx}")

    print("-" * 80)
    print("Pass 1: free per-frame scale from feet via H_inv (candidates for global s)...")

    frame_cache: list[dict] = []
    skipped: dict[str, int] = {}

    for row_idx, frame_value in enumerate(frames_3d):
        frame = int(frame_value)
        uv = pixels_by_frame.get(frame)
        if uv is None:
            skipped["no_pixels"] = skipped.get("no_pixels", 0) + 1
            continue
        h_inv = h_inv_by_frame.get(frame)
        if h_inv is None:
            skipped["no_h_for_frame"] = skipped.get("no_h_for_frame", 0) + 1
            continue

        points_cam = cam_xyz[row_idx]
        finite = np.isfinite(points_cam).all(axis=1)
        if int(finite.sum()) < MIN_FOOT_POINTS:
            skipped["too_few_3d"] = skipped.get("too_few_3d", 0) + 1
            continue

        origin = _placement_origin(points_cam, finite, origin_markers)
        shape = points_cam - origin

        src_list: list[np.ndarray] = []
        tgt_list: list[np.ndarray] = []
        for mi in foot_idx:
            if mi >= n_markers:
                continue
            if not np.isfinite(points_cam[mi]).all():
                continue
            if not np.isfinite(uv[mi]).all():
                continue
            xy = pixels_to_floor_xy(h_inv, uv[mi : mi + 1])[0]
            if not np.isfinite(xy).all():
                continue
            src_list.append(shape[mi])
            tgt_list.append(np.array([xy[0], xy[1], 0.0], dtype=np.float64))

        if len(src_list) < MIN_FOOT_POINTS:
            skipped["too_few_feet"] = skipped.get("too_few_feet", 0) + 1
            continue

        src_stack = np.stack(src_list)
        tgt_stack = np.stack(tgt_list)
        solved = solve_planar_similarity(src_stack, tgt_stack)
        if solved is None:
            skipped["umeyama_failed"] = skipped.get("umeyama_failed", 0) + 1
            continue
        _r_free, s_free, _t_free = solved
        span_cam = (
            float(np.linalg.norm(src_stack[0] - src_stack[1]))
            if len(src_stack) >= 2
            else float("nan")
        )
        span_h = (
            float(np.linalg.norm(tgt_stack[0, :2] - tgt_stack[1, :2]))
            if len(tgt_stack) >= 2
            else float("nan")
        )
        frame_cache.append(
            {
                "frame": frame,
                "shape": shape,
                "origin": origin,
                "src": src_stack,
                "tgt": tgt_stack,
                "s_free": float(s_free),
                "span_cam": span_cam,
                "span_h": span_h,
            }
        )

    if not frame_cache:
        return _fail(f"No frame could be placed (reasons: {skipped})", gui)

    mono_stature = float("nan")
    if n_markers > 20:
        nose_y = cam_xyz[:, 0, 1]
        feet_y = np.nanmax(cam_xyz[:, [13, 14, 17, 20], 1], axis=1)
        mono_stature = float(np.nanmedian(feet_y - nose_y))

    s_free_arr = np.array([c["s_free"] for c in frame_cache], dtype=np.float64)
    span_h_arr = np.array([c["span_h"] for c in frame_cache], dtype=np.float64)
    span_cam_arr = np.array([c["span_cam"] for c in frame_cache], dtype=np.float64)
    s_global, scale_info = estimate_robust_global_scale(
        s_free_arr,
        span_h_arr,
        span_cam_arr,
        expected_height_m=float(expected_height_m) if expected_height_m else None,
        mono_stature_m=mono_stature if np.isfinite(mono_stature) else None,
    )
    print(
        f"Global scale s={s_global:.4f} from {scale_info['source']} "
        f"({scale_info['n_good']}/{scale_info['n_candidates']} good H spans "
        f">= {MIN_FLOOR_SPAN_M_FOR_SCALE:g} m)"
    )

    print("Pass 2: fixed global scale; hold/slerp yaw when H foot span collapses...")
    from scipy.spatial.transform import Slerp

    provisional: list[dict] = []
    for entry in frame_cache:
        solved = solve_planar_similarity(entry["src"], entry["tgt"], fixed_scale=s_global)
        if solved is None:
            skipped["fixed_scale_failed"] = skipped.get("fixed_scale_failed", 0) + 1
            continue
        r_mat, s, t = solved
        provisional.append(
            {
                **entry,
                "R": r_mat,
                "s": float(s),
                "t": np.asarray(t, dtype=np.float64),
                "good_span": float(entry["span_h"]) >= MIN_FLOOR_SPAN_M_FOR_SCALE,
            }
        )

    if not provisional:
        return _fail(f"No frame could be placed after fixed-scale pass (reasons: {skipped})", gui)

    good_idx = [i for i, p in enumerate(provisional) if p["good_span"]]
    n_bad = len(provisional) - len(good_idx)
    print(
        f"Yaw trust: {len(good_idx)}/{len(provisional)} frames with span_h "
        f">= {MIN_FLOOR_SPAN_M_FOR_SCALE:g} m; slerp/hold on {n_bad} collapsed-span frames"
    )

    def _nearest_good(i: int) -> tuple[int | None, int | None]:
        prev_i = next((j for j in range(i - 1, -1, -1) if provisional[j]["good_span"]), None)
        next_i = next(
            (j for j in range(i + 1, len(provisional)) if provisional[j]["good_span"]), None
        )
        return prev_i, next_i

    solved_frames: list[int] = []
    shapes: list[np.ndarray] = []
    rotvecs: list[np.ndarray] = []
    translations: list[np.ndarray] = []
    scales: list[float] = []
    origins: list[np.ndarray] = []
    foot_xy_err: list[float] = []

    for i, p in enumerate(provisional):
        if p["good_span"]:
            r_mat = p["R"]
            t = p["t"]
            s = p["s"]
        else:
            prev_i, next_i = _nearest_good(i)
            if prev_i is not None and next_i is not None and next_i != prev_i:
                t_frac = (i - prev_i) / float(next_i - prev_i)
                r0 = Rotation.from_matrix(provisional[prev_i]["R"])
                r1 = Rotation.from_matrix(provisional[next_i]["R"])
                slerp = Slerp([0.0, 1.0], Rotation.concatenate([r0, r1]))
                r_mat = slerp([float(t_frac)]).as_matrix()[0]
            elif prev_i is not None:
                r_mat = provisional[prev_i]["R"]
            elif next_i is not None:
                r_mat = provisional[next_i]["R"]
            else:
                r_mat = p["R"]
            s = float(s_global)
            mu_src = p["src"].mean(axis=0)
            mu_tgt = p["tgt"].mean(axis=0)
            t = mu_tgt - s * (mu_src @ r_mat.T)

        placed_feet = (float(s) * (p["src"] @ r_mat.T)) + t
        err = np.linalg.norm(placed_feet[:, :2] - p["tgt"][:, :2], axis=1)
        foot_xy_err.append(float(np.nanmean(err)))
        solved_frames.append(int(p["frame"]))
        shapes.append(p["shape"])
        rotvecs.append(Rotation.from_matrix(r_mat).as_rotvec())
        translations.append(np.asarray(t, dtype=np.float64))
        scales.append(float(s))
        origins.append(p["origin"])

    if not solved_frames:
        return _fail(f"No frame could be placed after fixed-scale pass (reasons: {skipped})", gui)

    rotvecs_arr = np.stack(rotvecs)
    translations_arr = np.stack(translations)
    scales_arr = np.asarray(scales, dtype=np.float64)
    raw_world = _build_world_scaled(shapes, rotvecs_arr, translations_arr, scales_arr)

    smoothed = False
    if smooth_hz and smooth_hz > 0:
        rotvecs_s, translations_s = smooth_placement(
            rotvecs_arr, translations_arr, float(smooth_hz), float(point_rate)
        )
        # Scale is global/fixed — do not reintroduce per-frame log(s) jitter.
        scales_s = np.full_like(scales_arr, float(s_global))
        smoothed = not (
            np.array_equal(rotvecs_s, rotvecs_arr)
            and np.array_equal(translations_s, translations_arr)
        )
        if smoothed:
            world = _build_world_scaled(shapes, rotvecs_s, translations_s, scales_s)
            rotvecs_arr, translations_arr, scales_arr = rotvecs_s, translations_s, scales_s
        else:
            world = raw_world
            print("[yellow]Smoothing skipped: too few frames or cutoff >= Nyquist.[/yellow]")
    else:
        world = raw_world

    stats = _planar_report(
        world,
        raw_world,
        solved_frames,
        float(point_rate),
        foot_xy_err,
        scales_arr,
        n_markers,
        expected_height_m=float(expected_height_m) if expected_height_m else None,
    )
    print("-" * 80)
    print("=== Planar Alignment Complete ===")
    print(
        f"Frames placed: {len(solved_frames)}/{len(frames_3d)}"
        + (f"  skipped: {skipped}" if skipped else "")
    )
    print(
        f"Foot XY vs H (m): mean={stats['foot_xy_err_m_mean']:.4f} "
        f"p95={stats['foot_xy_err_m_p95']:.4f} max={stats['foot_xy_err_m_max']:.4f}"
    )
    print(
        f"Lowest foot above floor (m): mean={stats['floor_contact_m_mean']:+.3f} "
        f"(fit targets Z=0 on feet)"
    )
    print(
        f"Scale s: mean={stats['scale_mean']:.4f}  "
        f"p5={stats['scale_p5']:.4f}  p95={stats['scale_p95']:.4f}"
    )
    if stats.get("stature_m_mean") is not None:
        print(
            f"Stature proxy (nose−lowest foot, m): mean={stats['stature_m_mean']:.3f}"
            + (f"  (expected ~{expected_height_m:.2f} m, sanity only)" if expected_height_m else "")
        )
    print(
        f"Horizontal speed (m/s): median={stats['speed_median']:.2f} "
        f"p95={stats['speed_p95']:.2f} max={stats['speed_max']:.2f}"
        + (f"  [placement smoothed at {smooth_hz:g} Hz]" if smoothed else "  [raw placement]")
    )

    return _write_outputs(
        world,
        solved_frames,
        rotvecs_arr,
        translations_arr,
        scales_arr,
        output_directory,
        point_rate=float(point_rate),
        smooth_hz=float(smooth_hz) if smoothed else 0.0,
        stats=stats,
        mono3d_path=mono3d_path,
        homographies_path=homographies_path,
        ref3d_path=Path(ref3d_path).expanduser().resolve() if ref3d_path else None,
        pixels_path=Path(pixels_path).expanduser().resolve() if pixels_path else None,
        skeleton_json_path=skeleton_json_path,
        origins=np.stack(origins),
        mesh_source_dir=Path(mesh_source_dir).expanduser().resolve()
        if mesh_source_dir
        else run_dir,
        export_mesh=export_mesh,
        expected_height_m=float(expected_height_m) if expected_height_m else None,
        smooth_config_path=Path(smooth_config_path).expanduser().resolve()
        if smooth_config_path
        else None,
        gui=gui,
    )


def _fail(message: str, gui: bool):
    print(f"[red]Error: {message}[/red]")
    if gui:
        try:
            from tkinter import messagebox

            messagebox.showerror("Monocular planar alignment", message)
        except Exception:  # noqa: BLE001
            pass
    return None


def _build_world_scaled(shapes, rotvecs, translations, scales) -> np.ndarray:
    return np.stack(
        [
            float(scales[i]) * (shapes[i] @ Rotation.from_rotvec(rotvecs[i]).as_matrix().T)
            + translations[i]
            for i in range(len(shapes))
        ]
    )


def _ground_readme(extra: dict | None) -> str:
    if not extra:
        return ""
    f_cam = extra.get("focal_cam_px")
    s_step, s_stat = extra.get("s_step"), extra.get("s_stat")
    return (
        f"focal used             {extra['focal_used_px']:.0f} px ({extra['focal_source']}); "
        f"homography fit {extra['focal_h_px']:.0f} px (cost {extra['focal_h_cost']:.2f})"
        + (f"; sam3dinov3 default {f_cam:.0f} px\n" if f_cam else "\n")
        + f"camera from H          height {extra['camera_height_m']:.2f} m, "
        f"optical-axis pitch {extra['pitch_deg']:.1f} deg (floor normal = vertical)\n"
        f"scale source           {extra['s_source']}"
        + (f"  [step {s_step:.3f}]" if s_step is not None and np.isfinite(s_step) else "")
        + (f"  [stature {s_stat:.3f}]" if s_stat is not None and np.isfinite(s_stat) else "")
        + "\n"
        f"eye height            {extra['eye_height_m']:.3f} m (stature {extra['stature_from_eye_m']:.3f} m); "
        f"thigh+shank {extra['leg_thigh_shank_m']:.3f} m"
        + (
            "   sanity vs subject height: "
            + ", ".join(f"{k.split('_')[0]} {v * 100:+.1f}%" for k, v in extra["sanity"].items())
            if extra.get("sanity")
            else ""
        )
        + "\n"
        f"stance frames          {extra['stance_fraction'] * 100:.0f}%   stance foot |Z| "
        f"{extra['contact_z_mean']:.4f} m   outside calibrated rectangle "
        f"{extra['outside_fraction'] * 100:.0f}%\n"
        f"pelvis                 ML(X) range {extra['pelvis_x_range']:.2f} m, "
        f"AP(Y) range {extra['pelvis_y_range']:.2f} m, height {extra['pelvis_z_mean']:.2f} m"
        f"   yaw refinement {extra['yaw_deg']:+.2f} deg\n"
    )


def _planar_report(
    world,
    raw_world,
    frames,
    fps,
    foot_xy_err,
    scales,
    n_markers,
    *,
    expected_height_m,
):
    err = np.asarray(foot_xy_err, dtype=np.float64)
    finite_err = err[np.isfinite(err)]
    stats: dict = {
        "frames_placed": len(frames),
        "foot_xy_err_m_mean": float(finite_err.mean()) if finite_err.size else float("nan"),
        "foot_xy_err_m_p95": float(np.percentile(finite_err, 95))
        if finite_err.size
        else float("nan"),
        "foot_xy_err_m_max": float(finite_err.max()) if finite_err.size else float("nan"),
        "per_frame_foot_xy_err_m": err,
        "scale_mean": float(np.nanmean(scales)),
        "scale_p5": float(np.nanpercentile(scales, 5)),
        "scale_p95": float(np.nanpercentile(scales, 95)),
        "per_frame_scale": np.asarray(scales, dtype=np.float64),
    }

    foot_idx = [i for i in (13, 14, 15, 16, 17, 18, 19, 20) if i < n_markers]
    lowest = (
        np.nanmin(world[:, foot_idx, 2], axis=1) if foot_idx else np.nanmin(world[:, :, 2], axis=1)
    )
    stats["floor_contact_m_mean"] = float(np.nanmean(lowest))
    stats["floor_contact_m_p5"] = float(np.nanpercentile(lowest, 5))
    stats["floor_contact_m_p95"] = float(np.nanpercentile(lowest, 95))

    if n_markers > 0:
        nose = world[:, 0, 2]
        stature = nose - lowest
        stature = stature[np.isfinite(stature)]
        if stature.size:
            stats["stature_m_mean"] = float(np.nanmean(stature))
            stats["stature_m_p5"] = float(np.nanpercentile(stature, 5))
            stats["stature_m_p95"] = float(np.nanpercentile(stature, 95))
            if expected_height_m:
                stats["stature_vs_expected_m"] = stats["stature_m_mean"] - float(expected_height_m)

    hip_idx = [i for i in (9, 10) if i < n_markers]
    pelvis = np.nanmean(world[:, hip_idx, :], axis=1) if hip_idx else np.nanmean(world, axis=1)
    speed = np.linalg.norm(np.diff(pelvis, axis=0)[:, :2], axis=1) * fps
    speed = speed[np.isfinite(speed)]
    stats["speed_median"] = float(np.median(speed)) if speed.size else float("nan")
    stats["speed_p95"] = float(np.percentile(speed, 95)) if speed.size else float("nan")
    stats["speed_max"] = float(speed.max()) if speed.size else float("nan")

    raw_pelvis = (
        np.nanmean(raw_world[:, hip_idx, :], axis=1) if hip_idx else np.nanmean(raw_world, axis=1)
    )
    raw_speed = np.linalg.norm(np.diff(raw_pelvis, axis=0)[:, :2], axis=1) * fps
    raw_speed = raw_speed[np.isfinite(raw_speed)]
    stats["raw_speed_max"] = float(raw_speed.max()) if raw_speed.size else float("nan")
    return stats


def export_planar_mesh_sequence(
    mesh_source_dir: str | Path,
    export_fmt: str,
    origins: np.ndarray,
    rotmats: np.ndarray,
    translations: np.ndarray,
    scales: np.ndarray,
    frames: list[int],
    output_dir: str | Path,
) -> dict | None:
    """Apply the same scaled similarity to per-frame body meshes."""
    if export_fmt == "none":
        return None
    if export_fmt not in ("obj", "ply"):
        raise ValueError(f"export_fmt must be 'none', 'obj' or 'ply', got {export_fmt!r}")

    mesh_source_dir = Path(mesh_source_dir)
    mesh_frames_dir = mesh_source_dir / "meshes"
    mesh_faces_path = mesh_source_dir / "mesh_faces.npy"
    if not mesh_frames_dir.is_dir() or not mesh_faces_path.is_file():
        print(
            f"[yellow]No meshes/ + mesh_faces.npy in {mesh_source_dir}; skipping mesh export.[/yellow]"
        )
        return None

    faces = np.load(mesh_faces_path)
    out_dir = Path(output_dir) / f"meshes_{export_fmt}"
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = write_obj_mesh if export_fmt == "obj" else write_ply_mesh

    written = 0
    missing = 0
    for i, frame in enumerate(frames):
        src = mesh_frames_dir / f"frame_{int(frame):06d}.npz"
        mesh_cam = load_mesh_frame_camera(src) if src.is_file() else None
        if mesh_cam is None:
            missing += 1
            continue
        shape = mesh_cam - origins[i]
        mesh_world = float(scales[i]) * (shape @ rotmats[i].T) + translations[i]
        writer(out_dir / f"frame_{int(frame):06d}.{export_fmt}", mesh_world, faces)
        written += 1

    out_dir.joinpath("README_mesh_import.txt").write_text(
        "vaila monocular_planar_align — aligned mesh sequence\n"
        "====================================================\n\n"
        f"{written} frame(s), format .{export_fmt}, RAW (x, y, z) tatame/world frame.\n"
        "PREFERRED: run the *_blender_skeleton_viz.py script in the parent folder.\n",
        encoding="utf-8",
    )
    print(
        f"Mesh sequence written: {out_dir} ({written} frame(s)"
        + (f", {missing} missing)" if missing else ")")
    )
    return {"written": written, "missing": missing, "output_mesh_dir": str(out_dir)}


def _write_outputs(
    world,
    frames,
    rotvecs,
    translations,
    scales,
    output_directory,
    *,
    point_rate,
    smooth_hz,
    stats,
    mono3d_path,
    homographies_path,
    ref3d_path,
    pixels_path,
    skeleton_json_path,
    origins,
    mesh_source_dir,
    export_mesh,
    expected_height_m,
    smooth_config_path,
    gui,
    calibration_label="homographies.npz",
    ground_extra=None,
):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_dir = (
        Path(output_directory).expanduser().resolve() / f"processed_monocular_planar_{timestamp}"
    )
    new_dir.mkdir(parents=True, exist_ok=True)
    file_base = f"mono_planar_{timestamp}"

    n_markers = world.shape[1]
    header = ["frame"]
    for m in range(n_markers):  # 0-based like rec3d / monocular_dlt_align / getpixelvideo
        header.extend([f"p{m}_x", f"p{m}_y", f"p{m}_z"])
    rec3d_df = pd.DataFrame(
        np.column_stack([np.asarray(frames, dtype=np.float64), world.reshape(len(world), -1)]),
        columns=header,  # ty: ignore[invalid-argument-type]
    )
    rec3d_df["frame"] = rec3d_df["frame"].astype(int)

    csv_path = new_dir / f"{file_base}.csv"
    rec3d_df.to_csv(csv_path, index=False, float_format="%.6f")
    rec3d_df.to_csv(new_dir / f"{file_base}.3d", index=False, float_format="%.6f")
    print(f"World-frame 3D written: {csv_path}")

    try:
        import vaila.readcsv_export as readcsv_export
    except ImportError:
        import readcsv_export  # ty: ignore[unresolved-import]

    df_for_c3d = rec3d_df.copy()
    df_for_c3d.columns = [
        c if c == "frame" else f"{c.rsplit('_', 1)[0]}_{c.rsplit('_', 1)[1].upper()}"
        for c in df_for_c3d.columns
    ]
    for suffix, factor in (("_m", 1), ("_mm", 1000)):
        try:
            readcsv_export.auto_create_c3d_from_csv(
                df_for_c3d,
                str(new_dir / f"{file_base}{suffix}.c3d"),
                point_rate=point_rate,
                conversion_factor=factor,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[yellow]C3D ({suffix}) export failed: {exc}[/yellow]")

    save_rec3d_as_bvh(rec3d_df, str(new_dir), file_base, point_rate, gui=gui, swap_yz=True)

    mesh_summary = export_planar_mesh_sequence(
        mesh_source_dir,
        export_mesh,
        origins,
        Rotation.from_rotvec(rotvecs).as_matrix(),
        translations,
        scales,
        frames,
        new_dir,
    )

    report_df = pd.DataFrame(
        {
            "frame": frames,
            "foot_xy_err_m": stats["per_frame_foot_xy_err_m"],
            "scale": scales,
            "rotvec_x": rotvecs[:, 0],
            "rotvec_y": rotvecs[:, 1],
            "rotvec_z": rotvecs[:, 2],
            "translation_x_m": translations[:, 0],
            "translation_y_m": translations[:, 1],
            "translation_z_m": translations[:, 2],
        }
    )
    if ground_extra:
        report_df["subject_height_m"] = ground_extra.get("subject_height_m") or float("nan")
        report_df["scale_source"] = ground_extra.get("s_source", "")
    report_path = new_dir / f"{file_base}_alignment.csv"
    report_df.to_csv(report_path, index=False, float_format="%.6f")

    blender_script = generate_blender_companion_script(
        str(new_dir),
        file_base,
        skeleton_json_path,
        point_rate=point_rate,
        n_frames=len(rec3d_df),
        mesh_dir=f"meshes_{export_mesh}" if mesh_summary else None,
        unreconstructed_markers=find_unreconstructed_markers(rec3d_df),
    )
    write_calibration_report(
        new_dir,
        file_base,
        mono3d_path=mono3d_path,
        calib_path=homographies_path,
        point_rate=point_rate,
        smooth_hz=smooth_hz,
        stats=stats,
        validation=ground_extra or {},
        mode="planar",
    )

    if smooth_config_path is not None and smooth_config_path.is_file():
        shutil.copy2(smooth_config_path, new_dir / "smooth_config.toml")

    stature_line = ""
    if stats.get("stature_m_mean") is not None:
        stature_line = f"stature proxy (nose−foot Z) mean {stats['stature_m_mean']:.3f} m" + (
            f"  (expected ~{expected_height_m:.2f} m; sanity only, not fitted)\n"
            if expected_height_m
            else "\n"
        )

    (new_dir / "README_monocular_planar_align.txt").write_text(
        "vaila monocular -> planar (tatame) world alignment\n"
        f"build: {MODULE_BUILD}\n"
        "==================================================\n\n"
        f"monocular source (camera frame): {mono3d_path}\n"
        f"2D pixels                      : {pixels_path}\n"
        f"{calibration_label:<31}: {homographies_path}\n"
        f"{'ref2d' if ground_extra else 'ref3d'} (optional)               : {ref3d_path}\n"
        f"frames placed                  : {stats['frames_placed']}\n"
        f"point rate                     : {point_rate} Hz\n"
        f"placement smoothing            : "
        + (
            f"{smooth_hz:g} Hz zero-lag Butterworth on (R, T, log s)\n"
            if smooth_hz
            else "none (raw)\n"
        )
        + "\nWhat was done\n-------------\n"
        + (
            "The floor DLT2D gave H and the camera pose (floor normal = vertical, so the\n"
            "camera tilt is corrected). Only heel/toe pixels of feet in STANCE (low and\n"
            "slow) were mapped through H_inv (Z=0); swing frames keep the monocular shape\n"
            "and an interpolated translation. Rotation is fixed by the camera pose; one\n"
            "global scale and a per-frame translation were solved.\n\n"
            if ground_extra
            else "Foot ankle/heel (and optional toe) pixels were mapped through H_inv onto\n"
            "the metric floor plane (Z=0). A similarity (s, R, T) placed the monocular\n"
            "camera-frame body so those feet match the planar geometry. Scale is FREE\n"
            "because the tatame H is metric — this corrects default-FOV monocular depth.\n\n"
        )
        + "Quality\n-------\n"
        f"foot XY vs H (m)       mean {stats['foot_xy_err_m_mean']:.4f}  "
        f"p95 {stats['foot_xy_err_m_p95']:.4f}  max {stats['foot_xy_err_m_max']:.4f}\n"
        f"lowest foot above floor  mean {stats['floor_contact_m_mean']:+.3f} m  "
        f"(p5 {stats['floor_contact_m_p5']:+.3f}, p95 {stats['floor_contact_m_p95']:+.3f})\n"
        f"scale s                mean {stats['scale_mean']:.4f}  "
        f"p5 {stats['scale_p5']:.4f}  p95 {stats['scale_p95']:.4f}\n"
        + stature_line
        + _ground_readme(ground_extra)
        + f"horizontal speed (m/s)  median {stats['speed_median']:.2f}  "
        f"p95 {stats['speed_p95']:.2f}  max {stats['speed_max']:.2f}"
        + (f"   (raw max {stats['raw_speed_max']:.2f})\n" if smooth_hz else "\n")
        + "\nCaveats\n-------\n"
        "* Planar H constrains the floor, not a full 3D volume. Body proportions\n"
        "  still come from the monocular network; only global (s, R, T) are solved.\n"
        "* Prefer monocular_dlt_align.py when a real .dlt3d (non-coplanar) exists.\n"
        "* Prefer rec3d_one_dlt3d.py when 2+ synchronised calibrated cameras exist.\n\n"
        "Files\n-----\n"
        f"{file_base}.csv / .3d              world-frame 3D (vaila rec3d convention)\n"
        f"{file_base}_m.c3d / _mm.c3d        C3D in metres / millimetres\n"
        f"{file_base}.bvh                    mocap for Blender (Y/Z swapped)\n"
        f"{file_base}_alignment.csv          per-frame foot XY error, scale, pose\n"
        + (f"{Path(blender_script).name}   run this in Blender\n" if blender_script else "")
        + (
            f"meshes_{export_mesh}/                  aligned per-frame mesh "
            f"({mesh_summary['written']} frame(s))\n"
            if mesh_summary
            else ""
        )
        + (
            "smooth_config.toml               copy of the upstream filter config\n"
            if smooth_config_path and smooth_config_path.is_file()
            else ""
        ),
        encoding="utf-8",
    )

    print("\n=== Processing Complete ===")
    print(f"Output directory: {new_dir}")
    print(f"  - {file_base}.csv / .3d (planar world-frame 3D)")
    print(f"  - {file_base}_m.c3d / _mm.c3d (C3D)")
    print(f"  - {file_base}.bvh (Blender mocap)")
    print(f"  - {report_path.name}")
    if blender_script:
        print(f"  - {os.path.basename(blender_script)}")
    if mesh_summary:
        print(f"  - meshes_{export_mesh}/ ({mesh_summary['written']} frame(s))")

    if gui:
        try:
            from tkinter import messagebox

            messagebox.showinfo(
                "Monocular planar alignment",
                f"Alignment complete.\n\n"
                f"Frames: {stats['frames_placed']}\n"
                f"Foot XY err: {stats['foot_xy_err_m_mean']:.4f} m mean\n"
                f"Scale s: {stats['scale_mean']:.4f}\n\n"
                f"{new_dir}",
            )
        except Exception:  # noqa: BLE001
            pass
    return str(new_dir), file_base


def run_monocular_planar_align_gui():
    """Prompt for inputs, then run planar alignment."""
    print(MODULE_BUILD)
    from tkinter import Tk, filedialog, messagebox, simpledialog

    root = Tk()
    root.withdraw()
    try:
        mono3d = filedialog.askopenfilename(
            title="Monocular 3D CSV in the CAMERA frame (*_mhr70_rec3d*.csv)",
            filetypes=[("CSV", "*.csv"), ("All files", "*")],
        )
        if not mono3d:
            return None
        pixels = filedialog.askopenfilename(
            title="Same person's 2D pixels (*_markers*.csv) — Cancel to auto-detect",
            filetypes=[("CSV", "*.csv"), ("All files", "*")],
        )
        homog = filedialog.askopenfilename(
            title="Planar homographies.npz (Planar Geo) OR floor .dlt2d",
            filetypes=[("NPZ / DLT2D", "*.npz *.dlt2d"), ("All files", "*")],
        )
        if not homog:
            return None
        ref3d = ""
        ref2d = ""
        if Path(homog).suffix.lower() == ".dlt2d":
            # Floor DLT2D: the control points are the .ref2d (metres), never a .ref3d.
            sibling = Path(homog).with_suffix(".ref2d")
            if sibling.is_file():
                ref2d = str(sibling)
                print(f"Floor control points (.ref2d) auto-detected: {sibling}")
            else:
                ref2d = filedialog.askopenfilename(
                    title="Floor .ref2d (metres) — optional, Cancel to skip",
                    initialdir=str(Path(homog).parent),
                    filetypes=[("REF2D", "*.ref2d"), ("All files", "*")],
                )
        else:
            ref3d = filedialog.askopenfilename(
                title="target_calibration.ref3d — optional, Cancel to skip",
                filetypes=[("REF3D", "*.ref3d"), ("CSV", "*.csv"), ("All files", "*")],
            )
        subject_height = simpledialog.askfloat(
            "Subject height (m)",
            "Subject stature in metres - corrects the scale of the monocular rec3d\n"
            "(eye height = 0.93 x stature).\n"
            "Cancel = native SAM 3D Body scale (less exact):",
            minvalue=0.5,
            maxvalue=2.5,
        )
        output = ask_output_directory(mono3d, title="Output directory")
        if not output:
            return None
        fps = simpledialog.askfloat(
            "Capture rate",
            "Point rate (Hz):",
            minvalue=0.0001,
            initialvalue=DEFAULT_FPS,
        )
        if fps is None:
            return None
        smooth = simpledialog.askfloat(
            "Placement smoothing",
            "Zero-lag Butterworth cutoff (Hz) on (R, T, log s).\nEnter 0 to disable:",
            minvalue=0.0,
            initialvalue=DEFAULT_SMOOTH_HZ,
        )
        if smooth is None:
            smooth = DEFAULT_SMOOTH_HZ
        export_mesh = DEFAULT_EXPORT_MESH
        mesh_dir = Path(mono3d).parent
        has_local_meshes = (mesh_dir / "meshes").is_dir()
        if not has_local_meshes or not messagebox.askyesno(
            "Mesh export",
            "meshes/ found next to the monocular 3D CSV.\n\n"
            "Also export an aligned per-frame mesh sequence (.obj)?",
        ):
            export_mesh = "none"
        if export_mesh != "none" and not (mesh_dir / "meshes").is_dir():
            picked = filedialog.askdirectory(
                title="Mesh source dir (contains meshes/ + mesh_faces.npy) — Cancel to skip"
            )
            if picked:
                mesh_dir = Path(picked)
            else:
                export_mesh = "none"
        elif export_mesh == "none" and not has_local_meshes:
            picked = filedialog.askdirectory(
                title="Mesh source dir (contains meshes/ + mesh_faces.npy) — Cancel to skip"
            )
            if picked:
                mesh_dir = Path(picked)
                export_mesh = DEFAULT_EXPORT_MESH
    finally:
        root.destroy()

    return align_monocular_to_planar_world(
        mono3d,
        homog,
        output,
        pixels_path=pixels or None,
        ref3d_path=ref3d or None,
        point_rate=float(fps),
        smooth_hz=float(smooth),
        mesh_source_dir=mesh_dir,
        export_mesh=export_mesh,
        expected_height_m=subject_height or None,
        gui=True,
        ground_options={"ref2d_path": ref2d or None},
    )


# --------------------------------------------------------------------------- #
# Ground-plane alignment from a DLT2D (.dlt2d + .ref2d): no vertical reference
# --------------------------------------------------------------------------- #
#: MHR70 foot groups (0-based): heel + toes. Ankles sit ~8 cm above the floor,
#: so their pixels would carry parallax when mapped through H_inv.
LEFT_FOOT_ANCHORS: tuple[int, ...] = (17, 15, 16)
RIGHT_FOOT_ANCHORS: tuple[int, ...] = (20, 18, 19)
LEFT_HEEL, RIGHT_HEEL, NOSE_MARKER = 17, 20, 0
DEFAULT_STANCE_SPEED_MPS = 0.3
DEFAULT_STANCE_HEIGHT_M = 0.04
#: Height of the MHR70 heel / toe keypoints above the sole in stance (metres).
DEFAULT_HEEL_HEIGHT_M = 0.04
#: Printed at the start of every run so the log shows which build is executing.
MODULE_BUILD = "monocular_planar_align v0.4.19 · 15 Dec 2026 · scale = subject height (eye 0.93 H)"
DEFAULT_TOE_HEIGHT_M = 0.02
#: Eye height / stature (anthropometry, ~+-2 %); the mono body is scaled with it.
EYE_HEIGHT_FRACTION = 0.93
#: (thigh + shank) / stature (Winter): independent sanity check of the final scale.
LEG_SEGMENTS_FRACTION = 0.491
EYE_MARKERS = (1, 2)
SANITY_TOLERANCE = 0.05
#: Largest |n1-n2|/(n1+n2) + |cos| accepted for a homography-estimated focal.
MAX_FOCAL_FIT_COST = 0.35
MIN_DOUBLE_SUPPORT_FRAMES = 8


def planar_homography_from_dlt2d(coeffs: np.ndarray) -> np.ndarray:
    """World (X, Y metres) -> pixel homography from the 8 DLT2D coefficients.

    Convention of ``dlt2d.py``: ``u = (L1 X + L2 Y + L3) / (L7 X + L8 Y + 1)``,
    ``v = (L4 X + L5 Y + L6) / (L7 X + L8 Y + 1)``.
    """
    c = np.asarray(coeffs, dtype=np.float64).reshape(-1)
    if c.size != 8:
        raise ValueError(f"A DLT2D needs 8 coefficients, got {c.size}")
    return np.array([[c[0], c[1], c[2]], [c[3], c[4], c[5]], [c[6], c[7], 1.0]])


def load_dlt2d_file(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a ``.dlt2d`` CSV -> (frames (N,), coefficients (N, 8))."""
    df = pd.read_csv(path)
    cols = [c for c in df.columns if str(c).lower().startswith("dlt_param")]
    values = df[cols[:8]] if len(cols) >= 8 else df.iloc[:, 1:9]
    coeffs = values.to_numpy(dtype=np.float64)
    frames = df.iloc[:, 0].to_numpy(dtype=np.float64)
    ok = np.isfinite(coeffs).all(axis=1) & np.isfinite(frames)
    if not ok.any():
        raise ValueError(f"No finite DLT2D row in {path}")
    return frames[ok].astype(np.int64), coeffs[ok]


def load_dlt2d_homographies(
    path: str | Path, frame_ids: np.ndarray
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """``({frame: H}, {frame: H_inv})`` for ``frame_ids`` (1 row = fixed camera)."""
    frames, coeffs = load_dlt2d_file(path)
    h_all = np.stack([planar_homography_from_dlt2d(c) for c in coeffs])
    h_by, h_inv_by = {}, {}
    for fid in np.asarray(frame_ids, dtype=np.int64):
        idx = 0 if len(frames) == 1 else int(np.argmin(np.abs(frames - fid)))
        h_by[int(fid)] = h_all[idx]
        h_inv_by[int(fid)] = np.linalg.inv(h_all[idx])
    return h_by, h_inv_by


def read_ref2d_points(path: str | Path) -> np.ndarray:
    """First row of a ``.ref2d`` (frame,p0_x,p0_y,...) -> (n, 2) world metres."""
    df = pd.read_csv(path)
    row = df.iloc[0, 1:].to_numpy(dtype=np.float64)
    pts = row[: (len(row) // 2) * 2].reshape(-1, 2)
    return pts[np.isfinite(pts).all(axis=1)]


def _read_ref2d_pixels(ref2d_path: Path, n: int) -> np.ndarray | None:
    """Clicked pixels of the control points: sibling ``<stem>.csv`` or ``.toml``."""
    csv_path = ref2d_path.with_suffix(".csv")
    try:
        if csv_path.is_file():
            row = pd.read_csv(csv_path).iloc[0, 1:].to_numpy(dtype=np.float64)
            pts = row[: (len(row) // 2) * 2].reshape(-1, 2)
            if len(pts) >= n:
                return pts[:n]
        toml_path = ref2d_path.with_suffix(".toml")
        if toml_path.is_file():
            import tomllib

            data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
            pts_t = sorted(data.get("point", []), key=lambda p: int(p.get("marker", 0)))
            if len(pts_t) >= n:
                return np.array([[float(p["x"]), float(p["y"])] for p in pts_t[:n]])
    except Exception:  # noqa: BLE001
        return None
    return None


def validate_ref2d(h: np.ndarray, ref2d_path: str | Path | None) -> dict:
    """Reproject the ``.ref2d`` control points through ``H`` (calibration sanity)."""
    info: dict = {}
    if ref2d_path is None or not Path(ref2d_path).is_file():
        return info
    ref2d_path = Path(ref2d_path)
    world = read_ref2d_points(ref2d_path)
    if len(world) < 4:
        return info
    info["world_xy"] = world
    info["bbox_min"] = world.min(axis=0)
    info["bbox_max"] = world.max(axis=0)
    pixels = _read_ref2d_pixels(ref2d_path, len(world))
    if pixels is not None:
        err = np.linalg.norm(project_points(h, world) - pixels, axis=1)
        info["reproj_px_mean"] = float(err.mean())
        info["reproj_px_max"] = float(err.max())
    return info


def _decompose_plane_homography(
    h: np.ndarray, focal: float, cx: float, cy: float
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """``H ~ K [r1 r2 t]`` -> (R_world_to_cam, t, cost, mean column norm, sign of H)."""
    shift = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]])
    m = np.diag([1.0 / focal, 1.0 / focal, 1.0]) @ shift @ np.asarray(h, dtype=np.float64)
    n1, n2 = float(np.linalg.norm(m[:, 0])), float(np.linalg.norm(m[:, 1]))
    if n1 < 1e-12 or n2 < 1e-12:
        return np.eye(3), np.zeros(3), float("inf"), 1.0, 1.0
    r1, r2 = m[:, 0] / n1, m[:, 1] / n2
    t = m[:, 2] * 2.0 / (n1 + n2)
    sign = 1.0
    if t[2] < 0:  # the plane must be in front of the camera
        r1, r2, t, sign = -r1, -r2, -t, -1.0
    cost = abs(n1 - n2) / (n1 + n2) + abs(float(r1 @ r2))
    r_raw = np.column_stack([r1, r2, np.cross(r1, r2)])
    u, _, vt = np.linalg.svd(r_raw)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1.0
        r = u @ vt
    return r, t, float(cost), 0.5 * (n1 + n2), sign


def estimate_focal_from_homography(
    h: np.ndarray, cx: float, cy: float, f_min: float = 300.0, f_max: float = 12000.0
) -> tuple[float, float]:
    """Focal (px) that makes ``K^-1 H`` closest to ``[r1 r2 t]`` (r1 ⟂ r2, |r1| = |r2|).

    Returns ``(focal_px, cost)``; a large cost means the plane homography does
    not determine a focal length (e.g. fronto-parallel target).
    """
    from scipy.optimize import minimize_scalar

    grid = np.geomspace(f_min, f_max, 240)
    costs = np.array([_decompose_plane_homography(h, f, cx, cy)[2] for f in grid])
    i = int(np.argmin(costs))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    res = minimize_scalar(
        lambda f: _decompose_plane_homography(h, f, cx, cy)[2],
        bounds=(lo, hi),
        method="bounded",
    )
    return float(res.x), float(res.fun)


def camera_pose_from_plane_homography(h: np.ndarray, focal: float, cx: float, cy: float) -> dict:
    """Camera pose in the floor frame (X, Y from ``.ref2d``, Z up).

    ``R_wc`` columns are the world axes expressed in the camera frame, so a
    camera-frame vector ``v`` is ``R_wc.T @ v`` in the world, and a row-stacked
    body is ``body_cam @ R_wc``. ``Z`` is the plane normal ``r1 x r2``.
    """
    r_wc, t, cost, n_bar, sign = _decompose_plane_homography(h, focal, cx, cy)
    centre = -r_wc.T @ t
    if centre[2] <= 0:
        raise ValueError(
            "The camera ends up BELOW the floor frame (Z<0): the .ref2d points run clockwise "
            "seen from above, so X->Y is mirrored. Order the calibration points "
            "counter-clockwise (e.g. origin, +X corner, diagonal corner, +Y corner) and rebuild "
            "the .dlt2d, otherwise left/right would be mirrored."
        )
    up_cam = r_wc[:, 2]
    # Angle between the camera optical axis (+z) and the floor plane.
    pitch = float(np.degrees(np.arcsin(np.clip(abs(up_cam[2]), 0.0, 1.0))))
    # Third projection column (world Z) in the same scale/sign as H, so that
    # ``[h1, h2, h3 + z0 p3]`` is the homography of the plane Z = z0.
    shift_inv = np.array([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]])
    p3 = shift_inv @ np.diag([focal, focal, 1.0]) @ (n_bar * r_wc[:, 2])
    return {
        "H_signed": sign * np.asarray(h, dtype=np.float64),
        "p3": p3,
        "R_wc": r_wc,
        "t": t,
        "centre": centre,
        "cost": cost,
        "focal_px": float(focal),
        "camera_height_m": float(centre[2]),
        "pitch_deg": pitch,
    }


def floor_inverse_at_height(pose: dict, z0: float) -> np.ndarray:
    """Pixel -> (X, Y) homography of the plane ``Z = z0`` above the floor.

    A marker ``z0`` above the floor maps through H_inv to a point further away
    along the ray: ``D * z0 / (camera height - z0)`` (about 25 cm at 7 m with a
    1.2 m camera and a 4 cm heel), so stance anchors use the plane they really
    lie on instead of Z = 0.
    """
    hs = np.asarray(pose["H_signed"], dtype=np.float64)
    hz = np.column_stack([hs[:, 0], hs[:, 1], hs[:, 2] + float(z0) * pose["p3"]])
    return np.linalg.inv(hz)


def read_camera_focal(camera_csv: str | Path | None) -> float | None:
    """Median ``focal_length_px`` of a ``*_sam3dinov3_camera.csv``."""
    if camera_csv is None or not Path(camera_csv).is_file():
        return None
    try:
        col = pd.read_csv(camera_csv)["focal_length_px"].to_numpy(dtype=np.float64)
    except Exception:  # noqa: BLE001
        return None
    col = col[np.isfinite(col) & (col > 0)]
    return float(np.median(col)) if col.size else None


def find_image_size(*dirs: Path) -> tuple[int, int] | None:
    """``(width, height)`` from the nearest ``sam3dinov3_summary.json``."""
    import json

    for d in dirs:
        for cand in (d, d.parent):
            for p in sorted(cand.glob("*summary*.json")):
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    if data.get("width") and data.get("height"):
                        return int(data["width"]), int(data["height"])
                except Exception:  # noqa: BLE001
                    continue
    return None


def _windowed_speed(xy: np.ndarray, fps: float, half: int = 3) -> np.ndarray:
    """|x[k+half] - x[k-half]| / (2 half / fps); NaN where undefined."""
    n = len(xy)
    idx = np.arange(n)
    a, b = np.clip(idx - half, 0, n - 1), np.clip(idx + half, 0, n - 1)
    dt = np.maximum(b - a, 1) / float(fps)
    return np.linalg.norm(xy[b] - xy[a], axis=1) / dt


def _foot_floor_xy(
    uv: np.ndarray, inv_by_marker: dict[int, np.ndarray], anchors: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Per-marker XY on the plane each marker lies on -> ((M,2) array, group mean (2,))."""
    out = np.full((len(anchors), 2), np.nan)
    for k, mi in enumerate(anchors):
        if mi < len(uv) and np.isfinite(uv[mi]).all():
            out[k] = pixels_to_floor_xy(inv_by_marker[mi], uv[mi : mi + 1])[0]
    ok = np.isfinite(out).all(axis=1)
    mean = out[ok].mean(axis=0) if ok.any() else np.full(2, np.nan)
    return out, mean


def align_monocular_to_ground_plane(
    mono3d_path,
    dlt2d_path,
    output_directory,
    *,
    pixels_path=None,
    ref2d_path=None,
    camera_csv=None,
    focal_px=None,
    focal_source="auto",
    image_size=None,
    ref3d_path=None,
    point_rate=DEFAULT_FPS,
    smooth_hz=DEFAULT_SMOOTH_HZ,
    origin_markers=DEFAULT_PLACEMENT_ORIGIN_MARKERS,
    skeleton_json_path=None,
    mesh_source_dir=None,
    export_mesh=DEFAULT_EXPORT_MESH,
    expected_height_m=None,
    smooth_config_path=None,
    refine_yaw=False,
    stance_speed_mps=DEFAULT_STANCE_SPEED_MPS,
    stance_height_m=DEFAULT_STANCE_HEIGHT_M,
    foot_heel_height_m=DEFAULT_HEEL_HEIGHT_M,
    foot_toe_height_m=DEFAULT_TOE_HEIGHT_M,
    gui=False,
):
    """Place camera-frame mono3D on the floor from ``.dlt2d`` (+ ``.ref2d``) only.

    No vertical reference is needed: the camera pose comes from the plane
    homography, so the body is rotated exactly once (camera frame -> floor
    frame, Z = plane normal). Only a global scale and a per-frame translation
    are free; the translation is anchored on the feet that are really in
    stance, because H_inv is only valid for points ON the floor.

    Returns ``(output_dir, file_base)`` or ``None``.
    """
    mono3d_path = Path(mono3d_path).expanduser().resolve()
    dlt2d_path = Path(dlt2d_path).expanduser().resolve()
    run_dir = mono3d_path.parent
    print(MODULE_BUILD)
    print(f"Running script: {Path(__file__).name} (ground plane from DLT2D)")
    print(
        f"Subject height: {expected_height_m:.2f} m"
        if expected_height_m
        else "Subject height: not provided -> native mono scale (s=1.0)"
    )
    print(f"Monocular 3D (camera frame): {mono3d_path}")
    print(f"DLT2D (floor homography)   : {dlt2d_path}")

    frames_3d, cam_xyz = load_wide_positional(mono3d_path, 3)
    n_markers = cam_xyz.shape[1]
    if n_markers <= max(RIGHT_FOOT_ANCHORS + LEFT_FOOT_ANCHORS):
        return _fail(f"Need MHR70-style markers (>=21), got {n_markers}", gui)
    print(f"Loaded {len(frames_3d)} frames x {n_markers} markers (camera frame, metres)")

    # --- pixels -----------------------------------------------------------
    if pixels_path is None:
        auto = _find_sibling(run_dir, "*_markers*.csv")
        if auto is not None:
            pixels_path = auto
            print(f"Pixels auto-detected: {Path(auto).name}")
    if pixels_path is not None:
        frames_2d, uv_arr = load_wide_positional(pixels_path, 2)
        if uv_arr.shape[1] != n_markers:
            return _fail(
                f"Marker count mismatch: {mono3d_path.name} has {n_markers}, "
                f"{Path(pixels_path).name} has {uv_arr.shape[1]}",
                gui,
            )
        pixels_by_frame = {int(f): uv_arr[i] for i, f in enumerate(frames_2d)}
    else:
        long_csv = _find_sibling(run_dir, "*_keypoints2d.csv")
        if long_csv is None:
            return _fail("No 2D pixel source found. Pass --pixels (*_markers*.csv).", gui)
        pixels_by_frame = load_pixels_from_long_csv(long_csv)

    # --- calibration ------------------------------------------------------
    try:
        h_by_frame, _h_inv_by_frame = load_dlt2d_homographies(dlt2d_path, frames_3d)
    except Exception as exc:  # noqa: BLE001
        return _fail(f"Cannot read {dlt2d_path.name}: {exc}", gui)
    if ref2d_path is None and ref3d_path and Path(ref3d_path).suffix.lower() == ".ref2d":
        ref2d_path = ref3d_path  # a .ref2d given in the .ref3d slot is still the floor reference
    if ref2d_path is None:
        sib = dlt2d_path.with_suffix(".ref2d")
        ref2d_path = sib if sib.is_file() else None
    h0 = h_by_frame[int(frames_3d[0])]
    ref_info = validate_ref2d(h0, ref2d_path)
    if "reproj_px_mean" in ref_info:
        print(
            f"Calibration check (.ref2d): reprojection mean {ref_info['reproj_px_mean']:.2f} px, "
            f"max {ref_info['reproj_px_max']:.2f} px"
        )
        if ref_info["reproj_px_max"] > 3.0:
            print("[yellow]Warning: .ref2d reprojection > 3 px: check the calibration.[/yellow]")
    elif ref2d_path is not None:
        print(f"Calibration region from {Path(ref2d_path).name} (no pixel file to cross-check)")
    if len(h_by_frame) and len(set(map(id, h_by_frame.values()))) > 1:
        print("[yellow]Per-frame DLT2D: camera pose is taken from the first frame.[/yellow]")

    # --- camera pose from H (+ focal) --------------------------------------
    if camera_csv is None:
        camera_csv = _find_sibling(run_dir, "*_camera.csv")
    f_cam = read_camera_focal(camera_csv)
    size = image_size or find_image_size(run_dir, mono3d_path.parent)
    if size is None:
        size = (1920, 1080)
        print(
            "[yellow]Image size unknown (no summary json / --image-size): assuming 1920x1080[/yellow]"
        )
    cx, cy = size[0] / 2.0, size[1] / 2.0
    f_h, f_cost = estimate_focal_from_homography(h0, cx, cy)
    if focal_px:
        f_use, f_src = float(focal_px), "--focal-px"
    elif focal_source == "camera" and f_cam:
        f_use, f_src = f_cam, "sam3dinov3 camera.csv"
    elif focal_source == "homography" or (f_cam is None) or f_cost <= MAX_FOCAL_FIT_COST:
        f_use, f_src = f_h, "homography fit"
    else:
        f_use, f_src = f_cam, "sam3dinov3 camera.csv"
    print(
        f"Focal: homography fit {f_h:.0f} px (cost {f_cost:.2f})"
        + (f", sam3dinov3 default {f_cam:.0f} px" if f_cam else "")
        + f"  -> using {f_use:.0f} px ({f_src})"
    )
    try:
        pose = camera_pose_from_plane_homography(h0, f_use, cx, cy)
    except ValueError as exc:
        return _fail(str(exc), gui)
    r_wc = pose["R_wc"]
    print(
        f"Camera from H: height {pose['camera_height_m']:.2f} m, optical-axis pitch to the floor "
        f"{pose['pitch_deg']:.1f} deg, centre (X,Y,Z) "
        f"{np.array2string(pose['centre'], precision=2)} m"
    )

    # --- per-frame shapes, floor targets, stance --------------------------
    marker_height = {mi: float(foot_heel_height_m) for mi in (LEFT_HEEL, RIGHT_HEEL)}
    marker_height.update({mi: float(foot_toe_height_m) for mi in (15, 16, 18, 19)})
    inv_by_marker = {mi: floor_inverse_at_height(pose, hz) for mi, hz in marker_height.items()}
    if float(foot_heel_height_m) > 0 or float(foot_toe_height_m) > 0:
        print(
            f"Stance markers lie on planes Z = {foot_heel_height_m * 100:.0f} cm (heel) / "
            f"{foot_toe_height_m * 100:.0f} cm (toes): parallax-corrected floor targets"
        )
    rows: list[dict] = []
    skipped: dict[str, int] = {}
    for row_idx, frame_value in enumerate(frames_3d):
        frame = int(frame_value)
        uv = pixels_by_frame.get(frame)
        if uv is None:
            skipped["no_pixels"] = skipped.get("no_pixels", 0) + 1
            continue
        points_cam = cam_xyz[row_idx]
        finite = np.isfinite(points_cam).all(axis=1)
        if int(finite.sum()) < MIN_FOOT_POINTS:
            skipped["too_few_3d"] = skipped.get("too_few_3d", 0) + 1
            continue
        origin = _placement_origin(points_cam, finite, origin_markers)
        shape_cam = points_cam - origin
        shape_w = shape_cam @ r_wc  # floor-frame orientation (Z up), hips at origin
        fl, fl_mean = _foot_floor_xy(uv, inv_by_marker, LEFT_FOOT_ANCHORS)
        fr, fr_mean = _foot_floor_xy(uv, inv_by_marker, RIGHT_FOOT_ANCHORS)
        rows.append(
            {
                "frame": frame,
                "shape_cam": shape_cam,
                "shape_w": shape_w,
                "origin": origin,
                "floor": {"L": fl, "R": fr},
                "floor_mean": {"L": fl_mean, "R": fr_mean},
            }
        )
    if not rows:
        return _fail(f"No frame could be placed (reasons: {skipped})", gui)
    n = len(rows)
    frames_arr = np.array([r["frame"] for r in rows], dtype=np.int64)
    shape_w_all = np.stack([r["shape_w"] for r in rows])

    # Eye height of the mono body above the sole along the floor normal. The eyes (not the
    # nose, not the vertex) are the landmark whose height/stature ratio is well known.
    foot_z = np.nanmin(shape_w_all[:, [LEFT_HEEL, RIGHT_HEEL], 2], axis=1)
    eye_idx = [i for i in EYE_MARKERS if i < n_markers]
    eye_z = np.nanmean(shape_w_all[:, eye_idx, 2], axis=1)
    mono_eye_h = float(np.nanmedian(eye_z - foot_z)) + float(foot_heel_height_m)
    s_stat = (
        EYE_HEIGHT_FRACTION * float(expected_height_m) / mono_eye_h
        if expected_height_m and np.isfinite(mono_eye_h) and mono_eye_h > 0.2
        else float("nan")
    )
    s0 = s_stat if np.isfinite(s_stat) else 1.0

    stance: dict[str, np.ndarray] = {}
    for side, anchors in (("L", LEFT_FOOT_ANCHORS), ("R", RIGHT_FOOT_ANCHORS)):
        xy = np.stack([r["floor_mean"][side] for r in rows])
        speed = _windowed_speed(xy, float(point_rate))
        z_group = np.nanmean(shape_w_all[:, list(anchors), 2], axis=1)
        stance[side + "_speed"] = speed
        stance[side + "_z"] = z_group
    lowest = np.fmin(stance["L_z"], stance["R_z"])
    for side in ("L", "R"):
        low_ok = (stance[side + "_z"] - lowest) * s0 <= float(stance_height_m)
        slow_ok = np.nan_to_num(stance[side + "_speed"], nan=np.inf) <= float(stance_speed_mps)
        stance[side] = low_ok & slow_ok
    frac = float(np.mean(stance["L"] | stance["R"]))
    print(
        f"Stance: left {stance['L'].mean() * 100:.0f}%  right {stance['R'].mean() * 100:.0f}%  "
        f"any {frac * 100:.0f}% of {n} frames "
        f"(foot < {stance_height_m * 100:.0f} cm and < {stance_speed_mps:g} m/s on the floor)"
    )

    # --- global scale -------------------------------------------------------
    # (1) step check: heel span via H vs mono over ALL double-support frames, regression
    # through the origin (no span_h threshold: that filter keeps pixel-noise-inflated spans
    # and biases the scale high when the camera is low).
    ds = np.flatnonzero(stance["L"] & stance["R"])
    span_hs, span_cs = [], []
    for k in ds:
        a, b = rows[k]["floor"]["L"][0], rows[k]["floor"]["R"][0]  # heels
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            continue
        d = shape_w_all[k, LEFT_HEEL, :2] - shape_w_all[k, RIGHT_HEEL, :2]
        span_c = float(np.linalg.norm(d))
        if span_c >= MIN_CAM_SPAN_M_FOR_SCALE:
            span_hs.append(float(np.linalg.norm(a - b)))
            span_cs.append(span_c)
    span_h_a, span_c_a = np.asarray(span_hs), np.asarray(span_cs)
    s_step = float("nan")
    n_step = 0
    if len(span_h_a) >= MIN_DOUBLE_SUPPORT_FRAMES:
        ratio = span_h_a / span_c_a
        mad = float(np.median(np.abs(ratio - np.median(ratio)))) * 1.4826
        keep = np.abs(ratio - np.median(ratio)) <= 3.0 * max(mad, 1e-6)
        n_step = int(keep.sum())
        if n_step >= MIN_DOUBLE_SUPPORT_FRAMES:
            s_step = float((span_h_a[keep] * span_c_a[keep]).sum() / (span_c_a[keep] ** 2).sum())
    lo_s, hi_s = SCALE_ACCEPT_RANGE
    if np.isfinite(s_step) and not (lo_s <= s_step <= hi_s):
        s_step = float("nan")
    # (2) subject height (eye height) is authoritative when known.
    if np.isfinite(s_stat):
        s_global = s_stat
        s_src = (
            f"subject height {expected_height_m} m (eye = {EYE_HEIGHT_FRACTION:g} H; "
            f"mono eye height {mono_eye_h:.3f} m)"
        )
    else:
        # No height: keep the network's own metric body size. The heel span through H is far too
        # noisy with a low camera to drive the scale (it ranged 0.9-1.37 on real data).
        s_global, s_src = 1.0, "native SAM 3D Body scale (no subject height given)"
        print(
            "[yellow]No subject height given: using the native mono scale s=1.0. Provide the "
            "subject's height (GUI prompt / --subject-height-m) to correct the body size.[/yellow]"
        )
    print(
        f"Global scale s={s_global:.4f} from {s_src}"
        + (f"; heel-span check gives {s_step:.4f}" if np.isfinite(s_step) else "")
    )
    s_ref = s_stat if np.isfinite(s_stat) else 1.0
    if np.isfinite(s_step) and abs(s_step / s_ref - 1.0) > (0.10 if np.isfinite(s_stat) else 0.15):
        print(
            "[yellow]Warning: heel-span check and the applied scale differ by "
            f"{abs(s_step / s_ref - 1.0) * 100:.0f}% (the applied scale is kept; the heel span is "
            "unreliable with a low camera). Check the .ref2d metres and the height value.[/yellow]"
        )

    # --- optional global yaw refinement -------------------------------------
    yaw = 0.0
    if refine_yaw:
        cov = np.zeros((2, 2))
        for k in range(n):
            src, tgt = [], []
            for side, anchors in (("L", LEFT_FOOT_ANCHORS), ("R", RIGHT_FOOT_ANCHORS)):
                if not stance[side][k]:
                    continue
                for j, mi in enumerate(anchors):
                    t_xy = rows[k]["floor"][side][j]
                    if np.isfinite(t_xy).all():
                        src.append(s_global * shape_w_all[k, mi, :2])
                        tgt.append(t_xy)
            if len(src) >= 2:
                src_a, tgt_a = np.asarray(src), np.asarray(tgt)
                cov += (tgt_a - tgt_a.mean(0)).T @ (src_a - src_a.mean(0))
        if np.abs(cov).sum() > 0:
            u, _, vt = np.linalg.svd(cov)
            rot2 = u @ vt
            yaw = float(np.arctan2(rot2[1, 0], rot2[0, 0]))
        print(f"Yaw refinement (global): {np.degrees(yaw):+.2f} deg")
    c, s_ = np.cos(yaw), np.sin(yaw)
    r_yaw = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
    r_cw = r_yaw @ r_wc.T  # camera frame -> floor frame
    shape_w_all = shape_w_all @ r_yaw.T

    # --- translation: anchored on stance feet, interpolated elsewhere -----
    trans = np.full((n, 3), np.nan)
    targets: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(n)]
    for k in range(n):
        acc = []
        for side, anchors in (("L", LEFT_FOOT_ANCHORS), ("R", RIGHT_FOOT_ANCHORS)):
            if not stance[side][k]:
                continue
            for j, mi in enumerate(anchors):
                t_xy = rows[k]["floor"][side][j]
                if np.isfinite(t_xy).all() and np.isfinite(shape_w_all[k, mi]).all():
                    tgt3 = np.array([t_xy[0], t_xy[1], marker_height[mi]])
                    acc.append(tgt3 - s_global * shape_w_all[k, mi])
                    targets[k].append((mi, tgt3))
        if acc:
            trans[k] = np.mean(acc, axis=0)
    anchored = np.isfinite(trans).all(axis=1)
    if not anchored.any():
        return _fail("No stance foot found: relax --stance-speed-mps / --stance-height-m", gui)
    for axis in range(3):
        trans[:, axis] = np.interp(
            frames_arr.astype(np.float64),
            frames_arr[anchored].astype(np.float64),
            trans[anchored, axis],
        )
    print(f"Translation anchored on {int(anchored.sum())}/{n} frames; rest interpolated")

    shapes = [r["shape_cam"] for r in rows]
    rot_mat = Rotation.from_matrix(r_cw)
    rotvecs_arr = np.tile(rot_mat.as_rotvec(), (n, 1))
    scales_arr = np.full(n, float(s_global))
    raw_world = _build_world_scaled(shapes, rotvecs_arr, trans, scales_arr)
    translations_arr = trans
    world = raw_world
    smoothed = False
    if smooth_hz and smooth_hz > 0:
        rv_s, tr_s = smooth_placement(rotvecs_arr, trans, float(smooth_hz), float(point_rate))
        smoothed = not (np.array_equal(rv_s, rotvecs_arr) and np.array_equal(tr_s, trans))
        if smoothed:
            rotvecs_arr, translations_arr = rv_s, tr_s
            world = _build_world_scaled(shapes, rotvecs_arr, translations_arr, scales_arr)
        else:
            print("[yellow]Smoothing skipped: too few frames or cutoff >= Nyquist.[/yellow]")

    # --- quality ---------------------------------------------------------
    foot_err = np.full(n, np.nan)
    contact_z: list[float] = []
    outside = []
    for k in range(n):
        if not targets[k]:
            continue
        errs = [float(np.linalg.norm(world[k, mi, :2] - tgt[:2])) for mi, tgt in targets[k]]
        foot_err[k] = float(np.mean(errs))
        contact_z.extend(abs(float(world[k, mi, 2]) - float(tgt[2])) for mi, tgt in targets[k])
        if "bbox_min" in ref_info:
            pad = 0.0
            for _, tgt in targets[k]:
                outside.append(
                    bool(
                        np.any(tgt[:2] < ref_info["bbox_min"] - pad)
                        or np.any(tgt[:2] > ref_info["bbox_max"] + pad)
                    )
                )
    stats = _planar_report(
        world,
        raw_world,
        frames_arr.tolist(),
        float(point_rate),
        foot_err,
        scales_arr,
        n_markers,
        expected_height_m=float(expected_height_m) if expected_height_m else None,
    )
    pelvis_idx = [i for i in (9, 10) if i < n_markers]
    pelvis = np.nanmean(world[:, pelvis_idx, :], axis=1)
    eye_world = np.nanmedian(np.nanmean(world[:, eye_idx, 2], axis=1))
    leg_scaled = float("nan")
    leg_pairs = [(13, 11, 9), (14, 12, 10)]
    leg_vals = []
    for ank, kne, hip in leg_pairs:
        if max(ank, kne, hip) < n_markers:
            seg = np.nanmedian(
                np.linalg.norm(world[:, ank] - world[:, kne], axis=1)
                + np.linalg.norm(world[:, kne] - world[:, hip], axis=1)
            )
            leg_vals.append(float(seg))
    if leg_vals:
        leg_scaled = float(np.mean(leg_vals))
    stature_from_eye = float(eye_world / EYE_HEIGHT_FRACTION)
    sanity: dict = {}
    if expected_height_m:
        sanity["eye_err"] = float(eye_world / (EYE_HEIGHT_FRACTION * expected_height_m) - 1.0)
        sanity["leg_err"] = float(leg_scaled / (LEG_SEGMENTS_FRACTION * expected_height_m) - 1.0)
    extra = {
        "eye_height_m": float(eye_world),
        "stature_from_eye_m": stature_from_eye,
        "leg_thigh_shank_m": leg_scaled,
        "subject_height_m": float(expected_height_m) if expected_height_m else None,
        "sanity": sanity,
        "focal_cam_px": f_cam,
        "focal_h_px": f_h,
        "focal_h_cost": f_cost,
        "focal_used_px": f_use,
        "focal_source": f_src,
        "camera_height_m": pose["camera_height_m"],
        "pitch_deg": pose["pitch_deg"],
        "s_step": s_step,
        "s_stat": s_stat,
        "s_source": s_src,
        "stance_fraction": frac,
        "contact_z_mean": float(np.mean(contact_z)) if contact_z else float("nan"),
        "outside_fraction": float(np.mean(outside)) if outside else float("nan"),
        "pelvis_x_range": float(np.nanmax(pelvis[:, 0]) - np.nanmin(pelvis[:, 0])),
        "pelvis_y_range": float(np.nanmax(pelvis[:, 1]) - np.nanmin(pelvis[:, 1])),
        "pelvis_z_mean": float(np.nanmean(pelvis[:, 2])),
        "yaw_deg": float(np.degrees(yaw)),
    }
    print("-" * 80)
    print("=== Ground-plane (DLT2D) Alignment Complete ===")
    print(f"Frames placed: {n}/{len(frames_3d)}" + (f"  skipped: {skipped}" if skipped else ""))
    print(
        f"Stance-foot XY vs H (m): mean={stats['foot_xy_err_m_mean']:.4f} "
        f"p95={stats['foot_xy_err_m_p95']:.4f}   stance foot |Z| (m): {extra['contact_z_mean']:.4f}"
    )
    print(
        f"Pelvis ranges (m): ML(X)={extra['pelvis_x_range']:.2f}  AP(Y)={extra['pelvis_y_range']:.2f}"
        f"  height Z mean={extra['pelvis_z_mean']:.2f}"
    )
    if np.isfinite(extra["outside_fraction"]):
        print(
            f"Anchors outside the calibrated rectangle: {extra['outside_fraction'] * 100:.0f}% "
            "(H extrapolates there; accuracy drops with distance from the control points)"
        )
    print(
        f"Eye height {extra['eye_height_m']:.3f} m -> stature {extra['stature_from_eye_m']:.3f} m; "
        f"thigh+shank {extra['leg_thigh_shank_m']:.3f} m"
    )
    for key, label in (("eye_err", "eye height"), ("leg_err", "thigh+shank")):
        if key in sanity:
            ok = abs(sanity[key]) <= SANITY_TOLERANCE
            print(
                f"Sanity {label} vs subject height: {sanity[key] * 100:+.1f}% "
                + ("[OK]" if ok else "[yellow][REVIEW: > 5 %][/yellow]")
            )

    return _write_outputs(
        world,
        frames_arr.tolist(),
        rotvecs_arr,
        translations_arr,
        scales_arr,
        output_directory,
        point_rate=float(point_rate),
        smooth_hz=float(smooth_hz) if smoothed else 0.0,
        stats=stats,
        mono3d_path=mono3d_path,
        homographies_path=dlt2d_path,
        ref3d_path=Path(ref2d_path).expanduser().resolve() if ref2d_path else None,
        pixels_path=Path(pixels_path).expanduser().resolve() if pixels_path else None,
        skeleton_json_path=skeleton_json_path,
        origins=np.stack([r["origin"] for r in rows]),
        mesh_source_dir=Path(mesh_source_dir).expanduser().resolve()
        if mesh_source_dir
        else run_dir,
        export_mesh=export_mesh,
        expected_height_m=float(expected_height_m) if expected_height_m else None,
        smooth_config_path=Path(smooth_config_path).expanduser().resolve()
        if smooth_config_path
        else None,
        gui=gui,
        calibration_label=".dlt2d (floor DLT2D)",
        ground_extra=extra,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vaila.monocular_planar_align",
        description=(
            "Place a monocular camera-frame 3D reconstruction onto a metric "
            "ground plane using planar_geometry_tracker homographies.npz."
        ),
    )
    parser.add_argument("--mono3d", type=Path, help="Camera-frame *_mhr70_rec3d*.csv")
    parser.add_argument("--pixels", type=Path, help="Matching *_markers*.csv (2D pixels)")
    parser.add_argument(
        "--homographies", type=Path, help="homographies.npz from Planar Geo (or a .dlt2d)"
    )
    parser.add_argument("--dlt2d", type=Path, help="Floor .dlt2d (world metres -> pixel)")
    parser.add_argument("--ref2d", type=Path, help="Floor .ref2d control points (metres)")
    parser.add_argument("--camera-csv", type=Path, help="*_sam3dinov3_camera.csv (focal)")
    parser.add_argument("--focal-px", type=float, help="Force the focal length (px)")
    parser.add_argument(
        "--focal-source",
        choices=("auto", "homography", "camera"),
        default="auto",
        help="DLT2D mode focal: auto = homography fit when well conditioned",
    )
    parser.add_argument("--image-size", type=int, nargs=2, metavar=("W", "H"))
    parser.add_argument(
        "--refine-yaw", action="store_true", help="DLT2D mode: one global yaw refinement"
    )
    parser.add_argument(
        "--stance-speed-mps", type=float, default=DEFAULT_STANCE_SPEED_MPS, help="Stance speed cap"
    )
    parser.add_argument(
        "--stance-height-m", type=float, default=DEFAULT_STANCE_HEIGHT_M, help="Stance height cap"
    )
    parser.add_argument(
        "--heel-height-m", type=float, default=DEFAULT_HEEL_HEIGHT_M, help="Heel keypoint height"
    )
    parser.add_argument(
        "--toe-height-m", type=float, default=DEFAULT_TOE_HEIGHT_M, help="Toe keypoint height"
    )
    parser.add_argument("--ref3d", type=Path, help="Optional target_calibration.ref3d")
    parser.add_argument("-o", "--output", type=Path, help="Output parent directory")
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS, help="Point rate (Hz)")
    parser.add_argument(
        "--smooth-hz",
        type=float,
        default=DEFAULT_SMOOTH_HZ,
        help="Placement Butterworth cutoff (Hz); 0 disables",
    )
    parser.add_argument("--no-smooth", action="store_true", help="Disable placement smoothing")
    parser.add_argument(
        "--origin-markers",
        type=int,
        nargs="+",
        default=list(DEFAULT_PLACEMENT_ORIGIN_MARKERS),
        help="1-based markers for placement origin (default: MHR70 hips)",
    )
    parser.add_argument("--mesh-source-dir", type=Path, help="Dir with meshes/ + mesh_faces.npy")
    parser.add_argument(
        "--export-mesh",
        choices=("none", "obj", "ply"),
        default=DEFAULT_EXPORT_MESH,
        help="Aligned mesh export format",
    )
    parser.add_argument(
        "--subject-height-m",
        "--expected-height-m",
        dest="expected_height_m",
        type=float,
        default=None,
        help="Subject stature (m). DLT2D mode: sets the scale via eye height (0.93 H); "
        "planar .npz mode: stature sanity check / fallback scale",
    )
    parser.add_argument(
        "--smooth-config",
        type=Path,
        help="Optional smooth_config.toml to copy into the output folder",
    )
    parser.add_argument("--skeleton-json", type=Path, help="Optional Blender skeleton JSON")
    parser.add_argument("--gui", action="store_true", help="Force GUI even with some args")
    return parser


def main(argv: list[str] | None = None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.dlt2d is not None and args.homographies is None:
        args.homographies = args.dlt2d
    if args.gui or not any((args.mono3d, args.homographies, args.output)):
        return run_monocular_planar_align_gui()

    missing = [
        n
        for n, v in (
            ("--mono3d", args.mono3d),
            ("--homographies", args.homographies),
            ("--output", args.output),
        )
        if v is None
    ]
    if missing:
        parser.error(f"missing required arguments: {', '.join(missing)}")

    smooth_hz = 0.0 if args.no_smooth else float(args.smooth_hz)
    return align_monocular_to_planar_world(
        args.mono3d,
        args.homographies,
        args.output,
        pixels_path=args.pixels,
        ref3d_path=args.ref3d,
        point_rate=float(args.fps),
        smooth_hz=smooth_hz,
        origin_markers=tuple(args.origin_markers),
        skeleton_json_path=args.skeleton_json,
        mesh_source_dir=args.mesh_source_dir,
        export_mesh=args.export_mesh,
        expected_height_m=args.expected_height_m,
        smooth_config_path=args.smooth_config,
        gui=False,
        ground_options={
            "ref2d_path": args.ref2d,
            "camera_csv": args.camera_csv,
            "focal_px": args.focal_px,
            "focal_source": args.focal_source,
            "image_size": tuple(args.image_size) if args.image_size else None,
            "refine_yaw": args.refine_yaw,
            "stance_speed_mps": args.stance_speed_mps,
            "stance_height_m": args.stance_height_m,
            "foot_heel_height_m": args.heel_height_m,
            "foot_toe_height_m": args.toe_height_m,
        },
    )


if __name__ == "__main__":
    main()
