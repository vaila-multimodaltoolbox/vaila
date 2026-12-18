"""
================================================================================
Script: monocular_dlt_align.py
================================================================================

vailá - Multimodal Toolbox
© Paulo Santiago, Guilherme Cesar, Ligia Mochida, Bruno Bedo
https://github.com/vaila-multimodaltoolbox/vaila
Please see AUTHORS for contributors.

================================================================================
Author: Paulo Santiago
Version: 0.4.19
Created: 05 August 2026
Last Updated: 17 December 2026

================================================================================
Description
================================================================================

Bring a SINGLE-camera monocular 3D reconstruction (``sam3dinov3.py`` /
``sam3dinov3_visualize.py``) into a real, metric, DLT-calibrated LAB frame,
using that camera's ``.dlt3d`` coefficients (and optionally the ``.ref3d``
control points for validation).

Why this is needed
------------------
``sam3dinov3.py`` writes its 3D output in the CAMERA frame, using the OpenCV
convention: +X right, +Y **DOWN**, +Z forward (away from the lens), origin at
the lens. Opened directly in ``readcsv.py`` / Open3D / PyVista / Blender the
subject therefore appears upside-down and floating in an arbitrary place --
there is no floor, no lab axes, and no true metric scale. This module applies
the change of basis (rotation + translation) into the lab frame defined by the
``.ref3d`` control points, so the result drops straight into vailá's normal
rec3d workflow (CSV/.3d/C3D/BVH/Blender).

The scale problem, and why a rigid transform alone is NOT enough
---------------------------------------------------------------
Measured on the real 3-camera COD fixture (2026-08-05), camera c1:

  * the ``.dlt3d`` decomposes to a TRUE focal length of ~852 px, but
    ``sam3dinov3.py`` (run without ``--focal-px``) assumed the default-FOV
    value ``f = sqrt(W^2 + H^2)`` = 2202.9 px -- a factor of 2.56;
  * so the monocular depth was ~15.9 m where the calibrated volume actually
    sits at 3.9-11.7 m;
  * simply rotating/translating those camera-frame points into the lab frame
    put **0 of 70** markers inside the calibrated volume (58.8 px reprojection
    error), and naively rescaling the translation by the focal ratio was worse
    still (130.4 px), because the true camera also has a different principal
    point.

What actually works (and is what this module does)
--------------------------------------------------
Keep the monocular body's metric SHAPE (which is focal-independent and is the
one thing the network genuinely estimates well), and solve only for where that
body sits in the lab -- by minimising the reprojection error of its own 2D
keypoints through the REAL DLT camera:

    X_world[i] = R_fit @ S[i] + T_fit ,   S = body shape in lab axes

  1. ``solve_placement_translation`` gets T in closed form (the DLT projection
     equations are linear in the world point, so 2 linear equations per
     keypoint, least-squares over all of them).
  2. ``refine_placement`` then refines (R, T) together -- 6 DOF -- against the
     same reprojection residual.

Measured on that fixture, 631 frames: mean reprojection **1.01 px**, which is
better than the DLT calibration's own 2.35 px residual on its 12 control
points. The 6-DOF refinement rotates the body by a median of only 9.5 deg away
from the network's own orientation -- the systematic correction expected from
the 2.56x focal error, not noise fitting.

SCALE IS DELIBERATELY NOT A FREE PARAMETER. From one camera, moving a body
further away and making it proportionally bigger reprojects identically, so a
free scale is unidentifiable and would silently absorb real depth. The body's
metric size is taken from the network and left alone.

Independent validation (constraints the fit never uses)
-------------------------------------------------------
  * lowest foot lands at **+0.050 m** (mean) from the floor plane Z=0 -- the
    fit is driven purely by 2D reprojection and never sees the floor, so this
    is genuine evidence that the absolute depth AND the body size are jointly
    right to a few percent;
  * **100 %** of markers fall inside the calibrated volume;
  * horizontal speed and segment lengths stay biomechanically plausible.

Temporal smoothing (``--smooth-hz``, default 6 Hz)
--------------------------------------------------
Monocular depth flickers frame to frame. On the fixture the raw placement
produced pelvis speeds peaking at 27.5 m/s -- physically impossible. The
jitter is in the camera's depth direction (translation std 31/45 mm per frame
horizontally vs only 6 mm vertically), i.e. it is a placement artifact, not
articulation.

So the zero-lag Butterworth is applied to the 6-DOF PLACEMENT (translation +
rotation-as-quaternion), never to the 70 marker trajectories: the body stays
exactly rigid within each frame, so no filter can distort a limb length, and
the articulated motion is untouched. A body's global pose is genuinely
low-frequency, so 6 Hz is conservative here (it is a standard kinematic
cutoff). Measured effect: peak speed 27.5 -> 7.8 m/s and p95 12.6 -> 5.6 m/s,
at a cost of only 1.01 -> 1.18 px reprojection (still well under the
calibration's own 2.35 px), with the floor contact unchanged at 0.050 m.
Pass ``--no-smooth`` for the raw placement.

GOTCHA -- the rotation origin decides whether smoothing works at all.
Smoothing ``(R, T)`` is NOT invariant to where the body shape is centred,
because ``T`` is the world position of the shape's origin, so the filter has
to track that particular point. The raw fit is invariant (identical 1.01 px
either way), which makes this easy to get wrong silently. Measured: centring
on the plain marker centroid -- which for MHR70 sits near the HANDS, since 42
of its 70 markers are finger joints, moving at p95 13.6 m/s -- left 6 Hz
smoothing almost useless (1.88 px mean / 24.06 px max, still a 26.3 m/s
spike). Centring on the hip midpoint (origin at p95 5.6 m/s) gave 1.18 px /
3.45 px and 7.75 m/s. Hence ``DEFAULT_PLACEMENT_ORIGIN_MARKERS`` = the MHR70
hips; override with ``--origin-markers`` for a different marker layout.

================================================================================
Inputs
================================================================================

  --mono3d   Monocular 3D CSV in the CAMERA frame, wide, column ORDER only
             (col 0 = frame, then x,y,z per marker): the
             ``*_mhr70_rec3d.csv`` or ``*_mhr70_3d.csv`` written by
             sam3dinov3_visualize.py.
  --pixels   The SAME person's 2D keypoints in pixels, wide (col 0 = frame,
             then x,y per marker): ``*_id_NN_markers.csv``. Marker order must
             match --mono3d. Optional: omitted, the module falls back to the
             sibling ``*_sam3dinov3_keypoints2d.csv`` long table.
  --dlt3d    That camera's DLT3D coefficients (1 row = fixed camera, or one
             row per frame for a moving camera).
  --ref3d    Optional control points, used only to VALIDATE the calibration
             and report the working volume (never to fit anything).

================================================================================
Usage
================================================================================

GUI:  no arguments (or --gui); Frame B -> Markerless 3D -> Monocular -> DLT world

CLI:
  python -m vaila.monocular_dlt_align \\
      --mono3d  c1_cod_id_04_mhr70_rec3d.csv \\
      --pixels  c1_cod_id_04_markers.csv \\
      --dlt3d   c1_cod_markers_1_line.dlt3d \\
      --ref3d   c1c2c3_cod.ref3d \\
      --fps 119.88012001 -o ./out

Optional: mesh export (--mesh-source-dir / --export-mesh)
----------------------------------------------------------
When the ``sam3dinov3.py`` run that produced ``--mono3d`` was made with
``--save-mesh``, its ``meshes/frame_NNNNNN.npz`` (root-relative vertices +
``cam_t``, filtered to this person by ``sam3dinov3_visualize.py``) and
``mesh_faces.npy`` sit right next to it. This module can then place a full
per-frame body MESH in the same lab frame, not just the 70 MHR70 keypoints --
by applying the EXACT SAME per-frame rigid placement ((origin, R, T), already
solved above from the 2D reprojection) to every mesh vertex instead of just
the keypoints. No extra alignment fit is needed here (unlike
``rec3d_one_dlt3d.py``'s multi-camera Umeyama mesh fit): the mesh lives in
the identical monocular camera space as the keypoints that placed it, so the
same transform applies directly. ``--mesh-source-dir`` defaults to the
``--mono3d`` file's own directory; ``--export-mesh {none,obj,ply}`` defaults
to ``obj`` and silently no-ops (prints a note) when no ``meshes/`` is found.
Mesh files are written in the RAW (x, y, z) world frame -- same convention as
the reconstruction CSV, and the one the skeleton ends up in once Blender's
BVH importer applies its own default axis conversion -- matching
``rec3d_one_dlt3d.py``'s mesh convention regardless of the BVH's own
``swap_yz``.

Outputs (timestamped subfolder, same conventions as rec3d_one_dlt3d.py):
  <base>.csv / .3d               world-frame 3D, vailá rec3d convention
  <base>_m.c3d / <base>_mm.c3d   C3D in metres / millimetres
  <base>.bvh                     mocap for Blender (Y/Z swapped)
  <base>_blender_skeleton_viz.py Blender companion script
  <base>_alignment.csv           per-frame report (reprojection, R, T, n pts)
  meshes_obj/ (or meshes_ply/)   aligned per-frame mesh, one file per frame
                                  (needs --save-mesh in the source run)
  README_monocular_dlt_align.txt what was done, and the caveats

Related modules:
  sam3dinov3.py / sam3dinov3_visualize.py  produce the monocular input
  rec3d_one_dlt3d.py                        true MULTI-camera DLT (prefer it
                                            when you have 2+ synced cameras)
  dlt3d.py                                  computes the .dlt3d coefficients
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from rich import print
from scipy.optimize import least_squares
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation

try:
    from .mesh_alignment import write_obj_mesh, write_ply_mesh
    from .rec3d import (
        find_unreconstructed_markers,
        generate_blender_companion_script,
        save_rec3d_as_bvh,
    )
except ImportError:  # standalone execution
    from mesh_alignment import write_obj_mesh, write_ply_mesh  # ty: ignore[unresolved-import]
    from rec3d import (  # ty: ignore[unresolved-import]
        find_unreconstructed_markers,
        generate_blender_companion_script,
        save_rec3d_as_bvh,
    )

try:
    from .dialogsuser import ask_output_directory
except ImportError:
    from dialogsuser import ask_output_directory  # ty: ignore[unresolved-import]

DEFAULT_SMOOTH_HZ = 6.0
DEFAULT_FPS = 100.0
#: Output mesh format written by --export-mesh; "none" disables mesh export
#: even when a meshes/ source directory is found.
DEFAULT_EXPORT_MESH = "obj"
#: Minimum keypoints with finite 2D+3D needed before a frame can be placed
#: (3 unknowns for the linear translation solve; 6 keeps it well conditioned).
MIN_POINTS_FOR_PLACEMENT = 6
#: 0-based markers whose midpoint is the origin the placement rotates about.
#: Defaults to the MHR70 hips (p9/p10). This is NOT cosmetic -- see
#: ``_placement_origin`` for the measured reason it matters. These were 1-based
#: until 0.4.3, when every DLT/REC marker index in vaila was rebased to 0 to
#: match getpixelvideo.py's p0_x/p0_y columns.
DEFAULT_PLACEMENT_ORIGIN_MARKERS: tuple[int, ...] = (9, 10)


#: MHR70 markers used to estimate the subject's stature from the monocular shape.
EYE_MARKERS = (1, 2)
ANKLE_MARKERS = (13, 14)
#: (eye height - ankle height) / stature, Drillis & Contini / Winter proportions
#: (eye ~0.936 H, ankle joint ~0.039 H).
EYE_TO_ANKLE_FRACTION = 0.897
#: Sanity range for the body-size factor; outside it the stature input is almost
#: certainly a unit or marker mistake, so the factor is refused instead of applied.
MONO_SCALE_RANGE = (0.7, 1.4)


def estimate_mono_scale_from_height(cam_xyz: np.ndarray, subject_height_m: float) -> dict:
    """Body-size factor that makes the monocular stature equal ``subject_height_m``.

    SAM 3D Body returns a body of fixed proportions at its own scale; on the Andreas
    3-camera set it was 4.7 % smaller than the multi-camera REC3D (same factor on all
    three cameras), which shifts the placed body ~0.3-0.4 m along the optical axis at
    8-20 m. The stature of the shape is read from the eyes-to-ankles distance in the
    frames where the person is upright (that segment within ~25 deg of the camera's
    vertical), divided by 0.897 (anthropometric eye-to-ankle fraction). The accuracy of
    that stature is about +/-3 %, so prefer ``mono_scale`` when a reference exists.

    Returns a dict with ``scale``, ``mono_height_m`` and ``n_frames``; ``scale`` is None
    when too few upright frames are usable.
    """
    pts = np.asarray(cam_xyz, dtype=float)
    eye = np.nanmean(pts[:, list(EYE_MARKERS)], axis=1)
    ank = np.nanmean(pts[:, list(ANKLE_MARKERS)], axis=1)
    vec = eye - ank
    length = np.linalg.norm(vec, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        upright = np.abs(vec[:, 1]) / length > 0.9  # camera Y is vertical (OpenCV frame)
    ok = upright & np.isfinite(length) & (length > 0.2)
    if int(ok.sum()) < 10:
        return {"scale": None, "mono_height_m": None, "n_frames": int(ok.sum())}
    stature = float(np.percentile(length[ok], 75)) / EYE_TO_ANKLE_FRACTION
    return {
        "scale": float(subject_height_m) / stature,
        "mono_height_m": stature,
        "n_frames": int(ok.sum()),
    }


# --------------------------------------------------------------------------- #
# DLT camera
# --------------------------------------------------------------------------- #
@dataclass
class DltCamera:
    """A DLT3D camera decomposed into interpretable parts.

    Attributes:
        L: the 11 DLT coefficients.
        K: 3x3 intrinsics (focal in px, skew, principal point).
        R: 3x3 rotation WORLD -> CAMERA.
        C: camera centre in world coordinates (metres).
    """

    L: np.ndarray
    K: np.ndarray
    R: np.ndarray
    C: np.ndarray

    @property
    def focal_px(self) -> float:
        return float((self.K[0, 0] + self.K[1, 1]) / 2.0)

    @property
    def principal_point(self) -> tuple[float, float]:
        return float(self.K[0, 2]), float(self.K[1, 2])


def dlt_projection_matrix(L: np.ndarray) -> np.ndarray:
    """3x4 projection matrix from the 11 DLT coefficients.

    The homogeneous scale is fixed by the DLT convention P[2, 3] = 1.
    """
    L = np.asarray(L, dtype=np.float64).reshape(11)
    return np.array(
        [
            [L[0], L[1], L[2], L[3]],
            [L[4], L[5], L[6], L[7]],
            [L[8], L[9], L[10], 1.0],
        ],
        dtype=np.float64,
    )


def dlt_project(L: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    """Project world points (N, 3) to pixels (N, 2) through a DLT camera."""
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    hom = np.hstack([xyz, np.ones((len(xyz), 1))])
    uvw = hom @ dlt_projection_matrix(L).T
    with np.errstate(invalid="ignore", divide="ignore"):
        return uvw[:, :2] / uvw[:, 2:3]


def _rq3(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """RQ decomposition of a 3x3 matrix: M = upper-triangular @ orthonormal."""
    flip = np.flipud(np.eye(3))
    q, r = np.linalg.qr((flip @ M).T)
    upper = flip @ r.T @ flip
    ortho = flip @ q.T
    # K must have positive focal lengths; push the sign into the rotation.
    signs = np.diag(np.sign(np.diag(upper)))
    return upper @ signs, signs @ ortho


# A DLT3D solved from coplanar control points (every REF3D point at Z = 0,
# e.g. a floor/tatame target) leaves the Z column of P undetermined: the
# least-squares solve returns L3 = L7 = L11 = 0 and M = P[:, :3] is singular.
# Below this singular-value ratio the camera centre cannot be recovered.
PLANAR_DLT3D_RCOND = 1e-9


def dlt3d_is_planar(L: np.ndarray) -> bool:
    """True when the DLT3D came from coplanar (Z = 0) control points.

    Such a calibration is only a ground-plane homography: M = P[:, :3] is
    rank-deficient, so no camera centre/rotation can be decomposed from it.
    """
    s = np.linalg.svd(dlt_projection_matrix(L)[:, :3], compute_uv=False)
    return bool(s[0] == 0.0 or s[-1] / s[0] < PLANAR_DLT3D_RCOND)


def planar_homography_from_dlt3d(L: np.ndarray) -> np.ndarray:
    """World-plane (X, Y, Z=0) -> pixel homography H (3x3) of a planar DLT3D."""
    P = dlt_projection_matrix(L)
    return P[:, [0, 1, 3]].copy()


def decompose_dlt3d(L: np.ndarray) -> DltCamera:
    """Decompose DLT3D coefficients into intrinsics, rotation and centre.

    The DLT's implied camera frame is the OpenCV one (+x right, +y DOWN,
    +z forward) -- the same convention SAM 3D Body uses -- because the
    calibration's 2D points have v increasing downward from a top-left origin.
    Verified numerically on the real fixture: a control point 1.53 m higher in
    the world maps to a SMALLER camera Y, and every control point has positive
    camera Z. That is what makes camera -> world a plain rigid transform here,
    with no axis flip.
    """
    L = np.asarray(L, dtype=np.float64).reshape(11)
    if dlt3d_is_planar(L):
        raise ValueError(
            "DLT3D is planar (singular): every calibration control point has the same Z, "
            "so the camera centre cannot be recovered (L3 = L7 = L11 = 0). Add at least "
            "one control point off the plane (Z != 0) and recalibrate, or use the planar "
            "alignment (Monocular -> Planar world)."
        )
    P = dlt_projection_matrix(L)
    M = P[:, :3]
    K, R = _rq3(M)
    K = K / K[2, 2]
    if np.linalg.det(R) < 0:
        R = -R
    C = -np.linalg.solve(M, P[:, 3])
    return DltCamera(L=L, K=K, R=R, C=C)


def load_dlt3d_file(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a .dlt3d as (frame_values, coefficients (n_rows, 11))."""
    df = pd.read_csv(path)
    values = df.to_numpy(dtype=np.float64)
    if values.shape[1] < 12:
        raise ValueError(
            f"{path}: expected 12 columns (frame + 11 DLT coefficients), got {values.shape[1]}"
        )
    return values[:, 0], values[:, 1:12]


def validate_against_ref3d(
    camera: DltCamera, ref3d_path: str | Path, markers2d_path: str | Path | None = None
) -> dict:
    """Report how well this DLT reproduces its own control points.

    This never feeds the fit -- it is a health check on the calibration, so a
    bad camera is caught before its numbers are trusted.
    """
    ref = pd.read_csv(ref3d_path).to_numpy(dtype=np.float64)[0, 1:].reshape(-1, 3)
    report = {
        "n_control_points": int(len(ref)),
        "volume_min_m": ref.min(axis=0).tolist(),
        "volume_max_m": ref.max(axis=0).tolist(),
    }
    if markers2d_path is not None and Path(markers2d_path).is_file():
        meas = pd.read_csv(markers2d_path).to_numpy(dtype=np.float64)[0, 1:].reshape(-1, 2)
        if len(meas) == len(ref):
            err = np.linalg.norm(dlt_project(camera.L, ref) - meas, axis=1)
            report["calibration_reprojection_px_mean"] = float(err.mean())
            report["calibration_reprojection_px_max"] = float(err.max())
            report["calibration_reprojection_px_per_point"] = err.tolist()
    return report


# A physical pinhole camera has square pixels (fx ~= fy) and ~zero skew. The
# 11-parameter DLT does not enforce that, so a calibration built from wrong
# correspondences (points on a moving athlete, a ref3d that does not match
# where the points were clicked, collinear points) still "fits" by bending the
# intrinsics -- with exactly 6 control points it even reprojects 3 of them
# perfectly. Placing a body through such a camera is worse than not using the
# DLT at all, so these limits reject it up front.
MAX_CALIBRATION_REPROJECTION_PX = 10.0
MAX_FOCAL_ASPECT_DEVIATION = 0.25  # |fy/fx - 1|
MAX_SKEW_RATIO = 0.15  # |K[0,1]| / focal
MIN_REDUNDANT_CONTROL_POINTS = 7  # DLT3D has 11 unknowns; 6 points = no redundancy


def assess_dlt_camera(camera: DltCamera, validation: dict | None = None) -> tuple[list, list]:
    """Physical-plausibility check of a DLT camera and its calibration.

    Returns:
        (problems, warnings): problems make the placement untrustworthy;
        warnings are weaknesses that do not by themselves invalidate it.
    """
    validation = validation or {}
    problems: list[str] = []
    warnings: list[str] = []
    fx, fy, skew = float(camera.K[0, 0]), float(camera.K[1, 1]), float(camera.K[0, 1])
    aspect = fy / fx if fx > 0 else float("inf")
    if not np.isfinite(aspect) or abs(aspect - 1.0) > MAX_FOCAL_ASPECT_DEVIATION:
        problems.append(
            f"non-square pixels: fx {fx:.1f} px vs fy {fy:.1f} px (fy/fx {aspect:.2f}); "
            "a real camera gives ~1.0"
        )
    if abs(skew) / max(camera.focal_px, 1e-9) > MAX_SKEW_RATIO:
        problems.append(f"large skew {skew:.1f} px for a {camera.focal_px:.1f} px focal")
    mean_err = validation.get("calibration_reprojection_px_mean")
    if mean_err is not None and mean_err > MAX_CALIBRATION_REPROJECTION_PX:
        per_point = validation.get("calibration_reprojection_px_per_point") or []
        detail = ", ".join(f"p{i} {e:.1f}" for i, e in enumerate(per_point))
        problems.append(
            f"control points reproject with mean {mean_err:.1f} px "
            f"(limit {MAX_CALIBRATION_REPROJECTION_PX:.0f} px): {detail}"
        )
    n_points = validation.get("n_control_points")
    if n_points is not None and n_points < MIN_REDUNDANT_CONTROL_POINTS:
        warnings.append(
            f"only {n_points} control points: the 11-parameter DLT3D has no redundancy, so "
            "correspondence errors are absorbed into the camera instead of showing as residual. "
            f"Use >= {MIN_REDUNDANT_CONTROL_POINTS} (ideally 8-12) well-spread static points."
        )
    return problems, warnings


# --------------------------------------------------------------------------- #
# placement
# --------------------------------------------------------------------------- #
def solve_placement_translation(
    L: np.ndarray, shape_world: np.ndarray, uv: np.ndarray
) -> np.ndarray | None:
    """Closed-form translation placing an already-oriented body onto its rays.

    The DLT projection equations are linear in the world point, so with the
    body's shape fixed each keypoint contributes two linear equations in the
    three unknowns of T; all keypoints are solved together by least squares.

    Args:
        L: the 11 DLT coefficients.
        shape_world: (N, 3) body shape, already rotated into world axes and
            centred near the origin.
        uv: (N, 2) observed pixels for the same markers, NaN where missing.

    Returns:
        (3,) translation, or None when too few keypoints are usable.
    """
    L = np.asarray(L, dtype=np.float64).reshape(11)
    rows: list[np.ndarray] = []
    rhs: list[float] = []
    for i in range(len(shape_world)):
        u, v = uv[i]
        if not (np.isfinite(u) and np.isfinite(v) and np.isfinite(shape_world[i]).all()):
            continue
        r_u = np.array([L[0] - u * L[8], L[1] - u * L[9], L[2] - u * L[10]])
        r_v = np.array([L[4] - v * L[8], L[5] - v * L[9], L[6] - v * L[10]])
        rows.append(r_u)
        rhs.append(u - L[3] - r_u @ shape_world[i])
        rows.append(r_v)
        rhs.append(v - L[7] - r_v @ shape_world[i])
    if len(rows) < 2 * MIN_POINTS_FOR_PLACEMENT:
        return None
    solution, *_ = np.linalg.lstsq(np.asarray(rows), np.asarray(rhs), rcond=None)
    return solution


def refine_placement(
    L: np.ndarray,
    shape_world: np.ndarray,
    translation0: np.ndarray,
    uv: np.ndarray,
    rotvec0: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Refine the 6-DOF placement against the DLT reprojection residual.

    Scale is intentionally absent: from a single view, depth and size are
    degenerate (a bigger body further away reprojects identically), so a free
    scale would be unidentifiable and would quietly absorb real depth.

    Returns:
        (rotvec, translation), or None when too few keypoints are usable.
    """
    ok = np.isfinite(uv).all(axis=1) & np.isfinite(shape_world).all(axis=1)
    if int(ok.sum()) < MIN_POINTS_FOR_PLACEMENT:
        return None
    shape_ok, uv_ok = shape_world[ok], uv[ok]

    def residual(params: np.ndarray) -> np.ndarray:
        rot = Rotation.from_rotvec(params[:3]).as_matrix()
        return (dlt_project(L, (shape_ok @ rot.T) + params[3:6]) - uv_ok).ravel()

    start = np.concatenate(
        [np.zeros(3) if rotvec0 is None else np.asarray(rotvec0, dtype=np.float64), translation0]
    )
    out = least_squares(residual, start, method="lm", max_nfev=300)
    return out.x[:3], out.x[3:6]


def _placement_origin(
    points_cam: np.ndarray, finite: np.ndarray, origin_markers: tuple[int, ...] | None
) -> np.ndarray:
    """Point the placement rotation acts about, in the camera frame.

    The raw fit does not care where the shape is centred -- (R, T) simply
    absorbs the offset, and the fitted world points come out identical either
    way (measured: 1.01 px reprojection with either choice). SMOOTHING does
    care: ``T`` is the world position of whatever the shape origin is, so the
    filter has to track that point. Centre on something fast and the filter
    smears it.

    Measured on the fixture: the plain centroid of MHR70 sits near the HANDS
    (42 of its 70 markers are finger joints), and moves at p95 13.6 m/s; using
    it made 6 Hz smoothing produce 1.88 px mean / 24.06 px max reprojection and
    left a 26.3 m/s pelvis-speed spike -- i.e. the smoothing barely helped.
    Centring on the hip midpoint instead (origin moving at p95 5.6 m/s) gave
    1.18 px mean / 3.45 px max and a plausible 7.75 m/s peak.

    When only some of the requested markers are present in a frame their
    midpoint still uses the survivors (one hip is still a stable landmark, and
    far better than the hand-heavy centroid); the centroid is used only when
    none of them are available or the indices are out of range.
    """
    if origin_markers:
        idx = [m for m in origin_markers if 0 <= m < len(points_cam)]
        if idx:
            # An all-NaN slice here is the expected "fall back" path, not an
            # error, so its RuntimeWarning is suppressed deliberately.
            with np.errstate(invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                origin = np.nanmean(points_cam[idx], axis=0)
            if np.isfinite(origin).all():
                return origin
    return np.nanmean(points_cam[finite], axis=0)


def smooth_placement(
    rotvecs: np.ndarray, translations: np.ndarray, cutoff_hz: float, fps: float, order: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-lag Butterworth low-pass on the 6-DOF placement only.

    Filtering the PLACEMENT rather than the marker trajectories keeps the body
    exactly rigid within each frame, so no filter can distort a limb length,
    and articulated motion is left untouched.

    Rotations are filtered as quaternions with the hemisphere made continuous
    first (q and -q are the same rotation, so an unaligned sign flip would be
    read as a 360 deg swing and smeared across neighbouring frames).
    """
    n = len(translations)
    nyquist = fps / 2.0
    if n <= 3 * (order + 1) or not (0 < cutoff_hz < nyquist):
        return rotvecs, translations
    b, a = butter(order, cutoff_hz / nyquist, btype="low")
    translations_s = filtfilt(b, a, translations, axis=0)

    quats = Rotation.from_rotvec(rotvecs).as_quat()
    for i in range(1, len(quats)):
        if float(np.dot(quats[i], quats[i - 1])) < 0.0:
            quats[i] = -quats[i]
    quats_s = filtfilt(b, a, quats, axis=0)
    norms = np.linalg.norm(quats_s, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return Rotation.from_quat(quats_s / norms).as_rotvec(), translations_s


# --------------------------------------------------------------------------- #
# I/O helpers
# --------------------------------------------------------------------------- #
def load_wide_positional(path: str | Path, per_marker: int) -> tuple[np.ndarray, np.ndarray]:
    """Read a wide CSV by column ORDER, never by header text.

    Column 0 is the frame identifier; every following group of ``per_marker``
    columns is one marker. Matches the header-independence convention the rest
    of the DLT/REC family already follows, so SAM3/YOLO/MediaPipe-labelled
    files work without renaming.
    """
    df = pd.read_csv(path)
    values = df.to_numpy(dtype=np.float64)
    n_coord_cols = values.shape[1] - 1
    if n_coord_cols <= 0 or n_coord_cols % per_marker != 0:
        raise ValueError(
            f"{path}: expected 1 + N*{per_marker} columns, got {values.shape[1]} "
            f"({n_coord_cols} coordinate columns is not a multiple of {per_marker})"
        )
    return values[:, 0], values[:, 1:].reshape(len(values), -1, per_marker)


def load_pixels_from_long_csv(path: str | Path, person_id: int | None = None) -> dict:
    """Fallback 2D source: the long ``*_sam3dinov3_keypoints2d.csv`` table."""
    df = pd.read_csv(path)
    if person_id is not None and "person_id" in df.columns:
        df = df[df["person_id"] == person_id]
    out: dict[int, np.ndarray] = {}
    for frame, group in df.groupby("frame"):
        ordered = group.sort_values("kpt_idx")
        out[int(str(frame))] = ordered[["x_px", "y_px"]].to_numpy(dtype=np.float64)
    return out


def _find_sibling(directory: Path, pattern: str) -> Path | None:
    matches = sorted(directory.glob(pattern))
    return matches[0] if matches else None


# --------------------------------------------------------------------------- #
# mesh export
# --------------------------------------------------------------------------- #
def load_mesh_frame_camera(npz_path: str | Path) -> np.ndarray | None:
    """One frame's mesh vertices in the CAMERA frame (root-relative + cam_t).

    Same convention ``--mono3d`` already uses for the 70 keypoints (see the
    module docstring: "camera-frame is + pred_cam_t"), so the identical
    placement transform solved for the keypoints applies to these vertices
    unchanged. Written by ``sam3dinov3.py --save-mesh`` and filtered to one
    person by ``sam3dinov3_visualize.py`` into ``meshes/frame_NNNNNN.npz``
    (keys: ``vertices`` (1, V, 3), ``cam_t`` (1, 3), ``obj_ids`` (1,)).

    Returns:
        (V, 3) vertices, or None when the frame has no person recorded.
    """
    with np.load(npz_path) as data:
        obj_ids = np.asarray(data["obj_ids"])
        if obj_ids.size == 0:
            return None
        vertices = np.asarray(data["vertices"][0], dtype=np.float64)
        cam_t = np.asarray(data["cam_t"][0], dtype=np.float64)
    return vertices + cam_t


def export_aligned_mesh_sequence(
    mesh_source_dir: str | Path,
    export_fmt: str,
    origins: np.ndarray,
    rotmats: np.ndarray,
    translations: np.ndarray,
    camera_R: np.ndarray,
    frames: list[int],
    output_dir: str | Path,
    mesh_scale: float = 1.0,
) -> dict | None:
    """Place this run's per-frame mesh in the same world frame as the skeleton.

    Reuses, per frame, the exact ``(origin, R, T)`` already solved by
    ``align_monocular_to_world`` from the 2D reprojection -- the mesh lives
    in the identical monocular camera space as the keypoints that placed it,
    so no separate alignment fit is needed (contrast with
    ``rec3d_one_dlt3d.py``'s multi-camera Umeyama mesh fit, which reconciles
    independently-estimated monocular spaces from different cameras).

    Args:
        origins: (n_frames, 3) camera-frame placement-rotation origin, one
            per entry of ``frames`` (see ``_placement_origin``).
        rotmats: (n_frames, 3, 3) final (post-smoothing, if any) world
            rotation matrices, one per entry of ``frames``.
        translations: (n_frames, 3) final world translations.
        camera_R: (3, 3) the DLT camera's world -> camera rotation (so
            ``camera_R`` maps camera-frame vectors to world axes, matching
            ``shape_world = (points_cam - origin) @ camera_R`` above).
        frames: frame numbers, same order as origins/rotmats/translations.

    Returns:
        Summary dict (written, missing, output_mesh_dir), or None when no
        usable ``meshes/`` + ``mesh_faces.npy`` source could be found, or
        ``export_fmt == "none"``.
    """
    if export_fmt == "none":
        return None
    if export_fmt not in ("obj", "ply"):
        raise ValueError(f"export_fmt must be 'none', 'obj' or 'ply', got {export_fmt!r}")

    mesh_source_dir = Path(mesh_source_dir)
    mesh_frames_dir = mesh_source_dir / "meshes"
    mesh_faces_path = mesh_source_dir / "mesh_faces.npy"
    if not mesh_frames_dir.is_dir() or not mesh_faces_path.is_file():
        print(
            f"[yellow]No meshes/ + mesh_faces.npy in {mesh_source_dir}; skipping mesh export "
            f"(needs --save-mesh in the sam3dinov3.py run that produced this ID).[/yellow]"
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
        shape_world = (mesh_cam * mesh_scale - origins[i]) @ camera_R
        mesh_world = shape_world @ rotmats[i].T + translations[i]
        writer(out_dir / f"frame_{int(frame):06d}.{export_fmt}", mesh_world, faces)
        written += 1

    _write_mesh_import_readme(out_dir, export_fmt, written)
    print(
        f"Mesh sequence written: {out_dir} ({written} frame(s)"
        + (f", {missing} missing)" if missing else ")")
    )
    return {"written": written, "missing": missing, "output_mesh_dir": str(out_dir)}


def _write_mesh_import_readme(mesh_dir: Path, export_fmt: str, n_frames: int) -> None:
    """State the axis settings a manual Blender import needs, next to the files.

    Mesh vertices are written RAW (x, y, z) -- the same convention as the
    reconstruction CSV, and (once Blender's BVH importer applies its own
    default axis conversion) the same one the skeleton ends up in too. This
    is what a mesh-sequence add-on with no axis controls at all (Stop Motion
    OBJ / OBJSequence -- confirmed by reading its source: it assigns
    "v x y z" straight to Blender's mesh, no conversion) needs to line up
    with the BVH out of the box. Blender's own native File > Import >
    Wavefront (.obj) dialog DOES apply a conversion by default, so it needs
    an override to cancel it out. Matches rec3d_one_dlt3d.py's mesh
    convention (see that module for the measurements behind this choice).
    """
    mesh_dir.joinpath("README_mesh_import.txt").write_text(
        "vaila monocular_dlt_align -- aligned mesh sequence\n"
        "===================================================\n\n"
        f"{n_frames} frame(s), format .{export_fmt}, written in the RAW (x, y, z)\n"
        "DLT/world frame -- the same convention as the reconstruction CSV.\n"
        "Frame N of this sequence is frame N of the .c3d / .bvh in the parent folder.\n\n"
        "PREFERRED: run the *_blender_skeleton_viz.py script in the parent folder.\n"
        "It imports the BVH and this sequence and sets the scene rate and frame\n"
        "range -- none of which a manual import does.\n\n"
        "A mesh-sequence add-on with no axis settings (e.g. Stop Motion OBJ /\n"
        "OBJSequence) works with these files out of the box -- no configuration\n"
        "needed, because they never apply any axis conversion of their own.\n\n"
        "If you import these files with Blender's OWN File > Import > Wavefront\n"
        "(.obj) dialog instead, its defaults DO apply a conversion and will move\n"
        "the mesh away from the skeleton -- override the axis settings to:\n"
        "    Forward Y, Up Z  (override the dialog's defaults)\n",
        encoding="utf-8",
    )


# --------------------------------------------------------------------------- #
# main pipeline
# --------------------------------------------------------------------------- #
def align_monocular_to_world(
    mono3d_path,
    dlt3d_path,
    output_directory,
    pixels_path=None,
    ref3d_path=None,
    point_rate=DEFAULT_FPS,
    smooth_hz=DEFAULT_SMOOTH_HZ,
    refine=True,
    origin_markers=DEFAULT_PLACEMENT_ORIGIN_MARKERS,
    skeleton_json_path=None,
    mesh_source_dir=None,
    export_mesh=DEFAULT_EXPORT_MESH,
    gui=False,
    allow_bad_calibration=False,
    mono_scale=None,
    subject_height_m=None,
):
    """Align a monocular camera-frame reconstruction into the DLT lab frame.

    ``mono_scale`` multiplies the whole camera-frame body (keypoints and mesh) before the
    per-frame placement; ``subject_height_m`` derives it from the subject's stature
    (:func:`estimate_mono_scale_from_height`) when ``mono_scale`` is not given. Both
    None keep the network's native size. The factor used is stored in the report.

    Returns:
        (output_dir, file_base) on success, or None on failure.
    """
    mono3d_path = Path(mono3d_path).expanduser().resolve()
    dlt3d_path = Path(dlt3d_path).expanduser().resolve()
    run_dir = mono3d_path.parent

    print(f"Running script: {Path(__file__).name}")
    print(f"Monocular 3D (camera frame): {mono3d_path}")
    print(f"DLT3D calibration          : {dlt3d_path}")

    frames_3d, cam_xyz = load_wide_positional(mono3d_path, 3)
    n_markers = cam_xyz.shape[1]
    print(f"Loaded {len(frames_3d)} frames x {n_markers} markers (camera frame, metres)")

    # --- 2D pixels ---------------------------------------------------------
    if pixels_path is None:
        auto = _find_sibling(run_dir, "*_markers.csv")
        if auto is not None:
            pixels_path = auto
            print(f"Pixels auto-detected: {auto.name}")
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
                "No 2D pixel source found. Pass --pixels with the same person's "
                "*_markers.csv (the placement is solved from the 2D observations, "
                "so it cannot run without them).",
                gui,
            )
        print(f"Pixels from long table: {long_csv.name}")
        pixels_by_frame = load_pixels_from_long_csv(long_csv)

    # --- calibration -------------------------------------------------------
    dlt_frames, dlt_coeffs = load_dlt3d_file(dlt3d_path)
    if any(dlt3d_is_planar(L) for L in dlt_coeffs):
        return _align_planar_dlt3d(
            mono3d_path,
            frames_3d,
            dlt_frames,
            dlt_coeffs,
            output_directory,
            pixels_path=pixels_path,
            ref3d_path=ref3d_path,
            point_rate=point_rate,
            smooth_hz=smooth_hz,
            origin_markers=origin_markers,
            skeleton_json_path=skeleton_json_path,
            mesh_source_dir=mesh_source_dir,
            export_mesh=export_mesh,
            gui=gui,
        )
    fixed_camera = len(dlt_coeffs) == 1
    camera = decompose_dlt3d(dlt_coeffs[0])

    scale_value, scale_source = 1.0, "native"
    if mono_scale is not None:
        scale_value, scale_source = float(mono_scale), "mono_scale"
    elif subject_height_m is not None:
        est = estimate_mono_scale_from_height(cam_xyz, float(subject_height_m))
        if est["scale"] is None:
            print(
                "[yellow]Subject height ignored: fewer than 10 upright frames to measure "
                "the monocular stature; native size kept.[/yellow]"
            )
        else:
            scale_value, scale_source = est["scale"], f"subject_height_m={subject_height_m:g}"
            print(
                f"Monocular stature {est['mono_height_m']:.3f} m -> subject {subject_height_m:g} m"
                f" (body-size factor {scale_value:.3f}, {est['n_frames']} upright frames)"
            )
    if not (MONO_SCALE_RANGE[0] <= scale_value <= MONO_SCALE_RANGE[1]):
        return _fail(
            f"Body-size factor {scale_value:.3f} is outside {MONO_SCALE_RANGE}; check "
            "--mono-scale / --subject-height-m (metres).",
            gui,
        )
    if scale_value != 1.0:
        cam_xyz = cam_xyz * scale_value
        print(
            f"Body-size factor applied to the monocular shape: x{scale_value:.4f} ({scale_source})"
        )
    print(
        f"DLT camera: focal {camera.focal_px:.1f} px, principal point "
        f"({camera.principal_point[0]:.1f}, {camera.principal_point[1]:.1f}), "
        f"centre {np.array2string(camera.C, precision=3)} m"
    )
    validation: dict = {}
    if ref3d_path is not None:
        markers_1line = _find_sibling(dlt3d_path.parent, dlt3d_path.stem + ".csv")
        validation = validate_against_ref3d(camera, ref3d_path, markers_1line)
        if "calibration_reprojection_px_mean" in validation:
            print(
                f"Calibration check: {validation['n_control_points']} control points, "
                f"reprojection mean {validation['calibration_reprojection_px_mean']:.2f} px, "
                f"max {validation['calibration_reprojection_px_max']:.2f} px"
            )
        print(
            f"Calibrated volume (m): "
            f"X {validation['volume_min_m'][0]:.2f}..{validation['volume_max_m'][0]:.2f}  "
            f"Y {validation['volume_min_m'][1]:.2f}..{validation['volume_max_m'][1]:.2f}  "
            f"Z {validation['volume_min_m'][2]:.2f}..{validation['volume_max_m'][2]:.2f}"
        )

    problems, warnings = assess_dlt_camera(camera, validation)
    for warning in warnings:
        print(f"Calibration warning: {warning}")
    if problems and fixed_camera:
        message = (
            "The DLT3D calibration is not a physical camera, so placing the body through it "
            "would be worse than the monocular result alone:\n  - "
            + "\n  - ".join(problems)
            + "\nFix the calibration: every .ref3d point must be the SAME static landmark "
            "that was clicked in the 2D markers file (not a point on the athlete), with its "
            "true coordinates, non-coplanar and well spread; then rebuild the .dlt3d. "
            "Pass --allow-bad-calibration to run anyway."
        )
        if not allow_bad_calibration:
            return _fail(message, gui)
        print(f"[yellow]Warning (--allow-bad-calibration): {message}[/yellow]")
    validation["mono_scale"] = scale_value
    validation["mono_scale_source"] = scale_source
    validation["camera_problems"] = problems
    validation["camera_warnings"] = warnings

    dlt_by_frame = {int(round(f)): dlt_coeffs[i] for i, f in enumerate(dlt_frames)}
    if len(dlt_by_frame) < len(dlt_frames):
        print("[yellow]Duplicate frame numbers in the .dlt3d: the last row of each wins.[/yellow]")

    # Moving camera (one DLT row per frame): the camera->world rotation must come from
    # each frame's own DLT, and a non-physical row only drops that frame.
    camera_by_frame: dict[int, DltCamera | None] = {}
    if not fixed_camera:
        n_bad_rows = 0
        for f_value, L_row in zip(dlt_frames, dlt_coeffs, strict=True):
            cam_row = None
            try:
                if not dlt3d_is_planar(L_row):
                    cam_row = decompose_dlt3d(L_row)
                    row_problems, _ = assess_dlt_camera(cam_row)
                    if row_problems:
                        cam_row = None
            except (ValueError, np.linalg.LinAlgError):
                cam_row = None
            if cam_row is None:
                n_bad_rows += 1
            camera_by_frame[int(round(f_value))] = cam_row
        validation["camera_mode"] = "moving"
        validation["n_dlt_rows"] = int(len(dlt_coeffs))
        validation["n_dlt_rows_rejected"] = n_bad_rows
        print(
            f"Moving camera: {len(dlt_coeffs)} DLT rows, {n_bad_rows} not a physical camera "
            "(those frames are skipped). The ref3d/volume check below uses frame 0 only."
        )
    else:
        validation["camera_mode"] = "fixed"

    # --- per-frame placement ----------------------------------------------
    print("-" * 80)
    print("Solving placement (translation closed form, then 6-DOF refinement)...")
    solved_frames: list[int] = []
    shapes: list[np.ndarray] = []
    rotvecs: list[np.ndarray] = []
    translations: list[np.ndarray] = []
    per_frame_L: list[np.ndarray] = []
    origins: list[np.ndarray] = []
    skipped: dict[str, int] = {}
    rotvec_prev: np.ndarray | None = None

    for row_idx, frame_value in enumerate(frames_3d):
        frame = int(frame_value)
        uv = pixels_by_frame.get(frame)
        if uv is None:
            skipped["no_pixels"] = skipped.get("no_pixels", 0) + 1
            continue
        L = dlt_coeffs[0] if fixed_camera else dlt_by_frame.get(frame)
        if L is None:
            skipped["no_dlt_for_frame"] = skipped.get("no_dlt_for_frame", 0) + 1
            continue

        frame_camera = camera if fixed_camera else camera_by_frame.get(frame)
        if frame_camera is None:
            skipped["bad_camera"] = skipped.get("bad_camera", 0) + 1
            continue

        points_cam = cam_xyz[row_idx]
        finite = np.isfinite(points_cam).all(axis=1)
        if int(finite.sum()) < MIN_POINTS_FOR_PLACEMENT:
            skipped["too_few_3d"] = skipped.get("too_few_3d", 0) + 1
            continue
        # The rotation origin is irrelevant to the raw fit but decides how
        # well the placement can be smoothed -- see _placement_origin.
        origin = _placement_origin(points_cam, finite, origin_markers)
        shape_world = (points_cam - origin) @ frame_camera.R

        translation = solve_placement_translation(L, shape_world, uv)
        if translation is None:
            skipped["too_few_pixels"] = skipped.get("too_few_pixels", 0) + 1
            continue
        rotvec = np.zeros(3)
        if refine:
            refined = refine_placement(L, shape_world, translation, uv, rotvec_prev)
            if refined is not None:
                rotvec, translation = refined
                rotvec_prev = rotvec

        solved_frames.append(frame)
        shapes.append(shape_world)
        rotvecs.append(rotvec)
        translations.append(translation)
        per_frame_L.append(L)
        origins.append(origin)

    if not solved_frames:
        return _fail(f"No frame could be placed (reasons: {skipped})", gui)
    if not fixed_camera and len(solved_frames) < 0.5 * len(frames_3d):
        print(
            f"[yellow]Warning: only {len(solved_frames)}/{len(frames_3d)} frames could be placed "
            f"with the moving-camera DLT3D (skipped: {skipped}). Check the per-frame calibration."
            "[/yellow]"
        )

    rotvecs_arr = np.stack(rotvecs)
    translations_arr = np.stack(translations)
    raw_world = _build_world(shapes, rotvecs_arr, translations_arr)

    # --- smoothing ---------------------------------------------------------
    smoothed = False
    if smooth_hz and smooth_hz > 0:
        rotvecs_s, translations_s = smooth_placement(
            rotvecs_arr, translations_arr, float(smooth_hz), float(point_rate)
        )
        smoothed = not (
            np.array_equal(rotvecs_s, rotvecs_arr)
            and np.array_equal(translations_s, translations_arr)
        )
        if smoothed:
            world = _build_world(shapes, rotvecs_s, translations_s)
            rotvecs_arr, translations_arr = rotvecs_s, translations_s
        else:
            world = raw_world
            print("[yellow]Smoothing skipped: too few frames or cutoff >= Nyquist.[/yellow]")
    else:
        world = raw_world

    # --- report ------------------------------------------------------------
    stats = _placement_report(
        per_frame_L, world, raw_world, pixels_by_frame, solved_frames, float(point_rate), validation
    )
    print("-" * 80)
    print("=== Alignment Complete ===")
    print(
        f"Frames placed: {len(solved_frames)}/{len(frames_3d)}"
        + (f"  skipped: {skipped}" if skipped else "")
    )
    print(
        f"Reprojection (px): mean={stats['reprojection_px_mean']:.2f} "
        f"p95={stats['reprojection_px_p95']:.2f} max={stats['reprojection_px_max']:.2f}"
    )
    print(
        f"Lowest foot above floor (m): mean={stats['floor_contact_m_mean']:+.3f} "
        f"(independent check -- the fit never uses the floor)"
    )
    if "inside_volume_fraction" in stats:
        print(f"Markers inside calibrated volume: {stats['inside_volume_fraction'] * 100:.1f}%")
    print(
        f"Horizontal speed (m/s): median={stats['speed_median']:.2f} "
        f"p95={stats['speed_p95']:.2f} max={stats['speed_max']:.2f}"
        + (f"  [placement smoothed at {smooth_hz:g} Hz]" if smoothed else "  [raw placement]")
    )

    # --- write outputs -----------------------------------------------------
    return _write_outputs(
        world,
        solved_frames,
        rotvecs_arr,
        translations_arr,
        per_frame_L,
        pixels_by_frame,
        output_directory,
        point_rate=float(point_rate),
        smooth_hz=float(smooth_hz) if smoothed else 0.0,
        camera=camera,
        validation=validation,
        stats=stats,
        mono3d_path=mono3d_path,
        dlt3d_path=dlt3d_path,
        skeleton_json_path=skeleton_json_path,
        origins=np.stack(origins),
        mesh_source_dir=Path(mesh_source_dir).expanduser().resolve()
        if mesh_source_dir
        else run_dir,
        export_mesh=export_mesh,
        gui=gui,
        mono_scale=scale_value,
    )


def _align_planar_dlt3d(
    mono3d_path: Path,
    frames_3d: np.ndarray,
    dlt_frames: np.ndarray,
    dlt_coeffs: np.ndarray,
    output_directory,
    *,
    pixels_path,
    ref3d_path,
    point_rate,
    smooth_hz,
    origin_markers,
    skeleton_json_path,
    mesh_source_dir,
    export_mesh,
    gui,
):
    """Route a coplanar (Z = 0) DLT3D to the ground-plane alignment.

    A planar DLT3D cannot be decomposed into a camera, but it is exactly the
    floor homography ``monocular_planar_align`` consumes. Its H is written to
    ``<output>/planar_dlt3d_homographies.npz`` (one H per frame) and the
    planar pipeline places the body on the calibrated floor instead.
    """
    if not all(dlt3d_is_planar(L) for L in dlt_coeffs):
        return _fail(
            "The .dlt3d mixes planar (coplanar Z = 0) and volumetric rows; recalibrate "
            "every frame with the same control points.",
            gui,
        )
    try:
        from .monocular_planar_align import align_monocular_to_planar_world
    except ImportError:
        from monocular_planar_align import (  # ty: ignore[unresolved-import]
            align_monocular_to_planar_world,
        )

    print(
        "[yellow]DLT3D is planar: all control points share Z = 0, so no camera centre "
        "can be decomposed (L3 = L7 = L11 = 0). Using it as a floor homography and "
        "switching to the planar (ground-plane) alignment.[/yellow]"
    )
    if len(dlt_coeffs) == 1:
        frame_ids = np.asarray(frames_3d, dtype=np.int64)
        h_stack = np.repeat(planar_homography_from_dlt3d(dlt_coeffs[0])[None], len(frame_ids), 0)
    else:
        frame_ids = np.asarray(dlt_frames, dtype=np.int64)
        h_stack = np.stack([planar_homography_from_dlt3d(L) for L in dlt_coeffs])
    out_dir = Path(output_directory).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "planar_dlt3d_homographies.npz"
    np.savez_compressed(npz_path, frame_ids=frame_ids, H=h_stack, H_inv=np.linalg.inv(h_stack))
    print(f"Planar homographies        : {npz_path}")
    return align_monocular_to_planar_world(
        mono3d_path,
        npz_path,
        out_dir,
        pixels_path=pixels_path,
        ref3d_path=ref3d_path,
        point_rate=point_rate,
        smooth_hz=smooth_hz,
        origin_markers=origin_markers,
        skeleton_json_path=skeleton_json_path,
        mesh_source_dir=mesh_source_dir,
        export_mesh=export_mesh,
        gui=gui,
    )


def _fail(message: str, gui: bool):
    print(f"[red]Error: {message}[/red]")
    if gui:
        try:
            from tkinter import messagebox

            messagebox.showerror("Monocular DLT alignment", message)
        except Exception:  # noqa: BLE001 - a missing display must not mask the error
            pass
    return None


def _build_world(shapes, rotvecs, translations) -> np.ndarray:
    return np.stack(
        [
            shapes[i] @ Rotation.from_rotvec(rotvecs[i]).as_matrix().T + translations[i]
            for i in range(len(shapes))
        ]
    )


def _placement_report(per_frame_L, world, raw_world, pixels_by_frame, frames, fps, validation):
    """Diagnostics, including checks the fit itself never used."""
    reproj = []
    for i, frame in enumerate(frames):
        uv = pixels_by_frame[frame]
        err = np.linalg.norm(dlt_project(per_frame_L[i], world[i]) - uv, axis=1)
        err = err[np.isfinite(err)]
        reproj.append(float(err.mean()) if err.size else np.nan)
    reproj = np.asarray(reproj)
    finite_reproj = reproj[np.isfinite(reproj)]

    stats = {
        "frames_placed": len(frames),
        "reprojection_px_mean": float(finite_reproj.mean()) if finite_reproj.size else float("nan"),
        "reprojection_px_p95": float(np.percentile(finite_reproj, 95))
        if finite_reproj.size
        else float("nan"),
        "reprojection_px_max": float(finite_reproj.max()) if finite_reproj.size else float("nan"),
        "per_frame_reprojection_px": reproj,
    }

    # Floor contact: the lowest marker of the lower body. Uses only markers
    # that exist in every supported layout (feet are the last body markers
    # before the hands in MHR70), falling back to the global minimum.
    n_markers = world.shape[1]
    foot_idx = [i for i in (13, 14, 15, 16, 17, 18, 19, 20) if i < n_markers]
    lowest = (
        np.nanmin(world[:, foot_idx, 2], axis=1) if foot_idx else np.nanmin(world[:, :, 2], axis=1)
    )
    stats["floor_contact_m_mean"] = float(np.nanmean(lowest))
    stats["floor_contact_m_p5"] = float(np.nanpercentile(lowest, 5))
    stats["floor_contact_m_p95"] = float(np.nanpercentile(lowest, 95))

    if validation.get("volume_min_m") is not None:
        lo = np.asarray(validation["volume_min_m"]) - np.array([3.0, 3.0, 0.5])
        hi = np.asarray(validation["volume_max_m"]) + np.array([3.0, 3.0, 1.4])
        inside = ((world > lo) & (world < hi)).all(axis=2)
        stats["inside_volume_fraction"] = float(np.nanmean(inside))

    hip_idx = [i for i in (9, 10) if i < n_markers]
    pelvis = np.nanmean(world[:, hip_idx, :], axis=1) if hip_idx else np.nanmean(world, axis=1)
    step = np.diff(pelvis, axis=0)
    speed = np.linalg.norm(step[:, :2], axis=1) * fps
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


def write_calibration_report(
    new_dir,
    file_base,
    *,
    mono3d_path,
    calib_path,
    point_rate,
    smooth_hz,
    stats,
    validation,
    mode,
):
    """Write ``calibration_report.json`` (scalar stats only) next to the outputs.

    Shared by the DLT3D and planar aligners so ``sam3dinov3_calib`` reads one format.
    """
    import json

    def _plain(value):
        if isinstance(value, np.ndarray):
            return None
        if isinstance(value, np.floating | np.integer):
            return value.item()
        if isinstance(value, dict):
            return {k: v for k, v in ((k, _plain(v)) for k, v in value.items()) if v is not None}
        if isinstance(value, list | tuple):
            return [_plain(v) for v in value]
        return value

    try:
        (Path(new_dir) / "calibration_report.json").write_text(
            json.dumps(
                {
                    "mode": mode,
                    "file_base": file_base,
                    "mono3d": str(mono3d_path),
                    "calibration": str(calib_path),
                    "point_rate": point_rate,
                    "smooth_hz": smooth_hz,
                    "stats": _plain(stats),
                    "validation": _plain(validation or {}),
                },
                indent=2,
                default=str,
            )
            + "\n",
            encoding="utf-8",
        )
    except (OSError, TypeError, ValueError) as exc:
        print(f"Warning: could not write calibration_report.json: {exc}")


def _write_outputs(
    world,
    frames,
    rotvecs,
    translations,
    per_frame_L,
    pixels_by_frame,
    output_directory,
    *,
    point_rate,
    smooth_hz,
    camera,
    validation,
    stats,
    mono3d_path,
    dlt3d_path,
    skeleton_json_path,
    origins,
    mesh_source_dir,
    export_mesh,
    gui,
    mono_scale=1.0,
):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_dir = Path(output_directory).expanduser().resolve() / f"vaila_mono_dlt_{timestamp}"
    new_dir.mkdir(parents=True, exist_ok=True)
    file_base = f"mono_dlt_{timestamp}"

    n_markers = world.shape[1]
    # Marker m occupies world[:, m, :] and is labelled p{m}: 0-based, the same
    # convention rec3d.py / rec3d_one_dlt3d.py write and getpixelvideo.py reads,
    # so a column name and an array index are the same integer everywhere.
    header = ["frame"]
    for m in range(n_markers):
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

    # C3D (metres and millimetres) via the shared exporter.
    try:
        import vaila.readcsv_export as readcsv_export
    except ImportError:  # standalone execution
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
        except Exception as exc:  # noqa: BLE001 - a C3D failure must not lose the CSV
            print(f"[yellow]C3D ({suffix}) export failed: {exc}[/yellow]")

    save_rec3d_as_bvh(rec3d_df, str(new_dir), file_base, point_rate, gui=gui, swap_yz=True)

    # Optional per-frame mesh, placed with the exact same transform as the
    # skeleton above (see export_aligned_mesh_sequence).
    mesh_summary = export_aligned_mesh_sequence(
        mesh_source_dir,
        export_mesh,
        origins,
        Rotation.from_rotvec(rotvecs).as_matrix(),
        translations,
        camera.R,
        frames,
        new_dir,
        mesh_scale=mono_scale,
    )

    # Per-frame alignment report.
    report_df = pd.DataFrame(
        {
            "frame": frames,
            "reprojection_px": stats["per_frame_reprojection_px"],
            "rotvec_x": rotvecs[:, 0],
            "rotvec_y": rotvecs[:, 1],
            "rotvec_z": rotvecs[:, 2],
            "translation_x_m": translations[:, 0],
            "translation_y_m": translations[:, 1],
            "translation_z_m": translations[:, 2],
            "n_pixels_used": [
                int(np.isfinite(pixels_by_frame[f]).all(axis=1).sum()) for f in frames
            ],
        }
    )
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

    calib = ""
    if "calibration_reprojection_px_mean" in validation:
        calib = (
            f"calibration control points : {validation['n_control_points']}, reprojection "
            f"mean {validation['calibration_reprojection_px_mean']:.2f} px / "
            f"max {validation['calibration_reprojection_px_max']:.2f} px\n"
        )
    for problem in validation.get("camera_problems", []):
        calib += f"CALIBRATION PROBLEM (result unreliable): {problem}\n"
    for warning in validation.get("camera_warnings", []):
        calib += f"calibration warning: {warning}\n"
    (new_dir / "README_monocular_dlt_align.txt").write_text(
        "vaila monocular -> DLT world alignment\n"
        "======================================\n\n"
        f"monocular source (camera frame): {mono3d_path}\n"
        f"DLT3D calibration              : {dlt3d_path}\n"
        f"frames placed                  : {stats['frames_placed']}\n"
        f"point rate                     : {point_rate} Hz\n"
        f"placement smoothing            : "
        + (
            f"{smooth_hz:g} Hz zero-lag Butterworth on the 6-DOF pose\n"
            if smooth_hz
            else "none (raw)\n"
        )
        + f"camera focal (from DLT)        : {camera.focal_px:.1f} px\n"
        f"camera centre (world, m)       : {np.array2string(camera.C, precision=3)}\n"
        + calib
        + "\nWhat was done\n-------------\n"
        "The monocular 3D input is in the CAMERA frame (OpenCV: +x right, +y DOWN,\n"
        "+z forward). Its metric body SHAPE is kept; only the body's placement in the\n"
        "lab was solved, by minimising the reprojection of its own 2D keypoints through\n"
        "this camera's real DLT. Scale is deliberately NOT fitted: from one camera a\n"
        "bigger body further away reprojects identically, so a free scale would be\n"
        "unidentifiable and would quietly absorb real depth.\n\n"
        "Quality\n-------\n"
        f"reprojection (px)      mean {stats['reprojection_px_mean']:.2f}  "
        f"p95 {stats['reprojection_px_p95']:.2f}  max {stats['reprojection_px_max']:.2f}\n"
        f"lowest foot above floor  mean {stats['floor_contact_m_mean']:+.3f} m  "
        f"(p5 {stats['floor_contact_m_p5']:+.3f}, p95 {stats['floor_contact_m_p95']:+.3f})\n"
        "  ^ the fit never sees the floor, so this is INDEPENDENT evidence that the\n"
        "    absolute depth and the body size are jointly about right.\n"
        + (
            f"markers inside volume   {stats['inside_volume_fraction'] * 100:.1f}%\n"
            if "inside_volume_fraction" in stats
            else ""
        )
        + f"horizontal speed (m/s)  median {stats['speed_median']:.2f}  "
        f"p95 {stats['speed_p95']:.2f}  max {stats['speed_max']:.2f}"
        + (f"   (raw, unsmoothed max was {stats['raw_speed_max']:.2f})\n" if smooth_hz else "\n")
        + "\nCaveats\n-------\n"
        "* This is still a MONOCULAR estimate placed in a calibrated frame -- it is not\n"
        "  a triangulation. Body proportions come entirely from the network; if it\n"
        "  estimates the wrong stature, depth absorbs that error. With 2+ synchronised\n"
        "  calibrated cameras, prefer rec3d_one_dlt3d.py (true triangulation).\n"
        "* Depth is the least certain axis; the reprojection residual constrains the\n"
        "  viewing rays far better than the distance along them.\n\n"
        "Files\n-----\n"
        f"{file_base}.csv / .3d              world-frame 3D (vaila rec3d convention)\n"
        f"{file_base}_m.c3d / _mm.c3d        C3D in metres / millimetres\n"
        f"{file_base}.bvh                    mocap for Blender (Y/Z swapped)\n"
        f"{file_base}_alignment.csv          per-frame reprojection and placement\n"
        + (f"{Path(blender_script).name}   run this in Blender\n" if blender_script else "")
        + (
            f"meshes_{export_mesh}/                  aligned per-frame mesh "
            f"({mesh_summary['written']} frame(s); RAW x,y,z, see its own README_mesh_import.txt)\n"
            if mesh_summary
            else (
                f"(no mesh exported: no meshes/ found in {mesh_source_dir} -- rerun "
                "sam3dinov3.py with --save-mesh for that ID if a mesh is needed)\n"
                if export_mesh != "none"
                else ""
            )
        ),
        encoding="utf-8",
    )

    write_calibration_report(
        new_dir,
        file_base,
        mono3d_path=mono3d_path,
        calib_path=dlt3d_path,
        point_rate=point_rate,
        smooth_hz=smooth_hz,
        stats=stats,
        validation=validation,
        mode="dlt3d",
    )

    print("\n=== Processing Complete ===")
    print(f"Output directory: {new_dir}")
    print(f"  - {file_base}.csv / .3d (world-frame 3D)")
    print(f"  - {file_base}_m.c3d / _mm.c3d (C3D)")
    print(f"  - {file_base}.bvh (Blender mocap)")
    print(f"  - {report_path.name} (per-frame alignment report)")
    if blender_script:
        print(f"  - {os.path.basename(blender_script)} (run this in Blender)")
    if mesh_summary:
        print(f"  - meshes_{export_mesh}/ ({mesh_summary['written']} frame(s), aligned mesh)")

    if gui:
        try:
            from tkinter import messagebox

            mesh_line = (
                f"Mesh: {mesh_summary['written']} frame(s) -> meshes_{export_mesh}/\n\n"
                if mesh_summary
                else ""
            )
            messagebox.showinfo(
                "Monocular DLT alignment",
                f"Alignment complete.\n\n"
                f"Frames: {stats['frames_placed']}\n"
                f"Reprojection: {stats['reprojection_px_mean']:.2f} px mean\n"
                f"Foot above floor: {stats['floor_contact_m_mean']:+.3f} m\n\n"
                f"{mesh_line}"
                f"{new_dir}",
            )
        except Exception:  # noqa: BLE001
            pass
    return str(new_dir), file_base


# --------------------------------------------------------------------------- #
# GUI
# --------------------------------------------------------------------------- #
def run_monocular_dlt_align_gui():
    """Prompt for every input, then run the alignment."""
    from tkinter import Tk, filedialog, messagebox, simpledialog

    root = Tk()
    root.withdraw()
    try:
        mono3d = filedialog.askopenfilename(
            title="Monocular 3D CSV in the CAMERA frame (*_mhr70_rec3d.csv)",
            filetypes=[("CSV", "*.csv"), ("All files", "*")],
        )
        if not mono3d:
            return None
        pixels = filedialog.askopenfilename(
            title="Same person's 2D pixels (*_markers.csv) — Cancel to auto-detect",
            filetypes=[("CSV", "*.csv"), ("All files", "*")],
        )
        dlt3d = filedialog.askopenfilename(
            title="DLT3D file for THIS camera (*.dlt3d)",
            filetypes=[("DLT3D", "*.dlt3d"), ("CSV", "*.csv"), ("All files", "*")],
        )
        if not dlt3d:
            return None
        ref3d = filedialog.askopenfilename(
            title="Reference 3D control points (*.ref3d) — optional, Cancel to skip",
            filetypes=[("REF3D", "*.ref3d"), ("CSV", "*.csv"), ("All files", "*")],
        )
        output = ask_output_directory(mono3d, title="Output directory")
        if not output:
            return None
        fps = simpledialog.askfloat(
            "Capture rate",
            "Point rate (Hz), e.g. 119.88012001 for NTSC-derived 120000/1001:",
            minvalue=0.0001,
            initialvalue=DEFAULT_FPS,
        )
        if fps is None:
            return None
        smooth = simpledialog.askfloat(
            "Placement smoothing",
            "Zero-lag Butterworth cutoff (Hz) applied to the 6-DOF body placement\n"
            "only (never to the markers, so limb lengths cannot be distorted).\n"
            "Enter 0 to disable:",
            minvalue=0.0,
            initialvalue=DEFAULT_SMOOTH_HZ,
        )
        if smooth is None:
            smooth = DEFAULT_SMOOTH_HZ
        skeleton = filedialog.askopenfilename(
            title="Skeleton JSON for the Blender script — optional, Cancel to skip",
            filetypes=[("JSON", "*.json"), ("All files", "*")],
        )
        export_mesh = DEFAULT_EXPORT_MESH
        if not (Path(mono3d).parent / "meshes").is_dir() or not messagebox.askyesno(
            "Mesh export",
            "meshes/ found next to the monocular 3D CSV.\n\n"
            "Also export an aligned per-frame mesh sequence (.obj, for Blender)?",
        ):
            export_mesh = "none"
    finally:
        root.destroy()

    cli = [
        "uv run python -m vaila.monocular_dlt_align",
        "--mono3d",
        mono3d,
        "--dlt3d",
        dlt3d,
        "-o",
        output,
        "--fps",
        str(fps),
        "--smooth-hz",
        str(smooth),
        "--export-mesh",
        export_mesh,
    ]
    if pixels:
        cli.extend(["--pixels", pixels])
    if ref3d:
        cli.extend(["--ref3d", ref3d])
    if skeleton:
        cli.extend(["--skeleton", skeleton])
    print(">> " + " ".join(cli))

    try:
        return align_monocular_to_world(
            mono3d,
            dlt3d,
            output,
            pixels_path=pixels or None,
            ref3d_path=ref3d or None,
            point_rate=fps,
            smooth_hz=smooth,
            skeleton_json_path=skeleton or None,
            export_mesh=export_mesh,
            gui=True,
        )
    except Exception as exc:  # noqa: BLE001 - surface any failure in the GUI
        messagebox.showerror("Monocular DLT alignment", str(exc))
        raise


def _positive_float(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Align a monocular (single-camera) 3D reconstruction into a DLT-calibrated world frame."
    )
    parser.add_argument("--mono3d", type=Path, help="Monocular 3D CSV in the CAMERA frame")
    parser.add_argument(
        "--pixels", type=Path, default=None, help="Same person's 2D pixel CSV (wide)"
    )
    parser.add_argument("--dlt3d", type=Path, help="DLT3D coefficients for this camera")
    parser.add_argument(
        "--ref3d", type=Path, default=None, help="Control points, for validation only"
    )
    parser.add_argument("-o", "--output", type=Path, help="Output directory")
    parser.add_argument(
        "--fps",
        "--rate",
        dest="fps",
        type=float,
        default=DEFAULT_FPS,
        help=f"Point rate in Hz (default {DEFAULT_FPS}); fractional rates accepted",
    )
    parser.add_argument(
        "--smooth-hz",
        type=float,
        default=DEFAULT_SMOOTH_HZ,
        help=f"Butterworth cutoff on the 6-DOF placement (default {DEFAULT_SMOOTH_HZ}); 0 disables",
    )
    parser.add_argument(
        "--no-smooth", action="store_true", help="Disable placement smoothing (raw)"
    )
    parser.add_argument(
        "--no-refine",
        action="store_true",
        help="Translation only (skip the 6-DOF refinement); usually worse",
    )
    parser.add_argument(
        "--origin-markers",
        type=int,
        nargs="+",
        default=list(DEFAULT_PLACEMENT_ORIGIN_MARKERS),
        help=(
            "0-based markers whose midpoint the placement rotates about (default "
            f"{' '.join(map(str, DEFAULT_PLACEMENT_ORIGIN_MARKERS))} = MHR70 hips). Affects "
            "smoothing quality only: it must be a SLOW-moving body landmark, never the "
            "marker centroid when most markers are fingers."
        ),
    )
    parser.add_argument(
        "--skeleton", type=Path, default=None, help="Skeleton JSON for the Blender script"
    )
    parser.add_argument(
        "--mesh-source-dir",
        type=Path,
        default=None,
        dest="mesh_source_dir",
        help=(
            "Directory with meshes/frame_NNNNNN.npz + mesh_faces.npy (needs --save-mesh in "
            "the source sam3dinov3.py run). Defaults to --mono3d's own directory."
        ),
    )
    parser.add_argument(
        "--export-mesh",
        choices=("none", "obj", "ply"),
        default=DEFAULT_EXPORT_MESH,
        dest="export_mesh",
        help=(
            f"Aligned per-frame mesh format for Blender (default {DEFAULT_EXPORT_MESH}); "
            "silently skipped when no meshes/ source is found. 'none' disables."
        ),
    )
    parser.add_argument(
        "--mono-scale",
        type=float,
        default=None,
        help=(
            "Body-size factor applied to the monocular shape before placement (default 1.0 = "
            "native). SAM 3D Body measured ~4.7%% smaller than a 3-camera REC3D, i.e. ~1.04-1.05."
        ),
    )
    parser.add_argument(
        "--subject-height-m",
        type=_positive_float,
        default=None,
        help="Subject stature in metres; derives --mono-scale from the monocular stature",
    )
    parser.add_argument(
        "--allow-bad-calibration",
        action="store_true",
        help=(
            "Run even when the DLT3D is not a physical camera (non-square pixels, skew, "
            "control points reprojecting > 10 px); the result is then unreliable"
        ),
    )
    parser.add_argument("--gui", action="store_true", help="Force the GUI")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.gui or not any((args.mono3d, args.dlt3d, args.output)):
        run_monocular_dlt_align_gui()
        return 0
    missing = [
        n
        for n, v in (("--mono3d", args.mono3d), ("--dlt3d", args.dlt3d), ("--output", args.output))
        if not v
    ]
    if missing:
        parser.error(f"missing required argument(s): {', '.join(missing)}")
    result = align_monocular_to_world(
        args.mono3d,
        args.dlt3d,
        args.output,
        pixels_path=args.pixels,
        ref3d_path=args.ref3d,
        point_rate=args.fps,
        smooth_hz=0.0 if args.no_smooth else args.smooth_hz,
        refine=not args.no_refine,
        origin_markers=tuple(args.origin_markers),
        skeleton_json_path=args.skeleton,
        mesh_source_dir=args.mesh_source_dir,
        export_mesh=args.export_mesh,
        gui=False,
        allow_bad_calibration=args.allow_bad_calibration,
        mono_scale=args.mono_scale,
        subject_height_m=args.subject_height_m,
    )
    return 0 if result else 1


if __name__ == "__main__":
    sys.exit(main())
