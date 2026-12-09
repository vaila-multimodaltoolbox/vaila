"""
================================================================================
Script: anthropo_mesh.py
================================================================================

vailá - Multimodal Toolbox
© Paulo Santiago, Guilherme Cesar, Ligia Mochida, Bruno Bedo
https://github.com/vaila-multimodaltoolbox/vaila
Please see AUTHORS for contributors.

================================================================================
Author: Paulo Santiago
Version: 0.4.19
Created: 27 November 2026
Update Date: 09 December 2026

================================================================================
Description
================================================================================

Optional 3D body mesh for the photo anthropometry module: Meta SAM 3D Body
(DINOv3) with the MHR body model (Momentum Human Rig, 18 439 vertices,
36 874 faces), through the loader that ``vaila.sam3dinov3`` already provides.

1. **One fit per photo.** The YOLO26 person box and mask prompt SAM 3D Body;
   each view gives 45 shape + 28 scale (skeleton) parameters, a body pose, a
   posed mesh in camera coordinates and 70 keypoints.
2. **Per-view quality.** The posed mesh is projected with the model's focal
   length and compared with the silhouette (IoU); the body yaw comes from the
   3D hips and shoulders and is compared with the expected view (0, -90, +90,
   180 degrees). A view with IoU < 0.65 or a yaw error > 25 degrees is left
   out; the others are weighted by IoU x cos(yaw error).
3. **Fusion.** Weighted mean of the shape and scale parameters (the person is
   the same in every photo), then the MHR forward pass:
   * the NEUTRAL pose (all pose parameters zero: an A-pose with the arms away
     from the trunk) is the mesh that is cut for the girths;
   * the STANDING pose of the frontal photo (else the posterior) gives the
     native stature, so the metric scale factor is
     ``height_cm / native_stature_cm`` (the idea of 3D_Anthropometric_Measurement,
     reimplemented: none of its code is used);
   * the pose of every photo gives that view's keypoint heights, used to map
     body heights to image rows (scale independent of hair, shoes and cut feet).

The MHR mesh is hairless and closed (volume is meaningful). Without SAM 3D Body
the pipeline runs on the silhouettes alone, with lower confidence.

================================================================================
License
================================================================================

GNU Affero General Public License v3.0 - https://www.gnu.org/licenses/agpl-3.0.html
"""

from __future__ import annotations

import contextlib
import io
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from . import anthropo_geometry as geo
    from .anthropo_views import EXPECTED_YAW_DEG, angle_difference
except ImportError:
    import anthropo_geometry as geo  # ty: ignore[unresolved-import]
    from anthropo_views import (  # ty: ignore[unresolved-import]
        EXPECTED_YAW_DEG,
        angle_difference,
    )

IOU_MIN = 0.65
IOU_WARN = 0.75
YAW_ERROR_MAX = 25.0
N_SHAPE = 45
N_SCALE = 28
N_BODY_POSE = 133
N_HAND_POSE = 108
N_EXPR = 72
SETUP_HINT = (
    "SAM 3D Body is not available. Install it with `bash bin/setup_fifa_sam3d.sh` "
    "(extra `fifa` + gated Hugging Face weights) or run without the 3D mesh (--mesh none)."
)


@dataclass
class ViewMeshFit:
    view: str
    shape: np.ndarray
    scale: np.ndarray
    body_pose: np.ndarray
    hand_pose: np.ndarray
    vertices_cam: np.ndarray  # (N, 3) metres, OpenCV camera axes
    keypoints_2d: np.ndarray  # (70, 2) pixels
    keypoints_3d_cam: np.ndarray  # (70, 3) metres
    focal_px: float
    iou: float | None = None
    yaw_deg: float | None = None
    yaw_error_deg: float | None = None
    weight: float = 0.0
    used: bool = False
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "view": self.view,
            "iou": None if self.iou is None else round(float(self.iou), 4),
            "yaw_deg": None if self.yaw_deg is None else round(float(self.yaw_deg), 2),
            "yaw_error_deg": None
            if self.yaw_error_deg is None
            else round(float(self.yaw_error_deg), 2),
            "focal_px": round(float(self.focal_px), 2),
            "weight": round(float(self.weight), 4),
            "used": self.used,
            "reason": self.reason,
            "native_height_m": round(float(np.ptp(self.vertices_cam[:, 1])), 4),
        }


@dataclass
class FusedParams:
    shape: np.ndarray
    scale: np.ndarray
    weights: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights": {k: round(v, 4) for k, v in self.weights.items()},
            "shape_params": [round(float(v), 6) for v in self.shape],
            "scale_params": [round(float(v), 6) for v in self.scale],
        }


@dataclass
class BodyMesh:
    """Scaled body meshes in the body frame (cm, +Y up, floor at 0)."""

    faces: np.ndarray
    neutral_vertices_cm: np.ndarray
    neutral_kps_cm: np.ndarray
    standing_vertices_cm: np.ndarray
    standing_kps_cm: np.ndarray
    scale_factor: float
    native_stature_cm: float
    standing_view: str
    posed_kps_cm: dict[str, np.ndarray] = field(default_factory=dict)
    posed_vertices_cm: dict[str, np.ndarray] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------


def _sam3d_module() -> Any:
    try:
        from . import sam3dinov3 as s3
    except ImportError:
        import sam3dinov3 as s3  # ty: ignore[unresolved-import]
    return s3


def mesh_backend_available() -> tuple[bool, str]:
    """Whether SAM 3D Body can run here, and an actionable message when it cannot."""
    try:
        s3 = _sam3d_module()
        s3.resolve_sam3d_assets(None)
        s3.ensure_sam3d_importable()
        import importlib

        importlib.import_module(s3.SAM3D_PACKAGE)
    except Exception as exc:  # noqa: BLE001 - any failure means "not available"
        return False, f"{SETUP_HINT}\n({type(exc).__name__}: {exc})"
    return True, "SAM 3D Body ready"


def load_estimator(device: str = "auto") -> Any:
    s3 = _sam3d_module()
    torch_device = "cpu" if device == "cpu" else "cuda"
    return s3.load_sam3d_estimator(None, device=torch_device)


def release_gpu() -> None:
    with contextlib.suppress(Exception):
        _sam3d_module()._release_gpu_memory()


# ---------------------------------------------------------------------------
# One view
# ---------------------------------------------------------------------------


def _np(value: Any, dtype=np.float64) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def box_from_mask(mask: np.ndarray, pad_frac: float = 0.05) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    pad = pad_frac * float(ys.max() - ys.min())
    return np.array(
        [
            max(0.0, xs.min() - pad),
            max(0.0, ys.min() - pad),
            min(w - 1.0, xs.max() + pad),
            min(h - 1.0, ys.max() + pad),
        ],
        dtype=np.float32,
    )


def fit_from_output(view: str, out: dict[str, Any]) -> ViewMeshFit:
    """Turn one SAM 3D Body output dict into a ``ViewMeshFit``."""
    cam_t = _np(out["pred_cam_t"]).reshape(3)
    vertices = _np(out["pred_vertices"]).reshape(-1, 3) + cam_t
    kp3d = _np(out["pred_keypoints_3d"]).reshape(-1, 3) + cam_t
    return ViewMeshFit(
        view=view,
        shape=_np(out["shape_params"]).reshape(-1),
        scale=_np(out["scale_params"]).reshape(-1),
        body_pose=_np(out["body_pose_params"]).reshape(-1),
        hand_pose=_np(out["hand_pose_params"]).reshape(-1),
        vertices_cam=vertices,
        keypoints_2d=_np(out["pred_keypoints_2d"]).reshape(-1, 2),
        keypoints_3d_cam=kp3d,
        focal_px=float(_np(out["focal_length"]).reshape(-1)[0]),
    )


def fit_view(
    estimator: Any,
    image_bgr: np.ndarray,
    mask: np.ndarray,
    view: str,
    *,
    focal_px: float | None = None,
) -> ViewMeshFit:
    """SAM 3D Body on one photo, prompted with the subject box and mask."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    box = box_from_mask(mask)
    cam_int = None
    if focal_px:
        s3 = _sam3d_module()
        cam_int = s3.build_cam_int(float(focal_px), rgb.shape[1], rgb.shape[0])
    with contextlib.redirect_stdout(io.StringIO()):
        outputs = estimator.process_one_image(
            rgb,
            bboxes=box[None],
            masks=mask[None].astype(np.uint8),
            cam_int=cam_int,
            use_mask=True,
            inference_type="full",
        )
    if not outputs:
        raise RuntimeError(f"SAM 3D Body returned no body for the {view} photo")
    fit = fit_from_output(view, outputs[0])
    fit.iou = mesh_iou(fit, estimator.faces, mask)
    fit.yaw_deg = body_yaw_deg(fit.keypoints_3d_cam)
    fit.yaw_error_deg = angle_difference(fit.yaw_deg, EXPECTED_YAW_DEG[view])
    return fit


def project(vertices_cam: np.ndarray, focal_px: float, width: int, height: int) -> np.ndarray:
    z = np.maximum(vertices_cam[:, 2], 1e-6)
    return np.stack(
        [
            focal_px * vertices_cam[:, 0] / z + width / 2.0,
            focal_px * vertices_cam[:, 1] / z + height / 2.0,
        ],
        axis=1,
    )


def rasterize(
    vertices_cam: np.ndarray,
    faces: np.ndarray,
    focal_px: float,
    shape: tuple[int, int],
    scale: float = 0.5,
) -> np.ndarray:
    """Silhouette of the posed mesh at ``scale`` x the image size (one convex fill per face).

    ``cv2.fillPoly`` with all faces at once would apply the even-odd rule and
    punch holes where faces overlap, so faces are filled one by one.
    """
    h, w = shape
    uv = project(vertices_cam, focal_px, w, h) * scale
    canvas = np.zeros((max(1, int(h * scale)), max(1, int(w * scale))), np.uint8)
    tri = np.round(uv[np.asarray(faces)]).astype(np.int32)
    for t in tri:
        cv2.fillConvexPoly(canvas, t, 1)
    return canvas > 0


def mesh_iou(fit: ViewMeshFit, faces: np.ndarray, mask: np.ndarray, scale: float = 0.5) -> float:
    h, w = mask.shape
    sil = rasterize(fit.vertices_cam, faces, fit.focal_px, (h, w), scale)
    small = cv2.resize(mask.astype(np.uint8), sil.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    union = float((sil | small).sum())
    return float((sil & small).sum()) / union if union else 0.0


def body_yaw_deg(kp3d_cam: np.ndarray) -> float:
    """atan2(dz, dx) of (left - right) hips + shoulders: 0 facing the camera, 180 the back."""
    k = np.asarray(kp3d_cam, dtype=np.float64)
    d = (k[geo.MHR["left_hip"]] - k[geo.MHR["right_hip"]]) + (
        k[geo.MHR["left_shoulder"]] - k[geo.MHR["right_shoulder"]]
    )
    return math.degrees(math.atan2(float(d[2]), float(d[0])))


def select_views(fits: list[ViewMeshFit]) -> list[ViewMeshFit]:
    """Mark which fits enter the fusion and with what weight."""
    for fit in fits:
        reasons = []
        if fit.iou is None or fit.iou < IOU_MIN:
            reasons.append(
                f"mesh/silhouette IoU {fit.iou if fit.iou is not None else 'n/a'} < {IOU_MIN}"
            )
        if fit.yaw_error_deg is None or abs(fit.yaw_error_deg) > YAW_ERROR_MAX:
            reasons.append(f"yaw error {fit.yaw_error_deg} deg > {YAW_ERROR_MAX}")
        fit.used = not reasons
        fit.reason = "; ".join(reasons) if reasons else None
        fit.weight = (
            float(fit.iou or 0.0) * math.cos(math.radians(fit.yaw_error_deg or 0.0))
            if fit.used
            else 0.0
        )
    return fits


def fuse_fits(fits: list[ViewMeshFit]) -> FusedParams:
    used = [f for f in fits if f.used and f.weight > 0]
    if not used:
        raise RuntimeError("No photo gave a usable 3D fit (see the IoU / yaw of each view).")
    w = np.array([f.weight for f in used], dtype=np.float64)
    w = w / w.sum()
    shape = np.sum([wi * f.shape for wi, f in zip(w, used, strict=True)], axis=0)
    scale = np.sum([wi * f.scale for wi, f in zip(w, used, strict=True)], axis=0)
    return FusedParams(shape, scale, {f.view: float(wi) for wi, f in zip(w, used, strict=True)})


# ---------------------------------------------------------------------------
# MHR forward and the scaled body
# ---------------------------------------------------------------------------


def mhr_mesh(
    estimator: Any,
    shape: np.ndarray,
    scale: np.ndarray,
    body_pose: np.ndarray | None = None,
    hand_pose: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """MHR vertices and 70 keypoints (metres, body frame +Y up) for given parameters."""
    import torch

    head = estimator.model.head_pose
    dev = next(head.parameters()).device

    def t(value: np.ndarray | None, n: int) -> Any:
        arr = np.zeros(n, np.float32) if value is None else np.asarray(value, np.float32)
        return torch.tensor(arr, dtype=torch.float32, device=dev)[None]

    with torch.no_grad():
        out = head.mhr_forward(
            global_trans=torch.zeros(1, 3, device=dev),
            global_rot=torch.zeros(1, 3, device=dev),
            body_pose_params=t(body_pose, N_BODY_POSE),
            hand_pose_params=t(hand_pose, N_HAND_POSE),
            scale_params=t(scale, N_SCALE),
            shape_params=t(shape, N_SHAPE),
            expr_params=torch.zeros(1, N_EXPR, device=dev),
            return_keypoints=True,
        )
    vertices = out[0][0].detach().cpu().numpy().astype(np.float64)
    kps = out[1][0].detach().cpu().numpy().astype(np.float64)[:70]
    return vertices, kps


def _floor_shift(vertices: np.ndarray, kps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    floor = float(vertices[:, 1].min())
    shift = np.array([0.0, floor, 0.0])
    return vertices - shift, kps - shift


def standing_view_of(fits: list[ViewMeshFit]) -> ViewMeshFit:
    for name in ("frontal", "posterior", "lateral_right", "lateral_left"):
        for fit in fits:
            if fit.view == name and fit.used:
                return fit
    raise RuntimeError("No usable view to take the standing pose from.")


def build_body_mesh(
    estimator: Any,
    fused: FusedParams,
    fits: list[ViewMeshFit],
    height_cm: float,
) -> BodyMesh:
    """Neutral + standing meshes of the fused body, scaled so the standing stature = height_cm."""
    stand = standing_view_of(fits)
    sv, sk = mhr_mesh(estimator, fused.shape, fused.scale, stand.body_pose, stand.hand_pose)
    sv, sk = _floor_shift(sv, sk)
    native_cm = float(np.ptp(sv[:, 1])) * 100.0
    factor = height_cm / native_cm
    k = 100.0 * factor
    nv, nk = mhr_mesh(estimator, fused.shape, fused.scale)
    nv, nk = _floor_shift(nv, nk)
    posed: dict[str, np.ndarray] = {}
    posed_verts: dict[str, np.ndarray] = {}
    for fit in fits:
        pv, pk = mhr_mesh(estimator, fused.shape, fused.scale, fit.body_pose, fit.hand_pose)
        pv_shifted, pk_shifted = _floor_shift(pv, pk)
        posed[fit.view] = pk_shifted * k
        posed_verts[fit.view] = pv_shifted * k
    return BodyMesh(
        faces=np.asarray(estimator.faces),
        neutral_vertices_cm=nv * k,
        neutral_kps_cm=nk * k,
        standing_vertices_cm=sv * k,
        standing_kps_cm=sk * k,
        scale_factor=factor,
        native_stature_cm=native_cm,
        standing_view=stand.view,
        posed_kps_cm=posed,
        posed_vertices_cm=posed_verts,
    )


def per_view_bodies(
    estimator: Any, fits: list[ViewMeshFit], height_cm: float
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Each used view's OWN body (its shape/scale), scaled to height_cm.

    Returns ``{view: (neutral V, neutral kps, standing V, standing kps)}`` in cm;
    measuring each of them gives the between-view spread of every measurement.
    """
    out = {}
    for fit in fits:
        if not fit.used:
            continue
        sv, sk = _floor_shift(
            *mhr_mesh(estimator, fit.shape, fit.scale, fit.body_pose, fit.hand_pose)
        )
        k = 100.0 * height_cm / (float(np.ptp(sv[:, 1])) * 100.0)
        nv, nk = _floor_shift(*mhr_mesh(estimator, fit.shape, fit.scale))
        out[fit.view] = (nv * k, nk * k, sv * k, sk * k)
    return out


# ---------------------------------------------------------------------------
# Refinement against the silhouettes, colours from the photos
# ---------------------------------------------------------------------------

#: Silhouette refinement settings.
#: Photo colours: only surface seen within ~70 deg of the camera axis, away from the edge.
MIN_VIEW_COS = 0.35
REFINE_ITERATIONS = 250
REFINE_LR = 0.02
REFINE_COVERAGE_WEIGHT = 0.5
REFINE_PRIOR_WEIGHT = 1.0
REFINE_MAX_VIEW_DROP = 0.01
REFINE_KEYPOINT_WEIGHT = 1.0
#: Largest change of the body volume at equal stature; more means the fit is filling
#: loose clothing (on the reference photos it reached +40 %: a 75 kg body of 100 L).
REFINE_MAX_VOLUME_CHANGE = 0.05
REFINE_MAX_PLACEMENT_RMS_M = 0.005
REFINE_CONTOUR_POINTS = 1500
REFINE_RIM_COS = 0.25  # |cos(normal, line of sight)| below this = a silhouette (rim) vertex


def rigid_placement(body: np.ndarray, cam: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """``R``, ``t`` with ``cam ~= body @ R.T + t`` (same vertices, no scaling) and the RMS residual."""
    A = np.asarray(body, dtype=np.float64)
    B = np.asarray(cam, dtype=np.float64)
    ca, cb = A.mean(axis=0), B.mean(axis=0)
    U, _S, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(U @ Vt)) or 1.0)])
    R = (U @ D @ Vt).T
    t = cb - R @ ca
    rms = float(np.sqrt(np.mean(np.sum((A @ R.T + t - B) ** 2, axis=1))))
    return R, t, rms


@dataclass
class SilhouetteTarget:
    """One photo's silhouette for the refinement; rows outside [top, bottom] are not chased."""

    fit: ViewMeshFit
    mask: np.ndarray
    top_row: float  # hair: the contour above the ears is left out of the coverage term
    bottom_row: float  # shoes: the contour below the ankles is left out
    keypoints: np.ndarray | None = None  # COCO-17 (x, y, conf): anchors the skeleton


def silhouette_target(
    fit: ViewMeshFit, mask: np.ndarray, keypoints: np.ndarray, kp_conf: float = 0.3
) -> SilhouetteTarget:
    """Coverage rows from the COCO ears (hair above) and ankles (shoes below)."""
    k = np.asarray(keypoints, dtype=np.float64)
    ys, _xs = np.nonzero(mask)
    ears = [k[geo.COCO[n], 1] for n in ("left_ear", "right_ear") if k[geo.COCO[n], 2] >= kp_conf]
    ankles = [
        k[geo.COCO[n], 1] for n in ("left_ankle", "right_ankle") if k[geo.COCO[n], 2] >= kp_conf
    ]
    top = float(np.mean(ears)) if ears else float(ys.min())
    bottom = float(np.max(ankles)) if ankles else float(ys.max())
    return SilhouetteTarget(fit, np.asarray(mask, bool), top, bottom, k)


def _placed_fit(fit: ViewMeshFit, vertices_cam: np.ndarray) -> ViewMeshFit:
    return ViewMeshFit(
        fit.view,
        fit.shape,
        fit.scale,
        fit.body_pose,
        fit.hand_pose,
        vertices_cam,
        fit.keypoints_2d,
        fit.keypoints_3d_cam,
        fit.focal_px,
    )


def refine_to_silhouettes(
    estimator: Any,
    targets: list[SilhouetteTarget],
    fused: FusedParams,
    *,
    iterations: int = REFINE_ITERATIONS,
) -> tuple[FusedParams, dict[str, Any]]:
    """Adjust the fused shape (45) and skeleton scale (28) to every photo's silhouette.

    Each photo keeps its own pose; its camera placement comes from SAM 3D Body
    (rigid fit of its own mesh, residual ~0). Only the RIM vertices (normal
    nearly perpendicular to the line of sight: the ones that draw the
    silhouette) are matched to the contour: their squared distance (px) to the
    contour line, plus ``REFINE_COVERAGE_WEIGHT`` x the squared distance from
    each contour point to the nearest rim vertex (hair and shoes left out).
    Matching every vertex instead is biased outward (it widened a body whose
    silhouette was already exact by 7 %). Every vertex also pays its squared
    distance outside the silhouette, and
    ``REFINE_KEYPOINT_WEIGHT`` x the mean squared distance of the projected MHR
    joints to the YOLO26-pose joints (the skeleton cannot trade height for
    width); a quadratic prior keeps the parameters near the fused ones. The
    result is used only if the mean IoU improves, no photo loses more than
    ``REFINE_MAX_VIEW_DROP`` and the body volume at equal stature changes by at
    most ``REFINE_MAX_VOLUME_CHANGE`` (more = the fit is filling loose clothes).
    """
    import time

    import torch

    t0 = time.time()
    head = estimator.model.head_pose
    dev = next(head.parameters()).device
    faces = np.asarray(estimator.faces)
    info: dict[str, Any] = {"iterations": iterations, "views": {}, "accepted": False}

    placed = []
    for tg in targets:
        own, _k = mhr_mesh(
            estimator, tg.fit.shape, tg.fit.scale, tg.fit.body_pose, tg.fit.hand_pose
        )
        R, t, rms = rigid_placement(own, tg.fit.vertices_cam)
        if rms > REFINE_MAX_PLACEMENT_RMS_M:
            info["views"][tg.fit.view] = {"skipped": f"placement residual {rms * 1000:.1f} mm"}
            continue
        placed.append((tg, R, t))
    if not placed:
        info["reason"] = "no photo could be placed"
        return fused, info

    def iou_of(shape: np.ndarray, scale: np.ndarray, shifts: dict[str, np.ndarray]) -> dict:
        out = {}
        for tg, R, t in placed:
            v, _k = mhr_mesh(estimator, shape, scale, tg.fit.body_pose, tg.fit.hand_pose)
            cam = v @ R.T + t + shifts.get(tg.fit.view, 0.0)
            out[tg.fit.view] = mesh_iou(_placed_fit(tg.fit, cam), faces, tg.mask)
        return out

    before = iou_of(fused.shape, fused.scale, {})
    stand = placed[0][0].fit

    def volume_per_stature3(shape: np.ndarray, scale: np.ndarray) -> float:
        sv, _k = mhr_mesh(estimator, shape, scale, stand.body_pose, stand.hand_pose)
        nv, _k = mhr_mesh(estimator, shape, scale)
        return geo.mesh_volume(nv, faces) / float(np.ptp(sv[:, 1])) ** 3

    vol_before = volume_per_stature3(fused.shape, fused.scale)
    coco_ids = list(geo.COCO_TO_MHR)

    def tensor(a: Any) -> Any:
        return torch.tensor(np.asarray(a, np.float32), device=dev)

    shape0, scale0 = tensor(fused.shape)[None], tensor(fused.scale)[None]
    shape = shape0.clone().requires_grad_(True)
    scale = scale0.clone().requires_grad_(True)
    terms: list[dict[str, Any]] = []
    for tg, R, t in placed:
        m = tg.mask.astype(np.uint8)
        h, w = m.shape
        dt = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5).astype(np.float32)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=len)[:, 0, :].astype(np.float32)
        line = np.full_like(m, 255)
        cv2.drawContours(line, [c.astype(np.int32).reshape(-1, 1, 2)], -1, 0, 1)
        dt_line = cv2.distanceTransform(line, cv2.DIST_L2, 5).astype(np.float32)
        c = c[(c[:, 1] > tg.top_row) & (c[:, 1] < tg.bottom_row)]
        c = c[:: max(1, len(c) // REFINE_CONTOUR_POINTS)]
        # Rim vertices of the starting body in this photo (fixed during the fit).
        v0, _k = mhr_mesh(estimator, fused.shape, fused.scale, tg.fit.body_pose, tg.fit.hand_pose)
        cam0 = v0 @ R.T + t
        n0 = vertex_normals(cam0, faces)
        to_cam = -cam0 / (np.linalg.norm(cam0, axis=1, keepdims=True) + 1e-12)
        uv0 = project(cam0, tg.fit.focal_px, w, h)
        rim = (np.abs(np.einsum("ij,ij->i", n0, to_cam)) < REFINE_RIM_COS) & (
            (uv0[:, 1] > tg.top_row) & (uv0[:, 1] < tg.bottom_row)
        )
        kp_xy = np.zeros((0, 2), np.float32)
        kp_mhr = np.zeros(0, np.int64)
        if tg.keypoints is not None:
            k = np.asarray(tg.keypoints, dtype=np.float64)[coco_ids]
            ok = k[:, 2] >= 0.5
            kp_xy = k[ok, :2].astype(np.float32)
            kp_mhr = np.asarray([geo.COCO_TO_MHR[c_] for c_ in coco_ids], np.int64)[ok]
        terms.append(
            {
                "tg": tg,
                "R": tensor(R),
                "t": tensor(t),
                "shift": torch.zeros(3, device=dev, requires_grad=True),
                "dt": tensor(dt)[None, None],
                "dt_line": tensor(dt_line)[None, None],
                "rim": torch.tensor(np.flatnonzero(rim), device=dev),
                "contour": tensor(c),
                "pose": tensor(tg.fit.body_pose)[None],
                "hand": tensor(tg.fit.hand_pose)[None],
                "size": (w, h),
                "kp_xy": tensor(kp_xy),
                "kp_mhr": torch.tensor(kp_mhr, device=dev),
            }
        )
    flags = [p.requires_grad for p in head.parameters()]
    for p in head.parameters():
        p.requires_grad_(False)
    zero3 = torch.zeros(1, 3, device=dev)
    expr = torch.zeros(1, N_EXPR, device=dev)
    opt = torch.optim.Adam([shape, scale] + [d["shift"] for d in terms], lr=REFINE_LR)
    try:
        with torch.enable_grad():
            for _ in range(iterations):
                opt.zero_grad()
                loss = torch.zeros((), device=dev)
                for d in terms:
                    out = head.mhr_forward(
                        global_trans=zero3,
                        global_rot=zero3,
                        body_pose_params=d["pose"],
                        hand_pose_params=d["hand"],
                        scale_params=scale,
                        shape_params=shape,
                        expr_params=expr,
                        return_keypoints=True,
                    )
                    w, h = d["size"]
                    f = float(d["tg"].fit.focal_px)

                    def proj(X: Any, d: dict[str, Any] = d, f: float = f, w: int = w, h: int = h):
                        cam = X @ d["R"].T + d["t"] + 0.05 * d["shift"]
                        z = cam[:, 2].clamp(min=1e-3)
                        return f * cam[:, 0] / z + w / 2.0, f * cam[:, 1] / z + h / 2.0

                    u, v = proj(out[0][0])
                    if len(d["rim"]):
                        ur, vr = u[d["rim"]], v[d["rim"]]
                        g_rim = torch.stack([ur / (w - 1) * 2 - 1, vr / (h - 1) * 2 - 1], -1)
                        on_line = torch.nn.functional.grid_sample(
                            d["dt_line"], g_rim[None, None], align_corners=True
                        )
                        loss = loss + (on_line**2).mean()
                    if len(d["kp_mhr"]):
                        ku, kv = proj(out[1][0][d["kp_mhr"]])
                        kerr = (torch.stack([ku, kv], -1) - d["kp_xy"]) ** 2
                        loss = loss + REFINE_KEYPOINT_WEIGHT * kerr.sum(-1).mean()
                    grid = torch.stack([u / (w - 1) * 2 - 1, v / (h - 1) * 2 - 1], -1)[None, None]
                    outside = torch.nn.functional.grid_sample(d["dt"], grid, align_corners=True)
                    loss = loss + (outside**2).mean()
                    if len(d["contour"]) and len(d["rim"]):
                        rim_uv = torch.stack([u[d["rim"]], v[d["rim"]]], -1)
                        gap = torch.cdist(d["contour"], rim_uv).min(dim=1).values
                        loss = loss + REFINE_COVERAGE_WEIGHT * (gap**2).mean()
                prior = ((shape - shape0) ** 2).sum() + ((scale - scale0) ** 2).sum()
                (loss / len(terms) + REFINE_PRIOR_WEIGHT * prior).backward()
                opt.step()
    finally:
        for p, flag in zip(head.parameters(), flags, strict=True):
            p.requires_grad_(flag)
    new_shape = shape.detach().cpu().numpy()[0].astype(np.float64)
    new_scale = scale.detach().cpu().numpy()[0].astype(np.float64)
    shifts = {d["tg"].fit.view: 0.05 * d["shift"].detach().cpu().numpy() for d in terms}
    after = iou_of(new_shape, new_scale, shifts)
    mean_b, mean_a = float(np.mean(list(before.values()))), float(np.mean(list(after.values())))
    worst = min(after[v] - before[v] for v in after)
    vol_change = volume_per_stature3(new_shape, new_scale) / vol_before - 1.0
    reasons = []
    if not mean_a > mean_b:
        reasons.append(f"mean IoU {mean_b:.3f} -> {mean_a:.3f}")
    if worst < -REFINE_MAX_VIEW_DROP:
        reasons.append(f"one photo lost {-worst:.3f} IoU")
    if abs(vol_change) > REFINE_MAX_VOLUME_CHANGE:
        reasons.append(
            f"body volume at equal stature {100 * vol_change:+.0f} % (the fit follows loose "
            "clothing; photograph in tight clothes)"
        )
    accepted = not reasons
    for v in before:
        info["views"][v] = {"iou_before": round(before[v], 4), "iou_after": round(after[v], 4)}
    info.update(
        {
            "accepted": bool(accepted),
            "mean_iou_before": round(mean_b, 4),
            "mean_iou_after": round(mean_a, 4),
            "max_shape_change": round(float(np.abs(new_shape - fused.shape).max()), 4),
            "max_scale_change": round(float(np.abs(new_scale - fused.scale).max()), 4),
            "volume_change_pct": round(100.0 * vol_change, 1),
            "seconds": round(time.time() - t0, 1),
        }
    )
    if not accepted:
        info["reason"] = "; ".join(reasons)
        return fused, info
    return FusedParams(new_shape, new_scale, dict(fused.weights)), info


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def face_depth_buffer(
    vertices_cam: np.ndarray, faces: np.ndarray, focal_px: float, shape: tuple[int, int]
) -> np.ndarray:
    """Per-pixel depth of the nearest face, stored as that face's FARTHEST vertex depth.

    Faces are drawn far to near (painter's order by mean depth). Storing the
    farthest depth makes a point on the visible face pass ``z <= zbuf + tol``
    whatever the face's slant, while anything behind a real occluder (an arm
    in front of the trunk) still fails.
    """
    h, w = shape
    uv = project(vertices_cam, focal_px, w, h)
    F = np.asarray(faces)
    zmean = vertices_cam[F, 2].mean(axis=1)
    zmax = vertices_cam[F, 2].max(axis=1)
    zbuf = np.full((h, w), np.inf, np.float32)
    tri = np.round(uv[F] * 16).astype(np.int32)
    for i in np.argsort(-zmean):  # far first, near overwrite
        cv2.fillConvexPoly(zbuf, tri[i], float(zmax[i]), lineType=cv2.LINE_8, shift=4)
    return zbuf


def vertex_colors(
    fits: list[ViewMeshFit],
    images: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    faces: np.ndarray,
    *,
    depth_tol_m: float = 0.015,
    erode_px: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """RGB per vertex from the photos that see it (all MHR fits share the vertex order).

    A vertex takes the colour of every photo where it is in front (depth
    buffer of that photo's own fit), inside the eroded silhouette and facing
    the camera, weighted by cos^2 of the viewing angle; vertices no photo sees
    (soles, top of the head, armpits) get their neighbours' colour.
    Returns ``(colors uint8 (N, 3), seen bool (N,))``.
    """
    F = np.asarray(faces, dtype=np.int64)
    n_vert = len(fits[0].vertices_cam)
    acc = np.zeros((n_vert, 3))
    wsum = np.zeros(n_vert)
    for fit in fits:
        img, mask = images.get(fit.view), masks.get(fit.view)
        if img is None or mask is None or len(fit.vertices_cam) != n_vert:
            continue
        h, w = mask.shape
        V = fit.vertices_cam
        zbuf = face_depth_buffer(V, F, fit.focal_px, (h, w))
        inside = (
            cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=erode_px) > 0
        )
        uv = project(V, fit.focal_px, w, h)
        px = np.clip(np.round(uv[:, 0]).astype(int), 0, w - 1)
        py = np.clip(np.round(uv[:, 1]).astype(int), 0, h - 1)
        n = vertex_normals(V, F)
        if np.mean(np.einsum("ij,ij->i", n, V - V.mean(axis=0))) < 0:
            n = -n  # outward
        to_cam = -V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
        cos = np.einsum("ij,ij->i", n, to_cam)
        ok = (V[:, 2] <= zbuf[py, px] + depth_tol_m) & inside[py, px] & (cos > MIN_VIEW_COS)
        smooth = cv2.GaussianBlur(img, (5, 5), 0)
        rgb = smooth[py, px, ::-1].astype(np.float64)
        wgt = np.where(ok, cos**2, 0.0)
        acc += rgb * wgt[:, None]
        wsum += wgt
    seen = wsum > 0
    colors = np.zeros((n_vert, 3))
    colors[seen] = acc[seen] / wsum[seen, None]
    if seen.any() and not seen.all():
        # Spread colours into unseen vertices along the mesh edges.
        a = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
        b = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
        filled = seen.copy()
        for _ in range(200):
            src = filled[b]
            if not src.any():
                break
            s_acc = np.zeros((n_vert, 3))
            s_cnt = np.zeros(n_vert)
            np.add.at(s_acc, a[src], colors[b[src]])
            np.add.at(s_cnt, a[src], 1.0)
            new = (~filled) & (s_cnt > 0)
            if not new.any():
                break
            colors[new] = s_acc[new] / s_cnt[new, None]
            filled |= new
            if filled.all():
                break
    return np.clip(np.round(colors), 0, 255).astype(np.uint8), seen


def uv_layout(estimator: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """MHR texture coordinates (``(T, 2)``, 0-1, v up) and per-face texcoord indices."""
    try:
        mesh = estimator.model.head_pose.mhr.character_torch.mesh
        return _np(mesh.texcoords), _np(mesh.texcoord_faces, np.int64)
    except AttributeError:
        return None


def skinning(estimator: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """MHR linear-blend-skinning triplets ``(vertex, joint, weight)``."""
    try:
        lbs = estimator.model.head_pose.mhr.character_torch.linear_blend_skinning
        return (
            _np(lbs.vert_indices_flattened, np.int64),
            _np(lbs.skin_indices_flattened, np.int64),
            _np(lbs.skin_weights_flattened, np.float32),
        )
    except AttributeError:
        return None


def _push_pull(img: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Fill texels with zero weight from coarser averages (no holes, no black seams)."""
    if min(img.shape[:2]) <= 1 or np.all(weight > 0):
        return img
    h, w = weight.shape
    small_w = cv2.resize(weight, ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA)
    small = np.asarray(
        cv2.resize(img * weight[..., None], small_w.shape[::-1], interpolation=cv2.INTER_AREA),
        dtype=np.float32,
    )
    ok = small_w > 1e-6
    small[ok] = small[ok] / np.asarray(small_w, dtype=np.float32)[ok, None]
    filled = _push_pull(small, (small_w > 1e-6).astype(np.float32))
    up = cv2.resize(filled, (w, h), interpolation=cv2.INTER_LINEAR)
    out = img.copy()
    out[weight <= 0] = up[weight <= 0]
    return out


def sample_bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear samples ``(n, channels)`` of ``img`` at pixel coordinates (clamped)."""
    h, w = img.shape[:2]
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, w - 1.001)
    y = np.clip(np.asarray(y, dtype=np.float64), 0.0, h - 1.001)
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    im = img.astype(np.float64).reshape(h, w, -1)
    return (
        im[y0, x0] * (1 - fx) * (1 - fy)
        + im[y0, x0 + 1] * fx * (1 - fy)
        + im[y0 + 1, x0] * (1 - fx) * fy
        + im[y0 + 1, x0 + 1] * fx * fy
    )


def bake_texture(
    fits: list[ViewMeshFit],
    images: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    faces: np.ndarray,
    texcoords: np.ndarray,
    texcoord_faces: np.ndarray,
    *,
    size: int = 2048,
    depth_tol_m: float = 0.015,
    erode_px: int = 6,
) -> tuple[np.ndarray, float]:
    """Texture (``size`` x ``size`` RGB) of the body from the photos, on the MHR UV map.

    Every texel is a point of one face; in each photo where that point is in
    front (depth buffer of the photo's own fit), inside the eroded silhouette
    and facing the camera, the photo colour is taken with weight cos^2 of the
    viewing angle. Texels no photo sees are filled from their surroundings.
    Returns the texture and the fraction of the UV area that a photo saw.
    """
    F = np.asarray(faces, dtype=np.int64)
    TF = np.asarray(texcoord_faces, dtype=np.int64)
    uvpix = np.stack([texcoords[:, 0] * size, (1.0 - texcoords[:, 1]) * size], 1)
    fid = np.full((size, size), -1, np.int32)
    tri = np.round(uvpix[TF] * 16).astype(np.int32)
    for i in range(len(F)):
        cv2.fillConvexPoly(fid, tri[i], i, lineType=cv2.LINE_8, shift=4)
    ys, xs = np.nonzero(fid >= 0)
    f = fid[ys, xs]
    a, b, c = uvpix[TF[f, 0]], uvpix[TF[f, 1]], uvpix[TF[f, 2]]
    pt = np.stack([xs + 0.5, ys + 0.5], 1)
    v0, v1, v2 = b - a, c - a, pt - a
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    l1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
    l2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    bary = np.clip(np.stack([1.0 - l1 - l2, l1, l2], 1), 0.0, 1.0)
    bary /= bary.sum(axis=1, keepdims=True)
    acc = np.zeros((len(f), 3))
    wsum = np.zeros(len(f))
    for fit in fits:
        img, mask = images.get(fit.view), masks.get(fit.view)
        if img is None or mask is None:
            continue
        h, w = mask.shape
        V = fit.vertices_cam
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
        if np.mean(np.einsum("ij,ij->i", fn, V[F].mean(axis=1) - V.mean(axis=0))) < 0:
            fn = -fn
        P = np.einsum("nk,nkd->nd", bary, V[F[f]])
        uv = project(P, fit.focal_px, w, h)
        px = np.clip(np.round(uv[:, 0]).astype(int), 0, w - 1)
        py = np.clip(np.round(uv[:, 1]).astype(int), 0, h - 1)
        zbuf = face_depth_buffer(V, F, fit.focal_px, (h, w))
        inside = (
            cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=erode_px) > 0
        )
        to_cam = -P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
        cos = np.einsum("ij,ij->i", fn[f], to_cam)
        ok = (P[:, 2] <= zbuf[py, px] + depth_tol_m) & inside[py, px] & (cos > MIN_VIEW_COS)
        if not ok.any():
            continue
        rgb = sample_bilinear(img, uv[:, 0], uv[:, 1])[:, ::-1]
        wgt = np.where(ok, cos**2, 0.0)
        acc += rgb * wgt[:, None]
        wsum += wgt
    tex = np.zeros((size, size, 3), np.float32)
    weight = np.zeros((size, size), np.float32)
    seen = wsum > 0
    tex[ys[seen], xs[seen]] = (acc[seen] / wsum[seen, None]).astype(np.float32)
    weight[ys[seen], xs[seen]] = 1.0
    coverage = float(seen.sum()) / max(len(f), 1)
    tex = _push_pull(tex, weight)
    return np.clip(np.round(tex), 0, 255).astype(np.uint8), coverage


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------


def write_textured_obj(
    path: Path | str,
    vertices: np.ndarray,
    faces: np.ndarray,
    texcoords: np.ndarray,
    texcoord_faces: np.ndarray,
    texture_name: str,
) -> None:
    """OBJ + MTL with the photo texture (opens textured in Blender and MeshLab)."""
    path = Path(path)
    mtl = path.with_suffix(".mtl")
    mtl.write_text(
        f"newmtl subject\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nmap_Kd {texture_name}\n", encoding="utf-8"
    )
    lines = [f"mtllib {mtl.name}", "usemtl subject"]
    lines += [f"v {x:.4f} {y:.4f} {z:.4f}" for x, y, z in np.asarray(vertices, dtype=np.float64)]
    lines += [f"vt {u:.6f} {v:.6f}" for u, v in np.asarray(texcoords, dtype=np.float64)]
    F = np.asarray(faces, dtype=np.int64) + 1
    TF = np.asarray(texcoord_faces, dtype=np.int64) + 1
    lines += [
        f"f {a}/{ta} {b}/{tb} {c}/{tc}" for (a, b, c), (ta, tb, tc) in zip(F, TF, strict=True)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_obj_uv(path: Path | str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vertices, faces, texcoords and per-face texcoord indices of a textured OBJ."""
    verts, uvs, faces, tfaces = [], [], [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            verts.append([float(v) for v in line.split()[1:4]])
        elif line.startswith("vt "):
            uvs.append([float(v) for v in line.split()[1:3]])
        elif line.startswith("f "):
            corners = [c.split("/") for c in line.split()[1:4]]
            faces.append([int(c[0]) - 1 for c in corners])
            tfaces.append([int(c[1]) - 1 if len(c) > 1 and c[1] else -1 for c in corners])
    return (
        np.asarray(verts),
        np.asarray(faces, dtype=np.int64),
        np.asarray(uvs),
        np.asarray(tfaces, dtype=np.int64),
    )


def write_obj(
    path: Path | str,
    vertices: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray | None = None,
) -> None:
    """Wavefront OBJ (vertex unit as given; vailá writes centimetres).

    ``colors`` (uint8 RGB per vertex) go after the coordinates (``v x y z r g b``,
    0-1), the vertex-colour extension MeshLab and Blender read.
    """
    V = np.asarray(vertices, dtype=np.float64)
    if colors is None:
        lines = [f"v {x:.4f} {y:.4f} {z:.4f}" for x, y, z in V]
    else:
        C = np.asarray(colors, dtype=np.float64) / 255.0
        lines = [
            f"v {x:.4f} {y:.4f} {z:.4f} {r:.3f} {g:.3f} {b:.3f}"
            for (x, y, z), (r, g, b) in zip(V, C, strict=True)
        ]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in np.asarray(faces, dtype=np.int64)]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_obj(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    V, F, _C = read_obj_colors(path)
    return V, F


def read_obj_colors(path: Path | str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Vertices, faces and, when every vertex has one, the uint8 RGB vertex colours."""
    verts, cols, faces = [], [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            vals = line.split()[1:]
            verts.append([float(v) for v in vals[:3]])
            if len(vals) >= 6:
                cols.append([float(v) for v in vals[3:6]])
        elif line.startswith("f "):
            faces.append([int(v.split("/")[0]) - 1 for v in line.split()[1:4]])
    colors = None
    if cols and len(cols) == len(verts):
        colors = np.clip(np.round(np.asarray(cols) * 255.0), 0, 255).astype(np.uint8)
    return np.asarray(verts), np.asarray(faces, dtype=np.int64), colors


def fit_overlay(
    image_bgr: np.ndarray, fit: ViewMeshFit, faces: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """Mesh outline (green) over the silhouette outline (red)."""
    h, w = mask.shape
    sil = rasterize(fit.vertices_cam, faces, fit.focal_px, (h, w), 1.0).astype(np.uint8)
    out = image_bgr.copy()
    for m, color in ((mask.astype(np.uint8), (0, 0, 255)), (sil, (0, 220, 0))):
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, contours, -1, color, 2)
    text = f"{fit.view} IoU {fit.iou or 0.0:.2f} yaw err {fit.yaw_error_deg or 0.0:+.0f}"
    cv2.putText(out, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 160, 0), 3)
    return out
