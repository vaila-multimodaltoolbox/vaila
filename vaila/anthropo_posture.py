"""
================================================================================
Script: anthropo_posture.py
================================================================================

vailá - Multimodal Toolbox
© Paulo Santiago, Guilherme Cesar, Ligia Mochida, Bruno Bedo
https://github.com/vaila-multimodaltoolbox/vaila
Please see AUTHORS for contributors.

================================================================================
Author: Paulo Santiago
Version: 0.4.19
Created: 09 December 2026
Update Date: 09 December 2026

================================================================================
Description
================================================================================

Photogrammetric Postural Alignment Screening + Static 3D CoM-to-BoS Projection
(static balance proxy) for ``anthropometry_photos.py``.

Reuses exclusively the 2D COCO-17 keypoints, segmentation silhouettes, and
optional scaled standing 3D MHR mesh already computed in the anthropometry
pipeline (no additional neural networks).

Methodological boundaries & clinical terminology:
- Always identified as Photogrammetric Postural Alignment Screening / Triagem
  de Alinhamento Postural (Fotogrametria).
- NOT clinical posturography or stabilometry (which require time-series CoP
  from force plates). The 3D mesh centre-of-mass projection onto the plantar
  convex hull is reported explicitly as a Static 3D CoM-to-BoS Projection
  (static balance proxy).
- Unreliable markerless variables in clothed full-body photographs are
  intentionally excluded: sagittal pelvic tilt (ASIS-PSIS), radiological Cobb
  angle, and rearfoot varus/valgus.

================================================================================
License
================================================================================

GNU Affero General Public License v3.0 - https://www.gnu.org/licenses/agpl-3.0.html
"""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial import ConvexHull, QhullError

try:
    from . import anthropo_geometry as geo
    from . import anthropo_views as av
except ImportError:
    import anthropo_geometry as geo  # ty: ignore[unresolved-import]
    import anthropo_views as av  # ty: ignore[unresolved-import]

POSTURE_SCHEMA = "vaila.anthropo_posture/1.0"

SCREENING_TITLE_EN = "Photogrammetric Postural Alignment Screening"
SCREENING_TITLE_PT = "Triagem de Alinhamento Postural (Fotogrametria)"
COM_TITLE_EN = "Static 3D CoM-to-BoS Projection (static balance proxy)"
COM_TITLE_PT = "Projeção Estática 3D CoM-BoS (proxy estático de equilíbrio)"

DISCLAIMER_EN = (
    "Photogrammetric Postural Alignment Screening and Static 3D CoM-to-BoS Projection "
    "(static balance proxy). This is NOT clinical posturography or stabilometry (which "
    "require centre-of-pressure time series on a force platform) and does NOT estimate "
    "unreliable markerless variables such as sagittal pelvic tilt (ASIS-PSIS), "
    "radiological Cobb angle, or rearfoot varus/valgus."
)
DISCLAIMER_PT = (
    "Triagem de Alinhamento Postural (Fotogrametria) e Projeção Estática 3D CoM-BoS "
    "(proxy estático de equilíbrio). Isto NÃO é posturografia clínica nem estabilometria "
    "(que exigem séries temporais do centro de pressão em plataforma de força) e NÃO "
    "estima variáveis sem confiabilidade markerless como inclinação pélvica sagital "
    "(EIAS-EIPS), ângulo de Cobb radiológico ou valgo/varo de retropé."
)

EXCLUDED_UNRELIABLE_VARIABLES: tuple[str, ...] = (
    "sagittal_pelvic_tilt_asis_psis",
    "cobb_angle",
    "rearfoot_valgus_varus",
)

# Noise & protocol thresholds (first-principles physical constants)
KP_LOC_SD_PX = 2.5
UNCALIBRATED_ROLL_SD_DEG = 1.0
A_POSE_ABDUCTION_THRESHOLD_DEG = 20.0
PLANTAR_FLOOR_BAND_CM = 2.5
DORSAL_RMS_LOOSE_CM = 2.0
HAIR_STEP_THRESHOLD_CM = 2.2
NEAR_BOS_BOUNDARY_CM = 1.5
VALID_VERTICAL_VIEWS = av.VIEW_NAMES + ("frontal_relaxed",)

VerticalRef = tuple[str, float, float, float, float]


@dataclass(frozen=True)
class PostureMetricDef:
    id: str
    plane: str  # frontal | sagittal | 3d_static
    unit: str
    label_en: str
    label_pt: str
    roll_invariant: bool = False


POSTURE_METRIC_DEFS: tuple[PostureMetricDef, ...] = (
    PostureMetricDef(
        "head_tilt_deg",
        "frontal",
        "deg",
        "Head lateral tilt (+ left higher)",
        "Inclinação lateral da cabeça (+ esq. mais alta)",
        False,
    ),
    PostureMetricDef(
        "shoulder_level_deg",
        "frontal",
        "deg",
        "Shoulder girdle obliquity (+ left higher)",
        "Desnível dos ombros em ângulo (+ esq. mais alto)",
        False,
    ),
    PostureMetricDef(
        "shoulder_diff_cm",
        "frontal",
        "cm",
        "Shoulder height difference (+ left higher)",
        "Diferença vertical dos ombros (+ esq. mais alto)",
        False,
    ),
    PostureMetricDef(
        "pelvic_obliquity_deg",
        "frontal",
        "deg",
        "Pelvic obliquity (+ left hip higher)",
        "Obliquidade pélvica (+ quadril esq. mais alto)",
        False,
    ),
    PostureMetricDef(
        "hip_diff_cm",
        "frontal",
        "cm",
        "Hip height difference (+ left hip higher)",
        "Diferença vertical dos quadris (+ esq. mais alto)",
        False,
    ),
    PostureMetricDef(
        "shoulder_vs_pelvis_deg",
        "frontal",
        "deg",
        "Shoulder-to-pelvis relative angle (roll-invariant)",
        "Ângulo relativo ombros vs pelve (invariante ao roll)",
        True,
    ),
    PostureMetricDef(
        "trunk_lateral_shift_cm",
        "frontal",
        "cm",
        "Trunk lateral shift vs pelvis (+ left)",
        "Deslocamento lateral do tronco vs pelve (+ esquerda)",
        False,
    ),
    PostureMetricDef(
        "trunk_lateral_lean_deg",
        "frontal",
        "deg",
        "Trunk lateral lean vs vertical (+ left)",
        "Inclinação lateral do tronco vs vertical (+ esquerda)",
        False,
    ),
    PostureMetricDef(
        "knee_fppa_l_deg",
        "frontal",
        "deg",
        "Left knee FPPA (+ medial / valgus tendency)",
        "FPPA joelho esquerdo (+ tendência medial / valgo)",
        True,
    ),
    PostureMetricDef(
        "knee_fppa_r_deg",
        "frontal",
        "deg",
        "Right knee FPPA (+ medial / valgus tendency)",
        "FPPA joelho direito (+ tendência medial / valgo)",
        True,
    ),
    PostureMetricDef(
        "head_protraction_deg",
        "sagittal",
        "deg",
        "Head protraction proxy, ear-shoulder (+ anterior)",
        "Protração cefálica (proxy orelha-ombro, + anterior)",
        False,
    ),
    PostureMetricDef(
        "plumb_ear_ap_cm",
        "sagittal",
        "cm",
        "Ear AP offset to ankle plumb line (+ anterior)",
        "Desvio AP da orelha à linha de prumo (+ anterior)",
        False,
    ),
    PostureMetricDef(
        "plumb_shoulder_ap_cm",
        "sagittal",
        "cm",
        "Shoulder AP offset to ankle plumb line (+ anterior)",
        "Desvio AP do ombro à linha de prumo (+ anterior)",
        False,
    ),
    PostureMetricDef(
        "plumb_hip_ap_cm",
        "sagittal",
        "cm",
        "Hip AP offset to ankle plumb line (+ anterior)",
        "Desvio AP do quadril à linha de prumo (+ anterior)",
        False,
    ),
    PostureMetricDef(
        "plumb_knee_ap_cm",
        "sagittal",
        "cm",
        "Knee AP offset to ankle plumb line (+ anterior)",
        "Desvio AP do joelho à linha de prumo (+ anterior)",
        False,
    ),
    PostureMetricDef(
        "knee_sagittal_l_deg",
        "sagittal",
        "deg",
        "Left knee sagittal angle (+ flexion / - recurvatum)",
        "Joelho esquerdo sagital (+ flexão / - recurvatum)",
        True,
    ),
    PostureMetricDef(
        "knee_sagittal_r_deg",
        "sagittal",
        "deg",
        "Right knee sagittal angle (+ flexion / - recurvatum)",
        "Joelho direito sagital (+ flexão / - recurvatum)",
        True,
    ),
    PostureMetricDef(
        "thoracic_kyphosis_index",
        "sagittal",
        "%",
        "Thoracic kyphosis dorsal index (flexicurve proxy)",
        "Índice de cifose torácica dorsal (proxy flexicurva)",
        True,
    ),
    PostureMetricDef(
        "lumbar_lordosis_index",
        "sagittal",
        "%",
        "Lumbar lordosis dorsal index (flexicurve proxy)",
        "Índice de lordose lombar dorsal (proxy flexicurva)",
        True,
    ),
    PostureMetricDef(
        "com_bos_ap_cm",
        "3d_static",
        "cm",
        "3D CoM AP offset from BoS centroid (+ anterior)",
        "Projeção AP do CoM 3D ao centroide da BoS (+ anterior)",
        True,
    ),
    PostureMetricDef(
        "com_bos_ml_cm",
        "3d_static",
        "cm",
        "3D CoM ML offset from BoS centroid (+ anatomical left)",
        "Projeção ML do CoM 3D ao centroide da BoS (+ esquerda anat.)",
        True,
    ),
    PostureMetricDef(
        "com_within_bos",
        "3d_static",
        "bool",
        "3D CoM projection inside BoS convex hull",
        "Projeção do CoM 3D dentro da base de suporte (BoS)",
        True,
    ),
)
POSTURE_DEFS_BY_ID: dict[str, PostureMetricDef] = {d.id: d for d in POSTURE_METRIC_DEFS}


def _round_any(v: Any) -> Any:
    if isinstance(v, bool | np.bool_):
        return bool(v)
    if isinstance(v, float | np.floating):
        fv = float(v)
        return None if not math.isfinite(fv) else round(fv, 3)
    if isinstance(v, int | np.integer):
        return int(v)
    if isinstance(v, list | tuple):
        return [_round_any(x) for x in v]
    if isinstance(v, dict):
        return {k: _round_any(x) for k, x in v.items()}
    return v


@dataclass
class PostureMetric:
    id: str
    value: float | bool
    sd: float
    confidence: str  # high | medium | low
    method: str
    flags: list[str] = field(default_factory=list)
    views_used: list[str] = field(default_factory=list)
    sources: dict[str, Any] = field(default_factory=dict)

    @property
    def definition(self) -> PostureMetricDef:
        return POSTURE_DEFS_BY_ID[self.id]

    def to_dict(self) -> dict[str, Any]:
        d = self.definition
        val: float | bool
        if isinstance(self.value, bool | np.bool_) or d.unit == "bool":
            val = bool(self.value)
        else:
            val = round(float(self.value), 2)
        return {
            "id": self.id,
            "plane": d.plane,
            "label_en": d.label_en,
            "label_pt": d.label_pt,
            "value": val,
            "sd": round(float(self.sd), 2),
            "unit": d.unit,
            "confidence": self.confidence,
            "flags": sorted(set(self.flags)),
            "method": self.method,
            "views_used": list(self.views_used),
            "sources": {k: _round_any(v) for k, v in self.sources.items()},
        }


# ---------------------------------------------------------------------------
# Confidence & uncertainty helpers
# ---------------------------------------------------------------------------


_CONF_RANK = {"low": 0, "medium": 1, "high": 2}


def _cap_confidence(conf: str, cap: str) -> str:
    return cap if _CONF_RANK.get(conf, 0) > _CONF_RANK.get(cap, 0) else conf


def _confidence_from(confs: Sequence[float], *, flags: Sequence[str] = ()) -> str:
    min_c = min(confs) if confs else 0.0
    if "arms_touching_trunk" in flags and "thoracic" in " ".join(flags):
        base = "low"
    elif "contralateral_kp_fallback" in flags:
        base = "low" if min_c < 0.5 else "medium"
    elif min_c >= 0.70:
        base = "high"
    elif min_c >= 0.45:
        base = "medium"
    else:
        base = "low"
    if any(
        f in flags
        for f in ("a_pose_abduction", "loose_clothing_or_hair_dorsum", "arm_occludes_dorsum")
    ):
        return _cap_confidence(base, "low")
    if "eyes_fallback" in flags:
        return _cap_confidence(base, "medium")
    return base


def _kp_sd_px(conf: float) -> float:
    return KP_LOC_SD_PX / max(0.35, min(1.0, float(conf)))


def _px_per_cm(a: av.ViewAnalysis) -> tuple[float, float]:
    """Return ``(px_per_cm, rel_scale_sd)`` for *a*."""
    if a.scale is not None and a.scale.px_per_cm > 0:
        rel = max(0.01, float(a.scale.residual_px) / max(1.0, a.scale.px_per_cm * 150.0))
        return float(a.scale.px_per_cm), rel
    return max(1.0, a.person_height_px / 170.0), 0.05


# ---------------------------------------------------------------------------
# Vertical calibration & camera roll de-rotation
# ---------------------------------------------------------------------------


def parse_vertical_reference(text: str) -> list[VerticalRef]:
    """Parse one or ``;``-separated ``VIEW:x1,y1,x2,y2`` true-vertical references."""
    out: list[VerticalRef] = []
    for chunk in text.split(";"):
        part = chunk.strip()
        if not part:
            continue
        try:
            view, rest = part.split(":", 1)
            nums = [float(v.strip()) for v in rest.split(",")]
        except ValueError as exc:
            raise ValueError(f"vertical-reference must be VIEW:x1,y1,x2,y2 ({exc})") from exc
        view = view.strip()
        if view not in VALID_VERTICAL_VIEWS or len(nums) != 4:
            raise ValueError(
                f"vertical-reference: VIEW must be in {VALID_VERTICAL_VIEWS} with 4 numbers"
            )
        length = math.hypot(nums[2] - nums[0], nums[3] - nums[1])
        dy = abs(nums[3] - nums[1])
        if length < 20.0 or dy < 5.0:
            raise ValueError("vertical-reference segment must span at least 20 px vertically")
        out.append((view, nums[0], nums[1], nums[2], nums[3]))
    return out


def vertical_roll_rad(ref: VerticalRef) -> float:
    """Camera roll angle ``psi`` (rad) so de-rotating by ``psi`` makes ``ref`` vertical."""
    _view, x1, y1, x2, y2 = ref
    if y2 < y1:
        x1, y1, x2, y2 = x2, y2, x1, y1
    return math.atan2(x2 - x1, y2 - y1)


def derotate_points(pts: np.ndarray, image_shape: tuple[int, int], roll_rad: float) -> np.ndarray:
    """Rigidly de-rotate 2D image coordinates ``(N, 2)`` around the image centre."""
    arr = np.asarray(pts, dtype=np.float64).copy()
    if abs(roll_rad) < 1e-12:
        return arr
    h, w = image_shape[:2]
    cx, cy = w / 2.0, h / 2.0
    dx = arr[..., 0] - cx
    dy = arr[..., 1] - cy
    c = math.cos(roll_rad)
    s = math.sin(roll_rad)
    arr[..., 0] = cx + dx * c - dy * s
    arr[..., 1] = cy + dx * s + dy * c
    return arr


def rerotate_point(
    pt: tuple[float, float], image_shape: tuple[int, int], roll_rad: float
) -> tuple[float, float]:
    """Inverse of :func:`derotate_points` for overlay drawing."""
    if abs(roll_rad) < 1e-12:
        return float(pt[0]), float(pt[1])
    res = derotate_points(np.array([[pt[0], pt[1]]], dtype=np.float64), image_shape, -roll_rad)
    return float(res[0, 0]), float(res[0, 1])


@dataclass
class _CalView:
    name: str
    analysis: av.ViewAnalysis
    kps: np.ndarray  # (17, 3) calibrated x, y, conf
    roll_rad: float
    vertical_calibrated: bool
    px_per_cm: float
    rel_scale_sd: float


def _make_cal_view(name: str, analysis: av.ViewAnalysis, vref: VerticalRef | None) -> _CalView:
    roll = vertical_roll_rad(vref) if vref is not None else 0.0
    kps = np.asarray(analysis.keypoints, dtype=np.float64).copy()
    kps[:, :2] = derotate_points(kps[:, :2], analysis.image_shape, roll)
    px_cm, rel = _px_per_cm(analysis)
    return _CalView(
        name=name,
        analysis=analysis,
        kps=kps,
        roll_rad=roll,
        vertical_calibrated=vref is not None,
        px_per_cm=px_cm,
        rel_scale_sd=rel,
    )


def _kp_get(cv: _CalView, name: str, min_conf: float = 0.35) -> tuple[np.ndarray, float] | None:
    idx = geo.COCO[name]
    row = cv.kps[idx]
    if not (np.isfinite(row[0]) and np.isfinite(row[1]) and float(row[2]) >= min_conf):
        return None
    return row[:2].copy(), float(row[2])


def wrap_deg_180(angle_deg: float) -> float:
    """Wrap an angle into ``(-180, 180]`` degrees."""
    wrapped = (float(angle_deg) + 180.0) % 360.0 - 180.0
    return 180.0 if wrapped == -180.0 else wrapped


# ---------------------------------------------------------------------------
# Protocol detectors: A-pose abduction & sagittal facing direction
# ---------------------------------------------------------------------------


def arm_abduction_angles_deg(kps: np.ndarray) -> dict[str, Any]:
    """Shoulder-elbow abduction angles (deg) relative to trunk vertical axis."""
    k = np.asarray(kps, dtype=np.float64)

    def ok(name: str, mc: float = 0.3) -> np.ndarray | None:
        r = k[geo.COCO[name]]
        return r[:2] if np.isfinite(r[0]) and np.isfinite(r[1]) and r[2] >= mc else None

    ls, rs = ok("left_shoulder"), ok("right_shoulder")
    lh, rh = ok("left_hip"), ok("right_hip")
    if ls is not None and rs is not None and lh is not None and rh is not None:
        v_trunk = 0.5 * (lh + rh) - 0.5 * (ls + rs)
    else:
        v_trunk = np.array([0.0, 1.0], dtype=np.float64)
    n_t = float(np.linalg.norm(v_trunk))
    v_trunk = v_trunk / n_t if n_t > 1e-6 else np.array([0.0, 1.0])

    angles: dict[str, float | None] = {"left": None, "right": None}
    for side in ("left", "right"):
        s, el = ok(f"{side}_shoulder"), ok(f"{side}_elbow")
        if s is None or el is None:
            continue
        arm = el - s
        n_a = float(np.linalg.norm(arm))
        if n_a > 1e-6:
            c = float(np.clip(np.dot(arm / n_a, v_trunk), -1.0, 1.0))
            angles[side] = round(math.degrees(math.acos(c)), 1)
    vals = [v for v in angles.values() if v is not None]
    max_deg = max(vals) if vals else None
    return {
        "left_deg": angles["left"],
        "right_deg": angles["right"],
        "max_deg": max_deg,
        "is_abducted": bool(max_deg is not None and max_deg >= A_POSE_ABDUCTION_THRESHOLD_DEG),
    }


def detect_lateral_facing(a: av.ViewAnalysis) -> tuple[int, str]:
    """Infer anterior facing direction in a lateral view: ``+1`` (+x right), ``-1`` (-x left)."""
    k = np.asarray(a.keypoints, dtype=np.float64)
    ant_xs = [
        float(k[geo.COCO[n], 0])
        for n in ("nose", "left_eye", "right_eye")
        if np.isfinite(k[geo.COCO[n], 0]) and k[geo.COCO[n], 2] >= 0.35
    ]
    post_xs = [
        float(k[geo.COCO[n], 0])
        for n in ("left_ear", "right_ear", "left_shoulder", "right_shoulder")
        if np.isfinite(k[geo.COCO[n], 0]) and k[geo.COCO[n], 2] >= 0.35
    ]
    if ant_xs and post_xs:
        dx = float(np.mean(ant_xs) - np.mean(post_xs))
        if abs(dx) > 2.0:
            return (1 if dx > 0 else -1), "face_keypoints"

    # Fallback: foot mask overhang vs ankle x near the bottom of the mask.
    ankles = [
        k[geo.COCO[n], :2]
        for n in ("left_ankle", "right_ankle")
        if np.isfinite(k[geo.COCO[n], 0]) and k[geo.COCO[n], 2] >= 0.35
    ]
    ys, xs = np.nonzero(a.mask)
    if ankles and len(ys) > 0:
        y_ank = float(np.mean([p[1] for p in ankles]))
        x_ank = float(np.mean([p[0] for p in ankles]))
        foot_xs = xs[ys >= y_ank]
        if len(foot_xs) >= 10:
            overhang_right = float(foot_xs.max()) - x_ank
            overhang_left = x_ank - float(foot_xs.min())
            if abs(overhang_right - overhang_left) > 3.0:
                return (1 if overhang_right > overhang_left else -1), "foot_mask_fallback"

    return (1 if a.view == "lateral_right" else -1), "view_name_prior"


# ---------------------------------------------------------------------------
# Frontal / Posterior plane screening
# ---------------------------------------------------------------------------


def _frontal_pair_tilt(
    cv: _CalView,
    left_name: str,
    right_name: str,
    *,
    view_sign: int,
    extra_flags: Sequence[str] = (),
) -> tuple[PostureMetric, PostureMetric, float] | None:
    """Compute bilateral horizontal tilt (deg) and vertical difference (cm).

    Sign convention (+ = anatomical Left higher than anatomical Right):
    - In frontal/relaxed (``view_sign = +1``): anatomical left has larger ``x``;
    - In posterior (``view_sign = -1``): anatomical right has larger ``x``.
    In both views, image ``y`` increases downward so anatomical Left higher
    means ``y_left < y_right`` (``dy_up = y_right - y_left > 0``).
    """
    kp_l = _kp_get(cv, left_name)
    kp_r = _kp_get(cv, right_name)
    if kp_l is None or kp_r is None:
        return None
    p_l, c_l = kp_l
    p_r, c_r = kp_r
    dx_anat = float(view_sign) * float(p_l[0] - p_r[0])
    # Guard against posterior left/right keypoint swaps if width reverses unexpectedly
    if dx_anat <= 5.0:
        return None
    dy_up_px = float(p_r[1] - p_l[1])
    span_px = math.hypot(dx_anat, dy_up_px)
    tilt_deg = math.degrees(math.atan2(dy_up_px, dx_anat))
    diff_cm = dy_up_px / cv.px_per_cm

    sd_l = _kp_sd_px(c_l)
    sd_r = _kp_sd_px(c_r)
    sd_pair_px = math.hypot(sd_l, sd_r)
    kp_angle_sd = math.degrees(sd_pair_px / max(10.0, span_px))
    kp_diff_cm_sd = sd_pair_px / cv.px_per_cm

    flags = list(extra_flags)
    if not cv.vertical_calibrated:
        flags.append("vertical_uncalibrated")
        angle_sd = math.hypot(kp_angle_sd, UNCALIBRATED_ROLL_SD_DEG)
        diff_cm_sd = math.hypot(
            kp_diff_cm_sd,
            (span_px / cv.px_per_cm) * math.radians(UNCALIBRATED_ROLL_SD_DEG),
        )
    else:
        angle_sd = kp_angle_sd
        diff_cm_sd = math.hypot(kp_diff_cm_sd, abs(diff_cm) * cv.rel_scale_sd)

    conf = _confidence_from([c_l, c_r], flags=flags)
    method = "2d_keypoints_vertical_cal" if cv.vertical_calibrated else "2d_keypoints"
    src = {
        cv.name: {
            "angle_deg": round(tilt_deg, 2),
            "diff_cm": round(diff_cm, 2),
            "span_cm": round(span_px / cv.px_per_cm, 2),
        }
    }
    m_deg = PostureMetric("", tilt_deg, angle_sd, conf, method, flags, [cv.name], src)
    m_cm = PostureMetric("", diff_cm, diff_cm_sd, conf, method, flags, [cv.name], src)
    return m_deg, m_cm, kp_angle_sd


def _knee_fppa_in_view(cv: _CalView, side: str) -> PostureMetric | None:
    """Frontal Plane Projection Angle deviation from 180 deg (+ medial/valgus, - lateral/varus)."""
    other = "right" if side == "left" else "left"
    kp_h = _kp_get(cv, f"{side}_hip")
    kp_k = _kp_get(cv, f"{side}_knee")
    kp_a = _kp_get(cv, f"{side}_ankle")
    kp_ho = _kp_get(cv, f"{other}_hip", 0.25)
    kp_ao = _kp_get(cv, f"{other}_ankle", 0.25)
    if kp_h is None or kp_k is None or kp_a is None or kp_ho is None or kp_ao is None:
        return None
    H, ch = kp_h
    K, ck = kp_k
    A, ca = kp_a
    u = H - K
    v = A - K
    lu = float(np.linalg.norm(u))
    lv = float(np.linalg.norm(v))
    if lu < 10.0 or lv < 10.0:
        return None
    cos_a = float(np.clip(np.dot(u, v) / (lu * lv), -1.0, 1.0))
    dev_deg = 180.0 - math.degrees(math.acos(cos_a))

    # Signed side relative to hip-ankle axis compared with contralateral midline
    M_other = 0.5 * (kp_ho[0] + kp_ao[0])
    ha = A - H
    cross_k = ha[0] * (K[1] - H[1]) - ha[1] * (K[0] - H[0])
    cross_med = ha[0] * (M_other[1] - H[1]) - ha[1] * (M_other[0] - H[0])
    signed_deg = dev_deg if (cross_k * cross_med >= 0.0) else -dev_deg

    # Analytical error propagation from keypoint px noise on upper & lower segments
    sd_k = _kp_sd_px(ck)
    sd_h = _kp_sd_px(ch)
    sd_a = _kp_sd_px(ca)
    ang_sd = math.degrees(math.hypot((sd_k + sd_h) / lu, (sd_k + sd_a) / lv))
    mid = "knee_fppa_l_deg" if side == "left" else "knee_fppa_r_deg"
    conf = _confidence_from([ch, ck, ca])
    return PostureMetric(
        mid,
        signed_deg,
        ang_sd,
        conf,
        "2d_keypoints_roll_invariant",
        [],
        [cv.name],
        {cv.name: round(signed_deg, 2)},
    )


def _trunk_lateral_in_view(
    cv: _CalView, *, view_sign: int
) -> tuple[PostureMetric, PostureMetric] | None:
    kp_ls, kp_rs = _kp_get(cv, "left_shoulder"), _kp_get(cv, "right_shoulder")
    kp_lh, kp_rh = _kp_get(cv, "left_hip"), _kp_get(cv, "right_hip")
    if kp_ls is None or kp_rs is None or kp_lh is None or kp_rh is None:
        return None
    ms = 0.5 * (kp_ls[0] + kp_rs[0])
    mh = 0.5 * (kp_lh[0] + kp_rh[0])
    dx_cm = float(view_sign) * float(ms[0] - mh[0]) / cv.px_per_cm
    dy_px = float(mh[1] - ms[1])
    if dy_px < 10.0:
        return None
    dx_px = float(view_sign) * float(ms[0] - mh[0])
    lean_deg = math.degrees(math.atan2(dx_px, dy_px))

    confs = [kp_ls[1], kp_rs[1], kp_lh[1], kp_rh[1]]
    sd_mid_px = 0.5 * math.sqrt(sum(_kp_sd_px(c) ** 2 for c in confs))
    span_px = math.hypot(dx_px, dy_px)
    flags: list[str] = []
    if not cv.vertical_calibrated:
        flags.append("vertical_uncalibrated")
        shift_sd = math.hypot(
            sd_mid_px / cv.px_per_cm,
            (span_px / cv.px_per_cm) * math.radians(UNCALIBRATED_ROLL_SD_DEG),
        )
        lean_sd = math.hypot(math.degrees(sd_mid_px / span_px), UNCALIBRATED_ROLL_SD_DEG)
    else:
        shift_sd = math.hypot(sd_mid_px / cv.px_per_cm, abs(dx_cm) * cv.rel_scale_sd)
        lean_sd = math.degrees(sd_mid_px / span_px)

    src: dict[str, Any] = {cv.name: {"shift_cm": round(dx_cm, 2), "lean_deg": round(lean_deg, 2)}}
    kp_la, kp_ra = _kp_get(cv, "left_ankle", 0.3), _kp_get(cv, "right_ankle", 0.3)
    if kp_la is not None and kp_ra is not None:
        ma = 0.5 * (kp_la[0] + kp_ra[0])
        dx_ank_px = float(view_sign) * float(ms[0] - ma[0])
        dy_ank_px = float(ma[1] - ms[1])
        if dy_ank_px > 20.0:
            src["shift_vs_ankles_cm"] = round(dx_ank_px / cv.px_per_cm, 2)
            src["lean_vs_ankles_deg"] = round(math.degrees(math.atan2(dx_ank_px, dy_ank_px)), 2)

    conf = _confidence_from(confs, flags=flags)
    method = "2d_keypoints_vertical_cal" if cv.vertical_calibrated else "2d_keypoints"
    return (
        PostureMetric(
            "trunk_lateral_shift_cm", dx_cm, shift_sd, conf, method, flags, [cv.name], src
        ),
        PostureMetric(
            "trunk_lateral_lean_deg", lean_deg, lean_sd, conf, method, flags, [cv.name], src
        ),
    )


def _combine_metrics(
    metric_id: str, items: Sequence[PostureMetric], *, method: str | None = None
) -> PostureMetric | None:
    valid = [m for m in items if isinstance(m.value, int | float) and math.isfinite(float(m.value))]
    if not valid:
        return None
    if len(valid) == 1:
        only = valid[0]
        return PostureMetric(
            metric_id,
            float(only.value),
            float(only.sd),
            only.confidence,
            method or only.method,
            list(only.flags),
            list(only.views_used),
            dict(only.sources),
        )
    vals = np.array([float(m.value) for m in valid], dtype=np.float64)
    sds = np.array([max(0.05, float(m.sd)) for m in valid], dtype=np.float64)
    w = 1.0 / (sds**2)
    w /= w.sum()
    mean = float(np.sum(w * vals))
    # Inverse-variance uncertainty + inter-view discrepancy dispersion
    comb_sd = math.sqrt(1.0 / float(np.sum(1.0 / (sds**2))) + float(np.sum(w * (vals - mean) ** 2)))
    flags: list[str] = []
    views: list[str] = []
    sources: dict[str, Any] = {}
    for m in valid:
        flags.extend(m.flags)
        views.extend(m.views_used)
        sources.update(m.sources)
    flags = sorted(set(flags))
    if not POSTURE_DEFS_BY_ID[metric_id].roll_invariant and any(
        "vertical_uncalibrated" in m.flags for m in valid
    ):
        flags = sorted(set(flags + ["vertical_uncalibrated"]))
    else:
        flags = [f for f in flags if f != "vertical_uncalibrated"]
    conf_order = {"low": 0, "medium": 1, "high": 2}
    conf = min((m.confidence for m in valid), key=lambda c: conf_order.get(c, 0))
    return PostureMetric(
        metric_id,
        mean,
        comb_sd,
        conf,
        method or "+".join(dict.fromkeys(m.method for m in valid)),
        flags,
        list(dict.fromkeys(views)),
        sources,
    )


def _analyze_frontal_views(
    cal_frontal: _CalView,
    cal_posterior: _CalView | None,
) -> tuple[list[PostureMetric], dict[str, Any]]:
    f_abd = arm_abduction_angles_deg(cal_frontal.kps)
    f_abd_flag = ["a_pose_abduction"] if f_abd["is_abducted"] else []

    views_front_back: list[tuple[_CalView, int, list[str]]] = [
        (cal_frontal, 1, f_abd_flag),
    ]
    if cal_posterior is not None:
        p_abd = arm_abduction_angles_deg(cal_posterior.kps)
        views_front_back.append(
            (cal_posterior, -1, ["a_pose_abduction"] if p_abd["is_abducted"] else [])
        )

    out: list[PostureMetric] = []

    # Head tilt: prefer ears, fallback eyes in frontal
    head_items: list[PostureMetric] = []
    for cv, sign, _ef in views_front_back:
        res = _frontal_pair_tilt(cv, "left_ear", "right_ear", view_sign=sign)
        if res is not None:
            m_deg, _, _ = res
            m_deg.id = "head_tilt_deg"
            head_items.append(m_deg)
    if not head_items:
        res = _frontal_pair_tilt(
            cal_frontal, "left_eye", "right_eye", view_sign=1, extra_flags=["eyes_fallback"]
        )
        if res is not None:
            m_deg, _, _ = res
            m_deg.id = "head_tilt_deg"
            head_items.append(m_deg)
    m_head = _combine_metrics("head_tilt_deg", head_items)
    if m_head is not None:
        out.append(m_head)

    # Shoulders & Pelvis + roll-invariant Shoulder-vs-Pelvis
    sh_deg_items: list[PostureMetric] = []
    sh_cm_items: list[PostureMetric] = []
    pv_deg_items: list[PostureMetric] = []
    pv_cm_items: list[PostureMetric] = []
    rel_items: list[PostureMetric] = []

    for cv, sign, abd_flags in views_front_back:
        # When relaxed frontal is non-abducted, do not mix shoulder tilt from an abducted posterior A-pose
        use_shoulder_from_view = not (
            cv.name == "posterior" and not f_abd["is_abducted"] and bool(abd_flags)
        )
        sh_res = _frontal_pair_tilt(
            cv, "left_shoulder", "right_shoulder", view_sign=sign, extra_flags=abd_flags
        )
        pv_res = _frontal_pair_tilt(cv, "left_hip", "right_hip", view_sign=sign)
        if sh_res is not None and use_shoulder_from_view:
            s_d, s_c, s_kp_sd = sh_res
            s_d.id = "shoulder_level_deg"
            s_c.id = "shoulder_diff_cm"
            sh_deg_items.append(s_d)
            sh_cm_items.append(s_c)
        else:
            s_kp_sd = None
        if pv_res is not None:
            p_d, p_c, p_kp_sd = pv_res
            p_d.id = "pelvic_obliquity_deg"
            p_c.id = "hip_diff_cm"
            pv_deg_items.append(p_d)
            pv_cm_items.append(p_c)
        else:
            p_kp_sd = None

        if (
            sh_res is not None
            and pv_res is not None
            and use_shoulder_from_view
            and s_kp_sd is not None
            and p_kp_sd is not None
        ):
            # Roll cancels identically inside the SAME image: wrap((sh - pv))
            rel_deg = wrap_deg_180(float(sh_res[0].value) - float(pv_res[0].value))
            rel_sd = math.hypot(s_kp_sd, p_kp_sd)
            # Never emit vertical_uncalibrated on roll-invariant intersegmental angle
            rel_flags = list(abd_flags)
            kp_confs = [
                c
                for n in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
                if (g := _kp_get(cv, n)) is not None
                for c in (g[1],)
            ]
            rel_conf = _confidence_from(kp_confs, flags=rel_flags)
            rel_items.append(
                PostureMetric(
                    "shoulder_vs_pelvis_deg",
                    rel_deg,
                    rel_sd,
                    rel_conf,
                    "2d_keypoints_roll_invariant",
                    rel_flags,
                    [cv.name],
                    {cv.name: round(rel_deg, 2)},
                )
            )

    for mid, items in (
        ("shoulder_level_deg", sh_deg_items),
        ("shoulder_diff_cm", sh_cm_items),
        ("pelvic_obliquity_deg", pv_deg_items),
        ("hip_diff_cm", pv_cm_items),
        ("shoulder_vs_pelvis_deg", rel_items),
    ):
        comb = _combine_metrics(mid, items)
        if comb is not None:
            out.append(comb)

    # Trunk lateral shift & lean
    shift_items, lean_items = [], []
    for cv, sign, _ef in views_front_back:
        tr = _trunk_lateral_in_view(cv, view_sign=sign)
        if tr is not None:
            shift_items.append(tr[0])
            lean_items.append(tr[1])
    for mid, items in (
        ("trunk_lateral_shift_cm", shift_items),
        ("trunk_lateral_lean_deg", lean_items),
    ):
        comb = _combine_metrics(mid, items)
        if comb is not None:
            out.append(comb)

    # Knee FPPA (left & right): predominantly from frontal / relaxed frontal; fuse posterior only if consistent
    for side, mid in (("left", "knee_fppa_l_deg"), ("right", "knee_fppa_r_deg")):
        f_items = []
        fk = _knee_fppa_in_view(cal_frontal, side)
        if fk is not None:
            f_items.append(fk)
        if cal_posterior is not None:
            kp_lh = _kp_get(cal_posterior, "left_hip")
            kp_rh = _kp_get(cal_posterior, "right_hip")
            if kp_lh is not None and kp_rh is not None and kp_lh[0][0] < kp_rh[0][0]:
                pk = _knee_fppa_in_view(cal_posterior, side)
                if pk is not None:
                    f_items.append(pk)
        comb = _combine_metrics(mid, f_items)
        if comb is not None:
            out.append(comb)

    return out, f_abd


# ---------------------------------------------------------------------------
# Sagittal plane screening & Flexicurve dorsal curvature indices
# ---------------------------------------------------------------------------


def _select_sagittal_kp(
    cv: _CalView, side: str, joint: str, min_conf: float = 0.35
) -> tuple[np.ndarray, float, bool] | None:
    """Return ``(xy_cal, conf, used_contralateral_fallback)`` for a lateral view."""
    other = "right" if side == "left" else "left"
    ips = _kp_get(cv, f"{side}_{joint}", min_conf)
    con = _kp_get(cv, f"{other}_{joint}", max(min_conf, 0.45))
    if ips is not None:
        return ips[0], ips[1], False
    if con is not None:
        return con[0], con[1], True
    return None


def _curvature_indices_from_curve(
    up_cm: np.ndarray, ap_cm: np.ndarray
) -> tuple[float, float, dict[str, Any]] | None:
    """Compute thoracic kyphosis and lumbar lordosis indices (%) from ``(up_cm, ap_cm)``.

    ``up_cm`` rises monotonically from sacral level to C7/neck base; larger
    ``ap_cm`` is more ANTERIOR, smaller ``ap_cm`` is more POSTERIOR.
    Returns ``(tki_pct, lli_pct, detail)``.
    """
    if len(up_cm) < 12 or float(up_cm[-1] - up_cm[0]) < 15.0:
        return None
    u_grid = np.linspace(float(up_cm[0]), float(up_cm[-1]), 65)
    ap_interp = np.interp(u_grid, up_cm, ap_cm)

    # ~2.5 cm Gaussian-like smoothing kernel
    step_cm = float(u_grid[1] - u_grid[0])
    sigma_pts = max(1.0, 1.5 / max(1e-6, step_cm))
    half_k = max(2, int(round(2.5 * sigma_pts)))
    kx = np.arange(-half_k, half_k + 1, dtype=np.float64)
    ker = np.exp(-0.5 * (kx / sigma_pts) ** 2)
    ker /= ker.sum()
    pad = np.pad(ap_interp, (half_k, half_k), mode="edge")
    ap_s = np.convolve(pad, ker, mode="valid")

    # Locate lumbar anterior apex (max ap in [0.15, 0.50]) & thoracic posterior apex (min ap in [0.58, 0.92])
    n = len(u_grid)
    i_l_lo, i_l_hi = max(1, int(0.15 * n)), min(n - 2, int(0.52 * n))
    i_t_lo, i_t_hi = max(1, int(0.55 * n)), min(n - 2, int(0.92 * n))
    idx_lumbar = i_l_lo + int(np.argmax(ap_s[i_l_lo : i_l_hi + 1]))
    idx_thoracic = i_t_lo + int(np.argmin(ap_s[i_t_lo : i_t_hi + 1]))

    d2 = np.gradient(np.gradient(ap_s, step_cm), step_cm)
    if idx_thoracic > idx_lumbar + 2:
        sub = d2[idx_lumbar : idx_thoracic + 1]
        crossings = np.where((sub[:-1] <= 0.0) & (sub[1:] >= 0.0))[0]
        if len(crossings):
            k = int(crossings[len(crossings) // 2])
            idx_inf = idx_lumbar + k
        else:
            # Steepest negative->positive inflexion in mid-zone
            idx_inf = idx_lumbar + int(
                np.argmin(np.abs(np.gradient(ap_s[idx_lumbar : idx_thoracic + 1])))
            )
    else:
        idx_inf = int(0.48 * (n - 1))
    idx_inf = max(int(0.28 * n), min(int(0.68 * n), idx_inf))

    def segment_index(i0: int, i1: int, direction: str) -> tuple[float, float, float, int]:
        p0 = np.array([ap_s[i0], u_grid[i0]], dtype=np.float64)
        p1 = np.array([ap_s[i1], u_grid[i1]], dtype=np.float64)
        vec = p1 - p0
        L = float(np.linalg.norm(vec))
        if L < 5.0:
            return 0.0, 0.0, L, i0
        # Rotate segment unit tangent (dap, dup) by 90 deg:
        # Posterior normal (toward -ap for dup > 0): (-dup, dap)/L
        # Anterior normal  (toward +ap for dup > 0): (+dup, -dap)/L
        n_vec = (
            np.array([-vec[1], vec[0]], dtype=np.float64) / L
            if direction == "posterior"
            else np.array([vec[1], -vec[0]], dtype=np.float64) / L
        )
        pts = np.stack([ap_s[i0 : i1 + 1], u_grid[i0 : i1 + 1]], axis=1)
        signed = (pts - p0) @ n_vec
        k_best = int(np.argmax(signed))
        h = float(signed[k_best])
        if h <= 0.0:
            # Preserve inverted curvature as negative index
            k_min = int(np.argmin(signed))
            h = float(signed[k_min])
            k_best = k_min
        return 100.0 * h / L, h, L, i0 + k_best

    lli_pct, l_h, l_len, idx_l_apex = segment_index(0, idx_inf, "anterior")
    tki_pct, t_h, t_len, idx_t_apex = segment_index(idx_inf, n - 1, "posterior")

    detail = {
        "u_grid_cm": u_grid,
        "ap_smooth_cm": ap_s,
        "idx_inf": idx_inf,
        "idx_l_apex": idx_l_apex,
        "idx_t_apex": idx_t_apex,
        "thoracic_chord_cm": round(t_len, 2),
        "thoracic_depth_cm": round(t_h, 2),
        "lumbar_chord_cm": round(l_len, 2),
        "lumbar_depth_cm": round(l_h, 2),
    }
    return tki_pct, lli_pct, detail


def _dorsal_profile_from_mesh(
    standing_vertices_cm: np.ndarray, standing_kps_cm: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract hairless 3D spinal dorsal midline ``(up_cm, ap_cm)`` from standing mesh."""
    V = np.asarray(standing_vertices_cm, dtype=np.float64)
    K = np.asarray(standing_kps_cm, dtype=np.float64)
    if len(V) < 50 or len(K) <= max(geo.MHR["left_hip"], geo.MHR["right_hip"], geo.MHR["neck"]):
        return None
    y_hip = 0.5 * (K[geo.MHR["left_hip"], 1] + K[geo.MHR["right_hip"], 1])
    y_sh = 0.5 * (K[geo.MHR["left_shoulder"], 1] + K[geo.MHR["right_shoulder"], 1])
    y_neck = float(K[geo.MHR["neck"], 1])
    if y_neck <= y_sh:
        y_neck = y_sh + 5.0
    if y_neck - y_hip < 20.0:
        return None
    y_lo = y_hip + 0.05 * (y_neck - y_hip)
    y_hi = y_neck

    mid_x = float(0.5 * (K[geo.MHR["left_hip"], 0] + K[geo.MHR["right_hip"], 0]))
    # Anterior orientation sign (+Z or -Z) from nose vs ears
    sign_ant = 1.0
    if (
        np.linalg.norm(K[geo.MHR["nose"]]) > 0
        and np.linalg.norm(K[geo.MHR["left_ear"]]) > 0
        and np.linalg.norm(K[geo.MHR["right_ear"]]) > 0
    ):
        z_mid_ear = 0.5 * (K[geo.MHR["left_ear"], 2] + K[geo.MHR["right_ear"], 2])
        if K[geo.MHR["nose"], 2] < z_mid_ear:
            sign_ant = -1.0

    corridor = V[
        (np.abs(V[:, 0] - mid_x) <= 2.8) & (V[:, 1] >= y_lo - 1.0) & (V[:, 1] <= y_hi + 1.0)
    ]
    if len(corridor) < 20:
        return None
    bins = np.linspace(y_lo, y_hi, 36)
    ups, aps = [], []
    for yb in bins:
        band = corridor[np.abs(corridor[:, 1] - yb) <= 1.25]
        if len(band) == 0:
            continue
        # Most posterior point is minimum of sign_ant * Z
        aps.append(float(np.min(sign_ant * band[:, 2])))
        ups.append(float(yb))
    if len(ups) < 12:
        return None
    return np.asarray(ups, dtype=np.float64), np.asarray(aps, dtype=np.float64)


def _dorsal_profile_from_silhouette(
    cv: _CalView,
    side: str,
    dir_ap: int,
) -> tuple[np.ndarray, np.ndarray, bool, dict[str, Any]] | None:
    """Extract dorsal silhouette edge ``(up_cm, ap_cm)`` + arm-occlusion check."""
    kh = _select_sagittal_kp(cv, side, "hip", 0.30)
    ks = _select_sagittal_kp(cv, side, "shoulder", 0.30)
    if kh is None or ks is None:
        return None
    y_hip_cal = float(kh[0][1])
    y_sh_cal = float(ks[0][1])
    ke = _select_sagittal_kp(cv, side, "ear", 0.30)
    if ke is not None and ke[0][1] < y_sh_cal - 5.0:
        y_c7_cal = y_sh_cal - 0.25 * (y_sh_cal - float(ke[0][1]))
    else:
        y_c7_cal = y_sh_cal - 0.04 * cv.analysis.person_height_px
    span_cal = y_hip_cal - y_c7_cal
    if span_cal < 20.0:
        return None
    y_sacrum_cal = y_hip_cal - 0.05 * span_cal

    mask = np.asarray(cv.analysis.mask, bool)
    ys_m, xs_m = np.nonzero(mask)
    if len(ys_m) < 50:
        return None
    # Restrict roughly to rows near [y_c7_cal, y_sacrum_cal]
    pts_cal = derotate_points(np.stack([xs_m, ys_m], axis=1), cv.analysis.image_shape, cv.roll_rad)
    in_span = (pts_cal[:, 1] >= y_c7_cal - 4.0) & (pts_cal[:, 1] <= y_sacrum_cal + 4.0)
    pts_cal = pts_cal[in_span]
    if len(pts_cal) < 40:
        return None

    # Exclude points on the wrong side of anterior midline if arm or noise hangs far front,
    # while keeping posterior contour (smallest dir_ap * x_cal).
    mid_ap = float(dir_ap) * float(ks[0][0])
    # Bin from y_sacrum_cal (up low) up to y_c7_cal (up high)
    n_bins = 44
    y_bins = np.linspace(y_sacrum_cal, y_c7_cal, n_bins)
    half_h = max(2.0, abs(y_sacrum_cal - y_c7_cal) / (n_bins - 1))
    ups_cm, aps_cm = [], []
    dorsal_pts_cal: list[tuple[float, float]] = []
    for yb in y_bins:
        band = pts_cal[np.abs(pts_cal[:, 1] - yb) <= half_h]
        if len(band) == 0:
            continue
        ap_vals = float(dir_ap) * band[:, 0]
        # Exclude stray pixels > 35 cm away from shoulder AP if background bleed exists
        keep = np.abs(ap_vals - mid_ap) <= 35.0 * cv.px_per_cm
        if not np.any(keep):
            keep = np.ones(len(band), dtype=bool)
        band = band[keep]
        ap_vals = ap_vals[keep]
        idx_back = int(np.argmin(ap_vals))
        x_back_cal = float(band[idx_back, 0])
        ups_cm.append(-yb / cv.px_per_cm)
        aps_cm.append(float(ap_vals[idx_back]) / cv.px_per_cm)
        dorsal_pts_cal.append((x_back_cal, float(yb)))

    if len(ups_cm) < 12:
        return None

    # Arm occlusion check: elbow or wrist near or posterior to the dorsal edge
    arm_occludes = False
    for arm_j in ("elbow", "wrist"):
        ka = _select_sagittal_kp(cv, side, arm_j, 0.35)
        if ka is None:
            continue
        ax, ay = float(ka[0][0]), float(ka[0][1])
        if y_c7_cal <= ay <= y_sacrum_cal:
            u_a = -ay / cv.px_per_cm
            ap_a = float(dir_ap) * ax / cv.px_per_cm
            ap_edge = float(np.interp(u_a, ups_cm, aps_cm))
            if ap_a <= ap_edge + 1.5:
                arm_occludes = True

    pts_raw = [rerotate_point(p, cv.analysis.image_shape, cv.roll_rad) for p in dorsal_pts_cal]
    meta = {
        "y_sacrum_cal": y_sacrum_cal,
        "y_c7_cal": y_c7_cal,
        "dir_ap": dir_ap,
        "raw_dorsal_px": [[round(p[0], 1), round(p[1], 1)] for p in pts_raw],
    }
    return (
        np.asarray(ups_cm, dtype=np.float64),
        np.asarray(aps_cm, dtype=np.float64),
        arm_occludes,
        meta,
    )


def _analyze_sagittal_views(
    cal_laterals: Sequence[tuple[_CalView, str]],
    *,
    standing_vertices_cm: np.ndarray | None,
    standing_kps_cm: np.ndarray | None,
    refine_info: Mapping[str, Any] | None,
) -> tuple[list[PostureMetric], dict[str, Any], dict[str, Any]]:
    facing_info: dict[str, Any] = {}
    dorsal_vis: dict[str, Any] = {}

    protraction_items: list[PostureMetric] = []
    plumb_items: dict[str, list[PostureMetric]] = {
        "ear": [],
        "shoulder": [],
        "hip": [],
        "knee": [],
    }
    knee_sag_items: dict[str, list[PostureMetric]] = {"left": [], "right": []}
    sil_tki: list[tuple[float, float, list[str], str]] = []
    sil_lli: list[tuple[float, float, list[str], str]] = []
    sil_curves: list[tuple[str, np.ndarray, np.ndarray, bool, dict[str, Any]]] = []

    for cv, side in cal_laterals:
        dir_ap, face_src = detect_lateral_facing(cv.analysis)
        facing_info[cv.name] = {
            "dir_ap": dir_ap,
            "facing": "right" if dir_ap > 0 else "left",
            "source": face_src,
            "roll_deg": round(math.degrees(cv.roll_rad), 2),
        }

        ear = _select_sagittal_kp(cv, side, "ear")
        sh = _select_sagittal_kp(cv, side, "shoulder")
        hip = _select_sagittal_kp(cv, side, "hip")
        knee = _select_sagittal_kp(cv, side, "knee")
        ank = _select_sagittal_kp(cv, side, "ankle")

        def x_ap(xy: np.ndarray, sign: int = dir_ap) -> float:
            return float(sign) * float(xy[0])

        # Head protraction proxy (ear - shoulder vs vertical)
        if ear is not None and sh is not None:
            e_xy, ce, ef = ear
            s_xy, cs, sf = sh
            dx_px = x_ap(e_xy) - x_ap(s_xy)
            dy_px = float(s_xy[1] - e_xy[1])
            if dy_px > 5.0:
                deg = math.degrees(math.atan2(dx_px, dy_px))
                span_px = math.hypot(dx_px, dy_px)
                kp_sd_deg = math.degrees(math.hypot(_kp_sd_px(ce), _kp_sd_px(cs)) / span_px)
                flags = []
                if ef or sf:
                    flags.append("contralateral_kp_fallback")
                if not cv.vertical_calibrated:
                    flags.append("vertical_uncalibrated")
                    sd_deg = math.hypot(kp_sd_deg, UNCALIBRATED_ROLL_SD_DEG)
                else:
                    sd_deg = kp_sd_deg
                protraction_items.append(
                    PostureMetric(
                        "head_protraction_deg",
                        deg,
                        sd_deg,
                        _confidence_from([ce, cs], flags=flags),
                        "2d_keypoints_vertical_cal" if cv.vertical_calibrated else "2d_keypoints",
                        flags,
                        [cv.name],
                        {
                            cv.name: round(deg, 2),
                            "cva_disclaimer": "Markerless ear-shoulder proxy; does not replace palpated C7 craniovertebral angle (CVA).",
                        },
                    )
                )

        # Kendall ankle plumb line AP offsets
        if ank is not None:
            a_xy, ca, af = ank
            a_ap = x_ap(a_xy)
            for jname, jkp in (("ear", ear), ("shoulder", sh), ("hip", hip), ("knee", knee)):
                if jkp is None:
                    continue
                p_xy, cp, pf = jkp
                off_cm = (x_ap(p_xy) - a_ap) / cv.px_per_cm
                dy_cm = abs(float(a_xy[1] - p_xy[1])) / cv.px_per_cm
                kp_sd_cm = math.hypot(_kp_sd_px(cp), _kp_sd_px(ca)) / cv.px_per_cm
                flags = []
                if af or pf:
                    flags.append("contralateral_kp_fallback")
                if not cv.vertical_calibrated:
                    flags.append("vertical_uncalibrated")
                    off_sd = math.hypot(kp_sd_cm, dy_cm * math.radians(UNCALIBRATED_ROLL_SD_DEG))
                else:
                    off_sd = math.hypot(kp_sd_cm, abs(off_cm) * cv.rel_scale_sd)
                plumb_items[jname].append(
                    PostureMetric(
                        f"plumb_{jname}_ap_cm",
                        off_cm,
                        off_sd,
                        _confidence_from([cp, ca], flags=flags),
                        "2d_keypoints_vertical_cal" if cv.vertical_calibrated else "2d_keypoints",
                        flags,
                        [cv.name],
                        {cv.name: round(off_cm, 2)},
                    )
                )

        # Sagittal knee flexion/hyperextension (+ flexion, - recurvatum), roll-invariant
        if hip is not None and knee is not None and ank is not None:
            h_xy, ch, hf = hip
            k_xy, ck, kf = knee
            a_xy, ca, af = ank
            t = np.array([x_ap(k_xy) - x_ap(h_xy), float(h_xy[1] - k_xy[1])], dtype=np.float64)
            s = np.array([x_ap(a_xy) - x_ap(k_xy), float(k_xy[1] - a_xy[1])], dtype=np.float64)
            lt, ls = float(np.linalg.norm(t)), float(np.linalg.norm(s))
            if lt > 10.0 and ls > 10.0:
                cross = float(t[0] * s[1] - t[1] * s[0])
                dot = float(t[0] * s[0] + t[1] * s[1])
                # Normal sagittal extension points down: thigh (0, -lt), shank (0, -ls)
                # Flexed: knee shifts anterior (+x_ap) -> t=(+tx,-ty), s=(-sx,-sy) -> t x s < 0
                theta = math.degrees(math.atan2(-cross, dot))
                sd_deg = math.degrees(
                    math.hypot(
                        (_kp_sd_px(ck) + _kp_sd_px(ch)) / lt,
                        (_kp_sd_px(ck) + _kp_sd_px(ca)) / ls,
                    )
                )
                flags = ["contralateral_kp_fallback"] if (hf or kf or af) else []
                mid = "knee_sagittal_l_deg" if side == "left" else "knee_sagittal_r_deg"
                knee_sag_items[side].append(
                    PostureMetric(
                        mid,
                        theta,
                        sd_deg,
                        _confidence_from([ch, ck, ca], flags=flags),
                        "2d_keypoints_roll_invariant",
                        flags,
                        [cv.name],
                        {cv.name: round(theta, 2)},
                    )
                )

        # Dorsal silhouette profile for curvature indices
        prof = _dorsal_profile_from_silhouette(cv, side, dir_ap)
        if prof is not None:
            ups_cm, aps_cm, arm_occ, meta = prof
            sil_curves.append((cv.name, ups_cm, aps_cm, arm_occ, meta))

    # Mesh 3D dorsal spinal midline cross-check (if standing mesh exists)
    mesh_res: tuple[float, float, dict[str, Any]] | None = None
    mesh_curve: tuple[np.ndarray, np.ndarray] | None = None
    if standing_vertices_cm is not None and standing_kps_cm is not None:
        mesh_curve = _dorsal_profile_from_mesh(standing_vertices_cm, standing_kps_cm)
        if mesh_curve is not None:
            mesh_res = _curvature_indices_from_curve(mesh_curve[0], mesh_curve[1])

    # Check loose clothing from mesh refinement rejection
    refine_rejected = bool(refine_info and not refine_info.get("accepted", True))

    for vname, ups_cm, aps_cm, arm_occ, meta in sil_curves:
        res = _curvature_indices_from_curve(ups_cm, aps_cm)
        if res is None:
            continue
        tki_v, lli_v, detail = res
        flags_v: list[str] = []
        if arm_occ:
            flags_v.append("arm_occludes_dorsum")

        rms_cm: float | None = None
        hair_jump_cm: float | None = None
        if mesh_curve is not None:
            m_u, m_ap = mesh_curve
            u_norm_s = (ups_cm - ups_cm[0]) / max(1e-6, ups_cm[-1] - ups_cm[0])
            u_norm_m = (m_u - m_u[0]) / max(1e-6, m_u[-1] - m_u[0])
            ap_s0 = aps_cm - float(np.mean(aps_cm))
            ap_m0 = np.interp(u_norm_s, u_norm_m, m_ap - float(np.mean(m_ap)))
            rms_cm = float(np.sqrt(np.mean((ap_s0 - ap_m0) ** 2)))
            upper_mask = u_norm_s >= 0.70
            if np.any(upper_mask):
                # Posterior protrusion of silhouette relative to hairless 3D mesh in cervical-upper-thoracic band
                hair_jump_cm = float(np.max(ap_m0[upper_mask] - ap_s0[upper_mask]))

        if (
            (rms_cm is not None and rms_cm > DORSAL_RMS_LOOSE_CM)
            or (hair_jump_cm is not None and hair_jump_cm > HAIR_STEP_THRESHOLD_CM)
            or refine_rejected
        ):
            flags_v.append("loose_clothing_or_hair_dorsum")

        sd_curv = 5.0 if flags_v else 2.5
        sil_tki.append((tki_v, sd_curv, flags_v, vname))
        sil_lli.append((lli_v, sd_curv, flags_v, vname))
        dorsal_vis[vname] = {
            "raw_dorsal_px": meta["raw_dorsal_px"],
            "thoracic_kyphosis_index": round(tki_v, 2),
            "lumbar_lordosis_index": round(lli_v, 2),
            "mesh_rms_cm": None if rms_cm is None else round(rms_cm, 2),
            "hair_step_cm": None if hair_jump_cm is None else round(hair_jump_cm, 2),
            "flags": sorted(set(flags_v)),
        }

    out: list[PostureMetric] = []
    if protraction_items:
        m_prot = _combine_metrics("head_protraction_deg", protraction_items)
        if m_prot is not None:
            out.append(m_prot)
    for jname in ("ear", "shoulder", "hip", "knee"):
        if plumb_items[jname]:
            m_pl = _combine_metrics(f"plumb_{jname}_ap_cm", plumb_items[jname])
            if m_pl is not None:
                out.append(m_pl)
    for side in ("left", "right"):
        if knee_sag_items[side]:
            m_ks = _combine_metrics(
                "knee_sagittal_l_deg" if side == "left" else "knee_sagittal_r_deg",
                knee_sag_items[side],
            )
            if m_ks is not None:
                out.append(m_ks)

    # Fuse silhouette + 3D mesh dorsal curvature indices by inverse variance
    def _fuse_dorsal_metric(
        mid: str,
        sil_list: list[tuple[float, float, list[str], str]],
        mesh_val: float | None,
    ) -> PostureMetric | None:
        ests: list[tuple[float, float, str]] = [(v, sd, vn) for v, sd, _f, vn in sil_list]
        all_flags = sorted({fl for _v, _sd, fls, _vn in sil_list for fl in fls})
        views_used = [vn for _v, _sd, _f, vn in sil_list]
        sources: dict[str, Any] = {vn: round(v, 2) for v, _sd, _f, vn in sil_list}
        if mesh_val is not None:
            mesh_sd = 2.0
            ests.append((mesh_val, mesh_sd, "mesh_3d"))
            sources["mesh_3d_midline"] = round(mesh_val, 2)
        if not ests:
            return None
        vals = np.array([e[0] for e in ests], dtype=np.float64)
        sds = np.array([e[1] for e in ests], dtype=np.float64)
        w = 1.0 / (sds**2)
        w /= w.sum()
        mean = float(np.sum(w * vals))
        sd_tot = math.sqrt(
            1.0 / float(np.sum(1.0 / (sds**2))) + float(np.sum(w * (vals - mean) ** 2))
        )
        conf = "low" if all_flags else ("high" if mesh_val is not None and sil_list else "medium")
        method = (
            "silhouette+mesh_3d_midline"
            if (sil_list and mesh_val is not None)
            else "mesh_3d_midline"
            if mesh_val is not None
            else "silhouette_dorsal_contour"
        )
        return PostureMetric(mid, mean, sd_tot, conf, method, all_flags, views_used, sources)

    m_tki = _fuse_dorsal_metric(
        "thoracic_kyphosis_index", sil_tki, None if mesh_res is None else mesh_res[0]
    )
    if m_tki is not None:
        out.append(m_tki)
    m_lli = _fuse_dorsal_metric(
        "lumbar_lordosis_index", sil_lli, None if mesh_res is None else mesh_res[1]
    )
    if m_lli is not None:
        out.append(m_lli)

    return out, facing_info, dorsal_vis


# ---------------------------------------------------------------------------
# 3D Static CoM-to-BoS Projection (static balance proxy)
# ---------------------------------------------------------------------------


def volumetric_com_cm(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Exact 3D centre of mass ``(3,)`` of a closed triangle mesh via signed tetrahedra."""
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    if len(V) == 0 or len(F) == 0:
        return np.zeros(3, dtype=np.float64)
    v0 = V[F[:, 0]]
    v1 = V[F[:, 1]]
    v2 = V[F[:, 2]]
    signed_vol = np.einsum("ij,ij->i", v0, np.cross(v1, v2)) / 6.0
    total_vol = float(np.sum(signed_vol))
    if abs(total_vol) < 1e-6:
        return V.mean(axis=0)
    tet_centroids = (v0 + v1 + v2) / 4.0
    return (signed_vol[:, None] * tet_centroids).sum(axis=0) / total_vol


def _polygon_area_centroid_2d(poly: np.ndarray) -> tuple[float, float, float]:
    """Signed area, centroid x, centroid y of a closed 2D polygon ``(M, 2)``."""
    x = poly[:, 0]
    y = poly[:, 1]
    x_next = np.roll(x, -1)
    y_next = np.roll(y, -1)
    cross = x * y_next - x_next * y
    area = 0.5 * float(np.sum(cross))
    if abs(area) < 1e-9:
        return 0.0, float(x.mean()), float(y.mean())
    cx = float(np.sum((x + x_next) * cross)) / (6.0 * area)
    cy = float(np.sum((y + y_next) * cross)) / (6.0 * area)
    return abs(area), cx, cy


def _point_in_convex_polygon_margin(pt: np.ndarray, ccw_poly: np.ndarray) -> tuple[bool, float]:
    """Return ``(inside, signed_margin_cm)`` where ``> 0`` is strictly inside."""
    n = len(ccw_poly)
    if n < 3:
        return False, -float("inf")
    dists = []
    for i in range(n):
        a = ccw_poly[i]
        b = ccw_poly[(i + 1) % n]
        edge = b - a
        elen = float(np.linalg.norm(edge))
        if elen < 1e-9:
            continue
        # Leftward inward normal for CCW polygon: (-edge_y, edge_x) / elen
        signed_d = float((edge[0] * (pt[1] - a[1]) - edge[1] * (pt[0] - a[0])) / elen)
        dists.append(signed_d)
    if not dists:
        return False, -float("inf")
    margin = float(min(dists))
    return margin >= -1e-9, margin


def analyze_com_to_bos(
    standing_vertices_cm: np.ndarray,
    faces: np.ndarray,
    standing_kps_cm: np.ndarray | None = None,
) -> tuple[list[PostureMetric], dict[str, Any]]:
    """Compute Static 3D CoM-to-BoS Projection from a scaled standing 3D mesh."""
    V = np.asarray(standing_vertices_cm, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    com = volumetric_com_cm(V, F)

    # Determine anatomical ML (+ left) and AP (+ anterior) axis signs from standing keypoints
    sign_ml = 1.0
    sign_ap = 1.0
    if standing_kps_cm is not None and len(standing_kps_cm) >= 21:
        K = np.asarray(standing_kps_cm, dtype=np.float64)
        la, ra = K[geo.MHR["left_ankle"]], K[geo.MHR["right_ankle"]]
        if np.linalg.norm(la) > 0 and np.linalg.norm(ra) > 0 and la[0] != ra[0]:
            sign_ml = 1.0 if la[0] > ra[0] else -1.0
        nose = K[geo.MHR["nose"]]
        le, re = K[geo.MHR["left_ear"]], K[geo.MHR["right_ear"]]
        if np.linalg.norm(nose) > 0 and np.linalg.norm(le) > 0 and np.linalg.norm(re) > 0:
            z_ear = 0.5 * (le[2] + re[2])
            if nose[2] != z_ear:
                sign_ap = 1.0 if nose[2] > z_ear else -1.0

    floor_y = float(V[:, 1].min())
    plantar = V[V[:, 1] <= floor_y + PLANTAR_FLOOR_BAND_CM]
    if len(plantar) < 6:
        widen_band = max(PLANTAR_FLOOR_BAND_CM, 0.04 * float(np.ptp(V[:, 1])))
        plantar = V[V[:, 1] <= floor_y + widen_band]
    contact_source = "plantar_mesh_vertices"
    if len(plantar) < 6 and standing_kps_cm is not None:
        pts_k = [
            standing_kps_cm[i]
            for i in range(13, min(21, len(standing_kps_cm)))
            if np.linalg.norm(standing_kps_cm[i]) > 0
        ]
        if len(pts_k) >= 3:
            plantar = np.asarray(pts_k, dtype=np.float64)
            contact_source = "mhr_foot_keypoints_fallback"

    pts_2d = np.stack([sign_ml * plantar[:, 0], sign_ap * plantar[:, 2]], axis=1)
    com_ml = sign_ml * float(com[0])
    com_ap = sign_ap * float(com[2])

    try:
        hull = ConvexHull(pts_2d)
        poly = pts_2d[hull.vertices]
    except QhullError:
        pad = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]], dtype=np.float64)
        padded = np.vstack([pts_2d + d for d in pad])
        hull = ConvexHull(padded)
        poly = padded[hull.vertices]
    # Ensure CCW winding for signed distance
    area_signed = 0.5 * float(
        np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])
    )
    if area_signed < 0:
        poly = poly[::-1].copy()
    area_cm2, bos_ml, bos_ap = _polygon_area_centroid_2d(poly)
    within, margin_cm = _point_in_convex_polygon_margin(np.array([com_ml, com_ap]), poly)

    off_ml = com_ml - bos_ml
    off_ap = com_ap - bos_ap
    sd_com_cm = 0.5
    flags = ["near_bos_boundary"] if abs(margin_cm) < NEAR_BOS_BOUNDARY_CM else []
    conf = "high" if contact_source == "plantar_mesh_vertices" else "medium"
    common_src = {
        "standing_com_cm": [round(com_ml, 2), round(float(com[1]), 2), round(com_ap, 2)],
        "bos_centroid_cm": [round(bos_ml, 2), round(bos_ap, 2)],
        "bos_area_cm2": round(area_cm2, 1),
        "boundary_margin_cm": round(margin_cm, 2),
        "n_plantar_vertices": int(len(plantar)),
        "contact_source": contact_source,
    }
    metrics = [
        PostureMetric(
            "com_bos_ap_cm",
            off_ap,
            sd_com_cm,
            conf,
            "mesh_3d_volumetric_com",
            flags,
            ["standing_mesh"],
            common_src,
        ),
        PostureMetric(
            "com_bos_ml_cm",
            off_ml,
            sd_com_cm,
            conf,
            "mesh_3d_volumetric_com",
            flags,
            ["standing_mesh"],
            common_src,
        ),
        PostureMetric(
            "com_within_bos",
            bool(within),
            0.0,
            conf,
            "mesh_3d_volumetric_com",
            flags,
            ["standing_mesh"],
            common_src,
        ),
    ]
    summary = {
        "title_en": COM_TITLE_EN,
        "title_pt": COM_TITLE_PT,
        "com_ml_cm": round(com_ml, 2),
        "com_ap_cm": round(com_ap, 2),
        "com_height_cm": round(float(com[1]), 2),
        "bos_centroid_ml_cm": round(bos_ml, 2),
        "bos_centroid_ap_cm": round(bos_ap, 2),
        "offset_ml_cm": round(off_ml, 2),
        "offset_ap_cm": round(off_ap, 2),
        "bos_area_cm2": round(area_cm2, 1),
        "within_bos": bool(within),
        "boundary_margin_cm": round(margin_cm, 2),
        "hull_ml_cm": [round(float(v), 2) for v in poly[:, 0]],
        "hull_ap_cm": [round(float(v), 2) for v in poly[:, 1]],
    }
    return metrics, summary


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def analyze_posture(
    analyses: Mapping[str, av.ViewAnalysis],
    *,
    frontal_relaxed: av.ViewAnalysis | None = None,
    standing_vertices_cm: np.ndarray | None = None,
    faces: np.ndarray | None = None,
    standing_kps_cm: np.ndarray | None = None,
    refine_info: Mapping[str, Any] | None = None,
    vertical_references: Sequence[VerticalRef] = (),
) -> dict[str, Any]:
    """Run Photogrammetric Postural Alignment Screening and 3D CoM-to-BoS projection."""
    vref_map: dict[str, VerticalRef] = {vr[0]: vr for vr in vertical_references}
    metrics_by_id: dict[str, PostureMetric] = {}

    # 1. Frontal / Posterior
    use_relaxed = frontal_relaxed is not None and frontal_relaxed.status != "fail"
    frontal_src_name = "frontal_relaxed" if use_relaxed else "frontal"
    frontal_src = frontal_relaxed if use_relaxed else analyses.get("frontal")
    arm_abd: dict[str, Any] = {}
    if frontal_src is not None:
        vref_f = vref_map.get(frontal_src_name) or (
            vref_map.get("frontal") if frontal_src_name == "frontal" else None
        )
        cal_frontal = _make_cal_view(frontal_src_name, frontal_src, vref_f)
        cal_post = (
            _make_cal_view("posterior", analyses["posterior"], vref_map.get("posterior"))
            if "posterior" in analyses and analyses["posterior"].status != "fail"
            else None
        )
        f_metrics, arm_abd = _analyze_frontal_views(cal_frontal, cal_post)
        for m in f_metrics:
            metrics_by_id[m.id] = m

    # 2. Sagittal
    cal_lats: list[tuple[_CalView, str]] = []
    for vname, side in (("lateral_left", "left"), ("lateral_right", "right")):
        a = analyses.get(vname)
        if a is not None and a.status != "fail":
            cal_lats.append((_make_cal_view(vname, a, vref_map.get(vname)), side))
    facing_info: dict[str, Any] = {}
    dorsal_vis: dict[str, Any] = {}
    if cal_lats:
        s_metrics, facing_info, dorsal_vis = _analyze_sagittal_views(
            cal_lats,
            standing_vertices_cm=standing_vertices_cm,
            standing_kps_cm=standing_kps_cm,
            refine_info=refine_info,
        )
        for m in s_metrics:
            metrics_by_id[m.id] = m

    # 3. 3D Static CoM-to-BoS (only when standing mesh != None)
    com_bos: dict[str, Any] | None = None
    if (
        standing_vertices_cm is not None
        and faces is not None
        and len(standing_vertices_cm) >= 4
        and len(faces) >= 4
    ):
        c_metrics, com_bos = analyze_com_to_bos(standing_vertices_cm, faces, standing_kps_cm)
        for m in c_metrics:
            metrics_by_id[m.id] = m

    # Canonical output order
    ordered = [metrics_by_id[d.id] for d in POSTURE_METRIC_DEFS if d.id in metrics_by_id]
    metric_dicts = [m.to_dict() for m in ordered]
    by_plane = {
        plane: [m for m in metric_dicts if m["plane"] == plane]
        for plane in ("frontal", "sagittal", "3d_static")
    }
    all_flags = sorted({fl for m in metric_dicts for fl in m["flags"]})

    return {
        "schema": POSTURE_SCHEMA,
        "title_en": SCREENING_TITLE_EN,
        "title_pt": SCREENING_TITLE_PT,
        "disclaimer_en": DISCLAIMER_EN,
        "disclaimer_pt": DISCLAIMER_PT,
        "excluded_variables": list(EXCLUDED_UNRELIABLE_VARIABLES),
        "frontal_source": frontal_src_name if frontal_src is not None else None,
        "a_pose_detected": bool(arm_abd.get("is_abducted", False)),
        "arm_abduction_deg": arm_abd,
        "vertical_calibrated": bool(vref_map),
        "vertical_calibrated_views": sorted(vref_map),
        "sagittal_facing": facing_info,
        "dorsal_profiles": dorsal_vis,
        "com_bos": com_bos,
        "flags": all_flags,
        "metrics": metric_dicts,
        "by_plane": by_plane,
    }


# ---------------------------------------------------------------------------
# CSV & Visual Overlays
# ---------------------------------------------------------------------------


def write_posture_csv(path: Path, posture: Mapping[str, Any]) -> Path:
    """Write ``posture.csv`` from the dictionary returned by :func:`analyze_posture`."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "id",
                "plane",
                "label_en",
                "label_pt",
                "value",
                "sd",
                "unit",
                "confidence",
                "method",
                "views_used",
                "flags",
            ]
        )
        for m in posture.get("metrics", []):
            w.writerow(
                [
                    m["id"],
                    m["plane"],
                    m["label_en"],
                    m["label_pt"],
                    m["value"],
                    m["sd"],
                    m["unit"],
                    m["confidence"],
                    m["method"],
                    ";".join(m.get("views_used") or []),
                    ";".join(m.get("flags") or []),
                ]
            )
    return path


def _draw_calibrated_grid(
    canvas: np.ndarray,
    a: av.ViewAnalysis,
    roll_rad: float,
    *,
    step_cm: float = 20.0,
) -> None:
    h, w = canvas.shape[:2]
    px_cm, _ = _px_per_cm(a)
    step_px = max(20.0, step_cm * px_cm)
    cx, cy = w / 2.0, h / 2.0
    n_x = int(math.ceil(max(w, h) / step_px)) + 2
    overlay = canvas.copy()
    col = (210, 210, 210)
    for k in range(-n_x, n_x + 1):
        xg = cx + k * step_px
        p1 = rerotate_point((xg, -h * 0.5), (h, w), roll_rad)
        p2 = rerotate_point((xg, h * 1.5), (h, w), roll_rad)
        cv2.line(
            overlay,
            (int(round(p1[0])), int(round(p1[1]))),
            (int(round(p2[0])), int(round(p2[1]))),
            col,
            1,
            cv2.LINE_AA,
        )
        yg = cy + k * step_px
        q1 = rerotate_point((-w * 0.5, yg), (h, w), roll_rad)
        q2 = rerotate_point((w * 1.5, yg), (h, w), roll_rad)
        cv2.line(
            overlay,
            (int(round(q1[0])), int(round(q1[1]))),
            (int(round(q2[0])), int(round(q2[1]))),
            col,
            1,
            cv2.LINE_AA,
        )
    cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0.0, canvas)


def _draw_hud_box(
    canvas: np.ndarray, title: str, lines: Sequence[str], *, top_left: tuple[int, int] = (14, 14)
) -> None:
    x0, y0 = top_left
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.42, min(0.65, canvas.shape[1] / 1400.0))
    line_h = int(round(24 * scale / 0.5))
    max_w = max((cv2.getTextSize(s, font, scale, 1)[0][0] for s in [title, *lines]), default=240)
    box_w = min(canvas.shape[1] - 2 * x0, max_w + 20)
    box_h = min(canvas.shape[0] - 2 * y0, (len(lines) + 1) * line_h + 16)
    roi = canvas[y0 : y0 + box_h, x0 : x0 + box_w].copy()
    cv2.rectangle(canvas, (x0, y0), (x0 + box_w, y0 + box_h), (24, 28, 34), -1)
    cv2.addWeighted(
        canvas[y0 : y0 + box_h, x0 : x0 + box_w],
        0.78,
        roi,
        0.22,
        0.0,
        canvas[y0 : y0 + box_h, x0 : x0 + box_w],
    )
    cv2.putText(
        canvas, title, (x0 + 10, y0 + line_h), font, scale * 1.05, (255, 220, 110), 1, cv2.LINE_AA
    )
    for idx, line in enumerate(lines, start=1):
        col = (
            (140, 210, 255)
            if "flag" in line.lower() or "uncal" in line.lower() or "a_pose" in line.lower()
            else (240, 240, 240)
        )
        cv2.putText(
            canvas, line, (x0 + 10, y0 + (idx + 1) * line_h), font, scale, col, 1, cv2.LINE_AA
        )


def draw_posture_frontal_overlay(
    image_bgr: np.ndarray,
    analysis: av.ViewAnalysis,
    posture: Mapping[str, Any],
    *,
    vertical_ref: VerticalRef | None = None,
) -> np.ndarray:
    """Draw frontal postural grid, mid-ankle plumb line, joint levels, FPPA & HUD."""
    out = image_bgr.copy()
    roll = vertical_roll_rad(vertical_ref) if vertical_ref is not None else 0.0
    _draw_calibrated_grid(out, analysis, roll)

    k = np.asarray(analysis.keypoints, dtype=np.float64)
    cv = _make_cal_view(str(posture.get("frontal_source") or "frontal"), analysis, vertical_ref)

    def pt_raw(name: str, min_c: float = 0.35) -> tuple[int, int] | None:
        r = k[geo.COCO[name]]
        if not (np.isfinite(r[0]) and np.isfinite(r[1]) and r[2] >= min_c):
            return None
        return int(round(r[0])), int(round(r[1]))

    # Vertical plumb line through mid-ankle (or mid-hip fallback) in calibrated frame
    la, ra = _kp_get(cv, "left_ankle", 0.3), _kp_get(cv, "right_ankle", 0.3)
    lh, rh = _kp_get(cv, "left_hip", 0.3), _kp_get(cv, "right_hip", 0.3)
    anchor_cal = (
        0.5 * (la[0] + ra[0])
        if (la is not None and ra is not None)
        else 0.5 * (lh[0] + rh[0])
        if (lh is not None and rh is not None)
        else None
    )
    if anchor_cal is not None:
        p_top = rerotate_point((float(anchor_cal[0]), 10.0), out.shape[:2], roll)
        p_bot = rerotate_point(
            (float(anchor_cal[0]), float(out.shape[0] - 10)), out.shape[:2], roll
        )
        cv2.line(
            out,
            (int(round(p_top[0])), int(round(p_top[1]))),
            (int(round(p_bot[0])), int(round(p_bot[1]))),
            (0, 220, 255),
            2,
            cv2.LINE_AA,
        )

    # Bilateral horizontal segments
    for l_name, r_name, col in (
        ("left_ear", "right_ear", (80, 220, 255)),
        ("left_shoulder", "right_shoulder", (60, 210, 90)),
        ("left_hip", "right_hip", (255, 160, 40)),
    ):
        pl, pr = pt_raw(l_name), pt_raw(r_name)
        if pl and pr:
            cv2.line(out, pl, pr, col, 2, cv2.LINE_AA)
            cv2.circle(out, pl, 5, col, -1)
            cv2.circle(out, pr, 5, col, -1)

    # FPPA hip-knee-ankle chains
    for side in ("left", "right"):
        ph, pk, pa = pt_raw(f"{side}_hip"), pt_raw(f"{side}_knee"), pt_raw(f"{side}_ankle")
        if ph and pk and pa:
            cv2.line(out, ph, pk, (240, 110, 220), 2, cv2.LINE_AA)
            cv2.line(out, pk, pa, (240, 110, 220), 2, cv2.LINE_AA)
            cv2.line(out, ph, pa, (180, 180, 180), 1, cv2.LINE_AA)

    by_id = {m["id"]: m for m in posture.get("metrics", [])}
    lines = []
    for mid, label in (
        ("shoulder_level_deg", "Shoulder level"),
        ("pelvic_obliquity_deg", "Pelvic obliquity"),
        ("shoulder_vs_pelvis_deg", "Shoulder vs pelvis (roll-inv)"),
        ("trunk_lateral_shift_cm", "Trunk lat shift"),
        ("knee_fppa_l_deg", "Knee FPPA L"),
        ("knee_fppa_r_deg", "Knee FPPA R"),
    ):
        m = by_id.get(mid)
        if m is not None:
            fl = f" [{' '.join(m['flags'])}]" if m.get("flags") else ""
            lines.append(f"{label}: {m['value']:+.1f} +/- {m['sd']:.1f} {m['unit']}{fl}")
    if not posture.get("vertical_calibrated"):
        lines.append("Note: vertical_uncalibrated (use shoulder_vs_pelvis_deg)")
    if posture.get("a_pose_detected"):
        lines.append("Note: a_pose_abduction (arms abducted >= 20 deg)")
    _draw_hud_box(out, f"{SCREENING_TITLE_EN} (Frontal)", lines)
    return out


def draw_posture_lateral_overlay(
    images_by_view: Mapping[str, np.ndarray],
    analyses_by_view: Mapping[str, av.ViewAnalysis],
    posture: Mapping[str, Any],
    *,
    vertical_refs: Mapping[str, VerticalRef] = {},
) -> np.ndarray | None:
    """Draw sagittal Kendall plumb line, dorsal contour, knee angle & HUD."""
    panels: list[np.ndarray] = []
    by_id = {m["id"]: m for m in posture.get("metrics", [])}
    facing = posture.get("sagittal_facing") or {}
    dorsal = posture.get("dorsal_profiles") or {}

    for vname, side in (("lateral_left", "left"), ("lateral_right", "right")):
        if vname not in images_by_view or vname not in analyses_by_view:
            continue
        a = analyses_by_view[vname]
        if a.status == "fail":
            continue
        vref = vertical_refs.get(vname)
        roll = vertical_roll_rad(vref) if vref is not None else 0.0
        cv = _make_cal_view(vname, a, vref)
        panel = images_by_view[vname].copy()
        _draw_calibrated_grid(panel, a, roll)

        ank = _select_sagittal_kp(cv, side, "ankle")
        if ank is not None:
            ax, _ = float(ank[0][0]), float(ank[0][1])
            p_top = rerotate_point((ax, 10.0), panel.shape[:2], roll)
            p_bot = rerotate_point((ax, float(panel.shape[0] - 10)), panel.shape[:2], roll)
            cv2.line(
                panel,
                (int(round(p_top[0])), int(round(p_top[1]))),
                (int(round(p_bot[0])), int(round(p_bot[1]))),
                (0, 220, 255),
                2,
                cv2.LINE_AA,
            )
            for jname, col in (
                ("ear", (80, 220, 255)),
                ("shoulder", (60, 210, 90)),
                ("hip", (255, 160, 40)),
                ("knee", (240, 110, 220)),
            ):
                kp = _select_sagittal_kp(cv, side, jname)
                if kp is not None:
                    p_raw = rerotate_point(
                        (float(kp[0][0]), float(kp[0][1])), panel.shape[:2], roll
                    )
                    p_plumb = rerotate_point((ax, float(kp[0][1])), panel.shape[:2], roll)
                    pt1 = (int(round(p_plumb[0])), int(round(p_plumb[1])))
                    pt2 = (int(round(p_raw[0])), int(round(p_raw[1])))
                    cv2.line(panel, pt1, pt2, col, 2, cv2.LINE_AA)
                    cv2.circle(panel, pt2, 5, col, -1)

        # Draw dorsal contour trace
        dpts = (dorsal.get(vname) or {}).get("raw_dorsal_px") or []
        if len(dpts) >= 2:
            arr = np.asarray(dpts, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(panel, [arr], False, (50, 255, 180), 2, cv2.LINE_AA)

        f_txt = (facing.get(vname) or {}).get("facing", "?")
        lines = [f"View: {vname} (facing {f_txt})"]
        for mid, label in (
            ("head_protraction_deg", "Head protraction"),
            ("plumb_ear_ap_cm", "Ear AP"),
            ("plumb_shoulder_ap_cm", "Shoulder AP"),
            ("plumb_hip_ap_cm", "Hip AP"),
            ("knee_sagittal_l_deg" if side == "left" else "knee_sagittal_r_deg", f"Knee {side}"),
            ("thoracic_kyphosis_index", "Thoracic kyphosis idx"),
            ("lumbar_lordosis_index", "Lumbar lordosis idx"),
        ):
            m = by_id.get(mid)
            if m is not None:
                fl = f" [{' '.join(m['flags'])}]" if m.get("flags") else ""
                lines.append(f"{label}: {m['value']:+.1f} +/- {m['sd']:.1f} {m['unit']}{fl}")
        _draw_hud_box(panel, f"{SCREENING_TITLE_EN} (Sagittal)", lines)
        panels.append(panel)

    if not panels:
        return None
    if len(panels) == 1:
        return panels[0]
    target_h = min(p.shape[0] for p in panels)
    resized = [
        cv2.resize(p, (int(round(p.shape[1] * target_h / p.shape[0])), target_h))
        if p.shape[0] != target_h
        else p
        for p in panels
    ]
    sep = np.full((target_h, 6, 3), 240, dtype=np.uint8)
    return np.hstack([resized[0], sep, resized[1]])
