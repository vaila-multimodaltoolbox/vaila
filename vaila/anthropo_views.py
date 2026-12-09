"""
================================================================================
Script: anthropo_views.py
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

Per-view perception for the photo anthropometry module
(``anthropometry_photos.py``): one still photo of the person (frontal,
lateral left, lateral right or posterior) in, a ``ViewAnalysis`` out.

* **Segmentation**: Ultralytics YOLO26-seg person instances at full image
  resolution (``retina_masks``); the subject is the largest, most central
  person. The mask edge is refined with OpenCV GrabCut seeded by the YOLO mask
  and the refinement is reverted when it changes the area by more than 15 %.
* **Pose**: YOLO26-pose COCO-17 keypoints of the same person (``predict``, not
  ``track``: these are stills).
* **Depth**: YOLO26 Depth (``vaila.yolo_depth3d.predict_depth``, metres along
  the optical axis, 768 px by default). The person's depth is cleaned: mask
  eroded by 5 px (edge bleeding), values outside 0.3-15 m and beyond 3 MAD of
  the median dropped. Optional calibration: an Ultralytics ``calib.yaml``
  through ``model.calibrate()``, or one known camera-to-subject distance.
* **Quality checks** (``QualityCheck``: pass / warn / fail with Portuguese and
  English messages): single person, full body in the frame, person size,
  sharpness, keypoint confidence, knee extension, feet planted, arms away from
  the trunk, view rotation (yaw) and depth-vs-stature consistency.

The depth map is NOT used to measure absolute widths (monocular metric depth
is 8-9 % off on benchmarks, ~25 cm at 3 m); it gives the view rotation, a
scale-free cross-section shape and an independent stature check.

================================================================================
License
================================================================================

GNU Affero General Public License v3.0 - https://www.gnu.org/licenses/agpl-3.0.html
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from . import anthropo_geometry as geo
    from . import yolo_depth3d as yd
except ImportError:
    import anthropo_geometry as geo  # ty: ignore[unresolved-import]
    import yolo_depth3d as yd  # ty: ignore[unresolved-import]

VIEW_NAMES = ("frontal", "lateral_left", "lateral_right", "posterior")
#: Body yaw seen by the camera: angle of the (left - right) hip/shoulder vector
#: in the camera x-z plane, atan2(dz, dx). Facing the camera = 0.
EXPECTED_YAW_DEG = {
    "frontal": 0.0,
    "lateral_left": -90.0,
    "lateral_right": 90.0,
    "posterior": 180.0,
}
VIEW_ALIASES: dict[str, tuple[str, ...]] = {
    "frontal": ("frontal", "front", "frente", "anterior", "frontale"),
    "lateral_left": (
        "lateral_left",
        "left",
        "lado_esq",
        "lateral_esq",
        "lateral_esquerda",
        "esquerda",
        "esq",
        "left_side",
        "side_left",
    ),
    "lateral_right": (
        "lateral_right",
        "right",
        "lado_dir",
        "lateral_dir",
        "lateral_direita",
        "direita",
        "dir",
        "right_side",
        "side_right",
    ),
    "posterior": ("posterior", "back", "costas", "rear", "dorsal"),
}
RELAXED_FRONTAL_ALIASES: tuple[str, ...] = (
    "frontal_relaxed",
    "front_relaxed",
    "frente_relaxada",
    "frente_relaxado",
    "frontal_relaxada",
    "frontal_relaxado",
)
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")

DEFAULT_DEPTH_MODEL = "yolo26l-depth.pt"
DEFAULT_SEG_MODEL = "yolo26x-seg.pt"
DEFAULT_POSE_MODEL = "yolo26x-pose.pt"
DEPTH_MODELS = yd.DEPTH_MODELS
DEPTH_IMGSZ = 768

# QC thresholds
KP_CONF = 0.5
YAW_WARN_DEG = 10.0
YAW_FAIL_DEG = 25.0
SHARPNESS_WARN = 40.0
PERSON_SCALE_WARN = 0.5
PERSON_SCALE_FAIL = 0.3
KNEE_ANGLE_WARN = 165.0
FEET_LEVEL_WARN = 0.03
DEPTH_STATURE_WARN = 0.15
GRABCUT_MAX_AREA_CHANGE = 0.15


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class QualityCheck:
    id: str
    status: str  # pass | warn | fail
    value: Any = None
    message_pt: str = ""
    message_en: str = ""

    def to_dict(self) -> dict[str, Any]:
        value = self.value
        if isinstance(value, float):
            value = round(value, 3)
        return {
            "id": self.id,
            "status": self.status,
            "value": value,
            "message_pt": self.message_pt,
            "message_en": self.message_en,
        }


@dataclass
class ViewAnalysis:
    view: str
    path: Path
    image_shape: tuple[int, int]
    mask: np.ndarray
    keypoints: np.ndarray  # (17, 3) x, y, conf
    depth: np.ndarray | None = None  # metres, full frame
    depth_person: np.ndarray | None = None  # metres, NaN outside the cleaned person mask
    n_people: int = 1
    other_people_area_ratio: float = 0.0
    subject_conf: float = 0.0
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    mask_refined: bool = False
    mask_area_change: float = 0.0
    sharpness: float = 0.0
    depth_stats: dict[str, float] = field(default_factory=dict)
    checks: list[QualityCheck] = field(default_factory=list)
    yaw_deg: float | None = None
    yaw_source: str | None = None
    scale: geo.RowScale | None = None
    flags: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        states = {c.status for c in self.checks}
        return "fail" if "fail" in states else "warn" if "warn" in states else "pass"

    @property
    def person_height_px(self) -> int:
        return int(self.bbox[3] - self.bbox[1])

    def check(self, check_id: str) -> QualityCheck | None:
        return next((c for c in self.checks if c.id == check_id), None)

    def set_check(self, item: QualityCheck) -> None:
        self.checks = [c for c in self.checks if c.id != item.id] + [item]

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "status": self.status,
            "image_size": [int(self.image_shape[1]), int(self.image_shape[0])],
            "bbox": [int(v) for v in self.bbox],
            "person_height_px": self.person_height_px,
            "n_people": self.n_people,
            "subject_conf": round(float(self.subject_conf), 3),
            "mask_refined": self.mask_refined,
            "mask_area_change": round(float(self.mask_area_change), 4),
            "sharpness": round(float(self.sharpness), 1),
            "yaw_deg": None if self.yaw_deg is None else round(float(self.yaw_deg), 1),
            "yaw_source": self.yaw_source,
            "depth_stats": {k: round(float(v), 4) for k, v in self.depth_stats.items()},
            "scale": None if self.scale is None else self.scale.to_dict(),
            "flags": list(self.flags),
            "checks": [c.to_dict() for c in self.checks],
        }


@dataclass
class PerceptionModels:
    depth: Any
    seg: Any
    pose: Any
    device: str
    names: dict[str, str]


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def _tokens(stem: str) -> list[str]:
    return [t for t in re.split(r"[\s_\-\.]+", stem.lower()) if t]


def is_relaxed_frontal_filename(path: Path | str) -> bool:
    """Return True if *path* announces a relaxed-arms frontal posture photo."""
    stem = Path(path).stem.lower()
    if stem in RELAXED_FRONTAL_ALIASES:
        return True
    tokens = _tokens(stem)
    joined = "_".join(tokens)
    for alias in RELAXED_FRONTAL_ALIASES:
        alias_tokens = alias.split("_")
        n = len(alias_tokens)
        for i in range(len(tokens) - n + 1):
            if tokens[i : i + n] == alias_tokens:
                return True
        if alias in joined:
            return True
    return False


def view_of_filename(path: Path | str) -> str | None:
    """Which view a file name announces (``frontal.png``, ``costas.jpg``, ``P01_lado_esq.png``...)."""
    if is_relaxed_frontal_filename(path):
        return None
    stem = Path(path).stem.lower()
    for view, aliases in VIEW_ALIASES.items():
        if stem in aliases:
            return view
    tokens = _tokens(stem)
    joined = "_".join(tokens)
    for view in ("lateral_left", "lateral_right", "frontal", "posterior"):
        for alias in VIEW_ALIASES[view]:
            alias_tokens = alias.split("_")
            n = len(alias_tokens)
            for i in range(len(tokens) - n + 1):
                if tokens[i : i + n] == alias_tokens:
                    return view
            if "_" in alias and alias in joined:
                return view
    return None


def discover_views(folder: Path | str) -> dict[str, Path]:
    """Map the views found in a folder to their image files (first match wins)."""
    root = Path(folder)
    found: dict[str, Path] = {}
    for path in sorted(root.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        view = view_of_filename(path)
        if view is not None and view not in found:
            found[view] = path
    return found


def discover_relaxed_frontal(folder: Path | str) -> Path | None:
    """Return the first relaxed-arms frontal posture image in *folder*, if present."""
    root = Path(folder)
    if not root.is_dir():
        return None
    for path in sorted(root.iterdir()):
        if (
            path.is_file()
            and path.suffix.lower() in IMAGE_EXTS
            and is_relaxed_frontal_filename(path)
        ):
            return path
    return None


def read_image(path: Path | str) -> np.ndarray:
    """BGR image; raises a clear error for missing / unreadable files."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Image not found: {p}")
    data = np.fromfile(str(p), dtype=np.uint8)  # works with non-ASCII paths on Windows
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Not a readable image: {p}")
    return image


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def resolve_device(requested: str | None) -> str:
    if requested and requested != "auto":
        return requested
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def default_models_dir() -> Path:
    return Path(__file__).resolve().parent / "models"


def load_models(
    depth_model: str = DEFAULT_DEPTH_MODEL,
    seg_model: str = DEFAULT_SEG_MODEL,
    pose_model: str = DEFAULT_POSE_MODEL,
    *,
    device: str = "auto",
    models_dir: Path | None = None,
) -> PerceptionModels:
    """Load the three YOLO26 models (weights downloaded to ``vaila/models`` on first use)."""
    from ultralytics import YOLO

    mdir = Path(models_dir) if models_dir else default_models_dir()
    paths = {
        "depth": yd.ensure_weights(depth_model, mdir),
        "seg": yd.ensure_weights(seg_model, mdir),
        "pose": yd.ensure_weights(pose_model, mdir),
    }
    return PerceptionModels(
        depth=YOLO(str(paths["depth"])),
        seg=YOLO(str(paths["seg"])),
        pose=YOLO(str(paths["pose"])),
        device=resolve_device(device),
        names={k: str(v) for k, v in paths.items()},
    )


def calibrate_depth_model(
    model: Any, calib_yaml: Path | str, *, imgsz: int = DEPTH_IMGSZ, save_to: Path | None = None
) -> dict[str, Any]:
    """Ultralytics depth calibration on a labelled ``calib.yaml`` (val images + depth maps).

    It refits the global scale of the model's log-depth head (no network
    weights change). The calibrated checkpoint is saved beside the results so
    the run can be repeated with ``--depth-model <that file>``.
    """
    yaml_path = Path(calib_yaml)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Depth calibration YAML not found: {yaml_path}")
    returned = model.calibrate(data=str(yaml_path), imgsz=int(imgsz))
    info: dict[str, Any] = {"mode": "calib_yaml", "yaml": str(yaml_path), "imgsz": int(imgsz)}
    if save_to is not None:
        model.save(str(save_to))
        info["checkpoint"] = str(save_to)
    if isinstance(returned, Mapping):
        info["calibrate_result"] = {str(k): _jsonable(v) for k, v in returned.items()}
    return info


def _jsonable(value: Any) -> Any:
    if isinstance(value, int | float | str | bool) or value is None:
        return value
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)


# ---------------------------------------------------------------------------
# Segmentation, pose, depth
# ---------------------------------------------------------------------------


def segment_people(model: Any, image: np.ndarray, device: str) -> list[tuple[np.ndarray, float]]:
    """Every person instance as ``(full-resolution bool mask, confidence)``."""
    h, w = image.shape[:2]
    result = model.predict(image, device=device, classes=[0], retina_masks=True, verbose=False)[0]
    if result.masks is None or len(result.masks) == 0:
        return []
    data = result.masks.data
    masks = data.detach().cpu().numpy() if hasattr(data, "detach") else np.asarray(data)
    confs = result.boxes.conf if result.boxes is not None else None
    conf = (
        (confs.detach().cpu().numpy() if hasattr(confs, "detach") else np.asarray(confs))
        if confs is not None
        else np.ones(len(masks))
    )
    out = []
    for m, c in zip(masks, conf, strict=False):
        mb = m > 0.5
        if mb.shape != (h, w):
            mb = cv2.resize(mb.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        out.append((mb, float(c)))
    return out


def choose_subject(instances: list[tuple[np.ndarray, float]], width: int) -> int:
    """Index of the subject: the largest person, favouring the image centre."""
    best, best_score = 0, -1.0
    for i, (m, _c) in enumerate(instances):
        area = float(m.sum())
        if area <= 0:
            continue
        cx = float(np.nonzero(m)[1].mean())
        centrality = 1.0 - min(1.0, abs(cx - width / 2.0) / (width / 2.0))
        score = area * (0.5 + 0.5 * centrality)
        if score > best_score:
            best, best_score = i, score
    return best


def refine_mask_grabcut(
    image: np.ndarray, mask: np.ndarray, *, band_px: int = 10, iterations: int = 3
) -> tuple[np.ndarray, float]:
    """GrabCut seeded by the mask: certain core, uncertain band, certain background.

    Returns the refined mask and its relative area change. The caller keeps the
    original mask when the change is too large (GrabCut lost the person).
    """
    m = np.asarray(mask, dtype=np.uint8)
    if m.sum() == 0:
        return mask.astype(bool), 0.0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band_px + 1, 2 * band_px + 1))
    core = cv2.erode(m, kernel)
    outer = cv2.dilate(m, kernel)
    gc = np.full(m.shape, cv2.GC_BGD, dtype=np.uint8)
    gc[outer > 0] = cv2.GC_PR_BGD
    gc[m > 0] = cv2.GC_PR_FGD
    gc[core > 0] = cv2.GC_FGD
    # Preserve narrow background corridors separating distinct foreground runs
    # (e.g. inner thigh gap, arm-to-trunk gap) so GrabCut does not bridge limbs.
    horiz_k = cv2.getStructuringElement(cv2.MORPH_RECT, (4 * band_px + 1, 1))
    corridor = (cv2.morphologyEx(m, cv2.MORPH_CLOSE, horiz_k) > 0) & (m == 0)
    k3 = np.ones((1, 3), np.uint8)
    eroded_corridor = cv2.erode(corridor.astype(np.uint8), k3)
    thin_gap = corridor & (cv2.dilate(eroded_corridor, k3) == 0)
    separator_mask = (eroded_corridor > 0) | thin_gap
    gc[separator_mask] = cv2.GC_BGD
    ys, xs = np.nonzero(outer)
    pad = 4 * band_px
    y0, y1 = max(0, ys.min() - pad), min(m.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(m.shape[1], xs.max() + pad + 1)
    sub = gc[y0:y1, x0:x1].copy()
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(image[y0:y1, x0:x1], sub, (0, 0, 0, 0), bgd, fgd, iterations, cv2.GC_INIT_WITH_MASK)
    refined = np.zeros(m.shape, dtype=bool)
    refined[y0:y1, x0:x1] = (sub == cv2.GC_FGD) | (sub == cv2.GC_PR_FGD)
    refined[separator_mask] = False
    # Keep the components that hold part of the original core (drops background blobs;
    # an arm held away from the trunk is its own component and stays).
    n, labels = cv2.connectedComponents(refined.astype(np.uint8))
    if n > 2:
        overlap = np.bincount(labels[core > 0].ravel(), minlength=n)
        overlap[0] = 0
        refined = np.isin(labels, np.flatnonzero(overlap > 0))
    change = abs(float(refined.sum()) - float(m.sum())) / float(m.sum())
    return refined, change


def pose_keypoints_image(
    model: Any, image: np.ndarray, device: str, subject_mask: np.ndarray
) -> np.ndarray:
    """COCO-17 keypoints ``(17, 3)`` of the detection that best overlaps the subject mask."""
    result = model.predict(image, device=device, verbose=False)[0]
    empty = np.full((17, 3), np.nan)
    empty[:, 2] = 0.0
    if result.keypoints is None or len(result.keypoints) == 0:
        return empty
    data = result.keypoints.data
    kps = data.detach().cpu().numpy() if hasattr(data, "detach") else np.asarray(data)
    h, w = subject_mask.shape
    best, best_score = None, -1.0
    for kp in kps:
        xy = kp[:, :2]
        ok = (kp[:, 2] > 0.3) & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
        if not np.any(ok):
            continue
        inside = subject_mask[xy[ok, 1].astype(int), xy[ok, 0].astype(int)]
        score = float(inside.mean()) * float(ok.sum())
        if score > best_score:
            best, best_score = kp, score
    return np.asarray(best, dtype=np.float64) if best is not None else empty


def filter_person_depth(
    depth: np.ndarray,
    mask: np.ndarray,
    *,
    erode_px: int = 5,
    mad_k: float = 3.0,
    z_range: tuple[float, float] = (0.3, 15.0),
) -> tuple[np.ndarray, dict[str, float]]:
    """Person depth with NaN outside the eroded mask and outliers removed."""
    m = np.asarray(mask, dtype=np.uint8)
    if erode_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        m = cv2.erode(m, k)
    z = np.asarray(depth, dtype=np.float64)
    keep = (m > 0) & np.isfinite(z) & (z >= z_range[0]) & (z <= z_range[1])
    stats: dict[str, float] = {"n_pixels": float(keep.sum())}
    out = np.full(z.shape, np.nan, dtype=np.float32)
    if not np.any(keep):
        return out, stats
    vals = z[keep]
    med = float(np.median(vals))
    # MAD floor of 1 % of the distance: a flat (or synthetic) surface has MAD 0.
    mad = max(float(np.median(np.abs(vals - med))) * 1.4826, 0.01 * med)
    keep &= np.abs(z - med) <= mad_k * mad
    out[keep] = z[keep]
    vals = z[keep]
    stats.update(
        {
            "median_m": float(np.median(vals)),
            "p05_m": float(np.percentile(vals, 5)),
            "p95_m": float(np.percentile(vals, 95)),
            "mad_m": mad,
            "kept_fraction": float(keep.sum()) / max(1.0, stats["n_pixels"]),
        }
    )
    background = (np.asarray(mask) == 0) & np.isfinite(z) & (z > 0)
    if np.any(background):
        stats["background_median_m"] = float(np.median(z[background]))
    return out, stats


def sharpness(image: np.ndarray, bbox: tuple[int, int, int, int]) -> float:
    x0, y0, x1, y1 = bbox
    crop = image[max(0, y0) : max(y0 + 1, y1), max(0, x0) : max(x0 + 1, x1)]
    if crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    scale = 800.0 / max(gray.shape)
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def analyze_view(
    image: np.ndarray,
    view: str,
    models: PerceptionModels,
    *,
    path: Path | str = "",
    imgsz: int = DEPTH_IMGSZ,
    mask_refine: str = "grabcut",
    depth_scale: float = 1.0,
) -> ViewAnalysis:
    """Segment, pose and depth of one photo, plus the checks that need nothing else."""
    if view not in VIEW_NAMES:
        raise ValueError(f"Unknown view {view!r}; expected one of {VIEW_NAMES}")
    h, w = image.shape[:2]
    instances = segment_people(models.seg, image, models.device)
    if not instances:
        analysis = ViewAnalysis(
            view, Path(path), (h, w), np.zeros((h, w), bool), np.zeros((17, 3)), n_people=0
        )
        analysis.set_check(
            QualityCheck(
                "single_person",
                "fail",
                0,
                "Nenhuma pessoa detectada na foto.",
                "No person detected in the photo.",
            )
        )
        return analysis
    idx = choose_subject(instances, w)
    mask, conf = instances[idx]
    subject_area = float(mask.sum())
    others = [float(m.sum()) / subject_area for j, (m, _c) in enumerate(instances) if j != idx]
    refined, change = mask, 0.0
    used_refine = False
    if mask_refine == "grabcut":
        candidate, change = refine_mask_grabcut(image, mask)
        if change <= GRABCUT_MAX_AREA_CHANGE:
            refined, used_refine = candidate, True
    ys, xs = np.nonzero(refined)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    kps = pose_keypoints_image(models.pose, image, models.device, refined)
    depth = yd.predict_depth(models.depth, image, models.device, imgsz) * float(depth_scale)
    depth_person, stats = filter_person_depth(depth, refined)
    analysis = ViewAnalysis(
        view=view,
        path=Path(path),
        image_shape=(h, w),
        mask=refined,
        keypoints=kps,
        depth=depth,
        depth_person=depth_person,
        n_people=len(instances),
        other_people_area_ratio=max(others, default=0.0),
        subject_conf=conf,
        bbox=bbox,
        mask_refined=used_refine,
        mask_area_change=change,
        sharpness=sharpness(image, bbox),
        depth_stats=stats,
    )
    for item in basic_checks(analysis):
        analysis.set_check(item)
    return analysis


# ---------------------------------------------------------------------------
# Quality checks
# ---------------------------------------------------------------------------


def _kp_ok(kps: np.ndarray, name: str, conf: float = KP_CONF) -> bool:
    k = kps[geo.COCO[name]]
    return bool(np.isfinite(k[0]) and k[2] >= conf)


def _kp_xy(kps: np.ndarray, name: str) -> np.ndarray:
    return np.asarray(kps[geo.COCO[name], :2], dtype=np.float64)


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    v1, v2 = a - b, c - b
    cosang = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosang))))


def check_single_person(a: ViewAnalysis) -> QualityCheck:
    if a.n_people == 0:
        return QualityCheck(
            "single_person", "fail", 0, "Nenhuma pessoa detectada.", "No person detected."
        )
    if a.other_people_area_ratio >= 0.25:
        return QualityCheck(
            "single_person",
            "warn",
            a.n_people,
            f"{a.n_people} pessoas na foto; usei a maior e mais central.",
            f"{a.n_people} people in the photo; the largest, most central one was used.",
        )
    return QualityCheck("single_person", "pass", a.n_people)


def check_full_body(a: ViewAnalysis) -> QualityCheck:
    borders = geo.touches_border(a.mask)
    if not borders:
        return QualityCheck("full_body_visible", "pass", [])
    if any(b in borders for b in ("top", "left", "right")):
        return QualityCheck(
            "full_body_visible",
            "fail",
            borders,
            f"O corpo toca a borda da imagem ({', '.join(borders)}): parte do corpo está cortada. "
            "Afaste a câmera ou centralize a pessoa.",
            f"The body touches the image border ({', '.join(borders)}): part of it is cut off. "
            "Move the camera back or centre the person.",
        )
    h_px = max(1, a.person_height_px)
    ankles = [
        _kp_xy(a.keypoints, n)[1] for n in ("left_ankle", "right_ankle") if _kp_ok(a.keypoints, n)
    ]
    gap = (a.image_shape[0] - 1 - max(ankles)) / h_px if ankles else 0.0
    if ankles and gap >= 0.03:
        return QualityCheck(
            "full_body_visible",
            "warn",
            borders,
            "Os pés tocam a borda inferior: o nível do chão nesta vista é incerto "
            "(a estatura em pixels não é usada aqui). Deixe espaço abaixo dos pés.",
            "The feet touch the bottom border: the floor level in this view is uncertain "
            "(its pixel stature is not used). Leave room below the feet.",
        )
    return QualityCheck(
        "full_body_visible",
        "fail",
        borders,
        "Os pés estão cortados na borda inferior. Afaste a câmera.",
        "The feet are cut off at the bottom border. Move the camera back.",
    )


def check_person_scale(a: ViewAnalysis) -> QualityCheck:
    frac = a.person_height_px / float(a.image_shape[0])
    if frac < PERSON_SCALE_FAIL:
        status = "fail"
    elif frac < PERSON_SCALE_WARN:
        status = "warn"
    else:
        return QualityCheck("person_scale", "pass", frac)
    return QualityCheck(
        "person_scale",
        status,
        frac,
        f"A pessoa ocupa só {frac:.0%} da altura da imagem; aproxime a câmera (alvo >= 60 %).",
        f"The person fills only {frac:.0%} of the image height; move closer (aim for >= 60 %).",
    )


def check_sharpness(a: ViewAnalysis) -> QualityCheck:
    if a.sharpness >= SHARPNESS_WARN:
        return QualityCheck("sharpness", "pass", a.sharpness)
    return QualityCheck(
        "sharpness",
        "warn",
        a.sharpness,
        "Foto pouco nítida (borrada ou tremida); as bordas da silhueta ficam imprecisas.",
        "Blurry photo; the silhouette edges are imprecise.",
    )


def required_keypoints(view: str) -> tuple[tuple[str, ...], ...]:
    """Groups of keypoints of which at least one per group must be confident."""
    if view in ("frontal", "posterior"):
        return (("left_shoulder",), ("right_shoulder",), ("left_hip",), ("right_hip",))
    return (("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"))


def check_keypoints(a: ViewAnalysis) -> QualityCheck:
    missing = [
        "/".join(group)
        for group in required_keypoints(a.view)
        if not any(_kp_ok(a.keypoints, n) for n in group)
    ]
    if not missing:
        return QualityCheck("keypoint_confidence", "pass", [])
    return QualityCheck(
        "keypoint_confidence",
        "fail",
        missing,
        f"Pontos do corpo não encontrados com confiança: {', '.join(missing)}.",
        f"Body keypoints not found with confidence: {', '.join(missing)}.",
    )


def check_knees(a: ViewAnalysis) -> QualityCheck:
    angles = []
    for side in ("left", "right"):
        names = (f"{side}_hip", f"{side}_knee", f"{side}_ankle")
        if all(_kp_ok(a.keypoints, n) for n in names):
            angles.append(_angle(*(_kp_xy(a.keypoints, n) for n in names)))
    if not angles:
        return QualityCheck("knee_extension", "pass", None)
    worst = min(angles)
    if worst >= KNEE_ANGLE_WARN:
        return QualityCheck("knee_extension", "pass", worst)
    return QualityCheck(
        "knee_extension",
        "warn",
        worst,
        f"Joelho flexionado ({worst:.0f} graus); fique em pé com os joelhos estendidos.",
        f"Knee bent ({worst:.0f} deg); stand with the knees straight.",
    )


def check_feet_planted(a: ViewAnalysis) -> QualityCheck:
    if not (_kp_ok(a.keypoints, "left_ankle") and _kp_ok(a.keypoints, "right_ankle")):
        return QualityCheck("feet_planted", "pass", None)
    dy = abs(_kp_xy(a.keypoints, "left_ankle")[1] - _kp_xy(a.keypoints, "right_ankle")[1])
    frac = dy / max(1.0, float(a.person_height_px))
    if frac <= FEET_LEVEL_WARN:
        return QualityCheck("feet_planted", "pass", frac)
    return QualityCheck(
        "feet_planted",
        "warn",
        frac,
        "Um pé está levantado (foto no meio de um passo); use uma foto parada com os dois pés no chão.",
        "One foot is lifted (photo taken mid-step); use a still photo with both feet on the floor.",
    )


def arm_capsules(a: ViewAnalysis) -> np.ndarray | None:
    """Mask of both arms from the keypoints (radius ~3 % of the person's height)."""
    segments = []
    for side in ("left", "right"):
        pts = [f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist"]
        for p, q in zip(pts[:-1], pts[1:], strict=True):
            if _kp_ok(a.keypoints, p, 0.3) and _kp_ok(a.keypoints, q, 0.3):
                start = _kp_xy(a.keypoints, p)
                if p.endswith("shoulder"):
                    # Start the capsule below the shoulder so the trunk is not erased.
                    start = start + 0.35 * (_kp_xy(a.keypoints, q) - start)
                segments.append((start, _kp_xy(a.keypoints, q)))
    if not segments:
        return None
    return geo.capsule_mask(a.image_shape, segments, 0.03 * a.person_height_px)


def arm_axis_x(a: ViewAnalysis, row: float) -> list[float]:
    """Image x of each arm's centre line (shoulder-elbow-wrist-hand) at an image row."""
    out: list[float] = []
    for side in ("left", "right"):
        names = (f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist")
        if not all(_kp_ok(a.keypoints, n, 0.3) for n in names):
            continue
        pts = [_kp_xy(a.keypoints, n) for n in names]
        pts.append(pts[2] + 0.35 * (pts[2] - pts[1]))  # hand tip, roughly
        for p, q in zip(pts[:-1], pts[1:], strict=True):
            lo, hi = sorted((p[1], q[1]))
            if lo <= row <= hi and hi > lo:
                s = (row - p[1]) / (q[1] - p[1])
                out.append(float(p[0] + s * (q[0] - p[0])))
                break
    return out


def trunk_rows(a: ViewAnalysis) -> tuple[float, float] | None:
    """Image rows of the shoulder line and the hip line (mean of the confident sides)."""
    sh = [
        _kp_xy(a.keypoints, n)[1]
        for n in ("left_shoulder", "right_shoulder")
        if _kp_ok(a.keypoints, n)
    ]
    hp = [_kp_xy(a.keypoints, n)[1] for n in ("left_hip", "right_hip") if _kp_ok(a.keypoints, n)]
    if not sh or not hp:
        return None
    return float(np.mean(sh)), float(np.mean(hp))


def trunk_center_x(a: ViewAnalysis, row: float) -> float | None:
    names = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
    xs = [_kp_xy(a.keypoints, n)[0] for n in names if _kp_ok(a.keypoints, n)]
    return float(np.mean(xs)) if xs else None


def check_arms_separation(a: ViewAnalysis) -> QualityCheck:
    if a.view not in ("frontal", "posterior"):
        return QualityCheck("arms_separation", "pass", None)
    rows = trunk_rows(a)
    arms = arm_capsules(a)
    if rows is None or arms is None:
        return QualityCheck("arms_separation", "pass", None)
    touching = 0
    total = 0
    for t in np.linspace(0.3, 1.0, 15):
        row = rows[0] + t * (rows[1] - rows[0])
        cx = trunk_center_x(a, row)
        if cx is None:
            continue
        ext = geo.trunk_extent(a.mask, row, cx, exclude=arms, arm_x=arm_axis_x(a, row), band=0)
        total += 1
        touching += int("arms_touching_trunk" in ext.flags)
    frac = touching / total if total else 0.0
    if frac <= 0.3:
        return QualityCheck("arms_separation", "pass", frac)
    return QualityCheck(
        "arms_separation",
        "warn",
        frac,
        "Braços encostados no tronco: larguras de cintura e quadril na silhueta ficam incertas. "
        "Afaste os braços do corpo (30 a 45 graus).",
        "Arms touch the trunk: waist and hip widths in the silhouette are uncertain. "
        "Hold the arms 30-45 degrees away from the body.",
    )


def basic_checks(a: ViewAnalysis) -> list[QualityCheck]:
    return [
        check_single_person(a),
        check_full_body(a),
        check_person_scale(a),
        check_sharpness(a),
        check_keypoints(a),
        check_knees(a),
        check_feet_planted(a),
        check_arms_separation(a),
    ]


def yaw_from_depth(a: ViewAnalysis, focal_px: float) -> float | None:
    """Body rotation of a frontal/posterior photo from the depth of the left/right shoulder and hip.

    Returns the signed deviation from the facing direction, in degrees.
    """
    if a.depth is None or a.view not in ("frontal", "posterior"):
        return None
    angles = []
    for left, right in (("left_shoulder", "right_shoulder"), ("left_hip", "right_hip")):
        if not (_kp_ok(a.keypoints, left) and _kp_ok(a.keypoints, right)):
            continue
        uv = np.stack([_kp_xy(a.keypoints, left), _kp_xy(a.keypoints, right)])
        z, _n = yd.sample_depth(a.depth, uv, radius=8, mask=a.mask)
        if not np.all(np.isfinite(z)):
            continue
        dx_m = abs(uv[0, 0] - uv[1, 0]) * float(np.mean(z)) / focal_px
        if dx_m <= 0:
            continue
        angles.append(math.degrees(math.atan2(float(z[0] - z[1]), dx_m)))
    return float(np.mean(angles)) if angles else None


def yaw_from_side_keypoints(a: ViewAnalysis, frontal_shoulder_px: float | None) -> float | None:
    """Deviation of a lateral photo from 90 degrees, from how far apart the shoulders look."""
    if a.view not in ("lateral_left", "lateral_right") or not frontal_shoulder_px:
        return None
    if not (
        _kp_ok(a.keypoints, "left_shoulder", 0.3) and _kp_ok(a.keypoints, "right_shoulder", 0.3)
    ):
        return None
    dx = abs(_kp_xy(a.keypoints, "left_shoulder")[0] - _kp_xy(a.keypoints, "right_shoulder")[0])
    return math.degrees(math.asin(min(1.0, dx / frontal_shoulder_px)))


def yaw_check(deviation_deg: float | None, source: str | None) -> QualityCheck:
    if deviation_deg is None:
        return QualityCheck("view_yaw", "pass", None)
    dev = abs(deviation_deg)
    if dev <= YAW_WARN_DEG:
        return QualityCheck("view_yaw", "pass", deviation_deg)
    status = "fail" if dev > YAW_FAIL_DEG else "warn"
    return QualityCheck(
        "view_yaw",
        status,
        deviation_deg,
        f"A pessoa está girada {dev:.0f} graus em relação ao plano esperado ({source}). "
        "Use marcas no chão para girar de 90 em 90 graus.",
        f"The person is rotated {dev:.0f} deg from the expected plane ({source}). "
        "Use floor marks to turn in 90-degree steps.",
    )


def angle_difference(a: float, b: float) -> float:
    """Signed smallest difference a - b in degrees, in (-180, 180]."""
    d = (a - b + 180.0) % 360.0 - 180.0
    return 180.0 if d == -180.0 else d


def depth_stature_cm(a: ViewAnalysis, focal_px: float) -> float | None:
    """Stature implied by the depth map: median person depth x pixel height / focal."""
    z = a.depth_stats.get("median_m")
    if not z or focal_px <= 0:
        return None
    return float(z) * a.person_height_px / focal_px * 100.0


def depth_consistency_check(estimate_cm: float | None, height_cm: float) -> QualityCheck:
    if estimate_cm is None:
        return QualityCheck("depth_stature_consistency", "pass", None)
    err = (estimate_cm - height_cm) / height_cm
    if abs(err) <= DEPTH_STATURE_WARN:
        return QualityCheck("depth_stature_consistency", "pass", err)
    return QualityCheck(
        "depth_stature_consistency",
        "warn",
        err,
        f"A profundidade YOLO26 com a focal usada implica estatura {estimate_cm:.0f} cm "
        f"({err:+.0%}). Só informativo: indica escala da profundidade ou focal incorretas; "
        "use --focal-px/--fov-deg ou calibre a profundidade.",
        f"The YOLO26 depth with the focal used implies a stature of {estimate_cm:.0f} cm "
        f"({err:+.0%}). Informative only: the depth scale or the focal length is off; "
        "give --focal-px/--fov-deg or calibrate the depth.",
    )


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------


def colorize_depth(depth: np.ndarray) -> np.ndarray:
    return yd._colorize(np.nan_to_num(np.asarray(depth, dtype=np.float32), nan=0.0))


def person_point_cloud(
    a: ViewAnalysis, image: np.ndarray, focal_px: float, step: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """Camera-frame points (m) and RGB colours of the cleaned person depth."""
    if a.depth_person is None:
        return np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
    h, w = a.image_shape
    ys, xs = np.mgrid[0:h:step, 0:w:step]
    z = a.depth_person[ys, xs]
    ok = np.isfinite(z)
    uv = np.stack([xs[ok], ys[ok]], axis=1).astype(np.float64)
    K = yd.intrinsics_from_focal(focal_px, w, h)
    pts = yd.backproject_pinhole(uv, z[ok], K)
    rgb = image[ys[ok], xs[ok]][:, ::-1]
    return pts, rgb


def draw_overlay(
    image: np.ndarray,
    a: ViewAnalysis,
    levels: Iterable[tuple[str, float, float | None, float | None]] = (),
) -> np.ndarray:
    """Mask contour, keypoints and the measured rows (``(label, row, left, right)``)."""
    out = image.copy()
    contours, _ = cv2.findContours(
        a.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    cv2.drawContours(out, contours, -1, (0, 0, 255), 2)
    for x, y, c in a.keypoints:
        if np.isfinite(x) and c >= 0.3:
            cv2.circle(out, (int(x), int(y)), 6, (0, 255, 255), -1)
    for label, row, left, right in levels:
        y = int(round(row))
        x0 = int(left) if left is not None else 0
        x1 = int(right) if right is not None else out.shape[1] - 1
        cv2.line(out, (x0, y), (x1, y), (0, 200, 0), 2)
        cv2.putText(out, label, (x1 + 6, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 120, 0), 2)
    color = {"pass": (0, 160, 0), "warn": (0, 165, 255), "fail": (0, 0, 255)}[a.status]
    cv2.putText(out, f"{a.view}: {a.status}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 3)
    return out
