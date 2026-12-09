"""
================================================================================
Script: anthropo_geometry.py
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

Pure geometry for the photo anthropometry module (``anthropometry_photos.py``):
numpy / OpenCV / SciPy only, no neural network, fully testable.

* **Mesh**: plane x triangle-mesh intersection assembled into closed loops
  (``slice_mesh``), the "tape" perimeter of a cross-section (convex hull, as a
  tape measure bridges concavities), loop selection, volume and area of a
  closed mesh. Circumferences follow arXiv:2112.11992 (Skorvankova, Riecicky &
  Madaras): the mesh is cut by a horizontal plane (trunk, neck uses the neck
  axis) or by a plane normal to the limb segment (arm, forearm, wrist, thigh,
  calf); lengths are distances between joints.
* **Cross-section models** for the silhouette-only path: Ramanujan ellipse,
  superellipse perimeter, and the superellipse exponent fitted to a depth
  relief profile (scale-free, so the absolute error of a monocular depth map
  does not enter).
* **Silhouettes**: row runs, arm "capsule" masks from 2D keypoints, the trunk
  run at an image row and the leg runs.
* **Measurement catalogue** (``MEASUREMENT_DEFS``) with English and Portuguese
  labels, and the anatomical level rules (fractions of the trunk between the
  shoulder-joint line, t = 0, and the hip-joint line, t = 1).
* **Fusion**: inverse-variance mean of the mesh value and the
  silhouette-corrected value, plus their disagreement, and the confidence label.

Body frame used by the mesh functions: metres or centimetres, +Y up, +Z
toward the front of the body, +X to the body's LEFT (MHR neutral frame).

================================================================================
License
================================================================================

GNU Affero General Public License v3.0 - https://www.gnu.org/licenses/agpl-3.0.html
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

Vec = Sequence[float] | np.ndarray

# ---------------------------------------------------------------------------
# Keypoint tables
# ---------------------------------------------------------------------------

#: MHR70 indices (order of ``sam3dinov3.MHR70_NAMES``).
MHR = {
    "nose": 0,
    "left_eye": 1,
    "right_eye": 2,
    "left_ear": 3,
    "right_ear": 4,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_elbow": 7,
    "right_elbow": 8,
    "left_hip": 9,
    "right_hip": 10,
    "left_knee": 11,
    "right_knee": 12,
    "left_ankle": 13,
    "right_ankle": 14,
    "left_heel": 17,
    "right_heel": 20,
    "right_middle_tip": 29,
    "right_wrist": 41,
    "left_middle_tip": 50,
    "left_wrist": 62,
    "left_olecranon": 63,
    "right_olecranon": 64,
    "left_cubital_fossa": 65,
    "right_cubital_fossa": 66,
    "left_acromion": 67,
    "right_acromion": 68,
    "neck": 69,
}

#: COCO-17 indices (YOLO pose).
COCO = {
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

#: COCO-17 index -> MHR70 index of the same anatomical point.
COCO_TO_MHR = {
    COCO[name]: MHR[name]
    for name in (
        "nose",
        "left_eye",
        "right_eye",
        "left_ear",
        "right_ear",
        "left_shoulder",
        "right_shoulder",
        "left_elbow",
        "right_elbow",
        "left_wrist",
        "right_wrist",
        "left_hip",
        "right_hip",
        "left_knee",
        "right_knee",
        "left_ankle",
        "right_ankle",
    )
}

SIDES = ("left", "right")

# ---------------------------------------------------------------------------
# Measurement catalogue
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MeasureDef:
    id: str
    kind: str  # circumference | breadth | depth | length | stature | volume | area
    label_en: str
    label_pt: str
    region: str
    side: str | None = None
    unit: str = "cm"


def _bilateral(base: str, kind: str, en: str, pt: str, region: str) -> list[MeasureDef]:
    return [
        MeasureDef(
            f"{base}_{s[0]}",
            kind,
            f"{en} ({s})",
            f"{pt} ({'esquerda' if s == 'left' else 'direita'})",
            region,
            s,
        )
        for s in SIDES
    ]


MEASUREMENT_DEFS: tuple[MeasureDef, ...] = (
    MeasureDef("stature", "stature", "Stature", "Estatura", "body"),
    MeasureDef("neck_circ", "circumference", "Neck girth", "Perímetro do pescoço", "neck"),
    MeasureDef("chest_circ", "circumference", "Chest girth", "Perímetro do tórax", "trunk"),
    MeasureDef(
        "waist_circ_narrowest",
        "circumference",
        "Waist girth, narrowest (ISAK)",
        "Perímetro da cintura, menor (ISAK)",
        "trunk",
    ),
    MeasureDef(
        "waist_circ_who",
        "circumference",
        "Waist girth, rib-iliac midpoint (WHO)",
        "Perímetro da cintura, ponto médio costela-crista (OMS)",
        "trunk",
    ),
    MeasureDef(
        "waist_circ_iliac",
        "circumference",
        "Waist girth, iliac crest / navel (NHANES, Navy)",
        "Perímetro da cintura, crista ilíaca / umbigo (NHANES, Marinha)",
        "trunk",
    ),
    MeasureDef(
        "hip_circ", "circumference", "Hip girth, maximum", "Perímetro do quadril, máximo", "trunk"
    ),
    *_bilateral(
        "thigh_mid_circ", "circumference", "Mid-thigh girth", "Perímetro da coxa média", "thigh"
    ),
    *_bilateral(
        "calf_max_circ",
        "circumference",
        "Calf girth, maximum",
        "Perímetro da panturrilha, máximo",
        "calf",
    ),
    *_bilateral(
        "arm_relaxed_circ",
        "circumference",
        "Arm girth, relaxed",
        "Perímetro do braço relaxado",
        "arm",
    ),
    *_bilateral(
        "forearm_max_circ",
        "circumference",
        "Forearm girth, maximum",
        "Perímetro do antebraço, máximo",
        "forearm",
    ),
    *_bilateral("wrist_circ", "circumference", "Wrist girth", "Perímetro do punho", "wrist"),
    MeasureDef("bideltoid_breadth", "breadth", "Bideltoid breadth", "Largura bideltoide", "trunk"),
    MeasureDef(
        "biacromial_breadth",
        "breadth",
        "Biacromial breadth (joint model)",
        "Largura biacromial (modelo articular)",
        "trunk",
    ),
    MeasureDef("chest_breadth", "breadth", "Chest breadth", "Largura do tórax", "trunk"),
    MeasureDef(
        "waist_breadth",
        "breadth",
        "Waist breadth (WHO level)",
        "Largura da cintura (nível OMS)",
        "trunk",
    ),
    MeasureDef("hip_breadth", "breadth", "Hip breadth", "Largura do quadril", "trunk"),
    MeasureDef("chest_depth", "depth", "Chest depth", "Profundidade do tórax", "trunk"),
    MeasureDef(
        "waist_depth",
        "depth",
        "Waist depth (WHO level)",
        "Profundidade da cintura (nível OMS)",
        "trunk",
    ),
    MeasureDef("hip_depth", "depth", "Hip depth", "Profundidade do quadril", "trunk"),
    *_bilateral(
        "upper_arm_length",
        "length",
        "Upper-arm length (joint centres)",
        "Comprimento do braço (centros articulares)",
        "arm",
    ),
    *_bilateral(
        "forearm_length",
        "length",
        "Forearm length (joint centres)",
        "Comprimento do antebraço (centros articulares)",
        "forearm",
    ),
    *_bilateral(
        "thigh_length",
        "length",
        "Thigh length (joint centres)",
        "Comprimento da coxa (centros articulares)",
        "thigh",
    ),
    *_bilateral(
        "shank_length",
        "length",
        "Shank length (joint centres)",
        "Comprimento da perna (centros articulares)",
        "calf",
    ),
    MeasureDef(
        "trunk_length",
        "length",
        "Trunk length (neck to mid-hip)",
        "Comprimento do tronco (pescoço ao quadril)",
        "trunk",
    ),
    MeasureDef(
        "hip_height", "length", "Hip-joint height", "Altura do quadril (articulação)", "body"
    ),
    MeasureDef(
        "crotch_height", "length", "Crotch height (inside leg)", "Altura do entrepernas", "body"
    ),
    MeasureDef("arm_span_est", "length", "Arm span (estimated)", "Envergadura (estimada)", "body"),
    MeasureDef(
        "body_volume",
        "volume",
        "Body volume (3D mesh)",
        "Volume corporal (malha 3D)",
        "body",
        unit="L",
    ),
    MeasureDef(
        "body_surface_area",
        "area",
        "Body surface area (3D mesh)",
        "Área de superfície corporal (malha 3D)",
        "body",
        unit="m2",
    ),
)

DEFS_BY_ID: dict[str, MeasureDef] = {d.id: d for d in MEASUREMENT_DEFS}

#: Trunk levels as fractions t between the shoulder-joint line (0) and the
#: hip-joint line (1). Fixed levels are a single t; searched levels a range
#: with "min" or "max" of the trunk perimeter. Anatomical proxies, documented
#: as such: the joint centres stand in for the bony landmarks.
TRUNK_LEVELS: dict[str, tuple[str, float, float]] = {
    "chest_circ": ("fixed", 0.27, 0.27),
    "waist_circ_narrowest": ("min", 0.45, 0.85),
    "waist_circ_who": ("fixed", 0.70, 0.70),
    "waist_circ_iliac": ("fixed", 0.80, 0.80),
    "hip_circ": ("max", 0.95, 1.30),
}
#: Prior superellipse exponents of each cross-section (2 = ellipse).
SHAPE_PRIOR_N = {
    "neck": 2.0,
    "chest_circ": 2.3,
    "waist_circ_narrowest": 2.2,
    "waist_circ_who": 2.2,
    "waist_circ_iliac": 2.2,
    "hip_circ": 2.3,
    "thigh": 2.0,
    "calf": 2.0,
    "arm": 2.0,
    "forearm": 2.0,
    "wrist": 2.2,
}
#: Depth / width ratio assumed when only one dimension is seen (silhouette-only path).
DEPTH_WIDTH_PRIOR = {
    "neck": 1.05,
    "thigh": 1.0,
    "calf": 1.05,
    "arm": 1.0,
    "forearm": 0.85,
    "wrist": 0.7,
}

# ---------------------------------------------------------------------------
# Mesh primitives
# ---------------------------------------------------------------------------


def _unit(v: Vec) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n == 0.0:
        raise ValueError("zero-length vector")
    return v / n


def plane_basis(normal: Vec, hint: Vec = (1.0, 0.0, 0.0)) -> np.ndarray:
    """Two orthonormal in-plane axes (rows) for ``normal``; the first is closest to ``hint``."""
    n = _unit(normal)
    h = np.asarray(hint, dtype=np.float64)
    u = h - np.dot(h, n) * n
    if np.linalg.norm(u) < 1e-9:
        alt = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = alt - np.dot(alt, n) * n
    u = _unit(u)
    v = np.cross(n, u)
    return np.vstack([u, v])


def slice_mesh(
    vertices: np.ndarray, faces: np.ndarray, origin: Vec, normal: Vec
) -> list[np.ndarray]:
    """Closed loops (each ``(k, 3)``, ordered) where the plane cuts a triangle mesh.

    Vertices lying exactly on the plane are nudged to one side, so every
    crossing face contributes exactly one segment and a closed manifold gives
    closed loops. Open chains (holes in the mesh) are returned too.
    """
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    n = _unit(np.asarray(normal, dtype=np.float64))
    d = (V - np.asarray(origin, dtype=np.float64)) @ n
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    above = d[F] > 0
    count = above.sum(axis=1)
    crossing = (count == 1) | (count == 2)
    if not np.any(crossing):
        return []
    Fc = F[crossing]
    Ac = above[crossing]
    n_vert = len(V)
    # For each crossing face, its two crossing edges.
    edge_pairs = ((0, 1), (1, 2), (2, 0))
    keys = np.zeros((len(Fc), 2), dtype=np.int64)
    filled = np.zeros(len(Fc), dtype=np.int64)
    for a, b in edge_pairs:
        cross = Ac[:, a] != Ac[:, b]
        lo = np.minimum(Fc[:, a], Fc[:, b])
        hi = np.maximum(Fc[:, a], Fc[:, b])
        key = lo * n_vert + hi
        rows = np.flatnonzero(cross)
        keys[rows, filled[rows]] = key[rows]
        filled[rows] += 1
    uniq, inverse = np.unique(keys.reshape(-1), return_inverse=True)
    seg = inverse.reshape(-1, 2)
    a_idx = uniq // n_vert
    b_idx = uniq % n_vert
    t = d[a_idx] / (d[a_idx] - d[b_idx])
    points = V[a_idx] + t[:, None] * (V[b_idx] - V[a_idx])

    neighbours: list[list[int]] = [[] for _ in range(len(uniq))]
    for i, (p, q) in enumerate(seg):
        neighbours[p].append(i)
        neighbours[q].append(i)
    used = np.zeros(len(seg), dtype=bool)
    loops: list[np.ndarray] = []
    for start_seg in range(len(seg)):
        if used[start_seg]:
            continue
        used[start_seg] = True
        first, current = int(seg[start_seg, 0]), int(seg[start_seg, 1])
        chain = [first, current]
        while current != first:
            nxt = next((s for s in neighbours[current] if not used[s]), None)
            if nxt is None:
                break
            used[nxt] = True
            p, q = seg[nxt]
            current = int(q if p == current else p)
            chain.append(current)
        if chain[-1] == chain[0]:
            chain = chain[:-1]
        loops.append(points[chain])
    return loops


def polygon_perimeter(points2d: np.ndarray, closed: bool = True) -> float:
    p = np.asarray(points2d, dtype=np.float64)
    if len(p) < 2:
        return 0.0
    seg = np.diff(np.vstack([p, p[:1]]) if closed else p, axis=0)
    return float(np.sum(np.linalg.norm(seg, axis=1)))


def convex_hull_2d(points2d: np.ndarray) -> np.ndarray:
    """Ordered convex-hull vertices of a 2D point set."""
    from scipy.spatial import ConvexHull

    p = np.asarray(points2d, dtype=np.float64)
    if len(p) < 3:
        return p
    hull = ConvexHull(p)
    return p[hull.vertices]


def convex_perimeter(points2d: np.ndarray) -> float:
    """Perimeter of the convex hull: what a tape measure reads around a section."""
    return polygon_perimeter(convex_hull_2d(points2d))


def project_to_plane(points: np.ndarray, origin: Vec, basis: np.ndarray) -> np.ndarray:
    return (np.asarray(points, dtype=np.float64) - np.asarray(origin, dtype=np.float64)) @ basis.T


def point_in_polygon(polygon2d: np.ndarray, point2d: Vec) -> bool:
    poly = np.asarray(polygon2d, dtype=np.float32).reshape(-1, 1, 2)
    if len(poly) < 3:
        return False
    return cv2.pointPolygonTest(poly, (float(point2d[0]), float(point2d[1])), False) >= 0


def is_closed_manifold(faces: np.ndarray) -> bool:
    """True when every edge is shared by exactly two faces (volume is then meaningful)."""
    F = np.asarray(faces, dtype=np.int64)
    edges = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return bool(np.all(counts == 2))


def mesh_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Enclosed volume (cube of the vertex unit) of a closed, consistently oriented mesh."""
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0)


def mesh_area(vertices: np.ndarray, faces: np.ndarray) -> float:
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2.0)


# ---------------------------------------------------------------------------
# Cross-section models
# ---------------------------------------------------------------------------


def ellipse_perimeter(a: float, b: float) -> float:
    """Ramanujan's second approximation; ``a``, ``b`` are semi-axes."""
    if a <= 0 or b <= 0:
        return 0.0
    h = ((a - b) / (a + b)) ** 2
    return math.pi * (a + b) * (1.0 + 3.0 * h / (10.0 + math.sqrt(4.0 - 3.0 * h)))


def superellipse_points(a: float, b: float, n: float, samples: int = 2048) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * np.pi, samples, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    x = a * np.sign(c) * np.abs(c) ** (2.0 / n)
    y = b * np.sign(s) * np.abs(s) ** (2.0 / n)
    return np.stack([x, y], axis=1)


def superellipse_perimeter(a: float, b: float, n: float, samples: int = 4096) -> float:
    """Perimeter of ``|x/a|^n + |y/b|^n = 1`` (n = 2 is the ellipse)."""
    if a <= 0 or b <= 0:
        return 0.0
    return polygon_perimeter(superellipse_points(a, b, n, samples))


def _relief_model(u: np.ndarray, n: float) -> np.ndarray:
    return 1.0 - np.clip(1.0 - np.abs(u) ** n, 0.0, None) ** (1.0 / n)


def fit_superellipse_exponent(
    u: np.ndarray,
    relief: np.ndarray,
    *,
    u_ref: float = 0.8,
    n_range: tuple[float, float] = (1.6, 3.2),
) -> float | None:
    """Superellipse exponent that best explains a depth relief across a section.

    ``u`` is the normalised position across the width (-1..1) and ``relief``
    the surface depth minus the depth at the centre. Both sides are divided by
    their value at ``|u| = u_ref``, so the unknown scale of a monocular depth
    map cancels. Returns None when the relief is too flat or noisy to say.
    """
    u = np.asarray(u, dtype=np.float64)
    r = np.asarray(relief, dtype=np.float64)
    ok = np.isfinite(u) & np.isfinite(r) & (np.abs(u) <= u_ref + 0.05)
    if ok.sum() < 8:
        return None
    u, r = u[ok], r[ok]
    near_ref = np.abs(np.abs(u) - u_ref) < 0.06
    if not np.any(near_ref):
        return None
    r_ref = float(np.median(r[near_ref]))
    if not math.isfinite(r_ref) or r_ref <= 1e-6:
        return None
    target = r / r_ref
    grid = np.linspace(n_range[0], n_range[1], 81)
    errors = []
    for n in grid:
        model = _relief_model(u, n) / _relief_model(np.array([u_ref]), n)[0]
        errors.append(float(np.median(np.abs(model - target))))
    best = int(np.argmin(errors))
    if errors[best] > 0.35:
        return None
    return float(grid[best])


# ---------------------------------------------------------------------------
# Silhouettes
# ---------------------------------------------------------------------------


def row_runs(row: np.ndarray) -> list[tuple[int, int]]:
    """``[start, end)`` of every run of True pixels in one mask row."""
    r = np.asarray(row, dtype=bool).astype(np.int8)
    diff = np.diff(np.concatenate([[0], r, [0]]))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def run_containing(runs: Iterable[tuple[int, int]], x: float) -> tuple[int, int] | None:
    best: tuple[int, int] | None = None
    best_dist = math.inf
    for start, end in runs:
        if start <= x < end:
            return (start, end)
        dist = min(abs(x - start), abs(x - (end - 1)))
        if dist < best_dist:
            best, best_dist = (start, end), dist
    return best if best_dist <= 3 else None


def capsule_mask(
    shape: tuple[int, int], segments: Iterable[tuple[np.ndarray, np.ndarray]], radius_px: float
) -> np.ndarray:
    """Union of thick segments (limb "capsules") drawn on an empty mask."""
    out = np.zeros(shape[:2], dtype=np.uint8)
    r = max(1, int(round(radius_px)))
    for p, q in segments:
        p = np.asarray(p, dtype=np.float64)
        q = np.asarray(q, dtype=np.float64)
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q))):
            continue
        a = (int(round(p[0])), int(round(p[1])))
        b = (int(round(q[0])), int(round(q[1])))
        cv2.line(out, a, b, 1, thickness=2 * r)
        cv2.circle(out, a, r, 1, -1)
        cv2.circle(out, b, r, 1, -1)
    return out.astype(bool)


@dataclass
class RowExtent:
    width_px: float | None
    left: float | None = None
    right: float | None = None
    flags: list[str] = field(default_factory=list)


def trunk_extent(
    mask: np.ndarray,
    row: float,
    center_x: float,
    *,
    exclude: np.ndarray | None = None,
    arm_x: Sequence[float] | None = None,
    band: int = 3,
) -> RowExtent:
    """Width of the trunk run at an image row (median over ``row +- band``).

    The arm touches the trunk on a row when the arm centre line (``arm_x``,
    image x of each arm axis at this row) falls inside the run that holds the
    trunk centre; without ``arm_x``, when that run overlaps ``exclude`` (an
    arm/hand mask). Then the arm pixels of ``exclude`` are removed, the run is
    measured again and ``arms_touching_trunk`` is flagged (the edge there is a
    guess, not a contour).
    """
    h, w = mask.shape[:2]
    flags: set[str] = set()
    widths, lefts, rights = [], [], []
    r0 = int(round(row))
    for r in range(r0 - band, r0 + band + 1):
        if not 0 <= r < h:
            continue
        runs = row_runs(mask[r])
        run = run_containing(runs, center_x)
        if run is None:
            continue
        if arm_x is not None:
            touching = any(run[0] <= x < run[1] for x in arm_x)
        else:
            touching = exclude is not None and bool(np.any(exclude[r, run[0] : run[1]]))
        if touching:
            flags.add("arms_touching_trunk")
            if exclude is not None:
                cleaned = mask[r] & ~exclude[r]
                run2 = run_containing(row_runs(cleaned), center_x)
                if run2 is not None:
                    run = run2
        if run[0] == 0 or run[1] == w:
            flags.add("touches_image_border")
        widths.append(run[1] - run[0])
        lefts.append(run[0])
        rights.append(run[1])
    if not widths:
        return RowExtent(None, flags=["no_trunk_run"])
    return RowExtent(
        float(np.median(widths)),
        float(np.median(lefts)),
        float(np.median(rights)),
        sorted(flags),
    )


def limb_extent(
    mask: np.ndarray,
    row: float,
    x_hint: float,
    *,
    other_x: Sequence[float] = (),
    band: int = 3,
) -> RowExtent:
    """Width of the run that holds ``x_hint`` (one leg or one arm) at an image row.

    ``other_x`` are the axes of the neighbouring parts (the other leg, the trunk
    centre). When the run holds one of them the parts are merged on this row
    (legs inside wide shorts, an arm against the trunk) and no width is given.
    """
    h = mask.shape[0]
    widths, lefts, rights = [], [], []
    merged = 0
    r0 = int(round(row))
    for r in range(r0 - band, r0 + band + 1):
        if not 0 <= r < h:
            continue
        run = run_containing(row_runs(mask[r]), x_hint)
        if run is None:
            continue
        if any(run[0] <= x < run[1] for x in other_x):
            merged += 1
            continue
        widths.append(run[1] - run[0])
        lefts.append(run[0])
        rights.append(run[1])
    if not widths:
        return RowExtent(None, flags=["limbs_merged" if merged else "no_limb_run"])
    return RowExtent(float(np.median(widths)), float(np.median(lefts)), float(np.median(rights)))


def mask_vertical_extent(mask: np.ndarray) -> tuple[int, int] | None:
    rows = np.flatnonzero(np.any(mask, axis=1))
    if rows.size == 0:
        return None
    return int(rows[0]), int(rows[-1])


def touches_border(mask: np.ndarray, margin: int = 2) -> list[str]:
    """Which image borders the mask reaches (``top``, ``bottom``, ``left``, ``right``)."""
    m = np.asarray(mask, dtype=bool)
    out = []
    if np.any(m[:margin]):
        out.append("top")
    if np.any(m[-margin:]):
        out.append("bottom")
    if np.any(m[:, :margin]):
        out.append("left")
    if np.any(m[:, -margin:]):
        out.append("right")
    return out


# ---------------------------------------------------------------------------
# Scale from keypoints
# ---------------------------------------------------------------------------


@dataclass
class RowScale:
    """Image row of a body height: ``row = floor_row - px_per_cm * height_cm``."""

    px_per_cm: float
    floor_row: float
    n_points: int
    residual_px: float
    source: str

    def row_of(self, height_cm: float) -> float:
        return self.floor_row - self.px_per_cm * height_cm

    def to_dict(self) -> dict[str, Any]:
        return {
            "px_per_cm": round(self.px_per_cm, 4),
            "floor_row": round(self.floor_row, 2),
            "n_points": self.n_points,
            "residual_px": round(self.residual_px, 2),
            "source": self.source,
        }


def fit_row_scale(
    rows: np.ndarray, heights_cm: np.ndarray, *, source: str = "keypoint_fit"
) -> RowScale | None:
    """Robust line ``row = floor - s * height`` through matched keypoints.

    One pass of least squares, then a second one without the points whose
    residual exceeds 3 MAD (a mis-detected keypoint, a lifted foot).
    """
    r = np.asarray(rows, dtype=np.float64)
    hgt = np.asarray(heights_cm, dtype=np.float64)
    ok = np.isfinite(r) & np.isfinite(hgt)
    r, hgt = r[ok], hgt[ok]
    if len(r) < 3 or np.ptp(hgt) < 20.0:
        return None
    A = np.stack([np.ones_like(hgt), -hgt], axis=1)
    coef, *_ = np.linalg.lstsq(A, r, rcond=None)
    res = r - A @ coef
    mad = float(np.median(np.abs(res - np.median(res)))) * 1.4826
    keep = np.abs(res) <= max(3.0 * mad, 4.0)
    if keep.sum() >= 3 and keep.sum() < len(r):
        coef, *_ = np.linalg.lstsq(A[keep], r[keep], rcond=None)
        res = r[keep] - A[keep] @ coef
    floor_row, s = float(coef[0]), float(coef[1])
    if s <= 0:
        return None
    return RowScale(s, floor_row, int(keep.sum()), float(np.sqrt(np.mean(res**2))), source)


# ---------------------------------------------------------------------------
# Mesh measurements (body frame, centimetres)
# ---------------------------------------------------------------------------


@dataclass
class MeshSection:
    value_cm: float
    width_cm: float | None = None
    depth_cm: float | None = None
    hull: np.ndarray | None = None  # (k, 2) tape polygon in plane coordinates
    origin: np.ndarray | None = None
    normal: np.ndarray | None = None
    level_t: float | None = None
    flags: list[str] = field(default_factory=list)
    basis: np.ndarray | None = None  # (2, 3) in-plane axes of ``hull``
    vertex_ids: np.ndarray | None = None
    axial_grad_cm_per_cm: float = 0.0

    def loop_3d(self) -> np.ndarray | None:
        """The tape polygon back in the body frame, ``(k, 3)`` (for drawing)."""
        if self.hull is None or self.origin is None or self.basis is None or len(self.hull) < 3:
            return None
        return np.asarray(self.origin, dtype=np.float64) + np.asarray(self.hull) @ self.basis


#: In-plane axes of a horizontal trunk cut: hull columns are (x, z).
_TRUNK_BASIS = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def _kp(kps: np.ndarray, name: str) -> np.ndarray:
    return np.asarray(kps[MHR[name]], dtype=np.float64)


def _mid(kps: np.ndarray, a: str, b: str) -> np.ndarray:
    return 0.5 * (_kp(kps, a) + _kp(kps, b))


def trunk_frame(kps: np.ndarray) -> dict[str, Any]:
    """Shoulder / hip lines of a body-frame keypoint set (Y up)."""
    sh = _mid(kps, "left_shoulder", "right_shoulder")
    hp = _mid(kps, "left_hip", "right_hip")
    return {
        "shoulder_y": float(sh[1]),
        "hip_y": float(hp[1]),
        "center_xz": np.array([0.5 * (sh[0] + hp[0]), 0.5 * (sh[2] + hp[2])]),
        "trunk_cm": float(sh[1] - hp[1]),
    }


def level_y(frame: dict[str, Any], t: float) -> float:
    return frame["shoulder_y"] - t * frame["trunk_cm"]


def _segment_plane_point(p: np.ndarray, q: np.ndarray, y: float) -> np.ndarray | None:
    if (p[1] - y) * (q[1] - y) > 0 or p[1] == q[1]:
        return None
    s = (y - p[1]) / (q[1] - p[1])
    return p + s * (q - p)


def _limb_points_at(
    kps: np.ndarray, y: float, names: Sequence[tuple[str, str]]
) -> list[np.ndarray]:
    out = []
    for a, b in names:
        hit = _segment_plane_point(_kp(kps, a), _kp(kps, b), y)
        if hit is not None:
            out.append(np.array([hit[0], hit[2]]))
    return out


_ARM_SEGMENTS = (
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("left_wrist", "left_middle_tip"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("right_wrist", "right_middle_tip"),
)
_LEG_SEGMENTS = (
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
)


def trunk_section(
    vertices: np.ndarray, faces: np.ndarray, kps: np.ndarray, y: float
) -> MeshSection | None:
    """Tape section of the trunk at height ``y``: every loop except the arms and hands.

    Each loop of the horizontal cut is assigned to the nearest of: the trunk
    axis, an arm/hand segment, a leg segment. Trunk and leg loops are kept
    (below the hip line the tape goes around both buttocks), arm loops are
    dropped, and the convex hull of what is left is the tape path.
    """
    loops = slice_mesh(vertices, faces, (0.0, y, 0.0), (0.0, 1.0, 0.0))
    if not loops:
        return None
    frame = trunk_frame(kps)
    arm_pts = _limb_points_at(kps, y, _ARM_SEGMENTS)
    leg_pts = _limb_points_at(kps, y, _LEG_SEGMENTS)
    keep: list[np.ndarray] = []
    dropped_arm = False
    for loop in loops:
        xz = loop[:, [0, 2]]
        c = xz.mean(axis=0)
        d_trunk = float(np.linalg.norm(c - frame["center_xz"]))
        d_leg = min((float(np.linalg.norm(c - p)) for p in leg_pts), default=math.inf)
        d_arm = min((float(np.linalg.norm(c - p)) for p in arm_pts), default=math.inf)
        if d_arm < min(d_trunk, d_leg):
            dropped_arm = True
            continue
        keep.append(xz)
    if not keep:
        return None
    pts = np.vstack(keep)
    hull = convex_hull_2d(pts)
    flags = ["arm_loop_excluded"] if dropped_arm else []
    return MeshSection(
        value_cm=polygon_perimeter(hull),
        width_cm=float(np.ptp(hull[:, 0])),
        depth_cm=float(np.ptp(hull[:, 1])),
        hull=hull,
        origin=np.array([0.0, y, 0.0]),
        normal=np.array([0.0, 1.0, 0.0]),
        flags=flags,
        basis=_TRUNK_BASIS,
    )


def limb_section(
    vertices: np.ndarray,
    faces: np.ndarray,
    p: np.ndarray,
    q: np.ndarray,
    s: float,
    *,
    width_hint: Vec = (1.0, 0.0, 0.0),
) -> MeshSection | None:
    """Tape section normal to the segment ``p -> q`` at fraction ``s`` along it.

    The loop that contains the segment axis is chosen (else the nearest one).
    ``width_cm`` is the extent along the in-plane axis closest to
    ``width_hint`` (the image's horizontal for the frontal view), ``depth_cm``
    the extent across it.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    axis = q - p
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        return None
    origin = p + s * axis
    normal = axis / length
    loops = slice_mesh(vertices, faces, origin, normal)
    if not loops:
        return None
    basis = plane_basis(normal, width_hint)
    best, best_d = None, math.inf
    for loop in loops:
        pts = project_to_plane(loop, origin, basis)
        if point_in_polygon(pts, (0.0, 0.0)):
            best, best_d = pts, 0.0
            break
        d = float(np.linalg.norm(pts.mean(axis=0)))
        if d < best_d:
            best, best_d = pts, d
    if best is None or best_d > 0.5 * length:
        return None
    hull = convex_hull_2d(best)
    return MeshSection(
        value_cm=polygon_perimeter(hull),
        width_cm=float(np.ptp(hull[:, 0])),
        depth_cm=float(np.ptp(hull[:, 1])),
        hull=hull,
        origin=origin,
        normal=normal,
        level_t=s,
        basis=basis,
    )


def _search(
    fn, lo: float, hi: float, mode: str, steps: int = 36
) -> tuple[float, MeshSection | None]:
    best_t, best = lo, None
    for t in np.linspace(lo, hi, steps):
        sec = fn(float(t))
        if sec is None:
            continue
        if (
            best is None
            or (mode == "max" and sec.value_cm > best.value_cm)
            or (mode == "min" and sec.value_cm < best.value_cm)
        ):
            best_t, best = float(t), sec
    return best_t, best


def crotch_height(vertices: np.ndarray, faces: np.ndarray, kps: np.ndarray) -> float | None:
    """Highest level, below the hip line, where the legs are separate loops."""
    frame = trunk_frame(kps)
    knee_y = float(_mid(kps, "left_knee", "right_knee")[1])
    hip_y = frame["hip_y"]
    last_joined: float | None = None
    for y in np.linspace(hip_y, knee_y, 120):
        loops = slice_mesh(vertices, faces, (0.0, float(y), 0.0), (0.0, 1.0, 0.0))
        leg_pts = _limb_points_at(kps, float(y), _LEG_SEGMENTS)
        arm_pts = _limb_points_at(kps, float(y), _ARM_SEGMENTS)
        body_loops = []
        for loop in loops:
            c = loop[:, [0, 2]].mean(axis=0)
            d_leg = min((float(np.linalg.norm(c - p)) for p in leg_pts), default=math.inf)
            d_arm = min((float(np.linalg.norm(c - p)) for p in arm_pts), default=math.inf)
            if d_arm < d_leg:
                continue
            body_loops.append(loop)
        if len(body_loops) >= 2:
            return float(y) if last_joined is None else float(0.5 * (y + last_joined))
        last_joined = float(y)
    return None


def measure_mesh(
    vertices_cm: np.ndarray,
    faces: np.ndarray,
    kps_neutral_cm: np.ndarray,
    *,
    standing_vertices_cm: np.ndarray | None = None,
    standing_kps_cm: np.ndarray | None = None,
) -> tuple[dict[str, MeshSection], dict[str, float]]:
    """Every catalogue measurement on a scaled body mesh (body frame, cm).

    ``vertices_cm``/``kps_neutral_cm`` are the neutral A-pose (arms away from
    the trunk, for the girths). The standing pose, when given, gives the
    stature-related lengths (hip and crotch heights, bideltoid breadth).
    Returns the sections/values and the trunk level ``t`` each trunk girth used.
    """
    V, F, K = vertices_cm, faces, kps_neutral_cm
    out: dict[str, MeshSection] = {}
    levels: dict[str, float] = {}
    frame = trunk_frame(K)

    for mid, (mode, lo, hi) in TRUNK_LEVELS.items():

        def at(t: float) -> MeshSection | None:
            return trunk_section(V, F, K, level_y(frame, t))

        if mode == "fixed":
            t_used, sec = lo, at(lo)
            if sec is not None:
                y0 = level_y(frame, lo)
                sec_hi = trunk_section(V, F, K, y0 + 1.0)
                sec_lo = trunk_section(V, F, K, y0 - 1.0)
                if sec_hi is not None and sec_lo is not None:
                    sec.axial_grad_cm_per_cm = abs(sec_hi.value_cm - sec_lo.value_cm) / 2.0
        else:
            t_used, sec = _search(at, lo, hi, mode)
        if sec is not None:
            sec.level_t = t_used
            out[mid] = sec
            levels[mid] = t_used

    for mid, src in (("chest", "chest_circ"), ("waist", "waist_circ_who"), ("hip", "hip_circ")):
        sec = out.get(src)
        if sec is not None and sec.width_cm is not None:
            out[f"{mid}_breadth"] = MeshSection(sec.width_cm, level_t=sec.level_t)
            out[f"{mid}_depth"] = MeshSection(float(sec.depth_cm or 0.0), level_t=sec.level_t)

    # Neck: plane normal to the neck axis, a third of the way to the ears.
    neck = _kp(K, "neck")
    ears = _mid(K, "left_ear", "right_ear")
    sec = limb_section(V, F, neck, ears, 0.35)
    if sec is not None:
        out["neck_circ"] = sec

    for side in SIDES:
        s0 = side[0]
        sh, el, wr = _kp(K, f"{side}_shoulder"), _kp(K, f"{side}_elbow"), _kp(K, f"{side}_wrist")
        hp, kn, an = _kp(K, f"{side}_hip"), _kp(K, f"{side}_knee"), _kp(K, f"{side}_ankle")
        # Mid acromiale-radiale (ISAK): project midpoint onto the humerus shaft axis
        # when superficial bony landmarks are populated; fallback to shoulder->elbow 0.5.
        ac = _kp(K, f"{side}_acromion")
        ole = _kp(K, f"{side}_olecranon")
        cub = _kp(K, f"{side}_cubital_fossa")
        if float(np.linalg.norm(ac)) > 1e-6:
            radiale = (
                0.5 * (ole + cub)
                if float(np.linalg.norm(ole)) > 1e-6 and float(np.linalg.norm(cub)) > 1e-6
                else el
            )
            mid_isak = 0.5 * (ac + radiale)
            axis = el - sh
            denom = max(float(np.dot(axis, axis)), 1e-9)
            s_arm = float(np.clip(np.dot(mid_isak - sh, axis) / denom, 0.35, 0.55))
        else:
            s_arm = 0.5
        sec = limb_section(V, F, sh, el, s_arm)
        if sec is not None:
            ds_arm = 1.0 / max(float(np.linalg.norm(el - sh)), 1e-6)
            sec_p = limb_section(V, F, sh, el, s_arm + ds_arm)
            sec_m = limb_section(V, F, sh, el, s_arm - ds_arm)
            if sec_p is not None and sec_m is not None:
                sec.axial_grad_cm_per_cm = abs(sec_p.value_cm - sec_m.value_cm) / 2.0
            out[f"arm_relaxed_circ_{s0}"] = sec
        t_used, sec = _search(
            lambda s, a=el, b=wr: limb_section(V, F, a, b, s), 0.10, 0.45, "max", 15
        )
        if sec is not None:
            out[f"forearm_max_circ_{s0}"] = sec
        sec = limb_section(V, F, el, wr, 0.92)
        if sec is not None:
            sec.flags.append("mesh_only_detail")
            out[f"wrist_circ_{s0}"] = sec
        sec = limb_section(V, F, hp, kn, 0.5)
        if sec is not None:
            ds_th = 1.0 / max(float(np.linalg.norm(kn - hp)), 1e-6)
            sec_p = limb_section(V, F, hp, kn, 0.5 + ds_th)
            sec_m = limb_section(V, F, hp, kn, 0.5 - ds_th)
            if sec_p is not None and sec_m is not None:
                sec.axial_grad_cm_per_cm = abs(sec_p.value_cm - sec_m.value_cm) / 2.0
            out[f"thigh_mid_circ_{s0}"] = sec
        t_used, sec = _search(
            lambda s, a=kn, b=an: limb_section(V, F, a, b, s), 0.15, 0.55, "max", 20
        )
        if sec is not None:
            out[f"calf_max_circ_{s0}"] = sec
        out[f"upper_arm_length_{s0}"] = MeshSection(float(np.linalg.norm(el - sh)))
        out[f"forearm_length_{s0}"] = MeshSection(float(np.linalg.norm(wr - el)))
        out[f"thigh_length_{s0}"] = MeshSection(float(np.linalg.norm(kn - hp)))
        out[f"shank_length_{s0}"] = MeshSection(float(np.linalg.norm(an - kn)))

    out["biacromial_breadth"] = MeshSection(
        float(np.linalg.norm(_kp(K, "left_acromion") - _kp(K, "right_acromion")))
    )
    out["trunk_length"] = MeshSection(
        float(np.linalg.norm(_kp(K, "neck") - _mid(K, "left_hip", "right_hip")))
    )
    hand = [float(np.linalg.norm(_kp(K, f"{s}_middle_tip") - _kp(K, f"{s}_wrist"))) for s in SIDES]
    arm = [
        float(
            np.linalg.norm(_kp(K, f"{s}_elbow") - _kp(K, f"{s}_shoulder"))
            + np.linalg.norm(_kp(K, f"{s}_wrist") - _kp(K, f"{s}_elbow"))
        )
        for s in SIDES
    ]
    out["arm_span_est"] = MeshSection(
        float(np.linalg.norm(_kp(K, "left_shoulder") - _kp(K, "right_shoulder")))
        + sum(arm)
        + sum(hand)
    )

    if standing_vertices_cm is not None and standing_kps_cm is not None:
        Vs, Ks = standing_vertices_cm, standing_kps_cm
        floor = float(Vs[:, 1].min())
        out["stature"] = MeshSection(float(Vs[:, 1].max() - floor))
        out["hip_height"] = MeshSection(float(_mid(Ks, "left_hip", "right_hip")[1] - floor))
        ch = crotch_height(Vs, F, Ks)
        if ch is not None:
            out["crotch_height"] = MeshSection(ch - floor)
        fs = trunk_frame(Ks)
        band = (Vs[:, 1] <= float(_mid(Ks, "left_acromion", "right_acromion")[1])) & (
            Vs[:, 1] >= fs["shoulder_y"] - 0.2 * fs["trunk_cm"]
        )
        if np.any(band):
            out["bideltoid_breadth"] = MeshSection(float(np.ptp(Vs[band, 0])))

    if is_closed_manifold(F):
        out["body_volume"] = MeshSection(mesh_volume(V, F) / 1000.0)  # cm^3 -> L
    out["body_surface_area"] = MeshSection(mesh_area(V, F) / 1e4)  # cm^2 -> m^2
    if len(V) >= 8:
        from scipy.spatial import KDTree

        tree = KDTree(np.asarray(V, dtype=np.float64))
        for sec in out.values():
            lp = sec.loop_3d()
            if lp is not None and len(lp) > 0:
                _d, idx = tree.query(lp)
                sec.vertex_ids = np.unique(np.asarray(idx, dtype=np.int64))
    return out, levels


GEOMETRY_SCHEMA = "vaila.anthropometry_geometry/1.0"

_LENGTH_JOINTS = {
    "upper_arm_length": ("shoulder", "elbow"),
    "forearm_length": ("elbow", "wrist"),
    "thigh_length": ("hip", "knee"),
    "shank_length": ("knee", "ankle"),
}


def _xyz(p: np.ndarray) -> list[float]:
    return [round(float(c), 2) for c in p]


def measurement_geometry(
    sections: dict[str, MeshSection],
    kps_neutral_cm: np.ndarray,
    *,
    standing_vertices_cm: np.ndarray | None = None,
    standing_kps_cm: np.ndarray | None = None,
) -> dict[str, Any]:
    """Where each mesh measurement lies on the body, for drawing it (JSON-ready).

    * ``loops``: the tape path of every girth (neutral pose, cm);
    * ``segments``: a two-point line for lengths, breadths and depths (neutral
      pose) and for the heights (standing pose, floor at y = 0);
    * ``keypoints``: the named MHR joints of both poses.
    """
    K = np.asarray(kps_neutral_cm, dtype=np.float64)
    loops: dict[str, list[list[float]]] = {}
    for mid, sec in sections.items():
        if not mid.endswith("_circ") and "_circ_" not in mid:
            continue
        loop = sec.loop_3d()
        if loop is not None:
            loops[mid] = [_xyz(p) for p in loop]

    segments: dict[str, dict[str, Any]] = {}

    def seg(mid: str, p: np.ndarray, q: np.ndarray, frame: str = "neutral") -> None:
        if mid in sections:
            segments[mid] = {"frame": frame, "points": [_xyz(p), _xyz(q)]}

    for side in SIDES:
        for base, (a, b) in _LENGTH_JOINTS.items():
            seg(f"{base}_{side[0]}", _kp(K, f"{side}_{a}"), _kp(K, f"{side}_{b}"))
    seg("biacromial_breadth", _kp(K, "left_acromion"), _kp(K, "right_acromion"))
    seg("trunk_length", _kp(K, "neck"), _mid(K, "left_hip", "right_hip"))
    for name, src in (("chest", "chest_circ"), ("waist", "waist_circ_who"), ("hip", "hip_circ")):
        sec = sections.get(src)
        loop = sec.loop_3d() if sec is not None else None
        if loop is None:
            continue
        y = float(loop[:, 1].mean())
        cx, cz = float(np.mean(loop[:, 0])), float(np.mean(loop[:, 2]))
        x0, x1 = float(loop[:, 0].min()), float(loop[:, 0].max())
        z0, z1 = float(loop[:, 2].min()), float(loop[:, 2].max())
        seg(f"{name}_breadth", np.array([x0, y, cz]), np.array([x1, y, cz]))
        seg(f"{name}_depth", np.array([cx, y, z0]), np.array([cx, y, z1]))

    keypoints = {"neutral": {n: _xyz(K[i]) for n, i in MHR.items()}}
    if standing_vertices_cm is not None and standing_kps_cm is not None:
        Vs = np.asarray(standing_vertices_cm, dtype=np.float64)
        Ks = np.asarray(standing_kps_cm, dtype=np.float64)
        floor = float(Vs[:, 1].min())
        top = Vs[int(np.argmax(Vs[:, 1]))]
        # Lines drawn just in front of the body so they stay visible.
        front = float(Vs[:, 2].max()) + 2.0
        seg(
            "stature",
            np.array([top[0], floor, front]),
            np.array([top[0], top[1], front]),
            "standing",
        )
        hip = _mid(Ks, "left_hip", "right_hip")
        x_side = float(Vs[:, 0].min()) - 4.0
        seg(
            "hip_height",
            np.array([x_side, floor, hip[2]]),
            np.array([x_side, hip[1], hip[2]]),
            "standing",
        )
        if "crotch_height" in sections:
            h = floor + sections["crotch_height"].value_cm
            seg(
                "crotch_height",
                np.array([hip[0], floor, hip[2]]),
                np.array([hip[0], h, hip[2]]),
                "standing",
            )
        if "bideltoid_breadth" in sections:
            # Same band as measure_mesh: acromion line down to 20 % of the trunk.
            fs = trunk_frame(Ks)
            band = (Vs[:, 1] <= float(_mid(Ks, "left_acromion", "right_acromion")[1])) & (
                Vs[:, 1] >= fs["shoulder_y"] - 0.2 * fs["trunk_cm"]
            )
            if np.any(band):
                xb = Vs[band, 0]
                y = float(Vs[band, 1].mean())
                seg(
                    "bideltoid_breadth",
                    np.array([float(xb.min()), y, front]),
                    np.array([float(xb.max()), y, front]),
                    "standing",
                )
        keypoints["standing"] = {n: _xyz(Ks[i]) for n, i in MHR.items()}
    return {
        "schema": GEOMETRY_SCHEMA,
        "units": "cm",
        "axes": "+Y up, +Z toward the front of the body, +X to the body's left",
        "loops": loops,
        "segments": segments,
        "keypoints": keypoints,
    }


# ---------------------------------------------------------------------------
# Deformation of the mesh to the measured profile
# ---------------------------------------------------------------------------

#: Limb girths: (measurement prefix, segment start, segment end).
_LIMB_GIRTHS = (
    ("arm_relaxed_circ", "shoulder", "elbow"),
    ("forearm_max_circ", "elbow", "wrist"),
    ("wrist_circ", "elbow", "wrist"),
    ("thigh_mid_circ", "hip", "knee"),
    ("calf_max_circ", "knee", "ankle"),
)
PROFILE_LIMB_HALF_WIDTH = 0.35  # of the segment length, cosine fall-off around the level
PROFILE_PLATEAU_CM = 1.5  # trunk: full stretch within +-1.5 cm of each girth level
PROFILE_LIMB_PLATEAU = 0.06  # limbs: full stretch within +-6 % of the segment of the level


@dataclass
class LimbScaling:
    measure: str
    p: np.ndarray
    q: np.ndarray
    level: float
    factor: float
    part: str  # "arm_l" | "arm_r" | "leg_l" | "leg_r" | "neck"


@dataclass
class ProfileDeformation:
    """Smooth stretch of the body so its tape paths equal the reported girths.

    Trunk: anisotropic scale in the horizontal plane (x = width, z = depth)
    about each level's centre, interpolated linearly between the girth levels
    and back to 1 at the shoulder line and below the hip level. Limbs and neck:
    radial scale about the segment axis with a cosine fall-off along it.
    """

    knots_y: np.ndarray
    sx: np.ndarray
    sz: np.ndarray
    cx: np.ndarray
    cz: np.ndarray
    limbs: list[LimbScaling] = field(default_factory=list)
    targets: dict[str, dict[str, float]] = field(default_factory=dict)

    def trunk_factors(self, y: np.ndarray) -> tuple[np.ndarray, ...]:
        y = np.asarray(y, dtype=np.float64)
        if len(self.knots_y) < 2:
            one = np.ones_like(y)
            return one, one, np.zeros_like(y), np.zeros_like(y)
        return (
            np.interp(y, self.knots_y, self.sx, left=1.0, right=1.0),
            np.interp(y, self.knots_y, self.sz, left=1.0, right=1.0),
            np.interp(y, self.knots_y, self.cx),
            np.interp(y, self.knots_y, self.cz),
        )

    def apply(
        self,
        points: np.ndarray,
        *,
        body_weight: np.ndarray | float = 1.0,
        limb_weights: dict[str, np.ndarray | float] | None = None,
    ) -> np.ndarray:
        """Deformed copy of ``points``; weights say how much each point belongs to the
        trunk profile (``body_weight``: not arm, not head) and to each limb part."""
        P = np.asarray(points, dtype=np.float64).copy()
        sx, sz, cx, cz = self.trunk_factors(P[:, 1])
        wb = np.broadcast_to(np.asarray(body_weight, dtype=np.float64), (len(P),))
        P[:, 0] = cx + (1.0 + wb * (sx - 1.0)) * (P[:, 0] - cx)
        P[:, 2] = cz + (1.0 + wb * (sz - 1.0)) * (P[:, 2] - cz)
        for limb in self.limbs:
            w = 1.0 if limb_weights is None else limb_weights.get(limb.part, 0.0)
            wl = np.broadcast_to(np.asarray(w, dtype=np.float64), (len(P),))
            if not np.any(wl > 0):
                continue
            axis = limb.q - limb.p
            length2 = float(axis @ axis)
            s = (P - limb.p) @ axis / length2
            d = np.clip(np.abs(s - limb.level) - PROFILE_LIMB_PLATEAU, 0.0, None) / (
                PROFILE_LIMB_HALF_WIDTH - PROFILE_LIMB_PLATEAU
            )
            g = np.where(d < 1.0, 0.5 * (1.0 + np.cos(np.pi * np.clip(d, 0.0, 1.0))), 0.0)
            radial = P - (limb.p + s[:, None] * axis)
            P += ((limb.factor - 1.0) * g * wl)[:, None] * radial
        return P

    def to_dict(self) -> dict[str, Any]:
        return {
            "trunk_knots": [
                {"y": round(float(y), 2), "sx": round(float(a), 4), "sz": round(float(b), 4)}
                for y, a, b in zip(self.knots_y, self.sx, self.sz, strict=True)
            ],
            "limbs": {m.measure: round(m.factor, 4) for m in self.limbs},
            "targets": self.targets,
        }


def profile_deformation(
    sections: dict[str, MeshSection],
    kps_neutral_cm: np.ndarray,
    reported: dict[str, dict[str, Any]],
    *,
    min_change: float = 0.002,
) -> ProfileDeformation:
    """Build the deformation from the mesh sections and the reported measurements.

    ``reported[mid]`` has ``value`` (cm) and optionally ``sources.correction_wd``
    (the width / depth stretch the silhouettes asked for).
    """
    K = np.asarray(kps_neutral_cm, dtype=np.float64)
    frame = trunk_frame(K)
    ys, sxs, szs, cxs, czs = [], [], [], [], []
    targets: dict[str, dict[str, float]] = {}
    for mid in TRUNK_LEVELS:
        sec, rep = sections.get(mid), reported.get(mid)
        loop = sec.loop_3d() if sec is not None else None
        if loop is None or rep is None or sec is None or sec.hull is None:
            continue
        cw, cd = (rep.get("sources") or {}).get("correction_wd") or (1.0, 1.0)
        hull = np.asarray(sec.hull, dtype=np.float64)
        stretched = polygon_perimeter((hull - hull.mean(axis=0)) * np.array([cw, cd]))
        k = float(rep["value"]) / stretched if stretched > 0 else 1.0
        ys.append(float(loop[:, 1].mean()))
        sxs.append(k * float(cw))
        szs.append(k * float(cd))
        cxs.append(float(loop[:, 0].mean()))
        czs.append(float(loop[:, 2].mean()))
        targets[mid] = {"mesh_cm": round(sec.value_cm, 2), "target_cm": float(rep["value"])}
    if ys:
        order = np.argsort(ys)
        ys_a = np.asarray(ys)[order]
        top = frame["shoulder_y"]
        bottom = float(ys_a[0]) - 0.12 * frame["trunk_cm"]
        cx0, cz0 = np.asarray(cxs)[order], np.asarray(czs)[order]
        sx0, sz0 = np.asarray(sxs)[order], np.asarray(szs)[order]
        # A short plateau around each level: the faces the tape cuts have their
        # vertices ~1 cm above and below it, and must get the level's own stretch.
        bounds = np.concatenate([[bottom], ys_a, [top]])
        ky, ksx, ksz, kcx, kcz = [bottom], [1.0], [1.0], [cx0[0]], [cz0[0]]
        for i, y in enumerate(ys_a):
            gap = min(bounds[i + 1] - bounds[i], bounds[i + 2] - bounds[i + 1])
            half = min(PROFILE_PLATEAU_CM, 0.45 * gap)
            for yy in (y - half, y + half) if half > 1e-6 else (y,):
                ky.append(yy)
                ksx.append(sx0[i])
                ksz.append(sz0[i])
                kcx.append(cx0[i])
                kcz.append(cz0[i])
        ky.append(top)
        ksx.append(1.0)
        ksz.append(1.0)
        kcx.append(cx0[-1])
        kcz.append(cz0[-1])
        knots_y = np.asarray(ky)
        sx, sz, cx, cz = (np.asarray(v) for v in (ksx, ksz, kcx, kcz))
        keep = np.concatenate([[True], np.diff(knots_y) > 1e-6])
        deform = ProfileDeformation(knots_y[keep], sx[keep], sz[keep], cx[keep], cz[keep])
    else:
        z = np.zeros(0)
        deform = ProfileDeformation(z, z, z, z, z)
    limbs: list[LimbScaling] = []
    for prefix, a, b in _LIMB_GIRTHS:
        for side in SIDES:
            mid = f"{prefix}_{side[0]}"
            sec, rep = sections.get(mid), reported.get(mid)
            if sec is None or rep is None or sec.value_cm <= 0:
                continue
            k = float(rep["value"]) / sec.value_cm
            targets[mid] = {"mesh_cm": round(sec.value_cm, 2), "target_cm": float(rep["value"])}
            if abs(k - 1.0) < min_change:
                continue
            part = (
                "arm_"
                if prefix in ("arm_relaxed_circ", "forearm_max_circ", "wrist_circ")
                else "leg_"
            ) + side[0]
            level = sec.level_t if sec.level_t is not None else 0.5
            limbs.append(
                LimbScaling(mid, _kp(K, f"{side}_{a}"), _kp(K, f"{side}_{b}"), level, k, part)
            )
    sec, rep = sections.get("neck_circ"), reported.get("neck_circ")
    if sec is not None and rep is not None and sec.value_cm > 0:
        k = float(rep["value"]) / sec.value_cm
        targets["neck_circ"] = {"mesh_cm": round(sec.value_cm, 2), "target_cm": float(rep["value"])}
        if abs(k - 1.0) >= min_change:
            ears = _mid(K, "left_ear", "right_ear")
            limbs.append(LimbScaling("neck_circ", _kp(K, "neck"), ears, 0.35, k, "neck"))
    deform.limbs = limbs
    deform.targets = targets
    return deform


def deform_geometry(geometry: dict[str, Any], deform: ProfileDeformation) -> dict[str, Any]:
    """Move the tape loops and the A-pose bars onto the deformed body (in place, returned)."""
    limb_by_measure = {m.measure: m for m in deform.limbs}
    for mid, loop in list(geometry.get("loops", {}).items()):
        P = np.asarray(loop, dtype=np.float64)
        if mid in TRUNK_LEVELS:
            out = deform.apply(P, body_weight=1.0, limb_weights={})
        elif mid in limb_by_measure:
            limb = limb_by_measure[mid]
            out = deform.apply(P, body_weight=0.0, limb_weights={limb.part: 1.0})
        else:
            continue
        geometry["loops"][mid] = [_xyz(p) for p in out]
    for seg in geometry.get("segments", {}).values():
        if seg.get("frame") == "neutral":
            P = np.asarray(seg["points"], dtype=np.float64)
            seg["points"] = [_xyz(p) for p in deform.apply(P, body_weight=1.0, limb_weights={})]
    return geometry


def corrected_perimeter(hull: np.ndarray, sx: float, sy: float) -> float:
    """Perimeter of the tape polygon after scaling its two in-plane axes."""
    p = np.asarray(hull, dtype=np.float64) * np.array([sx, sy])
    return polygon_perimeter(p)


# ---------------------------------------------------------------------------
# Fusion and confidence
# ---------------------------------------------------------------------------


def inverse_variance_mean(values: Sequence[float], sds: Sequence[float]) -> tuple[float, float]:
    """Weighted mean and its SD inflated by the spread of the sources."""
    x = np.asarray(values, dtype=np.float64)
    s = np.maximum(np.asarray(sds, dtype=np.float64), 1e-6)
    w = 1.0 / s**2
    mean = float(np.sum(w * x) / np.sum(w))
    within = 1.0 / float(np.sum(w))
    spread = float(np.sum(w * (x - mean) ** 2) / np.sum(w)) if len(x) > 1 else 0.0
    return mean, math.sqrt(within + spread)


SERIOUS_FLAGS = frozenset(
    {
        "arms_touching_trunk",
        "hand_near_level",
        "correction_clamped",
        "method_disagreement",
        "silhouette_only_shape_prior",
        "mesh_only_detail",
        "unverified_by_silhouette",
        "touches_image_border",
    }
)


def confidence_from(value: float, sd: float, flags: Iterable[str]) -> str:
    """CV <= 2 % high, <= 5 % medium, else low; one step down with a serious flag."""
    cv = sd / value if value > 0 else math.inf
    level = 0 if cv <= 0.02 else 1 if cv <= 0.05 else 2
    if any(f in SERIOUS_FLAGS for f in flags):
        level += 1
    if level <= 0:
        return "high"
    return "medium" if level == 1 else "low"
