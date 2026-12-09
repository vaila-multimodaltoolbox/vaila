"""
================================================================================
Script: anthropometry_photos.py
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

Anthropometry and body composition from 3-4 photos of a standing person:
frontal, lateral (left and/or right) and posterior, plus height, mass, age and
sex. GUI (button "Anthropometry", Frame B row 7 of vaila.py) and CLI.

Pipeline (8 steps, each reported to the progress bar):

1. Models: YOLO26 Depth (default ``yolo26l-depth.pt``, 768 px), YOLO26-seg and
   YOLO26-pose; optional depth calibration (``calib.yaml`` -> ``model.calibrate()``
   or one measured camera-to-subject distance).
2. Segmentation + pose of every photo (``anthropo_views``).
3. Depth maps (metric, cleaned inside the person mask).
4. Quality control: full body, one person, posture, arms, sharpness, view yaw,
   depth-vs-stature consistency. A failed frontal photo stops the run unless
   ``--force``; a failed lateral or posterior photo is skipped.
5. 3D mesh (optional, ``anthropo_mesh``): SAM 3D Body / MHR fit per photo,
   IoU + yaw checks, fusion of the shape parameters, neutral + standing meshes
   scaled to the real height (``height_cm / native mesh stature``).
6. Measurements (``anthropo_geometry``): girths cut on the mesh (plane slices,
   arXiv:2112.11992) corrected axis by axis to the silhouette widths (frontal /
   posterior) and depths (laterals); breadths, depths, segment lengths, volume.
   Without the mesh: silhouettes + superellipse sections (shape from the depth
   relief) at lower confidence.
7. Body composition (``body_composition``): versioned equations, ensemble with
   95 % interval, fat and fat-free mass, BMI and shape indices.
8. Report in ``processed_anthropometry_YYYYMMDD_HHMMSS/``: JSON (schema
   ``vaila.anthropometry_photos/1.0``), CSVs, overlays, depth maps, point
   clouds, OBJ meshes, summary figure, the exact config (``run_config.toml``)
   and, with ``--reference`` (tape measures), ``validation.csv``.

Not a clinical diagnosis. Clothing, hair, shoes, posture and a single camera
all bias the numbers; see the help page for the capture protocol.

================================================================================
Usage
================================================================================

    uv run --no-sync vaila/anthropometry_photos.py            # window
    uv run --no-sync vaila/anthropometry_photos.py --input-dir DIR \\
        --height-cm 178 --mass-kg 72 --age 24 --sex male
    uv run --no-sync vaila/anthropometry_photos.py --frontal F.png \\
        --lateral-left L.png --posterior P.png --height-cm 178 --mass-kg 72 \\
        --age 24 --sex male --mesh none
    uv run --no-sync vaila/anthropometry_photos.py --input-dir DIR \\
        --reference DIR/reference.toml          # subject data + tape measures

================================================================================
License
================================================================================

GNU Affero General Public License v3.0 - https://www.gnu.org/licenses/agpl-3.0.html
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime
import json
import math
import os
import queue
import shlex
import sys
import threading
import time
import tomllib
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from . import anthropo_geometry as geo
    from . import anthropo_mesh as amesh
    from . import anthropo_posture as apost
    from . import anthropo_views as av
    from . import anthropometry_report as arep
    from . import body_composition as bc
    from . import body_regions as br
except ImportError:
    import anthropo_geometry as geo  # ty: ignore[unresolved-import]
    import anthropo_mesh as amesh  # ty: ignore[unresolved-import]
    import anthropo_posture as apost  # ty: ignore[unresolved-import]
    import anthropo_views as av  # ty: ignore[unresolved-import]
    import anthropometry_report as arep  # ty: ignore[unresolved-import]
    import body_composition as bc  # ty: ignore[unresolved-import]
    import body_regions as br  # ty: ignore[unresolved-import]

SCHEMA = "vaila.anthropometry_photos/1.0"
VAILA_VERSION = "0.4.19"
STEPS = (
    "Loading models",
    "Segmentation and pose",
    "Depth maps",
    "Quality control",
    "3D mesh",
    "Measurements",
    "Body composition",
    "Report",
)
MESH_MODES = ("auto", "sam3d", "none")
EDGE_SD_PX = 2.0 * math.sqrt(2.0)  # two mask edges, ~2 px each
MESH_REL_SD_FLOOR = 0.025
MESH_UNREFINED_TRUNK_SD_FLOOR = 0.035
MESH_UNREFINED_LIMB_SD_FLOOR = 0.045
UNOBSERVED_AXIS_REL_SD = 0.04
LEVEL_LANDMARK_SD_CM = 1.0
MEDIAL_CONTACT_SD_CM = 0.5
CORRECTION_LIMITS = (0.85, 1.15)
DISAGREEMENT_FLAG = 0.08

ProgressFn = Callable[[int, int, str], None]


class AnthropometryError(RuntimeError):
    """A failure the user can act on: ``action`` says what to do."""

    def __init__(self, message: str, action: str = "") -> None:
        super().__init__(message)
        self.action = action

    def __str__(self) -> str:
        base = super().__str__()
        return f"{base}\n-> {self.action}" if self.action else base


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class PipelineConfig:
    inputs: dict[str, Path]
    subject: bc.SubjectInfo
    frontal_relaxed: Path | None = None
    vertical_references: tuple[tuple[str, float, float, float, float], ...] = ()
    depth_model: str = av.DEFAULT_DEPTH_MODEL
    seg_model: str = av.DEFAULT_SEG_MODEL
    pose_model: str = av.DEFAULT_POSE_MODEL
    imgsz: int = av.DEPTH_IMGSZ
    device: str = "auto"
    mesh: str = "auto"
    mask_refine: str = "grabcut"
    refine_shape: bool = True
    anchor_reference: bool = True
    depth_calib_yaml: Path | None = None
    subject_distance_m: float | None = None
    focal_px: float | None = None
    fov_deg: float | None = None
    scale_reference: tuple[str, float, float, float, float, float] | None = None
    reference: Path | None = None
    include_volume: bool = False
    output_dir: Path | None = None
    force: bool = False
    save_point_clouds: bool = True

    def to_toml_dict(self) -> dict[str, Any]:
        def opt(value: Any) -> Any:
            return "" if value is None else str(value) if isinstance(value, Path) else value

        ref = self.scale_reference
        inputs_dict = {k: str(v) for k, v in self.inputs.items()}
        if self.frontal_relaxed is not None:
            inputs_dict["frontal_relaxed"] = str(self.frontal_relaxed)
        out: dict[str, Any] = {
            "inputs": inputs_dict,
            "subject": {
                "id": self.subject.subject_id,
                "sex": self.subject.sex,
                "age_years": self.subject.age_years,
                "mass_kg": self.subject.mass_kg,
                "height_cm": self.subject.height_cm,
            },
            "models": {
                "depth_model": self.depth_model,
                "seg_model": self.seg_model,
                "pose_model": self.pose_model,
                "imgsz": self.imgsz,
                "device": self.device,
                "mesh": self.mesh,
                "mask_refine": self.mask_refine,
                "refine_shape": self.refine_shape,
            },
            "depth": {
                "calib_yaml": opt(self.depth_calib_yaml),
                "subject_distance_m": opt(self.subject_distance_m),
                "focal_px": opt(self.focal_px),
                "fov_deg": opt(self.fov_deg),
            },
            "scale_reference": {}
            if ref is None
            else {
                "view": ref[0],
                "x1": ref[1],
                "y1": ref[2],
                "x2": ref[3],
                "y2": ref[4],
                "cm": ref[5],
            },
            "run": {
                "reference": opt(self.reference),
                "include_volume": self.include_volume,
                "anchor_reference": self.anchor_reference,
                "output_dir": opt(self.output_dir),
                "force": self.force,
                "save_point_clouds": self.save_point_clouds,
            },
        }
        if self.vertical_references:
            out["posture"] = {
                "vertical_references": [
                    f"{v}:{x1:g},{y1:g},{x2:g},{y2:g}"
                    for v, x1, y1, x2, y2 in self.vertical_references
                ]
            }
        return out


def parse_scale_reference(text: str) -> tuple[str, float, float, float, float, float]:
    """``VIEW:x1,y1,x2,y2,cm`` -> tuple (a known length lying in the person's plane)."""
    try:
        view, rest = text.split(":", 1)
        nums = [float(v) for v in rest.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"--scale-reference: expected VIEW:x1,y1,x2,y2,cm ({exc})"
        ) from exc
    if view not in av.VIEW_NAMES or len(nums) != 5 or nums[4] <= 0:
        raise argparse.ArgumentTypeError(
            f"--scale-reference: VIEW in {av.VIEW_NAMES} and 5 numbers (x1,y1,x2,y2,cm>0)"
        )
    return (view, nums[0], nums[1], nums[2], nums[3], nums[4])


def load_reference(path: Path | str) -> dict[str, Any]:
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    comp = dict(data.get("composition_extra", {})) | dict(data.get("composition", {}))
    return {
        "subject": dict(data.get("subject", {})),
        "tape_cm": {k: float(v) for k, v in dict(data.get("tape_cm", {})).items() if v != ""},
        "composition": comp,
        "composition_extra": dict(data.get("composition_extra", {})),
        "file": str(path),
    }


REFERENCE_TEMPLATE = """# vailá anthropometry: reference values of the person (tape measures, lab data).
# Leave a value out (or delete the line) when it was not measured.
# Ids are the measurement ids of anthropometry_result.json.

[subject]
id = "P01"
sex = "male"          # male | female
age_years = 24
mass_kg = 72.0
height_cm = 178.0
# date = "2026-01-15" # day these values were measured

[tape_cm]
neck_circ = 37.0
chest_circ = 96.0
waist_circ_narrowest = 80.0
waist_circ_who = 82.0
waist_circ_iliac = 85.0
hip_circ = 98.0
thigh_mid_circ_r = 54.0
thigh_mid_circ_l = 54.0
calf_max_circ_r = 37.0
calf_max_circ_l = 37.0
arm_relaxed_circ_r = 30.0
arm_relaxed_circ_l = 30.0
forearm_max_circ_r = 27.0
forearm_max_circ_l = 27.0
wrist_circ_r = 16.5
wrist_circ_l = 16.5

[composition]
body_fat_pct = 15.0
method = "BIA"        # BIA | DXA | skinfolds | ...
# fat_mass_kg = 10.8        # optional: checked against body_fat_pct x mass_kg
# fat_free_mass_kg = 61.2   # optional: checked against mass_kg - fat_mass_kg
# body_fat_sd_pct = 3.5     # optional: SD of the reference method (percentage points)
# visceral_fat_level = 4.0  # optional (BIA): visceral fat rating
# skeletal_muscle_pct = 40.0  # optional (BIA): skeletal muscle % of body mass
# date = "2026-01-15"
# source = "lab report"
"""

#: Largest difference between the subject data entered and the reference file
#: before a warning: height (cm), mass (kg), age (years).
SUBJECT_TOLERANCE = {"height_cm": 1.0, "mass_kg": 1.0, "age_years": 1.0}
#: Largest disagreement between values of the reference composition (kg; kg/m2).
REFERENCE_MASS_TOLERANCE_KG = 0.3
REFERENCE_INDEX_TOLERANCE = 0.1
#: Mesh volume above the volume the mass and the reference %fat imply by more
#: than this fraction is reported as an inconsistency.
VOLUME_EXCESS_WARN = 0.05
#: Gut gas (L) added to the residual lung volume inside the body surface.
GUT_GAS_L = 0.1


def _ref_number(d: dict[str, Any], key: str) -> float | None:
    v = d.get(key)
    if isinstance(v, bool) or v in (None, ""):
        return None
    try:
        out = float(v)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def subject_consistency(subject: bc.SubjectInfo, reference: dict[str, Any]) -> list[dict[str, Any]]:
    """Subject data entered vs the reference file, one row per field the file has."""
    ref = reference.get("subject") or {}
    rows: list[dict[str, Any]] = []
    sex = ref.get("sex")
    if sex not in (None, ""):
        rows.append(
            {
                "id": "sex",
                "entered": subject.sex,
                "reference": str(sex),
                "difference": None,
                "status": "pass" if str(sex) == subject.sex else "warn",
            }
        )
    for key, tol in SUBJECT_TOLERANCE.items():
        rv = _ref_number(ref, key)
        if rv is None:
            continue
        diff = float(getattr(subject, key)) - rv
        rows.append(
            {
                "id": key,
                "entered": float(getattr(subject, key)),
                "reference": rv,
                "difference": round(diff, 3),
                "status": "pass" if abs(diff) <= tol else "warn",
            }
        )
    return rows


def reference_composition(
    reference: dict[str, Any], subject: bc.SubjectInfo
) -> dict[str, Any] | None:
    """Whole-body composition of the reference file, completed and checked.

    The %fat is what carries over to the day of the photos; the masses are those of the
    file when the mass entered equals the reference mass, otherwise recomputed from the
    %fat and the mass entered. None when the file has no composition.
    """
    comp = reference.get("composition") or {}
    ref_subject = reference.get("subject") or {}
    ref_mass = _ref_number(ref_subject, "mass_kg") or subject.mass_kg
    ref_height = _ref_number(ref_subject, "height_cm") or subject.height_cm
    bf = _ref_number(comp, "body_fat_pct")
    fm = _ref_number(comp, "fat_mass_kg")
    ffm = _ref_number(comp, "fat_free_mass_kg")
    derived: str | None = None
    if bf is None and fm is not None:
        bf, derived = 100.0 * fm / ref_mass, "fat_mass_kg"
    elif bf is None and ffm is not None:
        bf, derived = 100.0 * (1.0 - ffm / ref_mass), "fat_free_mass_kg"
    if bf is None:
        return None
    h2_ref = (ref_height / 100.0) ** 2
    checks: list[dict[str, Any]] = []

    def check(cid: str, given: float | None, computed: float, tol: float, unit: str) -> None:
        if given is None:
            return
        diff = given - computed
        checks.append(
            {
                "id": cid,
                "given": round(given, 3),
                "computed": round(computed, 3),
                "difference": round(diff, 3),
                "unit": unit,
                "status": "pass" if abs(diff) <= tol + 1e-9 else "warn",
            }
        )

    if derived is None:
        check("fat_mass_kg", fm, bf * ref_mass / 100.0, REFERENCE_MASS_TOLERANCE_KG, "kg")
    if fm is not None and ffm is not None:
        check("fat_plus_fat_free_kg", fm + ffm, ref_mass, REFERENCE_MASS_TOLERANCE_KG, "kg")
    elif ffm is not None and derived is None:
        check(
            "fat_free_mass_kg",
            ffm,
            ref_mass * (1.0 - bf / 100.0),
            REFERENCE_MASS_TOLERANCE_KG,
            "kg",
        )
    check(
        "bmi", _ref_number(comp, "bmi_kg_m2"), ref_mass / h2_ref, REFERENCE_INDEX_TOLERANCE, "kg/m2"
    )
    ffm_ref = ffm if ffm is not None else ref_mass * (1.0 - bf / 100.0)
    check(
        "ffmi",
        _ref_number(comp, "ffmi_kg_m2"),
        ffm_ref / h2_ref,
        REFERENCE_INDEX_TOLERANCE,
        "kg/m2",
    )

    mass, h2 = subject.mass_kg, (subject.height_cm / 100.0) ** 2
    same_mass = abs(mass - ref_mass) <= 0.05
    fat = fm if (same_mass and fm is not None) else bf * mass / 100.0
    lean = ffm if (same_mass and ffm is not None) else mass - bf * mass / 100.0
    sd = _ref_number(comp, "body_fat_sd_pct")
    visceral = _ref_number(comp, "visceral_fat_level")
    sm_pct = _ref_number(comp, "skeletal_muscle_pct")
    sm_kg = round(sm_pct * mass / 100.0, 3) if sm_pct is not None else None
    if sm_pct is not None and sm_kg is not None:
        checks.append(
            {
                "id": "skeletal_muscle_lt_ffm",
                "given": sm_kg,
                "computed": round(lean, 3),
                "difference": round(sm_kg - lean, 3),
                "unit": "kg",
                "status": "pass" if 0.0 < sm_kg < lean else "warn",
            }
        )
    return {
        "method": str(comp.get("method", "") or ""),
        "date": str(comp.get("date", "") or ref_subject.get("date", "") or ""),
        "source": str(comp.get("source", "") or ""),
        "body_fat_pct": round(bf, 3),
        "body_fat_sd_pct": sd,
        "derived_from": derived,
        "reference_mass_kg": ref_mass,
        "fat_mass_kg": round(fat, 3),
        "fat_free_mass_kg": round(lean, 3),
        "fmi": round(fat / h2, 3),
        "ffmi": round(lean / h2, 3),
        "bmi": round(ref_mass / h2_ref, 3),
        "reported_bmi": _ref_number(comp, "bmi_kg_m2"),
        "reported_ffmi": _ref_number(comp, "ffmi_kg_m2"),
        "visceral_fat_level": visceral,
        "skeletal_muscle_pct": sm_pct,
        "skeletal_muscle_mass_kg": sm_kg,
        "checks": checks,
    }


def expected_body_volume_l(subject: bc.SubjectInfo, body_fat_pct: float) -> float:
    """Volume inside the skin that the weighed mass and a %fat imply (L).

    Tissue at the two-compartment density (Siri 1961) + predicted residual lung
    volume + 0.1 L of gut gas, the same terms hydrodensitometry subtracts.
    """
    return subject.mass_kg / br.density(body_fat_pct) + bc.residual_volume_l(subject) + GUT_GAS_L


def implied_girth(
    subject: bc.SubjectInfo, equation_id: str, inputs: dict[str, float], target_pct: float
) -> dict[str, Any] | None:
    """Waist girth that would make an equation give ``target_pct`` (other inputs as measured).

    Shows how far the photo waist is from what the reference composition implies;
    the equation's own error (SEE) still applies.
    """
    eq = bc.EQUATIONS_BY_ID.get(equation_id)
    keys = [k for k in inputs if k.startswith("waist_circ")]
    if eq is None or len(keys) != 1:
        return None
    key = keys[0]
    grid = np.linspace(40.0, 200.0, 3201)
    vals = np.full(grid.shape, np.nan)
    for i, w in enumerate(grid):
        trial = dict(inputs)
        trial[key] = float(w)
        try:
            vals[i] = float(eq.func(subject, trial)) - target_pct
        except (ValueError, ZeroDivisionError):
            continue
    ok = np.isfinite(vals)
    idx = np.where(ok[:-1] & ok[1:] & (np.sign(vals[:-1]) != np.sign(vals[1:])))[0]
    if idx.size == 0:
        return None
    i = int(idx[0])
    w = grid[i] - vals[i] * (grid[i + 1] - grid[i]) / (vals[i + 1] - vals[i])
    return {"id": key, "measured_cm": round(inputs[key], 2), "implied_cm": round(float(w), 1)}


def config_template(inputs: dict[str, Path] | None = None) -> str:
    import toml

    cfg = PipelineConfig(
        inputs=inputs or {v: Path(f"{v}.png") for v in av.VIEW_NAMES},
        subject=bc.SubjectInfo("male", 24, 72.0, 178.0, "P01"),
    )
    return "# vailá anthropometry run configuration (use with --config)\n" + toml.dumps(
        cfg.to_toml_dict()
    )


def config_from_toml(path: Path | str) -> dict[str, Any]:
    """Flat dict of CLI-style options from a run_config.toml (empty strings ignored)."""
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    flat: dict[str, Any] = {}
    for view, p in data.get("inputs", {}).items():
        if p:
            flat[view] = p
    subj = data.get("subject", {})
    for key, dest in (
        ("id", "subject_id"),
        ("sex", "sex"),
        ("age_years", "age"),
        ("mass_kg", "mass_kg"),
        ("height_cm", "height_cm"),
    ):
        if subj.get(key) not in (None, ""):
            flat[dest] = subj[key]
    for section in ("models", "depth", "run"):
        for key, value in data.get(section, {}).items():
            if value not in (None, ""):
                flat["depth_calib_yaml" if key == "calib_yaml" else key] = value
    ref = data.get("scale_reference", {})
    if ref:
        flat["scale_reference"] = (
            ref["view"],
            float(ref["x1"]),
            float(ref["y1"]),
            float(ref["x2"]),
            float(ref["y2"]),
            float(ref["cm"]),
        )
    vrefs = (data.get("posture") or {}).get("vertical_references")
    if vrefs:
        flat["vertical_reference"] = list(vrefs)
    return flat


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass
class Measurement:
    id: str
    value: float
    uncertainty: float
    confidence: str
    method: str
    sources: dict[str, Any] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)

    @property
    def definition(self) -> geo.MeasureDef:
        return geo.DEFS_BY_ID[self.id]

    def to_dict(self) -> dict[str, Any]:
        d = self.definition
        return {
            "id": self.id,
            "kind": d.kind,
            "label_en": d.label_en,
            "label_pt": d.label_pt,
            "unit": d.unit,
            "value": round(float(self.value), 2),
            "uncertainty": round(float(self.uncertainty), 2),
            "confidence": self.confidence,
            "method": self.method,
            "sources": {k: _round_any(v) for k, v in self.sources.items()},
            "flags": sorted(set(self.flags)),
        }


def _round_any(v: Any) -> Any:
    if isinstance(v, float):
        return round(v, 3)
    if isinstance(v, list | tuple):
        return [_round_any(x) for x in v]
    if isinstance(v, dict):
        return {k: _round_any(x) for k, x in v.items()}
    return v


@dataclass
class SubjectBody:
    """The subject's own mannequin: fused body stretched to the reported girths, with parts."""

    neutral: np.ndarray  # A-pose vertices (cm)
    standing: np.ndarray  # frontal-photo pose vertices (cm)
    base_labels: np.ndarray  # part of each vertex from the skeleton (arms, head; rest trunk/legs)
    labels: np.ndarray  # final part (Hologic leg cut applied)
    deformation: geo.ProfileDeformation
    crotch_y: float


def _fallback_part_weights(V: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Parts without skinning weights (tests, other meshes): arms beyond the shoulders, head above the chin."""
    shoulder_x = 0.5 * (abs(K[geo.MHR["left_shoulder"], 0]) + abs(K[geo.MHR["right_shoulder"], 0]))
    lab = np.full(len(V), br.PART_INDEX["trunk"])
    crotch = br.crotch_y_of(K)
    arm = (np.abs(V[:, 0]) > shoulder_x) & (V[:, 1] > crotch)
    lab[arm & (V[:, 0] > 0)] = br.PART_INDEX["arm_l"]
    lab[arm & (V[:, 0] < 0)] = br.PART_INDEX["arm_r"]
    lab[(V[:, 1] > br.chin_y(K)) & ~arm] = br.PART_INDEX["head"]
    W = np.zeros((len(V), len(br.PARTS)), np.float32)
    W[np.arange(len(V)), lab] = 1.0
    return W


def build_subject_body(
    body: amesh.BodyMesh,
    sections: dict[str, geo.MeshSection],
    measurements: list[Measurement],
    skin: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
) -> SubjectBody:
    """Parts from the skinning, then the mesh stretched so its tapes equal the reported girths."""
    V, K, F = body.neutral_vertices_cm, body.neutral_kps_cm, body.faces
    if skin is not None:
        W = br.skin_matrix(len(V), skin[0], skin[1], skin[2])
        PW = br.part_weights(W, br.joint_parts(V, W, K))
    else:
        PW = _fallback_part_weights(V, K)
    idx = br.PART_INDEX
    w_arm = PW[:, idx["arm_l"]] + PW[:, idx["arm_r"]]
    deform = geo.profile_deformation(sections, K, {m.id: m.to_dict() for m in measurements})
    neutral = deform.apply(
        V,
        body_weight=np.clip(1.0 - w_arm - PW[:, idx["head"]], 0.0, 1.0),
        limb_weights={
            "arm_l": PW[:, idx["arm_l"]],
            "arm_r": PW[:, idx["arm_r"]],
            "leg_l": PW[:, idx["leg_l"]],
            "leg_r": PW[:, idx["leg_r"]],
            "neck": np.clip(1.0 - w_arm, 0.0, 1.0),
        },
    )
    standing = body.standing_vertices_cm + (neutral - V)
    crotch = geo.crotch_height(neutral, F, K)
    crotch_y = float(crotch) if crotch is not None else br.crotch_y_of(K)
    base = PW.argmax(axis=1)
    return SubjectBody(
        neutral, standing, base, br.assign_parts(neutral, base, K, crotch_y), deform, crotch_y
    )


@dataclass
class PipelineResult:
    output_dir: Path
    result: dict[str, Any]
    measurements: list[Measurement]
    composition: bc.CompositionResult
    analyses: dict[str, av.ViewAnalysis]
    warnings: list[str]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _Progress:
    def __init__(self, fn: ProgressFn | None) -> None:
        self.fn = fn
        self.t0 = time.time()

    def __call__(self, step: int, message: str = "") -> None:
        text = f"[{step}/{len(STEPS)}] {STEPS[step - 1]}" + (f": {message}" if message else "")
        if self.fn is not None:
            self.fn(step, len(STEPS), text)
        else:
            print(f"{text}  ({time.time() - self.t0:.1f}s)", flush=True)


def make_output_dir(cfg: PipelineConfig) -> Path:
    base = cfg.output_dir or Path(cfg.inputs["frontal"]).resolve().parent
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(base) / f"processed_anthropometry_{stamp}"
    n = 1
    while out.exists():
        out = Path(base) / f"processed_anthropometry_{stamp}_{n}"
        n += 1
    (out / "views").mkdir(parents=True)
    return out


def _kp_ok(kps: np.ndarray, name: str, conf: float = av.KP_CONF) -> bool:
    return av._kp_ok(kps, name, conf)


def _kp_xy(kps: np.ndarray, name: str) -> np.ndarray:
    return av._kp_xy(kps, name)


def _interp_x(a: av.ViewAnalysis, p: str, q: str, row: float) -> float | None:
    """x of the segment p -> q of the image keypoints at an image row."""
    if not (_kp_ok(a.keypoints, p, 0.3) and _kp_ok(a.keypoints, q, 0.3)):
        return None
    P, Q = _kp_xy(a.keypoints, p), _kp_xy(a.keypoints, q)
    if abs(Q[1] - P[1]) < 1e-6:
        return float(0.5 * (P[0] + Q[0]))
    s = min(1.2, max(-0.2, (row - P[1]) / (Q[1] - P[1])))
    return float(P[0] + s * (Q[0] - P[0]))


def _kp_row(a: av.ViewAnalysis, p: str, q: str, s: float) -> float | None:
    if not (_kp_ok(a.keypoints, p, 0.3) and _kp_ok(a.keypoints, q, 0.3)):
        return None
    return float(
        _kp_xy(a.keypoints, p)[1] + s * (_kp_xy(a.keypoints, q)[1] - _kp_xy(a.keypoints, p)[1])
    )


def _combine(values: list[tuple[float, float]]) -> tuple[float, float] | None:
    """Mean of the same quantity seen in two views; SD includes half their difference."""
    vals = [(v, s) for v, s in values if v is not None and math.isfinite(v)]
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    x = np.array([v for v, _ in vals])
    sd = np.array([s for _, s in vals])
    mean = float(x.mean())
    spread = float(np.ptp(x)) / 2.0
    return mean, float(math.sqrt(float(np.mean(sd**2)) / len(vals) + spread**2))


def _sd_cm(width_px: float, scale: geo.RowScale) -> float:
    rel = max(0.01, scale.residual_px / (scale.px_per_cm * 150.0))
    return math.sqrt((EDGE_SD_PX / scale.px_per_cm) ** 2 + (rel * width_px / scale.px_per_cm) ** 2)


# ---------------------------------------------------------------------------
# Scale
# ---------------------------------------------------------------------------


def keypoint_scale(a: av.ViewAnalysis, posed_kps_cm: np.ndarray) -> geo.RowScale | None:
    """Rows of the confident image keypoints vs their heights on the mesh in that photo's pose."""
    rows, heights = [], []
    for coco_idx, mhr_idx in geo.COCO_TO_MHR.items():
        kp = a.keypoints[coco_idx]
        if np.isfinite(kp[0]) and kp[2] >= av.KP_CONF:
            rows.append(float(kp[1]))
            heights.append(float(posed_kps_cm[mhr_idx, 1]))
    return geo.fit_row_scale(np.array(rows), np.array(heights), source="mesh_keypoint_fit")


def silhouette_scale(a: av.ViewAnalysis, height_cm: float) -> geo.RowScale:
    top, bottom = geo.mask_vertical_extent(a.mask) or (0, 1)
    return geo.RowScale((bottom - top) / height_cm, float(bottom), 0, 0.0, "silhouette_stature")


def transfer_scale(a: av.ViewAnalysis, frontal: av.ViewAnalysis) -> geo.RowScale | None:
    """Scale of a view whose feet are not usable, from the frontal one (same camera)."""
    rows_v, rows_f = av.trunk_rows(a), av.trunk_rows(frontal)
    if rows_v is None or rows_f is None or frontal.scale is None:
        return None
    ratio = (rows_v[1] - rows_v[0]) / max(1e-6, rows_f[1] - rows_f[0])
    s = frontal.scale.px_per_cm * ratio
    bottom = (geo.mask_vertical_extent(a.mask) or (0, a.image_shape[0] - 1))[1]
    return geo.RowScale(s, float(bottom), 0, frontal.scale.residual_px, "transfer_frontal")


# ---------------------------------------------------------------------------
# Silhouette measurements
# ---------------------------------------------------------------------------


@dataclass
class SilValue:
    value: float
    sd: float
    flags: list[str] = field(default_factory=list)
    detail: dict[str, Any] = field(default_factory=dict)


class SilhouetteMeasurer:
    """Widths/depths of the body at anatomical levels, in cm, from every usable view."""

    def __init__(
        self,
        analyses: dict[str, av.ViewAnalysis],
        body: amesh.BodyMesh | None,
    ) -> None:
        self.analyses = analyses
        self.body = body
        self.overlay_levels: dict[str, list[tuple[str, float, float | None, float | None]]] = {
            v: [] for v in analyses
        }
        self.arm_masks = {v: av.arm_capsules(a) for v, a in analyses.items()}
        self.missed_flags: dict[tuple[str, str], list[str]] = {}

    # -- rows ---------------------------------------------------------------
    def section_row(
        self, view: str, sec: geo.MeshSection | None, fallback_row: float | None
    ) -> float | None:
        a = self.analyses[view]
        if (
            self.body is not None
            and sec is not None
            and sec.vertex_ids is not None
            and len(sec.vertex_ids) > 0
            and a.scale is not None
            and view in self.body.posed_vertices_cm
        ):
            pv = self.body.posed_vertices_cm[view]
            if int(sec.vertex_ids.max()) < len(pv):
                return a.scale.row_of(float(np.median(pv[sec.vertex_ids, 1])))
        return fallback_row

    def trunk_row(self, view: str, t: float) -> float | None:
        a = self.analyses[view]
        if self.body is not None and a.scale is not None and view in self.body.posed_kps_cm:
            frame = geo.trunk_frame(self.body.posed_kps_cm[view])
            return a.scale.row_of(geo.level_y(frame, t))
        rows = av.trunk_rows(a)
        if rows is None:
            return None
        return rows[0] + t * (rows[1] - rows[0])

    def segment_row(self, view: str, p: str, q: str, s: float) -> float | None:
        a = self.analyses[view]
        if self.body is not None and a.scale is not None and view in self.body.posed_kps_cm:
            K = self.body.posed_kps_cm[view]
            yp, yq = K[geo.MHR[p], 1], K[geo.MHR[q], 1]
            return a.scale.row_of(float(yp + s * (yq - yp)))
        return _kp_row(a, p, q, s)

    # -- primitives ---------------------------------------------------------
    def _wrist_near(self, a: av.ViewAnalysis, row: float) -> bool:
        for name in ("left_wrist", "right_wrist"):
            if (
                _kp_ok(a.keypoints, name, 0.3)
                and abs(_kp_xy(a.keypoints, name)[1] - row) < 0.05 * a.person_height_px
            ):
                return True
        return False

    def trunk_width(
        self, view: str, t: float, label: str, *, sec: geo.MeshSection | None = None
    ) -> SilValue | None:
        a = self.analyses[view]
        row = self.section_row(view, sec, self.trunk_row(view, t))
        if row is None or a.scale is None:
            return None
        cx = av.trunk_center_x(a, row)
        if cx is None:
            return None
        if view in ("frontal", "posterior"):
            ext = geo.trunk_extent(
                a.mask, row, cx, exclude=self.arm_masks.get(view), arm_x=av.arm_axis_x(a, row)
            )
        else:
            ext = geo.trunk_extent(a.mask, row, cx)
        if ext.width_px is None:
            return None
        flags = list(ext.flags)
        if view.startswith("lateral") and self._wrist_near(a, row):
            flags.append("hand_near_level")
        self.overlay_levels[view].append((label, row, ext.left, ext.right))
        detail: dict[str, Any] = {"row": row, "left": ext.left, "right": ext.right}
        return SilValue(
            ext.width_px / a.scale.px_per_cm, _sd_cm(ext.width_px, a.scale), flags, detail
        )

    def _segment_cos_tilt(self, a: av.ViewAnalysis, p: str, q: str) -> float:
        if not (_kp_ok(a.keypoints, p, 0.3) and _kp_ok(a.keypoints, q, 0.3)):
            return 1.0
        dp = _kp_xy(a.keypoints, q) - _kp_xy(a.keypoints, p)
        norm = float(np.linalg.norm(dp))
        if norm < 1e-6:
            return 1.0
        cos_t = abs(float(dp[1])) / norm
        return cos_t if 0.5 <= cos_t <= 1.0 else 1.0

    def _medial_thigh_contact_width(
        self,
        view: str,
        row: float,
        x: float,
        ox: float,
        p: str,
        q: str,
        cos_tilt: float,
        label: str,
    ) -> SilValue | None:
        a = self.analyses[view]
        if a.scale is None:
            return None
        # Confirm legs separate lower down along the thigh (rules out skirts/dresses).
        side = "left" if p.startswith("left") else "right"
        twin = "right" if side == "left" else "left"
        p_tw, q_tw = p.replace(side, twin, 1), q.replace(side, twin, 1)
        separated_below = False
        for s_chk in (0.65, 0.75, 0.85):
            r_chk = self.segment_row(view, p, q, s_chk)
            if r_chk is None or not (0 <= int(round(r_chk)) < a.image_shape[0]):
                continue
            runs_chk = geo.row_runs(a.mask[int(round(r_chk))])
            xl = _interp_x(a, p, q, r_chk)
            xr = _interp_x(a, p_tw, q_tw, r_chk)
            if xl is None or xr is None:
                continue
            rl = geo.run_containing(runs_chk, xl)
            rr = geo.run_containing(runs_chk, xr)
            if rl is not None and rr is not None and rl != rr:
                separated_below = True
                break
        if not separated_below:
            return None

        h = a.image_shape[0]
        r0 = int(round(row))
        x_mid = 0.5 * (x + ox)
        widths, lefts, rights = [], [], []
        for r in range(r0 - 3, r0 + 4):
            if not 0 <= r < h:
                continue
            run = geo.run_containing(geo.row_runs(a.mask[r]), x)
            if run is None:
                continue
            arm_xs = av.arm_axis_x(a, float(r))
            if any(run[0] <= ax < run[1] for ax in arm_xs):
                return None
            span = run[1] - run[0]
            if not (run[0] + 0.25 * span <= x_mid <= run[1] - 0.25 * span):
                return None
            seg_l, seg_r = (x_mid, float(run[1])) if x >= x_mid else (float(run[0]), x_mid)
            widths.append(seg_r - seg_l)
            lefts.append(seg_l)
            rights.append(seg_r)
        if not widths:
            return None
        w_px = float(np.median(widths)) * cos_tilt
        left_med, right_med = float(np.median(lefts)), float(np.median(rights))
        self.overlay_levels[view].append((label, row, left_med, right_med))
        return SilValue(
            w_px / a.scale.px_per_cm,
            math.hypot(_sd_cm(w_px, a.scale), MEDIAL_CONTACT_SD_CM),
            ["medial_thigh_contact"],
            {"row": row, "left": left_med, "right": right_med, "cos_tilt": cos_tilt},
        )

    def limb_width(
        self,
        view: str,
        p: str,
        q: str,
        s: float,
        label: str,
        *,
        sec: geo.MeshSection | None = None,
    ) -> SilValue | None:
        a = self.analyses[view]
        row = self.section_row(view, sec, self.segment_row(view, p, q, s))
        if row is None or a.scale is None:
            return None
        x = _interp_x(a, p, q, row)
        if x is None:
            return None
        cos_tilt = self._segment_cos_tilt(a, p, q)
        other: list[float] = []
        if p.endswith(("shoulder", "elbow")):
            cx = av.trunk_center_x(a, row)  # an arm run holding the trunk centre touches it
            if cx is not None:
                other.append(cx)
        else:
            side = "left" if p.startswith("left") else "right"
            twin = "right" if side == "left" else "left"
            ox = _interp_x(a, p.replace(side, twin, 1), q.replace(side, twin, 1), row)
            if ox is not None:
                other.append(ox)
        ext = geo.limb_extent(a.mask, row, x, other_x=other)
        if ext.width_px is None:
            if (
                p.endswith("hip")
                and q.endswith("knee")
                and "limbs_merged" in ext.flags
                and view in ("frontal", "posterior")
                and other
            ):
                sil = self._medial_thigh_contact_width(
                    view, row, x, other[0], p, q, cos_tilt, label
                )
                if sil is not None:
                    return sil
            self.missed_flags[(label, view)] = list(ext.flags)
            return None
        w_px = ext.width_px * cos_tilt
        flags: list[str] = []
        self.overlay_levels[view].append((label, row, ext.left, ext.right))
        return SilValue(
            w_px / a.scale.px_per_cm,
            _sd_cm(w_px, a.scale),
            flags,
            {"row": row, "left": ext.left, "right": ext.right, "cos_tilt": cos_tilt},
        )

    def limb_lateral_depth(
        self,
        side: str,
        p: str,
        q: str,
        s: float,
        label: str,
        *,
        sec: geo.MeshSection | None = None,
    ) -> SilValue | None:
        """Sagittal depth of a lower limb (thigh / calf) from lateral silhouettes, with stagger guard."""
        items: list[SilValue | None] = []
        twin = "right" if side == "left" else "left"
        for view in self.laterals():
            a = self.analyses[view]
            row = self.section_row(
                view, sec, self.segment_row(view, f"{side}_{p}", f"{side}_{q}", s)
            )
            if row is None or a.scale is None or self._wrist_near(a, row):
                continue
            x = _interp_x(a, f"{side}_{p}", f"{side}_{q}", row)
            if x is None:
                x = _interp_x(a, f"{twin}_{p}", f"{twin}_{q}", row)
            if x is None:
                continue
            mask_used = a.mask
            arms = self.arm_masks.get(view)
            if arms is not None and 0 <= int(round(row)) < a.image_shape[0]:
                r_int = int(round(row))
                run_raw = geo.run_containing(geo.row_runs(a.mask[r_int]), x)
                if run_raw is not None and bool(np.any(arms[r_int, run_raw[0] : run_raw[1]])):
                    mask_used = a.mask & ~arms
            ext = geo.limb_extent(mask_used, row, x)
            if ext.width_px is None:
                continue
            stagger_factor = 1.0
            if (
                self.body is not None
                and view in self.body.posed_vertices_cm
                and view in self.body.posed_kps_cm
            ):
                pv = self.body.posed_vertices_cm[view]
                pk = self.body.posed_kps_cm[view]
                y_view = (a.scale.floor_row - row) / a.scale.px_per_cm
                loops = geo.slice_mesh(pv, self.body.faces, (0.0, y_view, 0.0), (0.0, 1.0, 0.0))
                leg_pts = geo._limb_points_at(pk, y_view, geo._LEG_SEGMENTS)
                arm_pts = geo._limb_points_at(pk, y_view, geo._ARM_SEGMENTS)
                leg_loops = []
                for lp in loops:
                    c = lp[:, [0, 2]].mean(axis=0)
                    d_leg = min((float(np.linalg.norm(c - pt)) for pt in leg_pts), default=math.inf)
                    d_arm = min((float(np.linalg.norm(c - pt)) for pt in arm_pts), default=math.inf)
                    if d_leg < d_arm:
                        leg_loops.append(lp)
                if leg_loops:
                    d_single = float(np.median([np.ptp(lp[:, 2]) for lp in leg_loops]))
                    d_span = float(np.ptp(np.concatenate([lp[:, 2] for lp in leg_loops])))
                    if d_span > 1.35 * max(d_single, 1e-6):
                        continue
                    stagger_factor = min(1.0, d_single / max(d_span, 1e-6))
            elif _kp_ok(a.keypoints, "left_ankle", 0.3) and _kp_ok(a.keypoints, "right_ankle", 0.3):
                dx_ank = abs(
                    _kp_xy(a.keypoints, "left_ankle")[0] - _kp_xy(a.keypoints, "right_ankle")[0]
                )
                if dx_ank > 0.30 * ext.width_px:
                    continue
            cos_tilt = self._segment_cos_tilt(a, f"{side}_{p}", f"{side}_{q}")
            d_px = ext.width_px * cos_tilt * stagger_factor
            depth_cm = d_px / a.scale.px_per_cm
            sd_cm = math.hypot(_sd_cm(d_px, a.scale), 0.35 * abs(1.0 - stagger_factor) * depth_cm)
            self.overlay_levels[view].append((label, row, ext.left, ext.right))
            items.append(
                SilValue(
                    depth_cm,
                    sd_cm,
                    [],
                    {"row": row, "left": ext.left, "right": ext.right, "stagger": stagger_factor},
                )
            )
        return self.combine(items)

    def frontal_like(self) -> list[str]:
        return [v for v in ("frontal", "posterior") if v in self.analyses]

    def laterals(self) -> list[str]:
        return [v for v in ("lateral_left", "lateral_right") if v in self.analyses]

    def combine(self, items: list[SilValue | None]) -> SilValue | None:
        got = [i for i in items if i is not None]
        if not got:
            return None
        clean = [i for i in got if "arms_touching_trunk" not in i.flags] or got
        comb = _combine([(i.value, i.sd) for i in clean])
        if comb is None:
            return None
        flags = sorted(
            {f for i in got for f in i.flags if i in clean or f != "arms_touching_trunk"}
        )
        if len(clean) < len(got):
            flags.append("view_dropped_arms")
        return SilValue(
            comb[0], comb[1], flags, {"n_views": len(clean), "values": [i.value for i in clean]}
        )

    # -- depth relief -------------------------------------------------------
    def relief_exponent(self, t: float) -> float | None:
        ns = []
        for view in self.frontal_like():
            a = self.analyses[view]
            row = self.trunk_row(view, t)
            if row is None or a.depth_person is None:
                continue
            cx = av.trunk_center_x(a, row)
            if cx is None:
                continue
            ext = geo.trunk_extent(a.mask, row, cx, exclude=self.arm_masks.get(view))
            if ext.width_px is None or ext.left is None or ext.right is None:
                continue
            r = int(round(row))
            band = a.depth_person[max(0, r - 3) : r + 4, int(ext.left) : int(ext.right)]
            if band.size == 0:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns at the edges
                prof = np.nanmedian(band, axis=0)
            xs = np.arange(int(ext.left), int(ext.right)) + 0.5
            half = 0.5 * (ext.right - ext.left)
            u = (xs - 0.5 * (ext.left + ext.right)) / half
            centre = np.nanmedian(prof[np.abs(u) < 0.1]) if np.any(np.abs(u) < 0.1) else np.nan
            n = geo.fit_superellipse_exponent(u, prof - centre)
            if n is not None:
                ns.append(n)
        return float(np.mean(ns)) if ns else None


# ---------------------------------------------------------------------------
# Measurement assembly
# ---------------------------------------------------------------------------


def _mesh_sd(
    mid: str,
    value: float,
    spread: dict[str, list[float]],
    *,
    refine_accepted: bool = True,
    axial_grad: float = 0.0,
) -> float:
    vals = spread.get(mid, [])
    sd = float(np.std(vals, ddof=1)) if len(vals) >= 2 else 0.0
    if refine_accepted:
        rel_floor = MESH_REL_SD_FLOOR
    else:
        defn = geo.DEFS_BY_ID.get(mid)
        is_limb = defn is not None and defn.region in ("thigh", "calf", "arm", "forearm", "wrist")
        rel_floor = MESH_UNREFINED_LIMB_SD_FLOOR if is_limb else MESH_UNREFINED_TRUNK_SD_FLOOR
    base_sd = max(sd, rel_floor * abs(value))
    return math.hypot(base_sd, axial_grad * LEVEL_LANDMARK_SD_CM)


def _ratio(sil: SilValue | None, mesh_dim: float | None) -> tuple[float, bool]:
    if sil is None or not mesh_dim or "arms_touching_trunk" in sil.flags:
        return 1.0, False
    r = sil.value / mesh_dim
    lo, hi = CORRECTION_LIMITS
    return min(hi, max(lo, r)), not lo <= r <= hi


def fuse_girth(
    mid: str,
    sec: geo.MeshSection,
    spread: dict[str, list[float]],
    width: SilValue | None,
    depth: SilValue | None,
    *,
    refine_accepted: bool = True,
) -> Measurement:
    """Mesh girth + the same section stretched to the silhouette width/depth."""
    sd_m = _mesh_sd(
        mid,
        sec.value_cm,
        spread,
        refine_accepted=refine_accepted,
        axial_grad=sec.axial_grad_cm_per_cm,
    )
    flags = list(sec.flags)
    sources: dict[str, Any] = {
        "mesh_cm": sec.value_cm,
        "mesh_width_cm": sec.width_cm,
        "mesh_depth_cm": sec.depth_cm,
    }
    if sec.level_t is not None:
        sources["level"] = sec.level_t
    use_w = width is not None and bool(sec.width_cm) and "arms_touching_trunk" not in width.flags
    use_d = depth is not None and bool(sec.depth_cm) and "arms_touching_trunk" not in depth.flags
    rx, clamped_x = _ratio(width, sec.width_cm) if use_w else (1.0, False)
    ry, clamped_y = _ratio(depth, sec.depth_cm) if use_d else (1.0, False)
    for sil, used, axis in ((width, use_w, "width"), (depth, use_d, "depth")):
        if sil is not None and used:
            flags += sil.flags
        elif sil is not None:
            flags.append(f"silhouette_{axis}_not_used")
    if not (use_w or use_d) or sec.hull is None:
        if "mesh_only_detail" not in flags:
            flags.append("unverified_by_silhouette")
        conf = geo.confidence_from(sec.value_cm, sd_m, flags)
        return Measurement(mid, sec.value_cm, sd_m, conf, "mesh_slice", sources, flags)
    if clamped_x or clamped_y:
        flags.append("correction_clamped")
    corrected = geo.corrected_perimeter(sec.hull, rx, ry)
    # Uncertainty of the corrected value: numerical derivative along each axis,
    # including unobserved orthogonal aspect-ratio uncertainty when only 1 axis is seen.
    var = (0.01 * corrected) ** 2
    for sil, used, ax in ((width, use_w, 0), (depth, use_d, 1)):
        dim = float((sec.width_cm if ax == 0 else sec.depth_cm) or 1.0)
        step = 0.01 * dim
        bumped = (rx + (step / dim if ax == 0 else 0.0), ry + (step / dim if ax == 1 else 0.0))
        dp = (geo.corrected_perimeter(sec.hull, *bumped) - corrected) / step
        if sil is not None and used:
            var += (dp * sil.sd) ** 2
        else:
            var += (dp * (UNOBSERVED_AXIS_REL_SD * dim)) ** 2
    sd_c = math.hypot(math.sqrt(var), sec.axial_grad_cm_per_cm * LEVEL_LANDMARK_SD_CM)
    value, sd = geo.inverse_variance_mean([sec.value_cm, corrected], [sd_m, sd_c])
    if abs(corrected - sec.value_cm) / sec.value_cm > DISAGREEMENT_FLAG:
        flags.append("method_disagreement")
    sources.update(
        {
            "silhouette_corrected_cm": corrected,
            "correction_wd": [rx, ry],
            "silhouette_width_cm": None if width is None else width.value,
            "silhouette_depth_cm": None if depth is None else depth.value,
        }
    )
    conf = geo.confidence_from(value, sd, flags)
    return Measurement(mid, value, sd, conf, "mesh_slice+silhouette_correction", sources, flags)


def fuse_linear(
    mid: str,
    mesh_value: float | None,
    spread: dict[str, list[float]],
    sil: SilValue | None,
    *,
    refine_accepted: bool = True,
) -> Measurement | None:
    """Breadth / depth: mesh and silhouette values of the same distance."""
    vals, sds, flags = [], [], []
    sources: dict[str, Any] = {}
    if mesh_value is not None:
        vals.append(mesh_value)
        sds.append(_mesh_sd(mid, mesh_value, spread, refine_accepted=refine_accepted))
        sources["mesh_cm"] = mesh_value
    if sil is not None and "arms_touching_trunk" not in sil.flags:
        vals.append(sil.value)
        sds.append(sil.sd)
        sources["silhouette_cm"] = sil.value
        flags += sil.flags
    if not vals:
        return None
    value, sd = geo.inverse_variance_mean(vals, sds)
    method = "+".join(k.replace("_cm", "") for k in sources)
    return Measurement(
        mid, value, sd, geo.confidence_from(value, sd, flags), method, sources, flags
    )


def silhouette_girth(
    mid: str, width: SilValue | None, depth: SilValue | None, n: float | None, prior_key: str
) -> Measurement | None:
    """Girth without a mesh: superellipse through the silhouette width and depth."""
    if width is None:
        return None
    flags = list(width.flags)
    shape_n = n if n is not None else geo.SHAPE_PRIOR_N.get(prior_key, 2.0)
    if n is None:
        flags.append("silhouette_only_shape_prior")
    if depth is not None:
        D, sd_D = depth.value, depth.sd
        flags += depth.flags
    else:
        ratio = geo.DEPTH_WIDTH_PRIOR.get(prior_key, 1.0)
        D, sd_D = width.value * ratio, 0.1 * width.value * ratio
        flags.append("depth_assumed")
    W, sd_W = width.value, width.sd
    P = geo.superellipse_perimeter(W / 2, D / 2, shape_n)
    dPW = (geo.superellipse_perimeter((W + 0.1) / 2, D / 2, shape_n) - P) / 0.1
    dPD = (geo.superellipse_perimeter(W / 2, (D + 0.1) / 2, shape_n) - P) / 0.1
    sd = math.sqrt((dPW * sd_W) ** 2 + (dPD * sd_D) ** 2 + (0.04 * P) ** 2)
    sources = {"silhouette_width_cm": W, "silhouette_depth_cm": D, "superellipse_n": shape_n}
    return Measurement(
        mid, P, sd, geo.confidence_from(P, sd, flags), "silhouette_superellipse", sources, flags
    )


def assemble_measurements(
    analyses: dict[str, av.ViewAnalysis],
    body: amesh.BodyMesh | None,
    mesh_values: dict[str, geo.MeshSection],
    mesh_levels: dict[str, float],
    spread: dict[str, list[float]],
    height_cm: float,
    *,
    refine_accepted: bool = True,
) -> tuple[list[Measurement], SilhouetteMeasurer]:
    sm = SilhouetteMeasurer(analyses, body)
    out: dict[str, Measurement] = {}
    short = {
        "chest_circ": "chest",
        "waist_circ_narrowest": "waist_min",
        "waist_circ_who": "waist",
        "waist_circ_iliac": "waist_iliac",
        "hip_circ": "hip",
    }

    # Trunk girths, breadths, depths.
    silhouette_profiles: dict[str, float] = {}
    if body is None:
        # Searched levels on the frontal silhouette (no mesh to search on).
        for mid, (mode, lo, hi) in geo.TRUNK_LEVELS.items():
            if mode == "fixed":
                silhouette_profiles[mid] = lo
                continue
            best_t, best_w = None, None
            for t in np.linspace(lo, hi, 18):
                w = sm.trunk_width("frontal", float(t), "") if "frontal" in analyses else None
                if w is None or "arms_touching_trunk" in w.flags:
                    continue
                if (
                    best_w is None
                    or (mode == "min" and w.value < best_w)
                    or (mode == "max" and w.value > best_w)
                ):
                    best_t, best_w = float(t), w.value
            silhouette_profiles[mid] = best_t if best_t is not None else 0.5 * (lo + hi)
        for v in sm.overlay_levels:
            sm.overlay_levels[v].clear()

    for mid in geo.TRUNK_LEVELS:
        t = mesh_levels.get(mid) if body is not None else silhouette_profiles.get(mid)
        if t is None:
            continue
        label = short[mid]
        sec = mesh_values.get(mid)
        W = sm.combine([sm.trunk_width(v, t, label, sec=sec) for v in sm.frontal_like()])
        D = sm.combine([sm.trunk_width(v, t, label, sec=sec) for v in sm.laterals()])
        if sec is not None:
            m = fuse_girth(mid, sec, spread, W, D, refine_accepted=refine_accepted)
        else:
            m = silhouette_girth(mid, W, D, sm.relief_exponent(t), mid)
        if m is not None:
            out[mid] = m
        stem = {"chest_circ": "chest", "waist_circ_who": "waist", "hip_circ": "hip"}.get(mid)
        if stem:
            mb = mesh_values.get(f"{stem}_breadth")
            md = mesh_values.get(f"{stem}_depth")
            b = fuse_linear(
                f"{stem}_breadth",
                mb.value_cm if mb else None,
                spread,
                W,
                refine_accepted=refine_accepted,
            )
            d = fuse_linear(
                f"{stem}_depth",
                md.value_cm if md else None,
                spread,
                D,
                refine_accepted=refine_accepted,
            )
            if b is not None:
                out[b.id] = b
            if d is not None:
                out[d.id] = d

    # Neck (width only from the frontal / posterior silhouettes).
    neck_w = sm.combine([_neck_width(sm, v) for v in sm.frontal_like()])
    if "neck_circ" in mesh_values:
        out["neck_circ"] = fuse_girth(
            "neck_circ",
            mesh_values["neck_circ"],
            spread,
            neck_w,
            None,
            refine_accepted=refine_accepted,
        )
    else:
        m = silhouette_girth("neck_circ", neck_w, None, None, "neck")
        if m is not None:
            out["neck_circ"] = m

    # Limbs.
    limb_specs = (
        ("thigh_mid_circ", "hip", "knee", "thigh", 0.5),
        ("calf_max_circ", "knee", "ankle", "calf", 0.35),
        ("arm_relaxed_circ", "shoulder", "elbow", "arm", 0.5),
        ("forearm_max_circ", "elbow", "wrist", "forearm", 0.25),
    )
    for base, p, q, key, s_default in limb_specs:
        for side in geo.SIDES:
            mid = f"{base}_{side[0]}"
            sec = mesh_values.get(mid)
            s = sec.level_t if (sec is not None and sec.level_t is not None) else s_default
            label = f"{key}_{side[0]}"
            W = sm.combine(
                [
                    sm.limb_width(v, f"{side}_{p}", f"{side}_{q}", s, label, sec=sec)
                    for v in sm.frontal_like()
                ]
            )
            D = (
                sm.limb_lateral_depth(side, p, q, s, label, sec=sec)
                if base in ("thigh_mid_circ", "calf_max_circ")
                else None
            )
            if sec is not None:
                m_limb = fuse_girth(mid, sec, spread, W, D, refine_accepted=refine_accepted)
                if W is None and D is None:
                    missed = [
                        f
                        for v in sm.frontal_like()
                        for f in sm.missed_flags.get((label, v), [])
                        if f == "limbs_merged"
                    ]
                    if missed:
                        m_limb.flags = sorted(set(m_limb.flags + missed))
                out[mid] = m_limb
            else:
                m = silhouette_girth(mid, W, D, None, key)
                if m is not None:
                    out[mid] = m
    for side in geo.SIDES:
        mid = f"wrist_circ_{side[0]}"
        if mid in mesh_values:
            sec = mesh_values[mid]
            sd = _mesh_sd(mid, sec.value_cm, spread, refine_accepted=refine_accepted)
            out[mid] = Measurement(
                mid, sec.value_cm, sd, "low", "mesh_slice", {"mesh_cm": sec.value_cm}, sec.flags
            )

    # Bideltoid breadth.
    bid = _bideltoid(sm)
    mb = mesh_values.get("bideltoid_breadth")
    m = fuse_linear(
        "bideltoid_breadth",
        mb.value_cm if mb else None,
        spread,
        bid,
        refine_accepted=refine_accepted,
    )
    if m is not None:
        out[m.id] = m

    # Lengths, volume, area.
    for mid in (
        "biacromial_breadth",
        *[
            f"{b}_{s[0]}"
            for b in ("upper_arm_length", "forearm_length", "thigh_length", "shank_length")
            for s in geo.SIDES
        ],
        "trunk_length",
        "hip_height",
        "crotch_height",
        "arm_span_est",
        "body_volume",
        "body_surface_area",
    ):
        sec = mesh_values.get(mid)
        if sec is not None:
            sd = _mesh_sd(mid, sec.value_cm, spread, refine_accepted=refine_accepted)
            if mid == "body_volume":
                sd = max(sd, 0.02 * sec.value_cm)
            flags = list(sec.flags)
            if (
                mid in ("biacromial_breadth",)
                or mid.endswith("_length")
                or mid in ("arm_span_est",)
            ):
                flags.append("joint_centre_model")
            conf = geo.confidence_from(sec.value_cm, sd, flags)
            out[mid] = Measurement(
                mid, sec.value_cm, sd, conf, "mesh", {"mesh": sec.value_cm}, flags
            )
        elif body is None:
            m2 = _keypoint_length(mid, analyses)
            if m2 is not None:
                out[mid] = m2

    # Stature: the anchor.
    out["stature"] = Measurement("stature", height_cm, 0.0, "high", "input_anchor", {}, [])
    ordered = [out[d.id] for d in geo.MEASUREMENT_DEFS if d.id in out]
    return ordered, sm


def _neck_width(sm: SilhouetteMeasurer, view: str) -> SilValue | None:
    a = sm.analyses[view]
    if a.scale is None:
        return None
    if sm.body is not None and view in sm.body.posed_kps_cm:
        K = sm.body.posed_kps_cm[view]
        neck = K[geo.MHR["neck"], 1]
        ears = 0.5 * (K[geo.MHR["left_ear"], 1] + K[geo.MHR["right_ear"], 1])
        row = a.scale.row_of(float(neck + 0.35 * (ears - neck)))
    else:
        sh = [
            _kp_xy(a.keypoints, n)[1]
            for n in ("left_shoulder", "right_shoulder")
            if _kp_ok(a.keypoints, n)
        ]
        ears = [
            _kp_xy(a.keypoints, n)[1]
            for n in ("left_ear", "right_ear")
            if _kp_ok(a.keypoints, n, 0.3)
        ]
        if not sh or not ears:
            return None
        row = float(np.mean(sh) + 0.45 * (np.mean(ears) - np.mean(sh)))
    xs = [
        _kp_xy(a.keypoints, n)[0]
        for n in ("left_shoulder", "right_shoulder")
        if _kp_ok(a.keypoints, n)
    ]
    if not xs:
        return None
    ext = geo.limb_extent(a.mask, row, float(np.mean(xs)))
    if ext.width_px is None:
        return None
    sm.overlay_levels[view].append(("neck", row, ext.left, ext.right))
    return SilValue(
        ext.width_px / a.scale.px_per_cm,
        _sd_cm(ext.width_px, a.scale),
        ["hair_may_cover_neck"],
        {"row": row},
    )


def _bideltoid(sm: SilhouetteMeasurer) -> SilValue | None:
    items = []
    for view in sm.frontal_like():
        a = sm.analyses[view]
        rows = av.trunk_rows(a)
        if rows is None or a.scale is None:
            continue
        r0 = int(rows[0] - 0.05 * (rows[1] - rows[0]))
        r1 = int(rows[0] + 0.2 * (rows[1] - rows[0]))
        best = 0
        best_run = None
        for r in range(max(0, r0), min(a.image_shape[0], r1)):
            runs = geo.row_runs(a.mask[r])
            if not runs:
                continue
            cx = av.trunk_center_x(a, r)
            run = geo.run_containing(runs, cx if cx is not None else a.image_shape[1] / 2)
            if run is not None and run[1] - run[0] > best:
                best, best_run = run[1] - run[0], (r, run)
        if best_run is None:
            continue
        sm.overlay_levels[view].append(("bideltoid", best_run[0], best_run[1][0], best_run[1][1]))
        items.append(SilValue(best / a.scale.px_per_cm, _sd_cm(best, a.scale)))
    return sm.combine(items)


def _keypoint_length(mid: str, analyses: dict[str, av.ViewAnalysis]) -> Measurement | None:
    """Segment lengths from the frontal 2D keypoints (no mesh): low confidence."""
    a = analyses.get("frontal")
    if a is None or a.scale is None:
        return None
    pairs = {
        "biacromial_breadth": ("left_shoulder", "right_shoulder"),
        "upper_arm_length": ("shoulder", "elbow"),
        "forearm_length": ("elbow", "wrist"),
        "thigh_length": ("hip", "knee"),
        "shank_length": ("knee", "ankle"),
    }
    for stem, (p, q) in pairs.items():
        if mid == stem:
            names = (p, q)
            break
        if mid.startswith(stem):
            side = "left" if mid.endswith("_l") else "right"
            names = (f"{side}_{p}", f"{side}_{q}")
            break
    else:
        if mid == "hip_height":
            rows = av.trunk_rows(a)
            if rows is None:
                return None
            v = (a.scale.floor_row - rows[1]) / a.scale.px_per_cm
            return Measurement(mid, v, 0.05 * v, "low", "2d_keypoints", {}, ["2d_keypoints"])
        return None
    if not all(_kp_ok(a.keypoints, n) for n in names):
        return None
    d_px = float(np.linalg.norm(_kp_xy(a.keypoints, names[0]) - _kp_xy(a.keypoints, names[1])))
    v = d_px / a.scale.px_per_cm
    return Measurement(
        mid, v, 0.05 * v, "low", "2d_keypoints", {}, ["2d_keypoints", "joint_centre_model"]
    )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def resolve_focal(cfg: PipelineConfig, width: int, height: int) -> tuple[float, str]:
    if cfg.focal_px:
        return float(cfg.focal_px), "focal_px"
    if cfg.fov_deg:
        return float((width / 2.0) / math.tan(math.radians(cfg.fov_deg) / 2.0)), "fov_deg"
    return av.yd.default_focal_px(width, height), "default_diagonal_guess"


def validate_config(cfg: PipelineConfig) -> None:
    problems = cfg.subject.errors()
    if problems:
        raise AnthropometryError(
            "Subject data are invalid: " + "; ".join(problems),
            "Fill in sex (male/female), age (years), mass (kg) and height (cm).",
        )
    if "frontal" not in cfg.inputs:
        raise AnthropometryError(
            "The frontal photo is required.", "Give --frontal or a folder with frontal.png."
        )
    if not any(v in cfg.inputs for v in ("lateral_left", "lateral_right")):
        raise AnthropometryError(
            "At least one lateral photo is required (body depth).",
            "Give --lateral-left and/or --lateral-right.",
        )
    for view, path in cfg.inputs.items():
        if view not in av.VIEW_NAMES:
            raise AnthropometryError(f"Unknown view {view!r}.", f"Use one of {av.VIEW_NAMES}.")
        if not Path(path).is_file():
            raise AnthropometryError(f"{view} photo not found: {path}", "Check the file path.")
    if cfg.frontal_relaxed is not None and not Path(cfg.frontal_relaxed).is_file():
        raise AnthropometryError(
            f"frontal_relaxed photo not found: {cfg.frontal_relaxed}",
            "Check the --frontal-relaxed file path.",
        )
    if cfg.mesh not in MESH_MODES:
        raise AnthropometryError(f"mesh must be one of {MESH_MODES}", "Use --mesh auto|sam3d|none.")


def _scale_relaxed_frontal(
    a_rel: av.ViewAnalysis,
    body: amesh.BodyMesh | None,
    frontal: av.ViewAnalysis,
    height_cm: float,
) -> geo.RowScale | None:
    if body is not None:
        rows, heights = [], []
        for name in (
            "left_ear",
            "right_ear",
            "left_shoulder",
            "right_shoulder",
            "left_hip",
            "right_hip",
            "left_knee",
            "right_knee",
            "left_ankle",
            "right_ankle",
        ):
            kp = a_rel.keypoints[geo.COCO[name]]
            mhr_y = float(body.standing_kps_cm[geo.MHR[name], 1])
            if np.isfinite(kp[0]) and kp[2] >= av.KP_CONF and mhr_y != 0.0:
                rows.append(float(kp[1]))
                heights.append(mhr_y)
        sc = geo.fit_row_scale(np.array(rows), np.array(heights), source="mesh_keypoint_fit")
        if sc is not None:
            return sc
    fb, fp = a_rel.check("full_body_visible"), a_rel.check("feet_planted")
    if fb and fb.status == "pass" and fp and fp.status == "pass":
        return silhouette_scale(a_rel, height_cm)
    return transfer_scale(a_rel, frontal) or silhouette_scale(a_rel, height_cm)


def run_pipeline(
    cfg: PipelineConfig,
    progress: ProgressFn | None = None,
    *,
    models: av.PerceptionModels | None = None,
    estimator: Any | None = None,
) -> PipelineResult:
    """Run every step and write the report. ``models``/``estimator`` can be injected (tests)."""
    validate_config(cfg)
    step = _Progress(progress)
    warnings: list[str] = []
    out_dir = make_output_dir(cfg)

    # 1. Models --------------------------------------------------------------
    step(1, cfg.depth_model)
    if models is None:
        try:
            models = av.load_models(
                cfg.depth_model, cfg.seg_model, cfg.pose_model, device=cfg.device
            )
        except Exception as exc:  # noqa: BLE001 - re-raised with an action
            raise AnthropometryError(
                f"Could not load the YOLO26 models: {exc}",
                "Check the model names, the network (first download) or vaila/models/.",
            ) from exc
    depth_cal: dict[str, Any] = {"mode": "none", "scale": 1.0}
    if cfg.depth_calib_yaml:
        depth_cal = av.calibrate_depth_model(
            models.depth,
            cfg.depth_calib_yaml,
            imgsz=cfg.imgsz,
            save_to=out_dir / "depth_calibrated.pt",
        )
        depth_cal["scale"] = 1.0

    # 2-3. Segmentation, pose, depth ----------------------------------------
    images: dict[str, np.ndarray] = {}
    analyses: dict[str, av.ViewAnalysis] = {}
    for view in av.VIEW_NAMES:
        if view not in cfg.inputs:
            continue
        step(2, view)
        images[view] = av.read_image(cfg.inputs[view])
        analyses[view] = av.analyze_view(
            images[view],
            view,
            models,
            path=cfg.inputs[view],
            imgsz=cfg.imgsz,
            mask_refine=cfg.mask_refine,
        )
    frontal_relaxed_img: np.ndarray | None = None
    frontal_relaxed_analysis: av.ViewAnalysis | None = None
    if cfg.frontal_relaxed is not None:
        step(2, "frontal_relaxed")
        frontal_relaxed_img = av.read_image(cfg.frontal_relaxed)
        frontal_relaxed_analysis = av.analyze_view(
            frontal_relaxed_img,
            "frontal",
            models,
            path=cfg.frontal_relaxed,
            imgsz=cfg.imgsz,
            mask_refine=cfg.mask_refine,
        )
    step(3, "person depth statistics")
    if cfg.subject_distance_m:
        z = analyses["frontal"].depth_stats.get("median_m")
        if z:
            k = float(cfg.subject_distance_m) / float(z)
            for a in analyses.values():
                if a.depth is not None:
                    a.depth = a.depth * k
                if a.depth_person is not None:
                    a.depth_person = a.depth_person * k
                a.depth_stats = {
                    key: (val * k if key.endswith("_m") else val)
                    for key, val in a.depth_stats.items()
                }
            depth_cal = {
                "mode": "subject_distance",
                "distance_m": cfg.subject_distance_m,
                "scale": k,
            }
    h0, w0 = analyses["frontal"].image_shape
    focal_px, focal_source = resolve_focal(cfg, w0, h0)

    # 4. Quality control -----------------------------------------------------
    step(4)
    frontal = analyses["frontal"]
    shoulder_px = None
    if _kp_ok(frontal.keypoints, "left_shoulder") and _kp_ok(frontal.keypoints, "right_shoulder"):
        shoulder_px = abs(
            _kp_xy(frontal.keypoints, "left_shoulder")[0]
            - _kp_xy(frontal.keypoints, "right_shoulder")[0]
        )
    for view, a in analyses.items():
        if view in ("frontal", "posterior"):
            a.yaw_deg, a.yaw_source = av.yaw_from_depth(a, focal_px), "yolo26_depth"
        else:
            a.yaw_deg, a.yaw_source = av.yaw_from_side_keypoints(a, shoulder_px), "shoulder_overlap"
        a.set_check(av.yaw_check(a.yaw_deg, a.yaw_source))
        a.set_check(
            av.depth_consistency_check(av.depth_stature_cm(a, focal_px), cfg.subject.height_cm)
        )
    if frontal.status == "fail" and not cfg.force:
        failed = [c for c in frontal.checks if c.status == "fail"]
        raise AnthropometryError(
            "The frontal photo failed the quality control: "
            + " | ".join(c.message_en or c.id for c in failed),
            "Take the frontal photo again following the capture protocol, or run with --force.",
        )

    # 5. Mesh ----------------------------------------------------------------
    usable = {v: a for v, a in analyses.items() if v == "frontal" or a.status != "fail"}
    for v in analyses:
        if v not in usable:
            warnings.append(f"{v} photo skipped: failed the quality control.")
    if not any(v.startswith("lateral") for v in usable):
        warnings.append("No usable lateral photo: body depths come from the mesh or priors only.")
    body: amesh.BodyMesh | None = None
    fits: list[amesh.ViewMeshFit] = []
    fused: amesh.FusedParams | None = None
    mesh_values: dict[str, geo.MeshSection] = {}
    mesh_levels: dict[str, float] = {}
    geometry: dict[str, Any] | None = None
    spread: dict[str, list[float]] = {}
    refine_info: dict[str, Any] | None = None
    skin: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    uv: tuple[np.ndarray, np.ndarray] | None = None
    texture: np.ndarray | None = None
    texture_coverage: float | None = None
    vertex_rgb: np.ndarray | None = None
    mesh_status = "disabled"
    if cfg.mesh != "none":
        ok, msg = (True, "injected") if estimator is not None else amesh.mesh_backend_available()
        if not ok:
            if cfg.mesh == "sam3d":
                raise AnthropometryError(
                    msg, "Run `bash bin/setup_fifa_sam3d.sh` or use --mesh none."
                )
            warnings.append(
                "3D mesh unavailable; silhouette-only measurements. " + msg.splitlines()[0]
            )
            mesh_status = "unavailable"
        else:
            step(5, "SAM 3D Body")
            est = estimator if estimator is not None else amesh.load_estimator(cfg.device)
            for view, a in usable.items():
                step(5, f"fit {view}")
                fits.append(amesh.fit_view(est, images[view], a.mask, view, focal_px=cfg.focal_px))
            amesh.select_views(fits)
            for fit in fits:
                a = analyses[fit.view]
                a.yaw_deg, a.yaw_source = fit.yaw_error_deg, "sam3d_body"
                a.set_check(av.yaw_check(fit.yaw_error_deg, "sam3d_body"))
                status = (
                    "pass"
                    if (fit.iou or 0) >= amesh.IOU_WARN
                    else "warn"
                    if (fit.iou or 0) >= amesh.IOU_MIN
                    else "fail"
                )
                a.set_check(
                    av.QualityCheck(
                        "mesh_fit_iou",
                        status,
                        fit.iou,
                        ""
                        if status == "pass"
                        else f"Malha 3D e silhueta concordam pouco (IoU {fit.iou:.2f}).",
                        ""
                        if status == "pass"
                        else f"3D mesh and silhouette agree poorly (IoU {fit.iou:.2f}).",
                    )
                )
            try:
                fused = amesh.fuse_fits(fits)
            except RuntimeError as exc:
                if cfg.mesh == "sam3d":
                    raise AnthropometryError(
                        str(exc), "Check the photos (pose, clothing, framing)."
                    ) from exc
                warnings.append(f"3D mesh discarded: {exc}")
                fused = None
            if fused is not None and cfg.refine_shape:
                step(5, "fit to the silhouettes")
                try:
                    targets = [
                        amesh.silhouette_target(
                            f, analyses[f.view].mask, analyses[f.view].keypoints
                        )
                        for f in fits
                        if f.used
                    ]
                    fused, refine_info = amesh.refine_to_silhouettes(est, targets, fused)
                    if not refine_info.get("accepted"):
                        warnings.append(
                            "Fit to the silhouettes not used: "
                            + str(refine_info.get("reason", "no improvement"))
                            + "."
                        )
                except Exception as exc:  # noqa: BLE001 - optional step, reported
                    refine_info = {"accepted": False, "reason": f"{type(exc).__name__}: {exc}"}
                    warnings.append(f"Silhouette refinement skipped ({refine_info['reason']}).")
            if fused is not None:
                step(5, "fused body")
                body = amesh.build_body_mesh(est, fused, fits, cfg.subject.height_cm)
                per_view = amesh.per_view_bodies(est, fits, cfg.subject.height_cm)
                mesh_values, mesh_levels = geo.measure_mesh(
                    body.neutral_vertices_cm,
                    body.faces,
                    body.neutral_kps_cm,
                    standing_vertices_cm=body.standing_vertices_cm,
                    standing_kps_cm=body.standing_kps_cm,
                )
                geometry = geo.measurement_geometry(
                    mesh_values,
                    body.neutral_kps_cm,
                    standing_vertices_cm=body.standing_vertices_cm,
                    standing_kps_cm=body.standing_kps_cm,
                )
                for nv, nk, sv, sk in per_view.values():
                    vals, _lv = geo.measure_mesh(
                        nv, body.faces, nk, standing_vertices_cm=sv, standing_kps_cm=sk
                    )
                    for mid, sec in vals.items():
                        spread.setdefault(mid, []).append(sec.value_cm)
                mesh_status = "ok"
            if body is not None:
                step(5, "colours from the photos")
                skin = amesh.skinning(est)
                uv = amesh.uv_layout(est)
                seen_fits = [f for f in fits if f.used]
                masks = {v: a.mask for v, a in analyses.items()}
                try:
                    vertex_rgb, _seen = amesh.vertex_colors(seen_fits, images, masks, body.faces)
                    if uv is not None:
                        texture, texture_coverage = amesh.bake_texture(
                            seen_fits, images, masks, body.faces, uv[0], uv[1]
                        )
                except Exception as exc:  # noqa: BLE001 - cosmetic, reported
                    warnings.append(f"Photo texture not made ({type(exc).__name__}: {exc}).")
            (out_dir / "mesh").mkdir(exist_ok=True)
            for fit in fits:
                cv2.imwrite(
                    str(out_dir / "mesh" / f"{fit.view}_fit_overlay.jpg"),
                    amesh.fit_overlay(images[fit.view], fit, est.faces, analyses[fit.view].mask),
                )
            if estimator is None:
                del est
                amesh.release_gpu()

    # 6. Measurements --------------------------------------------------------
    step(6)
    for view, a in usable.items():
        if body is not None and view in body.posed_kps_cm:
            a.scale = keypoint_scale(a, body.posed_kps_cm[view])
    if frontal.scale is None:
        frontal.scale = silhouette_scale(frontal, cfg.subject.height_cm)
        frontal.flags.append("hair_shoes_in_scale")
        warnings.append(
            "No 3D mesh: the pixel scale comes from the silhouette height, which includes hair "
            "and shoes, so widths and girths are slightly underestimated."
        )
        fb_frontal = frontal.check("full_body_visible")
        if fb_frontal is not None and fb_frontal.status != "pass":
            frontal.flags.append("scale_from_touching_silhouette")
            warnings.append(
                "Frontal scale taken from a silhouette that touches the image border; stature "
                "in pixels may be short by a few millimetres to centimetres."
            )
    for a in usable.values():
        if a.scale is not None:
            continue
        fb, fp = a.check("full_body_visible"), a.check("feet_planted")
        if fb and fb.status == "pass" and fp and fp.status == "pass":
            a.scale = silhouette_scale(a, cfg.subject.height_cm)
        else:
            a.scale = transfer_scale(a, frontal)
    if frontal_relaxed_analysis is not None:
        frontal_relaxed_analysis.scale = _scale_relaxed_frontal(
            frontal_relaxed_analysis, body, frontal, cfg.subject.height_cm
        )
    measurements, sm = assemble_measurements(
        usable,
        body,
        mesh_values,
        mesh_levels,
        spread,
        cfg.subject.height_cm,
        refine_accepted=bool(refine_info and refine_info.get("accepted")),
    )
    subject: SubjectBody | None = None
    if body is not None:
        subject = build_subject_body(body, mesh_values, measurements, skin)
        # One body volume in the whole report: the mannequin stretched to the girths
        # (the one shown and cut into regions), the plain mesh kept as a source.
        vm = next((m for m in measurements if m.id == "body_volume"), None)
        if vm is not None:
            v_subject = geo.mesh_volume(subject.neutral, body.faces) / 1000.0
            vm.sources = {"mesh": vm.value, "mannequin": v_subject}
            vm.uncertainty = math.hypot(vm.uncertainty, v_subject - vm.value)
            vm.value = v_subject
            vm.method = "mesh+profile"
        if geometry is not None:
            geo.deform_geometry(geometry, subject.deformation)
            geometry["vertex_parts"] = [int(v) for v in subject.labels]
            geometry["parts"] = list(br.PARTS)

    # Stature estimates and scale errors.
    statures: dict[str, float | None] = {"input": cfg.subject.height_cm}
    statures["mesh_native"] = body.native_stature_cm if body is not None else None
    depth_vals = [av.depth_stature_cm(a, focal_px) for a in usable.values()]
    depth_vals = [v for v in depth_vals if v is not None]
    statures["depth_metric"] = float(np.median(depth_vals)) if depth_vals else None
    statures["silhouette_hair_shoes"] = None
    if (
        body is not None
        and frontal.scale is not None
        and frontal.scale.source == "mesh_keypoint_fit"
    ):
        top, bottom = geo.mask_vertical_extent(frontal.mask) or (0, 0)
        statures["silhouette_hair_shoes"] = (bottom - top) / frontal.scale.px_per_cm
    statures["reference_object"] = None
    ref_err = None
    if cfg.scale_reference is not None:
        view, x1, y1, x2, y2, cm = cfg.scale_reference
        a = usable.get(view)
        if a is not None and a.scale is not None:
            s_ref = math.hypot(x2 - x1, y2 - y1) / cm
            ref_err = (a.scale.px_per_cm / s_ref - 1.0) * 100.0
            statures["reference_object"] = cfg.subject.height_cm * a.scale.px_per_cm / s_ref
    scale_error = {
        k: (None if v is None else (v - cfg.subject.height_cm) / cfg.subject.height_cm * 100.0)
        for k, v in statures.items()
        if k != "input"
    }
    if ref_err is not None:
        scale_error["reference_object"] = ref_err

    # 7. Body composition ---------------------------------------------------
    step(7)
    by_id = {m.id: m for m in measurements}
    bc_inputs: dict[str, bc.MeasureInput] = {}
    for mid in (
        "neck_circ",
        "waist_circ_narrowest",
        "waist_circ_who",
        "waist_circ_iliac",
        "hip_circ",
    ):
        if mid in by_id:
            m = by_id[mid]
            bc_inputs[mid] = bc.MeasureInput(m.value, m.uncertainty, m.confidence)
    if "body_volume" in by_id:
        m = by_id["body_volume"]
        bc_inputs["body_volume_l"] = bc.MeasureInput(m.value, m.uncertainty, m.confidence)
    overall = _overall_status(usable)
    composition = bc.estimate_composition(
        cfg.subject, bc_inputs, include_volume=cfg.include_volume, qc_passed=overall != "fail"
    )
    warnings += composition.warnings
    reference = load_reference(cfg.reference) if cfg.reference else None
    ref_comp = reference_composition(reference, cfg.subject) if reference else None
    ens = composition.to_dict()["ensemble"]
    anchor: dict[str, Any] | None = None
    if ref_comp is not None and cfg.anchor_reference:
        anchor = {
            "source": "reference",
            "method": ref_comp["method"],
            "date": ref_comp["date"],
            "body_fat_pct": ref_comp["body_fat_pct"],
            "body_fat_sd_pct": ref_comp["body_fat_sd_pct"],
            "fat_mass_kg": ref_comp["body_fat_pct"] * cfg.subject.mass_kg / 100.0,
            "photo_estimate_pct": composition.body_fat_pct,
        }
    elif composition.body_fat_pct is not None:
        anchor = {
            "source": "photo_ensemble",
            "body_fat_pct": float(composition.body_fat_pct),
            "body_fat_sd_pct": float(ens.get("sd_pct") or 0.0),
            "fat_mass_kg": float(ens.get("fat_mass_kg") or 0.0),
        }
    regional: dict[str, Any] | None = None
    if subject is not None and anchor is not None:
        try:
            volumes = br.region_volumes(
                subject.neutral,
                body.faces if body is not None else np.zeros((0, 3), int),
                subject.base_labels,
                body.neutral_kps_cm if body is not None else np.zeros((70, 3)),
                crotch_y=subject.crotch_y,
            )
            regional = br.regional_composition(
                volumes,
                sex=cfg.subject.sex,
                age=cfg.subject.age_years,
                height_cm=cfg.subject.height_cm,
                mass_kg=cfg.subject.mass_kg,
                body_fat_pct=float(anchor["body_fat_pct"]),
                body_fat_sd=float(anchor["body_fat_sd_pct"] or 0.0),
                fat_mass_kg=float(anchor["fat_mass_kg"]),
                air_l=bc.residual_volume_l(cfg.subject) + GUT_GAS_L,
            )
            regional["anchor"] = _round_any(anchor)
            warnings += regional["warnings"]
            if geometry is not None:
                geometry["region_levels"] = volumes["levels"]
        except Exception as exc:  # noqa: BLE001 - optional block, reported
            warnings.append(f"Regional composition not computed ({type(exc).__name__}: {exc}).")

    # 8. Report & Posture Screening -----------------------------------------
    step(8, str(out_dir))
    posture: dict[str, Any] | None = None
    try:
        stand_v = (
            subject.standing
            if subject is not None
            else (body.standing_vertices_cm if body is not None else None)
        )
        posture = apost.analyze_posture(
            usable,
            frontal_relaxed=frontal_relaxed_analysis,
            standing_vertices_cm=stand_v,
            faces=body.faces if body is not None else None,
            standing_kps_cm=body.standing_kps_cm if body is not None else None,
            refine_info=refine_info,
            vertical_references=cfg.vertical_references,
        )
    except Exception as exc:  # noqa: BLE001 - screening block is non-fatal
        warnings.append(f"Postural screening not computed ({type(exc).__name__}: {exc}).")
    validation = (
        validate_against(
            measurements, composition, reference, subject=cfg.subject, ref_comp=ref_comp
        )
        if reference
        else None
    )
    if validation is not None:
        warnings += reference_warnings(validation)
    result = build_result_dict(
        cfg,
        analyses,
        fits,
        fused,
        body,
        measurements,
        composition,
        statures,
        scale_error,
        focal_px,
        focal_source,
        depth_cal,
        mesh_status,
        models.names,
        warnings,
        validation,
        out_dir,
    )
    result["config"]["refine_shape"] = cfg.refine_shape
    result["config"]["anchor_reference"] = cfg.anchor_reference
    if result.get("mesh") is not None:
        result["mesh"]["refinement"] = refine_info
        result["mesh"]["texture"] = (
            None
            if texture is None
            else {
                "size_px": int(texture.shape[0]),
                "photo_coverage": round(texture_coverage or 0, 3),
            }
        )
        if subject is not None:
            result["mesh"]["profile"] = subject.deformation.to_dict()
    result["regional_composition"] = regional
    result["posture"] = posture
    if subject is not None:
        result["outputs"]["subject_obj"] = str(out_dir / "mesh" / "subject_neutral.obj")
    if regional is not None:
        result["outputs"]["regional_csv"] = str(out_dir / "regional_composition.csv")
    if posture is not None:
        result["outputs"]["posture_csv"] = str(out_dir / "posture.csv")
        if frontal_relaxed_img is not None or "frontal" in images:
            result["outputs"]["overlay_posture_frontal"] = str(
                out_dir / "overlay_posture_frontal.png"
            )
        if any(v in images for v in ("lateral_left", "lateral_right")):
            result["outputs"]["overlay_posture_lateral"] = str(
                out_dir / "overlay_posture_lateral.png"
            )
    write_outputs(
        out_dir,
        cfg,
        result,
        analyses,
        images,
        sm,
        body,
        measurements,
        composition,
        validation,
        focal_px,
        geometry=geometry,
        subject=subject,
        texture=texture,
        uv=uv,
        vertex_rgb=vertex_rgb,
        regional=regional,
        posture=posture,
        frontal_relaxed_img=frontal_relaxed_img,
        frontal_relaxed_analysis=frontal_relaxed_analysis,
    )
    return PipelineResult(out_dir, result, measurements, composition, analyses, warnings)


def _overall_status(analyses: dict[str, av.ViewAnalysis]) -> str:
    states = {a.status for a in analyses.values()}
    return "fail" if "fail" in states else "warn" if "warn" in states else "pass"


def validate_against(
    measurements: list[Measurement],
    composition: bc.CompositionResult,
    reference: dict[str, Any],
    *,
    subject: bc.SubjectInfo | None = None,
    ref_comp: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Estimates vs the reference file: tape measures, subject data, composition, volume."""
    by_id = {m.id: m for m in measurements}
    rows = []
    for mid, ref in reference.get("tape_cm", {}).items():
        m = by_id.get(mid)
        if m is None:
            rows.append(
                {
                    "id": mid,
                    "estimated": None,
                    "reference": ref,
                    "error": None,
                    "error_pct": None,
                    "within_uncertainty": None,
                }
            )
            continue
        err = m.value - ref
        rows.append(
            {
                "id": mid,
                "estimated": round(m.value, 2),
                "reference": ref,
                "error": round(err, 2),
                "error_pct": round(100.0 * err / ref, 2) if ref else None,
                "within_uncertainty": bool(abs(err) <= 1.96 * m.uncertainty),
                "confidence": m.confidence,
            }
        )
    errs = [abs(float(r["error"])) for r in rows if r["error"] is not None]
    out: dict[str, Any] = {
        "n": len(errs),
        "mae_cm": round(float(np.mean(errs)), 2) if errs else None,
        "rows": rows,
    }
    comp_ref = reference.get("composition", {})
    if comp_ref.get("body_fat_pct") not in (None, "") and composition.body_fat_pct is not None:
        ref_bf = float(comp_ref["body_fat_pct"])
        out["body_fat"] = {
            "estimated_pct": round(composition.body_fat_pct, 2),
            "reference_pct": ref_bf,
            "reference_method": comp_ref.get("method", ""),
            "error_pct_points": round(composition.body_fat_pct - ref_bf, 2),
        }
    out["file"] = reference.get("file")
    if subject is None:
        return out
    out["subject_checks"] = subject_consistency(subject, reference)
    if ref_comp is None:
        ref_comp = reference_composition(reference, subject)
    if ref_comp is None:
        return out
    out["reference_composition"] = ref_comp
    comp = composition.to_dict()
    ens, idx = comp["ensemble"], comp["indices"]
    h2 = (subject.height_cm / 100.0) ** 2
    fm_est = ens.get("fat_mass_kg")
    ffm_est = ens.get("fat_free_mass_kg")
    pairs = (
        ("bmi", "kg/m2", idx.get("bmi"), ref_comp["reported_bmi"] or ref_comp["bmi"]),
        ("body_fat_pct", "%", ens.get("body_fat_pct"), ref_comp["body_fat_pct"]),
        ("fat_mass_kg", "kg", fm_est, ref_comp["fat_mass_kg"]),
        ("fat_free_mass_kg", "kg", ffm_est, ref_comp["fat_free_mass_kg"]),
        ("fmi", "kg/m2", None if fm_est is None else fm_est / h2, ref_comp["fmi"]),
        (
            "ffmi",
            "kg/m2",
            None if ffm_est is None else ffm_est / h2,
            ref_comp["reported_ffmi"] or ref_comp["ffmi"],
        ),
    )
    out["composition_rows"] = [
        {
            "id": cid,
            "unit": unit,
            "estimated": None if est is None else round(float(est), 2),
            "reference": None if ref is None else round(float(ref), 2),
            "error": None if est is None or ref is None else round(float(est) - float(ref), 2),
        }
        for cid, unit, est, ref in pairs
    ]
    ci = ens.get("ci95_pct")
    out["reference_in_ci95"] = None if not ci else bool(ci[0] <= ref_comp["body_fat_pct"] <= ci[1])
    rows_eq = []
    for est in comp["estimates"]:
        if est.get("body_fat_pct") is None:
            continue
        rows_eq.append(
            {
                "equation": est["equation"],
                "estimated_pct": est["body_fat_pct"],
                "error_pct_points": round(est["body_fat_pct"] - ref_comp["body_fat_pct"], 2),
                "in_ensemble": bool(est.get("in_ensemble")),
                "valid": bool(est.get("valid")),
                "implied": implied_girth(
                    subject,
                    est["equation"],
                    {k: float(v) for k, v in (est.get("inputs") or {}).items()},
                    ref_comp["body_fat_pct"],
                ),
            }
        )
    out["equations"] = rows_eq
    vm = by_id.get("body_volume")
    if vm is not None:
        expected = expected_body_volume_l(subject, ref_comp["body_fat_pct"])
        air = bc.residual_volume_l(subject) + GUT_GAS_L
        tissue = vm.value - air
        implied_density = subject.mass_kg / tissue if tissue > 0 else None
        out["volume"] = {
            "mesh_l": round(vm.value, 2),
            "expected_l": round(expected, 2),
            "air_l": round(air, 2),
            "excess_pct": round(100.0 * (vm.value / expected - 1.0), 1),
            "implied_density_kg_l": None if implied_density is None else round(implied_density, 4),
            "implied_body_fat_pct": None
            if implied_density is None
            else round(495.0 / implied_density - 450.0, 1),
        }
    return out


def reference_warnings(validation: dict[str, Any]) -> list[str]:
    """Inconsistencies between the run and the reference file, as warnings."""
    out: list[str] = []
    for c in validation.get("subject_checks", []):
        if c["status"] == "warn":
            out.append(
                f"Subject {c['id']} entered {c['entered']} differs from the reference file "
                f"({c['reference']}); check the data entered (the reference was measured)."
            )
    ref = validation.get("reference_composition") or {}
    for c in ref.get("checks", []):
        if c["status"] == "warn":
            out.append(
                f"Reference file: {c['id']} is {c['given']} {c['unit']} but the other values "
                f"give {c['computed']} {c['unit']}; check the reference report."
            )
    vol = validation.get("volume")
    if vol and vol["excess_pct"] / 100.0 > VOLUME_EXCESS_WARN:
        out.append(
            f"The 3D body is {vol['excess_pct']:+.0f} % larger than the {vol['expected_l']:.1f} L "
            f"that the weighed mass at the reference {ref.get('body_fat_pct', 0):.1f} % fat "
            "implies: loose clothing or hair enlarge the mesh and the girths, so the girth "
            "equations overestimate body fat. Tape measures or tight clothing fix this."
        )
    if validation.get("reference_in_ci95") is False:
        bf = validation.get("body_fat") or {}
        out.append(
            f"The reference body fat ({bf.get('reference_pct')} %, {bf.get('reference_method')}) "
            f"is outside the 95 % interval of the photo estimate ({bf.get('estimated_pct')} %)."
        )
    return out


def build_result_dict(
    cfg: PipelineConfig,
    analyses: dict[str, av.ViewAnalysis],
    fits: list[amesh.ViewMeshFit],
    fused: amesh.FusedParams | None,
    body: amesh.BodyMesh | None,
    measurements: list[Measurement],
    composition: bc.CompositionResult,
    statures: dict[str, float | None],
    scale_error: dict[str, float | None],
    focal_px: float,
    focal_source: str,
    depth_cal: dict[str, Any],
    mesh_status: str,
    model_paths: dict[str, str],
    warnings: list[str],
    validation: dict[str, Any] | None,
    out_dir: Path,
) -> dict[str, Any]:
    comp = composition.to_dict()
    views = {}
    for v, a in analyses.items():
        d = a.to_dict()
        fit = next((f for f in fits if f.view == v), None)
        d["mesh_fit"] = None if fit is None else fit.to_dict()
        views[v] = d
    return {
        "schema": SCHEMA,
        "vaila_version": VAILA_VERSION,
        "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "subject": cfg.subject.to_dict(),
        "inputs": {k: str(v) for k, v in cfg.inputs.items()},
        "config": {
            "depth_model": cfg.depth_model,
            "seg_model": cfg.seg_model,
            "pose_model": cfg.pose_model,
            "model_files": model_paths,
            "imgsz": cfg.imgsz,
            "device": cfg.device,
            "mesh": cfg.mesh,
            "mesh_backend": "sam3d_mhr" if body is not None else "none",
            "mesh_status": mesh_status,
            "mask_refine": cfg.mask_refine,
            "focal_px": round(focal_px, 2),
            "focal_source": focal_source,
            "depth_calibration": _round_any(depth_cal),
        },
        "quality": {"overall": _overall_status(analyses), "views": views},
        "scale": {
            "px_per_cm": {
                v: None if a.scale is None else round(a.scale.px_per_cm, 4)
                for v, a in analyses.items()
            },
            "scale_source": {
                v: None if a.scale is None else a.scale.source for v, a in analyses.items()
            },
            "mesh_scale_factor": None if body is None else round(body.scale_factor, 5),
            "standing_pose_view": None if body is None else body.standing_view,
            "stature_estimates_cm": {
                k: None if v is None else round(v, 2) for k, v in statures.items()
            },
            "scale_error_pct": {
                k: None if v is None else round(v, 2) for k, v in scale_error.items()
            },
        },
        "mesh": None
        if fused is None
        else {"fusion": fused.to_dict(), "levels_trunk_t": dict(geo.TRUNK_LEVELS)},
        "measurements": [m.to_dict() for m in measurements],
        "indices": comp["indices"],
        "body_composition": {
            "equations_version": comp["equations_version"],
            "estimates": comp["estimates"],
            "ensemble": comp["ensemble"],
            "equations": bc.equations_table(),
        },
        "validation": validation,
        "warnings": list(dict.fromkeys(warnings)),
        "outputs": {
            "json": str(out_dir / "anthropometry_result.json"),
            "measurements_csv": str(out_dir / "measurements.csv"),
            "body_composition_csv": str(out_dir / "body_composition.csv"),
            "quality_csv": str(out_dir / "quality_report.csv"),
            "summary_png": str(out_dir / "summary.png"),
            "report_pt": str(out_dir / arep.REPORT_NAMES["pt"]),
            "report_en": str(out_dir / arep.REPORT_NAMES["en"]),
            "body_3d_html": str(out_dir / arep.VIEWER_NAME) if body is not None else None,
            "body_3d_views_png": str(out_dir / arep.VIEWS_PNG_NAME) if body is not None else None,
            "mesh_obj": str(out_dir / "mesh" / "fused_neutral.obj") if body is not None else None,
            "validation_csv": str(out_dir / "validation.csv")
            if validation and validation.get("rows")
            else None,
            "reference_csv": str(out_dir / "reference_comparison.csv")
            if validation and validation.get("reference_composition")
            else None,
        },
    }


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------


def write_outputs(
    out_dir: Path,
    cfg: PipelineConfig,
    result: dict[str, Any],
    analyses: dict[str, av.ViewAnalysis],
    images: dict[str, np.ndarray],
    sm: SilhouetteMeasurer,
    body: amesh.BodyMesh | None,
    measurements: list[Measurement],
    composition: bc.CompositionResult,
    validation: dict[str, Any] | None,
    focal_px: float,
    *,
    geometry: dict[str, Any] | None = None,
    subject: SubjectBody | None = None,
    texture: np.ndarray | None = None,
    uv: tuple[np.ndarray, np.ndarray] | None = None,
    vertex_rgb: np.ndarray | None = None,
    regional: dict[str, Any] | None = None,
    posture: dict[str, Any] | None = None,
    frontal_relaxed_img: np.ndarray | None = None,
    frontal_relaxed_analysis: av.ViewAnalysis | None = None,
) -> None:
    import toml

    (out_dir / "anthropometry_result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with open(out_dir / "measurements.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "id",
                "kind",
                "label_en",
                "label_pt",
                "value",
                "unit",
                "uncertainty",
                "confidence",
                "method",
                "mesh_value",
                "silhouette_value",
                "flags",
            ]
        )
        for m in measurements:
            d = m.to_dict()
            src = d["sources"]
            sil = src.get("silhouette_corrected_cm", src.get("silhouette_cm"))
            w.writerow(
                [
                    d["id"],
                    d["kind"],
                    d["label_en"],
                    d["label_pt"],
                    d["value"],
                    d["unit"],
                    d["uncertainty"],
                    d["confidence"],
                    d["method"],
                    src.get("mesh_cm", src.get("mesh")),
                    sil,
                    ";".join(d["flags"]),
                ]
            )
    comp = composition.to_dict()
    with open(out_dir / "body_composition.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "equation",
                "body_fat_pct",
                "see_pct",
                "sd_measure_pct",
                "sd_total_pct",
                "valid",
                "in_ensemble",
                "reason",
            ]
        )
        for e in comp["estimates"]:
            w.writerow(
                [
                    e["equation"],
                    e["body_fat_pct"],
                    e["see_pct"],
                    e["sd_measure_pct"],
                    e["sd_total_pct"],
                    e["valid"],
                    e["in_ensemble"],
                    e["reason"] or "",
                ]
            )
        ens = comp["ensemble"]
        w.writerow([])
        w.writerow(
            [
                "ensemble",
                ens["body_fat_pct"],
                "",
                "",
                ens["sd_pct"],
                "",
                "",
                f"confidence={ens['confidence']}; fallback={ens['fallback']}",
            ]
        )
        w.writerow(
            [
                "fat_mass_kg",
                ens["fat_mass_kg"],
                "",
                "",
                "",
                "",
                "",
                f"ci95={ens['ci95_fat_mass_kg']}",
            ]
        )
        w.writerow(["fat_free_mass_kg", ens["fat_free_mass_kg"]])
        for k, v in comp["indices"].items():
            w.writerow([k, v])
    with open(out_dir / "quality_report.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["view", "check", "status", "value", "message_en", "message_pt"])
        for v, a in analyses.items():
            for c in a.checks:
                d = c.to_dict()
                w.writerow([v, d["id"], d["status"], d["value"], d["message_en"], d["message_pt"]])
    if validation and validation.get("rows"):
        with open(out_dir / "validation.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(
                [
                    "id",
                    "estimated",
                    "reference",
                    "error",
                    "error_pct",
                    "within_uncertainty",
                    "confidence",
                ]
            )
            for r in validation["rows"]:
                w.writerow(
                    [
                        r["id"],
                        r["estimated"],
                        r["reference"],
                        r["error"],
                        r["error_pct"],
                        r["within_uncertainty"],
                        r.get("confidence", ""),
                    ]
                )
            w.writerow(["MAE", validation["mae_cm"], "", "", "", "", ""])
    if validation and validation.get("reference_composition"):
        rc_ = validation["reference_composition"]
        with open(out_dir / "reference_comparison.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["group", "id", "estimated", "reference", "error", "unit", "note"])
            note = f"{rc_['method']} {rc_['date']}".strip()
            for r in validation.get("subject_checks", []):
                w.writerow(
                    [
                        "subject",
                        r["id"],
                        r["entered"],
                        r["reference"],
                        r["difference"],
                        "",
                        r["status"],
                    ]
                )
            for r in validation.get("composition_rows", []):
                w.writerow(
                    [
                        "composition",
                        r["id"],
                        r["estimated"],
                        r["reference"],
                        r["error"],
                        r["unit"],
                        note,
                    ]
                )
            for r in validation.get("equations", []):
                imp = r.get("implied") or {}
                w.writerow(
                    [
                        "equation",
                        r["equation"],
                        r["estimated_pct"],
                        rc_["body_fat_pct"],
                        r["error_pct_points"],
                        "%",
                        f"{imp['id']} {imp['measured_cm']} cm; {imp['implied_cm']} cm would match"
                        if imp
                        else "",
                    ]
                )
            vol = validation.get("volume")
            if vol:
                w.writerow(
                    [
                        "volume",
                        "body_volume",
                        vol["mesh_l"],
                        vol["expected_l"],
                        round(vol["mesh_l"] - vol["expected_l"], 2),
                        "L",
                        f"{vol['excess_pct']:+.1f} %",
                    ]
                )
            for c in rc_.get("checks", []):
                w.writerow(
                    [
                        "reference_check",
                        c["id"],
                        c["computed"],
                        c["given"],
                        c["difference"],
                        c["unit"],
                        c["status"],
                    ]
                )
            if rc_.get("visceral_fat_level") is not None:
                w.writerow(
                    [
                        "bia_extra",
                        "visceral_fat_level",
                        "",
                        rc_["visceral_fat_level"],
                        "",
                        "level",
                        note,
                    ]
                )
            if rc_.get("skeletal_muscle_pct") is not None:
                sm_kg = rc_.get("skeletal_muscle_mass_kg")
                w.writerow(
                    [
                        "bia_extra",
                        "skeletal_muscle_pct",
                        "",
                        rc_["skeletal_muscle_pct"],
                        "",
                        "%",
                        f"{sm_kg} kg SMM" if sm_kg is not None else note,
                    ]
                )

    views_dir = out_dir / "views"
    for v, a in analyses.items():
        img = images[v]
        cv2.imwrite(
            str(views_dir / f"{v}_overlay.jpg"),
            av.draw_overlay(img, a, sm.overlay_levels.get(v, [])),
        )
        cv2.imwrite(str(views_dir / f"{v}_mask.png"), a.mask.astype(np.uint8) * 255)
        if a.depth is not None:
            cv2.imwrite(str(views_dir / f"{v}_depth.png"), av.colorize_depth(a.depth))
        if cfg.save_point_clouds and a.depth_person is not None:
            pts, rgb = av.person_point_cloud(a, img, focal_px)
            if len(pts):
                av.yd.write_ply(views_dir / f"{v}_points.ply", pts, rgb)
    if body is not None:
        mesh_dir = out_dir / "mesh"
        mesh_dir.mkdir(exist_ok=True)
        amesh.write_obj(mesh_dir / "fused_neutral.obj", body.neutral_vertices_cm, body.faces)
        amesh.write_obj(mesh_dir / "fused_standing.obj", body.standing_vertices_cm, body.faces)
        (mesh_dir / "mhr_params.json").write_text(
            json.dumps(result.get("mesh"), indent=2), encoding="utf-8"
        )
        if geometry is not None:
            (mesh_dir / "measurement_geometry.json").write_text(
                json.dumps(geometry, indent=1), encoding="utf-8"
            )
        if subject is not None:
            if texture is not None and uv is not None:
                cv2.imwrite(
                    str(mesh_dir / "subject_texture.jpg"),
                    texture[:, :, ::-1],
                    [int(cv2.IMWRITE_JPEG_QUALITY), 88],
                )
                for name, verts in (("neutral", subject.neutral), ("standing", subject.standing)):
                    amesh.write_textured_obj(
                        mesh_dir / f"subject_{name}.obj",
                        verts,
                        body.faces,
                        uv[0],
                        uv[1],
                        "subject_texture.jpg",
                    )
            else:
                for name, verts in (("neutral", subject.neutral), ("standing", subject.standing)):
                    amesh.write_obj(mesh_dir / f"subject_{name}.obj", verts, body.faces, vertex_rgb)
    if regional is not None:
        with open(out_dir / "regional_composition.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(
                [
                    "region",
                    "volume_l",
                    "fat_g",
                    "lean_plus_bone_g",
                    "total_g",
                    "fat_pct",
                    "fat_pct_sd",
                ]
            )
            w.writerows(br.regions_table_rows(regional))
            w.writerow([])
            for key, value in regional["indices"].items():
                w.writerow([key, value, "NHANES percentile", regional["percentiles"].get(key)])
            w.writerow(["model", regional["model_version"], regional["reference"]])
            anchor = regional.get("anchor") or {}
            if anchor:
                w.writerow(
                    [
                        "anchor",
                        anchor.get("source"),
                        f"{anchor.get('body_fat_pct')} % fat",
                        " ".join(str(anchor.get(k) or "") for k in ("method", "date")).strip(),
                    ]
                )
    (out_dir / "run_config.toml").write_text(
        "# Exact configuration of this run (repeat with --config run_config.toml)\n"
        + toml.dumps(cfg.to_toml_dict()),
        encoding="utf-8",
    )
    if posture is not None:
        with contextlib.suppress(Exception):
            apost.write_posture_csv(out_dir / "posture.csv", posture)
        vref_map = {vr[0]: vr for vr in cfg.vertical_references}
        use_relaxed = (
            frontal_relaxed_analysis is not None
            and frontal_relaxed_analysis.status != "fail"
            and frontal_relaxed_img is not None
        )
        pf_img = frontal_relaxed_img if use_relaxed else images.get("frontal")
        pf_ana = frontal_relaxed_analysis if use_relaxed else analyses.get("frontal")
        if pf_img is not None and pf_ana is not None:
            vref_f = vref_map.get("frontal_relaxed" if use_relaxed else "frontal") or (
                vref_map.get("frontal") if not use_relaxed else None
            )
            with contextlib.suppress(Exception):
                cv2.imwrite(
                    str(out_dir / "overlay_posture_frontal.png"),
                    apost.draw_posture_frontal_overlay(
                        pf_img, pf_ana, posture, vertical_ref=vref_f
                    ),
                )
        with contextlib.suppress(Exception):
            lat_ov = apost.draw_posture_lateral_overlay(
                images, analyses, posture, vertical_refs=vref_map
            )
            if lat_ov is not None:
                cv2.imwrite(str(out_dir / "overlay_posture_lateral.png"), lat_ov)
    (out_dir / "README.txt").write_text(_readme(result), encoding="utf-8")
    with contextlib.suppress(Exception):
        write_summary_figure(out_dir / "summary.png", result, analyses, images, sm)
    try:
        arep.build_reports(out_dir)
    except Exception as exc:  # the numbers are already saved; the report is a bonus
        print(f"WARNING: teaching report not written ({type(exc).__name__}: {exc})", flush=True)


def _readme(result: dict[str, Any]) -> str:
    ens = result["body_composition"]["ensemble"]
    lines = [
        "vailá - anthropometry and body composition from photos",
        f"schema {result['schema']}, vailá {result['vaila_version']}, {result['created']}",
        "",
        f"Quality control: {result['quality']['overall']}",
        f"Mesh backend: {result['config']['mesh_backend']} ({result['config']['mesh_status']})",
        f"Body fat (ensemble): {ens['body_fat_pct']} % (95 % CI {ens['ci95_pct']}), confidence {ens['confidence']}",
        "",
        "Files:",
        "  anthropometry_result.json  everything below, machine-readable",
        "  measurements.csv           value +- uncertainty, confidence, method, flags",
        "  body_composition.csv       every equation + ensemble + indices",
        "  quality_report.csv         every quality check of every photo",
        "  views/*_overlay.jpg        silhouette, keypoints and measured levels",
        "  views/*_depth.png|_mask.png|_points.ply   YOLO26 depth, mask, point cloud (camera frame, m)",
        "  relatorio_pt.html          teaching report in Portuguese (open in a browser; prints to PDF)",
        "  report_en.html             teaching report in English",
        "  body_3d.html               interactive 3D mannequin with the tape paths (offline WebGL)",
        "  body_3d_views.png          front / side / back / 3-4 renders of the mannequin",
        "  mesh/fused_neutral.obj     fused MHR body in the neutral pose, centimetres",
        "  mesh/fused_standing.obj    the same body in the frontal photo's pose",
        "  mesh/subject_neutral.obj   YOUR mannequin: fitted to the silhouettes, stretched to the",
        "                             reported girths, textured with the photos (+ .mtl, subject_texture.jpg)",
        "  regional_composition.csv   DEXA-style regions (arms, legs, trunk, head, android, gynoid): MODEL",
        "  posture.csv                photogrammetric postural screening & static 3D CoM-to-BoS proxy",
        "  overlay_posture_*.png      frontal & lateral postural alignment overlays",
        "  mesh/measurement_geometry.json|measurement_loops.obj   where every measure lies on the body",
        "  mesh/*_fit_overlay.jpg     3D fit (green) vs silhouette (red) per photo",
        "  run_config.toml            exact settings; repeat with --config",
        "  validation.csv             (with --reference) error against tape measures",
        "  reference_comparison.csv   (with --reference [composition]) photos vs BIA/DXA:",
        "                             subject data, %fat, masses, every equation, body volume",
        "",
        "Warnings:",
        *[f"  - {w}" for w in result["warnings"]],
        "",
        "Estimates for research and screening, not a clinical diagnosis.",
    ]
    return "\n".join(lines) + "\n"


def write_summary_figure(
    path: Path,
    result: dict[str, Any],
    analyses: dict[str, av.ViewAnalysis],
    images: dict[str, np.ndarray],
    sm: SilhouetteMeasurer,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    views = [v for v in av.VIEW_NAMES if v in analyses]
    fig = plt.figure(figsize=(16, 10))
    grid = fig.add_gridspec(2, max(4, len(views)), height_ratios=[3, 2])
    for i, v in enumerate(views):
        ax = fig.add_subplot(grid[0, i])
        overlay = av.draw_overlay(images[v], analyses[v], sm.overlay_levels.get(v, []))
        ax.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{v} ({analyses[v].status})")
        ax.axis("off")
    ax = fig.add_subplot(grid[1, : max(2, len(views) // 2)])
    ax.axis("off")
    rows = [
        [m["label_en"], f"{m['value']:.1f} ± {m['uncertainty']:.1f} {m['unit']}", m["confidence"]]
        for m in result["measurements"]
        if m["kind"] == "circumference" and not m["id"].endswith("_l")
    ]
    if rows:
        table = ax.table(
            cellText=rows,
            colLabels=["Girth", "Value", "Confidence"],
            colWidths=[0.62, 0.23, 0.15],
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
    ax2 = fig.add_subplot(grid[1, max(2, len(views) // 2) :])
    # Ensemble members, plus the BMI equation as a labelled reference; the
    # experimental volume method only when it was put in the ensemble.
    ests = [
        e
        for e in result["body_composition"]["estimates"]
        if e["valid"] and (e["in_ensemble"] or e["equation"] == bc.FALLBACK_EQUATION)
    ]
    names = [e["equation"].split("_")[0] + ("" if e["in_ensemble"] else " (ref.)") for e in ests]
    vals = [e["body_fat_pct"] for e in ests]
    errs = [1.96 * (e["sd_total_pct"] or 0) for e in ests]
    colors = ["#7a9cc6"] * len(vals)
    ens = result["body_composition"]["ensemble"]
    if ens["body_fat_pct"] is not None:
        names.append("ENSEMBLE")
        vals.append(ens["body_fat_pct"])
        errs.append(1.96 * (ens["sd_pct"] or 0))
        colors.append("#c65f3a")
    if vals:
        ax2.barh(names, vals, xerr=errs, color=colors)
        ax2.set_xlabel("Body fat (%) ± 95 % interval")
    subj = result["subject"]
    fig.suptitle(
        f"vailá anthropometry - {subj['id'] or 'subject'}: {subj['sex']}, {subj['age_years']} y, "
        f"{subj['mass_kg']} kg, {subj['height_cm']} cm - QC {result['quality']['overall']}"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="anthropometry_photos",
        description="Anthropometry and body composition from frontal, lateral and posterior photos "
        "(YOLO26 Depth + segmentation + optional SAM 3D Body mesh). No arguments opens the window.",
    )
    g = p.add_argument_group("photos")
    g.add_argument(
        "--input-dir",
        type=Path,
        help="folder with frontal/lateral_left/lateral_right/posterior images",
    )
    g.add_argument("--frontal", type=Path)
    g.add_argument(
        "--frontal-relaxed",
        type=Path,
        help="optional relaxed-arms frontal photo for postural screening",
    )
    g.add_argument("--lateral-left", type=Path)
    g.add_argument("--lateral-right", type=Path)
    g.add_argument("--posterior", type=Path)
    s = p.add_argument_group("subject")
    s.add_argument("--height-cm", type=float)
    s.add_argument("--mass-kg", type=float)
    s.add_argument("--age", type=float, help="age in years")
    s.add_argument("--sex", choices=bc.SEXES)
    s.add_argument("--subject-id", default="")
    m = p.add_argument_group("models")
    m.add_argument(
        "--depth-model",
        default=None,
        help=f"YOLO26 depth weights (default {av.DEFAULT_DEPTH_MODEL})",
    )
    m.add_argument("--seg-model", default=None)
    m.add_argument("--pose-model", default=None)
    m.add_argument("--imgsz", type=int, default=None)
    m.add_argument("--device", default=None, help="auto | cpu | 0 ...")
    m.add_argument(
        "--mesh",
        choices=MESH_MODES,
        default=None,
        help="3D mesh: auto (if installed), sam3d (required), none",
    )
    m.add_argument("--mask-refine", choices=("grabcut", "none"), default=None)
    d = p.add_argument_group("depth / scale")
    d.add_argument(
        "--depth-calib-yaml",
        type=Path,
        help="Ultralytics depth calibration dataset (model.calibrate)",
    )
    d.add_argument("--subject-distance-m", type=float, help="measured camera-to-subject distance")
    d.add_argument("--focal-px", type=float)
    d.add_argument("--fov-deg", type=float, help="horizontal field of view")
    d.add_argument(
        "--scale-reference",
        type=parse_scale_reference,
        help="VIEW:x1,y1,x2,y2,cm known length in the person's plane",
    )
    d.add_argument(
        "--vertical-reference",
        action="append",
        help="VIEW:x1,y1,x2,y2 true-vertical plumb reference for camera roll calibration",
    )
    r = p.add_argument_group("run")
    r.add_argument(
        "--reference",
        type=Path,
        help="reference.toml: subject data, tape measures and lab composition (BIA/DXA)",
    )
    r.add_argument(
        "--no-reference-anchor",
        action="store_true",
        help="DEXA-style regions from the photo estimate even when the reference file has a "
        "measured body fat",
    )
    r.add_argument(
        "--include-volume",
        action="store_true",
        help="add the experimental mesh-volume density method to the ensemble",
    )
    r.add_argument(
        "--config", type=Path, help="run_config.toml of a previous run (CLI options override it)"
    )
    r.add_argument("--write-config-template", type=Path)
    r.add_argument("--write-reference-template", type=Path)
    r.add_argument(
        "--rebuild-report",
        type=Path,
        metavar="DIR",
        help="rebuild relatorio_pt.html, report_en.html, body_3d.html and body_3d_views.png "
        "of an existing processed_anthropometry_* folder (no network runs)",
    )
    r.add_argument("--output-dir", type=Path)
    r.add_argument("--no-point-clouds", action="store_true")
    r.add_argument(
        "--no-refine-shape",
        action="store_true",
        help="keep the SAM 3D Body shape; do not adjust it to the four silhouettes",
    )
    r.add_argument(
        "--force", action="store_true", help="continue even when the frontal photo fails the QC"
    )
    r.add_argument(
        "--dry-run", action="store_true", help="validate the inputs and print the plan, run nothing"
    )
    return p


_DEFAULTS: dict[str, Any] = {
    "depth_model": av.DEFAULT_DEPTH_MODEL,
    "seg_model": av.DEFAULT_SEG_MODEL,
    "pose_model": av.DEFAULT_POSE_MODEL,
    "imgsz": av.DEPTH_IMGSZ,
    "device": "auto",
    "mesh": "auto",
    "mask_refine": "grabcut",
}


def config_from_args(args: argparse.Namespace) -> PipelineConfig:
    """Merge (defaults < --config < --reference subject < CLI) into a PipelineConfig."""
    merged: dict[str, Any] = dict(_DEFAULTS)
    if args.config:
        merged.update(config_from_toml(args.config))
    if args.reference:
        subj = load_reference(args.reference)["subject"]
        for key, dest in (
            ("id", "subject_id"),
            ("sex", "sex"),
            ("age_years", "age"),
            ("mass_kg", "mass_kg"),
            ("height_cm", "height_cm"),
        ):
            if subj.get(key) not in (None, ""):
                merged[dest] = subj[key]
    cli = {k: v for k, v in vars(args).items() if v not in (None, False, "")}
    merged.update(cli)
    inputs: dict[str, Path] = {}
    relaxed_path: Path | None = None
    if merged.get("input_dir"):
        folder = Path(merged["input_dir"])
        if not folder.is_dir():
            raise AnthropometryError(f"Folder not found: {folder}", "Check --input-dir.")
        inputs.update(av.discover_views(folder))
        relaxed_path = av.discover_relaxed_frontal(folder)
    for view in av.VIEW_NAMES:
        if merged.get(view):
            inputs[view] = Path(merged[view])
    if merged.get("frontal_relaxed"):
        relaxed_path = Path(merged["frontal_relaxed"])
    raw_vref = merged.get("vertical_reference")
    vrefs: list[tuple[str, float, float, float, float]] = []
    if raw_vref:
        items = [raw_vref] if isinstance(raw_vref, str) else list(raw_vref)
        for item in items:
            try:
                vrefs.extend(apost.parse_vertical_reference(str(item)))
            except ValueError as exc:
                raise AnthropometryError(
                    str(exc), "Use VIEW:x1,y1,x2,y2 (e.g. frontal:100,40,100,900)."
                ) from exc
    missing = [k for k in ("sex", "age", "mass_kg", "height_cm") if merged.get(k) in (None, "")]
    if missing:
        raise AnthropometryError(
            f"Missing subject data: {', '.join(missing)}",
            "Give --sex, --age, --mass-kg and --height-cm (or a --reference file with [subject]).",
        )
    return PipelineConfig(
        inputs=inputs,
        subject=bc.SubjectInfo(
            str(merged["sex"]),
            float(merged["age"]),
            float(merged["mass_kg"]),
            float(merged["height_cm"]),
            str(merged.get("subject_id", "")),
        ),
        frontal_relaxed=relaxed_path,
        vertical_references=tuple(vrefs),
        depth_model=str(merged["depth_model"]),
        seg_model=str(merged["seg_model"]),
        pose_model=str(merged["pose_model"]),
        imgsz=int(merged["imgsz"]),
        device=str(merged["device"]),
        mesh=str(merged["mesh"]),
        mask_refine=str(merged["mask_refine"]),
        depth_calib_yaml=Path(merged["depth_calib_yaml"])
        if merged.get("depth_calib_yaml")
        else None,
        subject_distance_m=merged.get("subject_distance_m"),
        focal_px=merged.get("focal_px"),
        fov_deg=merged.get("fov_deg"),
        scale_reference=merged.get("scale_reference"),
        reference=Path(merged["reference"]) if merged.get("reference") else None,
        include_volume=bool(merged.get("include_volume", False)),
        output_dir=Path(merged["output_dir"]) if merged.get("output_dir") else None,
        force=bool(merged.get("force", False)),
        save_point_clouds=bool(merged.get("save_point_clouds", True))
        and not bool(merged.get("no_point_clouds", False)),
        refine_shape=bool(merged.get("refine_shape", True))
        and not bool(merged.get("no_refine_shape", False)),
        anchor_reference=bool(merged.get("anchor_reference", True))
        and not bool(merged.get("no_reference_anchor", False)),
    )


def cli_command(cfg: PipelineConfig) -> list[str]:
    """The CLI that repeats a run configured in the window."""
    cmd = ["uv", "run", "--no-sync", "vaila/anthropometry_photos.py"]
    flag = {
        "frontal": "--frontal",
        "lateral_left": "--lateral-left",
        "lateral_right": "--lateral-right",
        "posterior": "--posterior",
    }
    for view, path in cfg.inputs.items():
        cmd += [flag[view], str(path)]
    if cfg.frontal_relaxed is not None:
        cmd += ["--frontal-relaxed", str(cfg.frontal_relaxed)]
    s = cfg.subject
    cmd += [
        "--height-cm",
        f"{s.height_cm:g}",
        "--mass-kg",
        f"{s.mass_kg:g}",
        "--age",
        f"{s.age_years:g}",
        "--sex",
        s.sex,
    ]
    if s.subject_id:
        cmd += ["--subject-id", s.subject_id]
    for attr, opt in (
        ("depth_model", "--depth-model"),
        ("imgsz", "--imgsz"),
        ("device", "--device"),
        ("mesh", "--mesh"),
        ("mask_refine", "--mask-refine"),
    ):
        value = getattr(cfg, attr)
        if value != _DEFAULTS.get(attr):
            cmd += [opt, str(value)]
    for attr, opt in (
        ("depth_calib_yaml", "--depth-calib-yaml"),
        ("subject_distance_m", "--subject-distance-m"),
        ("focal_px", "--focal-px"),
        ("fov_deg", "--fov-deg"),
        ("reference", "--reference"),
        ("output_dir", "--output-dir"),
    ):
        value = getattr(cfg, attr)
        if value not in (None, ""):
            cmd += [opt, str(value)]
    if cfg.scale_reference:
        v, x1, y1, x2, y2, cm = cfg.scale_reference
        cmd += ["--scale-reference", f"{v}:{x1:g},{y1:g},{x2:g},{y2:g},{cm:g}"]
    for v, x1, y1, x2, y2 in cfg.vertical_references:
        cmd += ["--vertical-reference", f"{v}:{x1:g},{y1:g},{x2:g},{y2:g}"]
    if cfg.include_volume:
        cmd.append("--include-volume")
    if cfg.force:
        cmd.append("--force")
    if not cfg.save_point_clouds:
        cmd.append("--no-point-clouds")
    if not cfg.refine_shape:
        cmd.append("--no-refine-shape")
    if not cfg.anchor_reference:
        cmd.append("--no-reference-anchor")
    return cmd


def print_result_summary(res: PipelineResult) -> None:
    r = res.result
    print("\n" + "=" * 72)
    print(f"Anthropometry - QC {r['quality']['overall']} - mesh {r['config']['mesh_backend']}")
    for v, d in r["quality"]["views"].items():
        bad = [c for c in d["checks"] if c["status"] != "pass"]
        print(f"  {v:14s} {d['status']:5s} " + "; ".join(f"{c['id']}={c['status']}" for c in bad))
    print("Measurements:")
    for m in r["measurements"]:
        print(
            f"  {m['label_en']:48s} {m['value']:8.1f} ± {m['uncertainty']:4.1f} {m['unit']:3s} {m['confidence']:6s} {','.join(m['flags'])}"
        )
    ens = r["body_composition"]["ensemble"]
    print(
        f"Body fat: {ens['body_fat_pct']} % (95 % CI {ens['ci95_pct']}), FM {ens['fat_mass_kg']} kg, FFM {ens['fat_free_mass_kg']} kg, confidence {ens['confidence']}"
    )
    st = r["scale"]["stature_estimates_cm"]
    print("Stature estimates (cm): " + ", ".join(f"{k}={v}" for k, v in st.items()))
    val = r.get("validation")
    if val and val.get("n"):
        print(f"Validation vs tape: MAE {val['mae_cm']} cm over {val['n']} measures")
    if val and val.get("reference_composition"):
        rc_ = val["reference_composition"]
        label = " ".join(x for x in (rc_["method"], rc_["date"]) if x) or "reference"
        print(f"Reference composition ({label}):")
        for row in val.get("composition_rows", []):
            print(
                f"  {row['id']:18s} photos {row['estimated']!s:>7}  reference {row['reference']!s:>7}  "
                f"difference {row['error']!s:>6} {row['unit']}"
            )
        for row in val.get("equations", []):
            imp = row.get("implied") or {}
            extra = (
                f"  ({imp['id']} {imp['measured_cm']} cm; {imp['implied_cm']} cm would match)"
                if imp
                else ""
            )
            print(f"  {row['equation']:32s} {row['error_pct_points']:+6.1f} p.p.{extra}")
        if val.get("volume"):
            v_ = val["volume"]
            print(
                f"  body volume {v_['mesh_l']} L vs {v_['expected_l']} L expected ({v_['excess_pct']:+.1f} %)"
            )
    rc_reg = r.get("regional_composition") or {}
    if rc_reg.get("anchor"):
        a_ = rc_reg["anchor"]
        print(f"DEXA-style regions anchored on: {a_['source']} {a_['body_fat_pct']} % fat")
    post = r.get("posture") or {}
    if post.get("metrics"):
        print(f"{post.get('title_en', 'Postural Screening')}:")
        for m in post["metrics"]:
            fl = f" [{','.join(m['flags'])}]" if m.get("flags") else ""
            val_s = str(m["value"]) if m["unit"] == "bool" else f"{m['value']:+.1f} ± {m['sd']:.1f}"
            print(f"  {m['id']:28s} {val_s:>14s} {m['unit']:4s} {m['confidence']:6s}{fl}")
    for w in r["warnings"]:
        print(f"  ! {w}")
    print(f"Output: {res.output_dir}")
    for key in ("report_pt", "report_en", "body_3d_html"):
        path = r["outputs"].get(key)
        if path and Path(path).is_file():
            print(f"  {key:13s} {path}")
    print("=" * 72)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    with contextlib.suppress(Exception):
        try:
            from .gpu_subprocess import reexec_self_if_nvrtc_env_missing
        except ImportError:
            from gpu_subprocess import reexec_self_if_nvrtc_env_missing  # ty: ignore[unresolved-import]
        reexec_self_if_nvrtc_env_missing()
    if not argv:
        run_anthropometry_photos()
        return 0
    args = build_parser().parse_args(argv)
    if args.write_config_template:
        args.write_config_template.write_text(config_template(), encoding="utf-8")
        print(f"Wrote {args.write_config_template}")
        return 0
    if args.write_reference_template:
        args.write_reference_template.write_text(REFERENCE_TEMPLATE, encoding="utf-8")
        print(f"Wrote {args.write_reference_template}")
        return 0
    if args.rebuild_report:
        try:
            written = arep.build_reports(args.rebuild_report.expanduser())
        except FileNotFoundError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        for path in written.values():
            print(f"Wrote {path}")
        return 0
    try:
        cfg = config_from_args(args)
        validate_config(cfg)
        if args.dry_run:
            print("Dry run - inputs are valid. Plan:")
            for v, p in cfg.inputs.items():
                print(f"  {v:14s} {p}")
            print(f"  subject: {cfg.subject.to_dict()}")
            ok, msg = amesh.mesh_backend_available() if cfg.mesh != "none" else (False, "disabled")
            print(f"  mesh: {cfg.mesh} -> {'available' if ok else msg.splitlines()[0]}")
            print("  command: " + shlex.join(cli_command(cfg)))
            return 0
        res = run_pipeline(cfg)
    except AnthropometryError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print_result_summary(res)
    return 0


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------


def run_anthropometry_photos() -> None:
    """Window: choose the photos and the subject data, run, see the results."""
    import tkinter as tk

    root = tk.Tk()
    build_window(root)
    root.mainloop()


def build_window(root: Any) -> None:
    """Fill ``root`` with the input form, the progress bar and the log."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    try:
        from .cli_highlight import print_gui_cli_mirror
    except ImportError:
        from cli_highlight import print_gui_cli_mirror  # ty: ignore[unresolved-import]

    root.title("vailá - Anthropometry and body composition from photos")
    root.geometry("860x760")
    frm = ttk.Frame(root, padding=10)
    frm.pack(fill="both", expand=True)

    paths = {v: tk.StringVar() for v in av.VIEW_NAMES}
    labels = {
        "frontal": "Frontal (required)",
        "lateral_left": "Lateral left",
        "lateral_right": "Lateral right",
        "posterior": "Posterior",
    }
    box = ttk.LabelFrame(frm, text="Photos (frontal + at least one lateral)", padding=8)
    box.pack(fill="x")

    def pick(view: str) -> None:
        f = filedialog.askopenfilename(
            title=f"{labels[view]} photo",
            filetypes=[("Images", " ".join(f"*{e}" for e in av.IMAGE_EXTS)), ("All", "*.*")],
        )
        if f:
            paths[view].set(f)

    def load_folder() -> None:
        d = filedialog.askdirectory(title="Folder with the photos")
        if not d:
            return
        found = av.discover_views(d)
        for v in av.VIEW_NAMES:
            paths[v].set(str(found.get(v, "")))
        relaxed_var.set(str(av.discover_relaxed_frontal(d) or ""))
        if not found:
            messagebox.showwarning(
                "No photos found",
                "Name the files frontal / lateral_left / lateral_right / posterior "
                "(or frente / lado_esq / lado_dir / costas).",
            )

    for i, v in enumerate(av.VIEW_NAMES):
        ttk.Label(box, text=labels[v], width=18).grid(row=i, column=0, sticky="w")
        ttk.Entry(box, textvariable=paths[v], width=70).grid(row=i, column=1, sticky="we", padx=4)
        ttk.Button(box, text="...", width=3, command=lambda v=v: pick(v)).grid(row=i, column=2)
    relaxed_var = tk.StringVar()

    def pick_relaxed() -> None:
        f = filedialog.askopenfilename(
            title="Frontal relaxed (posture) photo",
            filetypes=[("Images", " ".join(f"*{e}" for e in av.IMAGE_EXTS)), ("All", "*.*")],
        )
        if f:
            relaxed_var.set(f)

    ttk.Label(box, text="Frontal relaxed (opt)", width=18).grid(row=4, column=0, sticky="w")
    ttk.Entry(box, textvariable=relaxed_var, width=70).grid(row=4, column=1, sticky="we", padx=4)
    ttk.Button(box, text="...", width=3, command=pick_relaxed).grid(row=4, column=2)
    ttk.Button(box, text="Load folder...", command=load_folder).grid(
        row=5, column=1, sticky="w", pady=4
    )

    subj = ttk.LabelFrame(frm, text="Subject", padding=8)
    subj.pack(fill="x", pady=6)
    sv = {
        "subject_id": tk.StringVar(),
        "sex": tk.StringVar(value="male"),
        "age": tk.StringVar(),
        "mass_kg": tk.StringVar(),
        "height_cm": tk.StringVar(),
    }
    ttk.Label(subj, text="ID").grid(row=0, column=0)
    ttk.Entry(subj, textvariable=sv["subject_id"], width=12).grid(row=0, column=1)
    ttk.Label(subj, text="Sex").grid(row=0, column=2)
    ttk.Combobox(subj, textvariable=sv["sex"], values=bc.SEXES, width=8, state="readonly").grid(
        row=0, column=3
    )
    for j, (key, text) in enumerate(
        (("age", "Age (y)"), ("mass_kg", "Mass (kg)"), ("height_cm", "Height (cm)"))
    ):
        ttk.Label(subj, text=text).grid(row=0, column=4 + 2 * j)
        ttk.Entry(subj, textvariable=sv[key], width=8).grid(row=0, column=5 + 2 * j)

    def load_reference_file() -> None:
        f = filedialog.askopenfilename(
            title="Reference file (reference.toml: subject data, tape, lab composition)",
            filetypes=[("TOML", "*.toml"), ("All", "*.*")],
        )
        if not f:
            return
        try:
            ref = load_reference(f)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Reference file", f"Could not read {f}:\n{exc}")
            return
        av_vars["reference"].set(f)
        subj_ref = ref["subject"]
        for key, dest in (
            ("id", "subject_id"),
            ("sex", "sex"),
            ("age_years", "age"),
            ("mass_kg", "mass_kg"),
            ("height_cm", "height_cm"),
        ):
            if subj_ref.get(key) not in (None, ""):
                sv[dest].set(
                    f"{subj_ref[key]:g}" if isinstance(subj_ref[key], float) else str(subj_ref[key])
                )

    ttk.Button(subj, text="Load reference...", command=load_reference_file).grid(
        row=0, column=10, padx=8
    )

    mod = ttk.LabelFrame(frm, text="Models", padding=8)
    mod.pack(fill="x")
    depth_var = tk.StringVar(value=av.DEFAULT_DEPTH_MODEL)
    imgsz_var = tk.StringVar(value=str(av.DEPTH_IMGSZ))
    mesh_ok, mesh_msg = amesh.mesh_backend_available()
    mesh_var = tk.BooleanVar(value=mesh_ok)
    ttk.Label(mod, text="Depth model").grid(row=0, column=0)
    ttk.Combobox(mod, textvariable=depth_var, values=list(av.DEPTH_MODELS), width=18).grid(
        row=0, column=1
    )
    ttk.Label(mod, text="imgsz").grid(row=0, column=2)
    ttk.Entry(mod, textvariable=imgsz_var, width=6).grid(row=0, column=3)
    ttk.Checkbutton(
        mod,
        text="3D mesh (SAM 3D Body)" + ("" if mesh_ok else " - not installed"),
        variable=mesh_var,
        state="normal" if mesh_ok else "disabled",
    ).grid(row=0, column=4, padx=8)

    adv = ttk.LabelFrame(frm, text="Advanced (optional)", padding=8)
    adv.pack(fill="x", pady=6)
    av_vars = {
        k: tk.StringVar()
        for k in (
            "calib_yaml",
            "distance",
            "focal",
            "fov",
            "scale_ref",
            "reference",
            "vertical_ref",
        )
    }
    adv_rows = (
        ("calib_yaml", "Depth calib.yaml"),
        ("distance", "Camera-subject distance (m)"),
        ("focal", "Focal length (px)"),
        ("fov", "Horizontal FOV (deg)"),
        ("scale_ref", "Scale reference VIEW:x1,y1,x2,y2,cm"),
        ("reference", "Reference (tape, BIA/DXA) .toml"),
        ("vertical_ref", "Vertical ref VIEW:x1,y1,x2,y2"),
    )
    for i, (key, text) in enumerate(adv_rows):
        ttk.Label(adv, text=text).grid(row=i // 2, column=(i % 2) * 2, sticky="w")
        ttk.Entry(adv, textvariable=av_vars[key], width=32).grid(
            row=i // 2, column=(i % 2) * 2 + 1, padx=4
        )
    vol_var = tk.BooleanVar(value=False)
    ttk.Checkbutton(adv, text="Include experimental volume method", variable=vol_var).grid(
        row=4, column=0, columnspan=2, sticky="w"
    )
    anchor_var = tk.BooleanVar(value=True)
    ttk.Checkbutton(
        adv,
        text="DEXA-style regions from the reference body fat (when given)",
        variable=anchor_var,
    ).grid(row=4, column=2, columnspan=2, sticky="w")

    run_box = ttk.Frame(frm)
    run_box.pack(fill="x", pady=4)
    bar = ttk.Progressbar(run_box, maximum=len(STEPS), length=500)
    bar.pack(side="left", padx=4)
    step_var = tk.StringVar(value="Ready")
    ttk.Label(run_box, textvariable=step_var).pack(side="left", padx=6)
    log = tk.Text(frm, height=14)
    log.pack(fill="both", expand=True)
    events: queue.Queue = queue.Queue()

    def build_cfg() -> PipelineConfig:
        def num(text: str) -> float | None:
            text = text.strip()
            return float(text) if text else None

        inputs = {v: Path(p.get()) for v, p in paths.items() if p.get().strip()}
        missing = [k for k in ("age", "mass_kg", "height_cm") if not sv[k].get().strip()]
        if missing:
            raise AnthropometryError(
                f"Missing subject data: {', '.join(missing)}", "Fill in age, mass and height."
            )
        try:
            subject = bc.SubjectInfo(
                sv["sex"].get(),
                float(sv["age"].get()),
                float(sv["mass_kg"].get()),
                float(sv["height_cm"].get()),
                sv["subject_id"].get().strip(),
            )
            cfg = PipelineConfig(
                inputs=inputs,
                subject=subject,
                frontal_relaxed=Path(relaxed_var.get().strip())
                if relaxed_var.get().strip()
                else None,
                vertical_references=tuple(
                    apost.parse_vertical_reference(av_vars["vertical_ref"].get().strip())
                )
                if av_vars["vertical_ref"].get().strip()
                else (),
                depth_model=depth_var.get(),
                imgsz=int(imgsz_var.get()),
                mesh="auto" if mesh_var.get() else "none",
                depth_calib_yaml=Path(av_vars["calib_yaml"].get())
                if av_vars["calib_yaml"].get().strip()
                else None,
                subject_distance_m=num(av_vars["distance"].get()),
                focal_px=num(av_vars["focal"].get()),
                fov_deg=num(av_vars["fov"].get()),
                scale_reference=parse_scale_reference(av_vars["scale_ref"].get().strip())
                if av_vars["scale_ref"].get().strip()
                else None,
                reference=Path(av_vars["reference"].get())
                if av_vars["reference"].get().strip()
                else None,
                include_volume=vol_var.get(),
                anchor_reference=anchor_var.get(),
            )
        except (ValueError, argparse.ArgumentTypeError) as exc:
            raise AnthropometryError(
                f"Invalid value: {exc}", "Use numbers with a dot as decimal separator."
            ) from exc
        validate_config(cfg)
        return cfg

    def worker(cfg: PipelineConfig) -> None:
        try:
            res = run_pipeline(cfg, lambda i, n, msg: events.put(("progress", i, msg)))
            events.put(("done", res))
        except AnthropometryError as exc:
            events.put(("error", str(exc)))
        except Exception as exc:  # noqa: BLE001 - shown to the user, with the type
            import traceback

            events.put(("error", f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc(limit=4)}"))

    def poll() -> None:
        try:
            while True:
                ev = events.get_nowait()
                if ev[0] == "progress":
                    bar["value"] = ev[1]
                    step_var.set(ev[2])
                    log.insert("end", ev[2] + "\n")
                    log.see("end")
                elif ev[0] == "done":
                    bar["value"] = len(STEPS)
                    step_var.set("Done")
                    run_btn.state(["!disabled"])
                    results_window(root, ev[1])
                    return
                elif ev[0] == "error":
                    step_var.set("Error")
                    run_btn.state(["!disabled"])
                    log.insert("end", "ERROR: " + ev[1] + "\n")
                    messagebox.showerror("Anthropometry", ev[1])
                    return
        except queue.Empty:
            pass
        root.after(150, poll)

    def start() -> None:
        try:
            cfg = build_cfg()
        except AnthropometryError as exc:
            messagebox.showerror("Anthropometry", str(exc))
            return
        print_gui_cli_mirror("anthropometry_photos", cli_command(cfg))
        run_btn.state(["disabled"])
        bar["value"] = 0
        log.delete("1.0", "end")
        threading.Thread(target=worker, args=(cfg,), daemon=True).start()
        root.after(150, poll)

    def rebuild_report() -> None:
        folder = filedialog.askdirectory(title="processed_anthropometry_* folder")
        if not folder:
            return
        try:
            written = arep.build_reports(Path(folder))
        except Exception as exc:  # shown to the user, nothing else to do
            messagebox.showerror("Anthropometry", f"{type(exc).__name__}: {exc}")
            return
        log.insert("end", "".join(f"Wrote {p}\n" for p in written.values()))
        _open_path(written["report_pt"])

    run_btn = ttk.Button(run_box, text="Run", command=start)
    run_btn.pack(side="right", padx=4)
    ttk.Button(run_box, text="Report from a previous run...", command=rebuild_report).pack(
        side="right", padx=4
    )
    if not mesh_ok:
        log.insert("end", mesh_msg + "\n")


def results_window(root: Any, res: PipelineResult, *, show: bool = True) -> Any:
    """Window with the measurements, the body composition and the quality checks."""
    import tkinter as tk
    from tkinter import ttk

    win = tk.Toplevel(root)
    if not show:
        win.withdraw()
    win.title("Anthropometry - results")
    win.geometry("980x640")
    nb = ttk.Notebook(win)
    nb.pack(fill="both", expand=True)
    cols = ("value", "unc", "conf", "method", "flags")
    tab = ttk.Frame(nb)
    nb.add(tab, text="Measurements")
    tree = ttk.Treeview(tab, columns=cols, show="tree headings")
    tree.heading("#0", text="Measurement")
    for c, t in zip(cols, ("Value", "±", "Confidence", "Method", "Flags"), strict=True):
        tree.heading(c, text=t)
    tree.column("#0", width=300)
    for m in res.result["measurements"]:
        tree.insert(
            "",
            "end",
            text=m["label_en"],
            values=(
                f"{m['value']:.1f} {m['unit']}",
                f"{m['uncertainty']:.1f}",
                m["confidence"],
                m["method"],
                ", ".join(m["flags"]),
            ),
        )
    tree.pack(fill="both", expand=True)
    tab2 = ttk.Frame(nb)
    nb.add(tab2, text="Body composition")
    comp = res.result["body_composition"]
    txt = tk.Text(tab2)
    ens = comp["ensemble"]
    lines = [
        f"Body fat (ensemble): {ens['body_fat_pct']} %   95 % CI {ens['ci95_pct']}",
        f"Fat mass: {ens['fat_mass_kg']} kg   Fat-free mass: {ens['fat_free_mass_kg']} kg",
        f"Confidence: {ens['confidence']}   Fallback: {ens['fallback']}",
        f"Equations version: {comp['equations_version']}",
        "",
    ]
    for e in comp["estimates"]:
        state = (
            f"{e['body_fat_pct']} % (SD {e['sd_total_pct']})"
            if e["valid"]
            else f"not used: {e['reason']}"
        )
        lines.append(f"{e['equation']:34s} {state}{'  [ensemble]' if e['in_ensemble'] else ''}")
    lines += ["", "Indices: " + ", ".join(f"{k}={v}" for k, v in res.result["indices"].items())]
    post = res.result.get("posture") or {}
    if post.get("metrics"):
        lines += ["", f"{post.get('title_en', 'Postural Screening')}:"]
        for m in post["metrics"]:
            fl = f"  [{','.join(m['flags'])}]" if m.get("flags") else ""
            val_s = str(m["value"]) if m["unit"] == "bool" else f"{m['value']:+.1f} ± {m['sd']:.1f}"
            lines.append(f"  {m['id']:28s} {val_s} {m['unit']} ({m['confidence']}){fl}")
    txt.insert("1.0", "\n".join(lines))
    txt.pack(fill="both", expand=True)
    tab3 = ttk.Frame(nb)
    nb.add(tab3, text="Quality control")
    qtree = ttk.Treeview(tab3, columns=("status", "message"), show="tree headings")
    qtree.heading("#0", text="View / check")
    qtree.heading("status", text="Status")
    qtree.heading("message", text="Message")
    qtree.column("message", width=600)
    for v, d in res.result["quality"]["views"].items():
        node = qtree.insert("", "end", text=v, values=(d["status"], ""), open=True)
        for c in d["checks"]:
            qtree.insert(node, "end", text=c["id"], values=(c["status"], c["message_en"]))
    qtree.pack(fill="both", expand=True)
    btns = ttk.Frame(win)
    btns.pack(fill="x")
    ttk.Button(btns, text="Open folder", command=lambda: _open_path(res.output_dir)).pack(
        side="left", padx=4, pady=4
    )
    ttk.Button(
        btns,
        text="Open JSON",
        command=lambda: _open_path(res.output_dir / "anthropometry_result.json"),
    ).pack(side="left", padx=4)
    # Teaching outputs (written by anthropometry_report at the end of the run).
    for label, name in (
        ("Relatório (PT)", arep.REPORT_NAMES["pt"]),
        ("Report (EN)", arep.REPORT_NAMES["en"]),
        ("Boneco 3D / 3D body", arep.VIEWER_NAME),
    ):
        path = res.output_dir / name
        if path.is_file():
            ttk.Button(btns, text=label, command=lambda p=path: _open_path(p)).pack(
                side="left", padx=4
            )
    return win


def _open_path(path: Path) -> None:
    import subprocess

    with contextlib.suppress(Exception):
        if sys.platform.startswith("win"):
            os.startfile(str(path))  # type: ignore[attr-defined]  # noqa: S606
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])


if __name__ == "__main__":
    raise SystemExit(main())
