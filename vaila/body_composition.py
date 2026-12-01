"""
================================================================================
Script: body_composition.py
================================================================================

vailá - Multimodal Toolbox
© Paulo Santiago, Guilherme Cesar, Ligia Mochida, Bruno Bedo
https://github.com/vaila-multimodaltoolbox/vaila
Please see AUTHORS for contributors.

================================================================================
Author: Paulo Santiago
Version: 0.4.19
Created: 27 November 2026
Update Date: 27 November 2026

================================================================================
Description
================================================================================

Body-composition estimates from anthropometric measurements: explicit,
documented and versioned equations (no machine learning, numpy only).

Every equation lives in ``EQUATIONS`` with its citation, the population it was
built on, the measurements it needs, its standard error of estimate (SEE) and
whether it enters the ensemble. ``EQUATIONS_VERSION`` is written into every
result, so a report always says which equation set produced it.

Equations (body fat, %):

* ``navy_dod_hodgdon_beckett_1984`` -- U.S. Navy / DoD circumference equation
  (Hodgdon & Beckett 1984; DoDI 1308.3). Men: abdomen (navel level) and neck;
  women: waist, hip and neck; both with height. Inches inside the logarithms.
* ``rfm_woolcott_bergman_2018`` -- Relative Fat Mass, height / waist (NHANES,
  DXA reference). Sci Rep 8:10980.
* ``lean_han_deurenberg_1996`` -- waist + age, densitometry reference.
  Am J Clin Nutr 63:4-14.
* ``deurenberg_1991_bmi`` -- BMI + age + sex. Br J Nutr 65:105-114. Not image
  based: reported as a reference and used ALONE only as the fallback when no
  circumference equation is valid.
* ``volume_siri_experimental`` -- body density from the 3D mesh volume
  (mass / (V - residual lung volume - 0.1 L)), then Siri. Experimental and out
  of the ensemble unless asked for: a 1 % volume error is ~2 %BF.

Uncertainty: each estimate carries its SEE plus the measurement error
propagated by Monte Carlo (fixed seed). The ensemble is an inverse-variance
weighted mean; its SD is the weighted mean variance (the equations share
inputs, so their errors are NOT independent and do not average out) plus the
between-equation spread. FM = mass x %BF / 100; FFM = mass - FM.

This is an estimate for research and screening, not a clinical diagnosis.

================================================================================
License
================================================================================

GNU Affero General Public License v3.0 - https://www.gnu.org/licenses/agpl-3.0.html
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

EQUATIONS_VERSION = "vaila-bodycomp-2026.11.1"
SEXES = ("male", "female")
CONFIDENCES = ("high", "medium", "low")
#: %BF outside this range is treated as a failed estimate, not a result.
PHYSIOLOGICAL_BF_RANGE = (2.0, 60.0)
#: Ensemble SD thresholds (percentage points) for the confidence label.
SD_HIGH = 4.0
SD_MEDIUM = 5.5

IN_PER_CM = 1.0 / 2.54


@dataclass(frozen=True)
class SubjectInfo:
    """Basic data of the person assessed."""

    sex: str
    age_years: float
    mass_kg: float
    height_cm: float
    subject_id: str = ""

    def errors(self) -> list[str]:
        """Problems that make the subject data unusable (empty list when fine)."""
        out: list[str] = []
        if self.sex not in SEXES:
            out.append(f"sex must be one of {SEXES}, got {self.sex!r}")
        checks = (
            ("age_years", self.age_years, 1.0, 120.0),
            ("mass_kg", self.mass_kg, 10.0, 400.0),
            ("height_cm", self.height_cm, 50.0, 250.0),
        )
        for name, value, lo, hi in checks:
            if not (isinstance(value, int | float) and math.isfinite(value) and lo <= value <= hi):
                out.append(f"{name} must be a number in [{lo:g}, {hi:g}], got {value!r}")
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.subject_id,
            "sex": self.sex,
            "age_years": self.age_years,
            "mass_kg": self.mass_kg,
            "height_cm": self.height_cm,
        }


@dataclass(frozen=True)
class MeasureInput:
    """One measurement given to the equations (cm, or litres for a volume)."""

    value: float
    sd: float = 0.0
    confidence: str = "medium"


@dataclass(frozen=True)
class Equation:
    """A body-fat equation with everything needed to judge and cite it."""

    id: str
    name: str
    citation: str
    doi: str | None
    population: str
    kind: str  # "circumference" | "bmi" | "volume"
    inputs: Mapping[str, tuple[str, ...]]  # sex -> measurement ids
    see_pct: Mapping[str, float]  # sex -> SEE (%BF)
    see_note: str
    age_range: tuple[float, float]
    in_ensemble: bool
    func: Callable[[SubjectInfo, Mapping[str, float]], float]


@dataclass
class CompositionEstimate:
    equation: str
    body_fat_pct: float | None
    see_pct: float | None
    sd_measure_pct: float | None
    sd_total_pct: float | None
    inputs: dict[str, float]
    valid: bool
    in_ensemble: bool
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "equation": self.equation,
            "body_fat_pct": _r(self.body_fat_pct),
            "see_pct": _r(self.see_pct),
            "sd_measure_pct": _r(self.sd_measure_pct),
            "sd_total_pct": _r(self.sd_total_pct),
            "inputs": {k: _r(v) for k, v in self.inputs.items()},
            "valid": self.valid,
            "in_ensemble": self.in_ensemble,
            "reason": self.reason,
        }


@dataclass
class CompositionResult:
    equations_version: str
    subject: SubjectInfo
    indices: dict[str, float | None]
    estimates: list[CompositionEstimate]
    body_fat_pct: float | None
    sd_pct: float | None
    ci95_pct: tuple[float, float] | None
    fat_mass_kg: float | None
    fat_free_mass_kg: float | None
    ci95_fat_mass_kg: tuple[float, float] | None
    confidence: str
    fallback: str | None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "equations_version": self.equations_version,
            "indices": {k: _r(v, 4) for k, v in self.indices.items()},
            "estimates": [e.to_dict() for e in self.estimates],
            "ensemble": {
                "body_fat_pct": _r(self.body_fat_pct),
                "sd_pct": _r(self.sd_pct),
                "ci95_pct": _rpair(self.ci95_pct),
                "fat_mass_kg": _r(self.fat_mass_kg),
                "fat_free_mass_kg": _r(self.fat_free_mass_kg),
                "ci95_fat_mass_kg": _rpair(self.ci95_fat_mass_kg),
                "confidence": self.confidence,
                "fallback": self.fallback,
            },
            "warnings": list(self.warnings),
        }


def _r(value: float | None, ndigits: int = 2) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return round(float(value), ndigits)


def _rpair(pair: tuple[float, float] | None) -> list[float | None] | None:
    return None if pair is None else [_r(pair[0]), _r(pair[1])]


# ---------------------------------------------------------------------------
# Equations
# ---------------------------------------------------------------------------


def _navy(subject: SubjectInfo, m: Mapping[str, float]) -> float:
    h_in = subject.height_cm * IN_PER_CM
    if subject.sex == "male":
        diff = (m["waist_circ_iliac"] - m["neck_circ"]) * IN_PER_CM
        return 86.010 * math.log10(diff) - 70.041 * math.log10(h_in) + 36.76
    total = (m["waist_circ_narrowest"] + m["hip_circ"] - m["neck_circ"]) * IN_PER_CM
    return 163.205 * math.log10(total) - 97.684 * math.log10(h_in) - 78.387


def _rfm(subject: SubjectInfo, m: Mapping[str, float]) -> float:
    base = 64.0 if subject.sex == "male" else 76.0
    return base - 20.0 * subject.height_cm / m["waist_circ_iliac"]


def _lean(subject: SubjectInfo, m: Mapping[str, float]) -> float:
    waist = m["waist_circ_who"]
    if subject.sex == "male":
        return 0.567 * waist + 0.101 * subject.age_years - 31.8
    return 0.439 * waist + 0.221 * subject.age_years - 9.4


def bmi(subject: SubjectInfo) -> float:
    return subject.mass_kg / (subject.height_cm / 100.0) ** 2


def _deurenberg(subject: SubjectInfo, _m: Mapping[str, float]) -> float:
    sex = 1.0 if subject.sex == "male" else 0.0
    return 1.20 * bmi(subject) + 0.23 * subject.age_years - 10.8 * sex - 5.4


def residual_volume_l(subject: SubjectInfo) -> float:
    """Predicted residual lung volume (L), Goldman & Becklake (1959) as usually cited.

    Only feeds the experimental volume method; the coefficients come from
    secondary citations and are flagged as such in the help page.
    """
    if subject.sex == "male":
        return 0.027 * subject.height_cm + 0.017 * subject.age_years - 3.477
    return 0.032 * subject.height_cm + 0.009 * subject.age_years - 3.900


def _volume_siri(subject: SubjectInfo, m: Mapping[str, float]) -> float:
    volume = m["body_volume_l"] - residual_volume_l(subject) - 0.1
    density = subject.mass_kg / volume
    return 495.0 / density - 450.0


EQUATIONS: tuple[Equation, ...] = (
    Equation(
        id="navy_dod_hodgdon_beckett_1984",
        name="U.S. Navy / DoD circumference equation",
        citation=(
            "Hodgdon JA, Beckett MB (1984). Prediction of percent body fat for U.S. Navy "
            "men (NHRC Rep. 84-11) and women (NHRC Rep. 84-29) from body circumferences "
            "and height. Adopted in DoD Instruction 1308.3."
        ),
        doi=None,
        population="U.S. Navy personnel, adults; hydrostatic weighing reference",
        kind="circumference",
        inputs={
            "male": ("waist_circ_iliac", "neck_circ"),
            "female": ("waist_circ_narrowest", "hip_circ", "neck_circ"),
        },
        see_pct={"male": 3.52, "female": 3.72},
        see_note=(
            "Men: n=594, R=0.903, SEE 3.52 %BF (DTIC ADA370158). Women: 3.72 %BF as cited "
            "by secondary sources. Known to underestimate %BF at the individual level."
        ),
        age_range=(17.0, 60.0),
        in_ensemble=True,
        func=_navy,
    ),
    Equation(
        id="rfm_woolcott_bergman_2018",
        name="Relative Fat Mass (RFM)",
        citation=(
            "Woolcott OO, Bergman RN (2018). Relative fat mass (RFM) as a new estimator of "
            "whole-body fat percentage - a cross-sectional study in American adult "
            "individuals. Sci Rep 8:10980."
        ),
        doi="10.1038/s41598-018-29362-1",
        population="NHANES 1999-2006 adults (>=20 y); DXA reference",
        kind="circumference",
        inputs={"male": ("waist_circ_iliac",), "female": ("waist_circ_iliac",)},
        see_pct={"male": 4.5, "female": 4.5},
        see_note="SEE not stated in the sources read; conservative 4.5 %BF assumed.",
        age_range=(20.0, 80.0),
        in_ensemble=True,
        func=_rfm,
    ),
    Equation(
        id="lean_han_deurenberg_1996",
        name="Waist + age (Lean, Han & Deurenberg)",
        citation=(
            "Lean MEJ, Han TS, Deurenberg P (1996). Predicting body composition by "
            "densitometry from simple anthropometric measurements. Am J Clin Nutr 63:4-14."
        ),
        doi="10.1093/ajcn/63.1.4",
        population="63 men, 84 women, 18-83 y (Glasgow); underwater weighing reference",
        kind="circumference",
        inputs={"male": ("waist_circ_who",), "female": ("waist_circ_who",)},
        see_pct={"male": 4.5, "female": 4.5},
        see_note=(
            "R^2 0.78 (men) / 0.70 (women) in derivation; SEE not stated in the sources "
            "read; conservative 4.5 %BF assumed."
        ),
        age_range=(18.0, 83.0),
        in_ensemble=True,
        func=_lean,
    ),
    Equation(
        id="deurenberg_1991_bmi",
        name="BMI + age + sex (Deurenberg)",
        citation=(
            "Deurenberg P, Weststrate JA, Seidell JC (1991). Body mass index as a measure of "
            "body fatness: age- and sex-specific prediction formulas. Br J Nutr 65:105-114."
        ),
        doi="10.1079/bjn19910073",
        population="1229 subjects (adults >15 y for this formula); densitometry reference",
        kind="bmi",
        inputs={"male": (), "female": ()},
        see_pct={"male": 4.1, "female": 4.1},
        see_note="R^2 0.79, SEE 4.1 %BF (adults). Overestimates %BF in obesity.",
        age_range=(16.0, 83.0),
        in_ensemble=False,
        func=_deurenberg,
    ),
    Equation(
        id="volume_siri_experimental",
        name="3D mesh volume -> density -> Siri (experimental)",
        citation=(
            "Siri WE (1961). Body composition from fluid spaces and density. Residual volume: "
            "Goldman HI, Becklake MR (1959), as usually cited."
        ),
        doi=None,
        population="Not validated for photo-derived meshes",
        kind="volume",
        inputs={"male": ("body_volume_l",), "female": ("body_volume_l",)},
        see_pct={"male": 8.0, "female": 8.0},
        see_note=(
            "Experimental: SEE assumed 8 %BF (a 1 % volume error is ~2 %BF). Out of the "
            "ensemble unless include_volume=True."
        ),
        age_range=(18.0, 80.0),
        in_ensemble=False,
        func=_volume_siri,
    ),
)

EQUATIONS_BY_ID: dict[str, Equation] = {eq.id: eq for eq in EQUATIONS}
FALLBACK_EQUATION = "deurenberg_1991_bmi"


# ---------------------------------------------------------------------------
# Indices
# ---------------------------------------------------------------------------


def _value(measures: Mapping[str, MeasureInput], key: str) -> float | None:
    item = measures.get(key)
    if item is None or not math.isfinite(float(item.value)) or item.value <= 0:
        return None
    return float(item.value)


def anthropometric_indices(
    subject: SubjectInfo, measures: Mapping[str, MeasureInput]
) -> dict[str, float | None]:
    """BMI, waist/hip, waist/height, ABSI, BRI and conicity (waist = WHO midpoint)."""
    h_m = subject.height_cm / 100.0
    b = bmi(subject)
    waist = _value(measures, "waist_circ_who")
    hip = _value(measures, "hip_circ")
    out: dict[str, float | None] = {
        "bmi": b,
        "whr": None,
        "whtr": None,
        "absi": None,
        "bri": None,
        "conicity": None,
    }
    if waist is None:
        return out
    wc_m = waist / 100.0
    out["whtr"] = waist / subject.height_cm
    if hip is not None:
        out["whr"] = waist / hip
    # Krakauer & Krakauer 2012 (PLoS One 7:e39504).
    out["absi"] = wc_m / (b ** (2.0 / 3.0) * h_m**0.5)
    # Thomas et al. 2013 (Obesity 21:2264-2271).
    ratio = (wc_m / (2.0 * math.pi)) ** 2 / (0.5 * h_m) ** 2
    out["bri"] = 364.2 - 365.5 * math.sqrt(1.0 - ratio) if ratio < 1.0 else None
    # Valdez 1991 (J Clin Epidemiol 44:955-956).
    out["conicity"] = wc_m / (0.109 * math.sqrt(subject.mass_kg / h_m))
    return out


# ---------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------


def _check_inputs(
    eq: Equation, subject: SubjectInfo, measures: Mapping[str, MeasureInput]
) -> tuple[dict[str, float], str | None]:
    if subject.sex not in eq.inputs:
        return {}, f"no {subject.sex} version"
    values: dict[str, float] = {}
    for key in eq.inputs[subject.sex]:
        value = _value(measures, key)
        if value is None:
            return values, f"missing {key}"
        if eq.kind == "circumference" and measures[key].confidence == "low":
            values[key] = value
            return values, f"{key} has low confidence"
        values[key] = value
    return values, None


def _evaluate(
    eq: Equation,
    subject: SubjectInfo,
    measures: Mapping[str, MeasureInput],
    rng: np.random.Generator,
    n_mc: int,
) -> CompositionEstimate:
    in_ensemble = eq.in_ensemble
    see = eq.see_pct.get(subject.sex)
    values, reason = _check_inputs(eq, subject, measures)
    if reason is not None:
        return CompositionEstimate(eq.id, None, see, None, None, values, False, False, reason)
    try:
        estimate = float(eq.func(subject, values))
    except (ValueError, ZeroDivisionError) as exc:
        return CompositionEstimate(
            eq.id, None, see, None, None, values, False, False, f"domain error: {exc}"
        )
    lo, hi = PHYSIOLOGICAL_BF_RANGE
    if not (math.isfinite(estimate) and lo <= estimate <= hi):
        return CompositionEstimate(
            eq.id,
            estimate if math.isfinite(estimate) else None,
            see,
            None,
            None,
            values,
            False,
            False,
            f"outside the physiological range {lo:g}-{hi:g} %",
        )
    sd_measure = _propagate(eq, subject, measures, values, rng, n_mc)
    sd_total = math.sqrt((see or 0.0) ** 2 + sd_measure**2)
    return CompositionEstimate(
        eq.id, estimate, see, sd_measure, sd_total, values, True, in_ensemble, None
    )


def _propagate(
    eq: Equation,
    subject: SubjectInfo,
    measures: Mapping[str, MeasureInput],
    values: Mapping[str, float],
    rng: np.random.Generator,
    n_mc: int,
) -> float:
    """SD of the equation output caused by the measurement SDs (Monte Carlo)."""
    noisy = [k for k in values if measures[k].sd > 0]
    if not noisy or n_mc < 2:
        return 0.0
    draws = {k: rng.normal(values[k], measures[k].sd, n_mc) for k in noisy}
    outputs = []
    for i in range(n_mc):
        sample = dict(values)
        for k in noisy:
            sample[k] = float(draws[k][i])
        try:
            outputs.append(float(eq.func(subject, sample)))
        except (ValueError, ZeroDivisionError):
            continue
    arr = np.asarray(outputs, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0


def _ensemble(
    estimates: list[CompositionEstimate],
) -> tuple[float, float] | None:
    members = [e for e in estimates if e.valid and e.in_ensemble and e.sd_total_pct]
    if not members:
        return None
    x = np.array([e.body_fat_pct for e in members], dtype=np.float64)
    var = np.array([e.sd_total_pct for e in members], dtype=np.float64) ** 2
    w = 1.0 / var
    mean = float(np.sum(w * x) / np.sum(w))
    within = float(np.sum(w * var) / np.sum(w))
    between = float(np.sum(w * (x - mean) ** 2) / np.sum(w))
    return mean, math.sqrt(within + between)


def estimate_composition(
    subject: SubjectInfo,
    measures: Mapping[str, MeasureInput],
    *,
    include_volume: bool = False,
    qc_passed: bool = True,
    n_mc: int = 2000,
    seed: int = 0,
) -> CompositionResult:
    """Run every equation, build the ensemble and the fat / fat-free masses."""
    problems = subject.errors()
    if problems:
        raise ValueError("; ".join(problems))
    rng = np.random.default_rng(seed)
    warnings: list[str] = []
    estimates: list[CompositionEstimate] = []
    for eq in EQUATIONS:
        est = _evaluate(eq, subject, measures, rng, n_mc)
        if eq.id == "volume_siri_experimental" and include_volume and est.valid:
            est.in_ensemble = True
        estimates.append(est)
        lo, hi = eq.age_range
        if est.valid and not lo <= subject.age_years <= hi:
            warnings.append(
                f"{eq.id}: age {subject.age_years:g} outside the {lo:g}-{hi:g} y population"
            )

    fallback: str | None = None
    combined = _ensemble(estimates)
    if combined is None:
        bmi_est = next(e for e in estimates if e.equation == FALLBACK_EQUATION)
        if bmi_est.valid and bmi_est.sd_total_pct:
            fallback = "bmi_only"
            combined = (float(bmi_est.body_fat_pct or 0.0), float(bmi_est.sd_total_pct))
            warnings.append(
                "No circumference equation was valid; the ensemble falls back to the "
                "BMI equation (Deurenberg 1991), which does not use the images."
            )

    result = CompositionResult(
        equations_version=EQUATIONS_VERSION,
        subject=subject,
        indices=anthropometric_indices(subject, measures),
        estimates=estimates,
        body_fat_pct=None,
        sd_pct=None,
        ci95_pct=None,
        fat_mass_kg=None,
        fat_free_mass_kg=None,
        ci95_fat_mass_kg=None,
        confidence="low",
        fallback=fallback,
        warnings=warnings,
    )
    if combined is None:
        warnings.append("No body-fat estimate could be computed.")
        return result

    mean, sd = combined
    lo_ci, hi_ci = mean - 1.96 * sd, mean + 1.96 * sd
    result.body_fat_pct = mean
    result.sd_pct = sd
    result.ci95_pct = (max(0.0, lo_ci), hi_ci)
    result.fat_mass_kg = subject.mass_kg * mean / 100.0
    result.fat_free_mass_kg = subject.mass_kg - result.fat_mass_kg
    result.ci95_fat_mass_kg = (
        subject.mass_kg * max(0.0, lo_ci) / 100.0,
        subject.mass_kg * hi_ci / 100.0,
    )
    result.confidence = confidence_label(sd, qc_passed=qc_passed, fallback=fallback)
    return result


def confidence_label(sd_pct: float, *, qc_passed: bool, fallback: str | None) -> str:
    """``high`` / ``medium`` / ``low`` from the ensemble SD, the image QC and the fallback."""
    if fallback is not None:
        return "low"
    if sd_pct <= SD_HIGH and qc_passed:
        return "high"
    if sd_pct <= SD_MEDIUM:
        return "medium"
    return "low"


def equations_table() -> list[dict[str, Any]]:
    """Plain description of the equation set (for the JSON report and the help page)."""
    return [
        {
            "id": eq.id,
            "name": eq.name,
            "citation": eq.citation,
            "doi": eq.doi,
            "population": eq.population,
            "kind": eq.kind,
            "inputs": {sex: list(keys) for sex, keys in eq.inputs.items()},
            "see_pct": dict(eq.see_pct),
            "see_note": eq.see_note,
            "age_range": list(eq.age_range),
            "in_ensemble_by_default": eq.in_ensemble,
        }
        for eq in EQUATIONS
    ]
