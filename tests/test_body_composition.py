"""Tests of vaila/body_composition.py: every equation against hand-computed values."""

import math

import pytest

from vaila import body_composition as bc

MALE = bc.SubjectInfo(sex="male", age_years=30, mass_kg=72.0, height_cm=178.0)
FEMALE = bc.SubjectInfo(sex="female", age_years=30, mass_kg=60.0, height_cm=165.0)


def _m(**values):
    return {k: bc.MeasureInput(v, 0.0, "high") for k, v in values.items()}


def _est(result, eq_id):
    return next(e for e in result.estimates if e.equation == eq_id)


def test_navy_dod_equation_matches_hand_values():
    male = bc.estimate_composition(MALE, _m(waist_circ_iliac=85.0, neck_circ=38.0), n_mc=0)
    assert _est(male, "navy_dod_hodgdon_beckett_1984").body_fat_pct == pytest.approx(16.4907, 1e-4)
    female = bc.estimate_composition(
        FEMALE, _m(waist_circ_narrowest=70.0, hip_circ=98.0, neck_circ=33.0), n_mc=0
    )
    assert _est(female, "navy_dod_hodgdon_beckett_1984").body_fat_pct == pytest.approx(
        26.1563, 1e-4
    )


def test_rfm_lean_deurenberg_and_volume_match_hand_values():
    r = bc.estimate_composition(
        MALE,
        _m(waist_circ_iliac=85.0, waist_circ_who=84.0, neck_circ=38.0, body_volume_l=70.0),
        n_mc=0,
    )
    assert _est(r, "rfm_woolcott_bergman_2018").body_fat_pct == pytest.approx(22.1176, 1e-4)
    assert _est(r, "lean_han_deurenberg_1996").body_fat_pct == pytest.approx(18.858, 1e-4)
    assert _est(r, "deurenberg_1991_bmi").body_fat_pct == pytest.approx(17.9693, 1e-4)
    assert _est(r, "volume_siri_experimental").body_fat_pct == pytest.approx(17.9194, 1e-4)
    f = bc.estimate_composition(FEMALE, _m(waist_circ_iliac=80.0, waist_circ_who=72.0), n_mc=0)
    assert _est(f, "rfm_woolcott_bergman_2018").body_fat_pct == pytest.approx(34.75)
    assert _est(f, "lean_han_deurenberg_1996").body_fat_pct == pytest.approx(28.838)


def test_ensemble_uses_circumference_equations_only_by_default():
    r = bc.estimate_composition(
        MALE,
        _m(waist_circ_iliac=85.0, waist_circ_who=84.0, neck_circ=38.0, body_volume_l=70.0),
        n_mc=0,
    )
    members = {e.equation for e in r.estimates if e.in_ensemble}
    assert members == {
        "navy_dod_hodgdon_beckett_1984",
        "rfm_woolcott_bergman_2018",
        "lean_han_deurenberg_1996",
    }
    vals = [_est(r, k).body_fat_pct for k in members]
    assert min(vals) <= r.body_fat_pct <= max(vals)
    assert r.fallback is None
    with_volume = bc.estimate_composition(
        MALE,
        _m(waist_circ_iliac=85.0, waist_circ_who=84.0, neck_circ=38.0, body_volume_l=70.0),
        include_volume=True,
        n_mc=0,
    )
    assert _est(with_volume, "volume_siri_experimental").in_ensemble


def test_masses_add_up_and_ci_contains_the_estimate():
    r = bc.estimate_composition(
        MALE, _m(waist_circ_iliac=85.0, waist_circ_who=84.0, neck_circ=38.0)
    )
    fm, ffm, bf, sd = r.fat_mass_kg, r.fat_free_mass_kg, r.body_fat_pct, r.sd_pct
    assert fm is not None and ffm is not None and bf is not None and sd is not None
    assert r.ci95_pct is not None and r.ci95_fat_mass_kg is not None
    assert fm + ffm == pytest.approx(MALE.mass_kg)
    assert fm == pytest.approx(MALE.mass_kg * bf / 100)
    lo, hi = r.ci95_pct
    assert lo < bf < hi
    assert hi - lo == pytest.approx(2 * 1.96 * sd, rel=1e-6) or lo == 0.0
    assert r.ci95_fat_mass_kg[0] < fm < r.ci95_fat_mass_kg[1]


def test_low_confidence_circumferences_fall_back_to_bmi():
    measures = {
        "waist_circ_iliac": bc.MeasureInput(85.0, 3.0, "low"),
        "waist_circ_who": bc.MeasureInput(84.0, 3.0, "low"),
        "neck_circ": bc.MeasureInput(38.0, 1.0, "high"),
    }
    r = bc.estimate_composition(MALE, measures)
    assert r.fallback == "bmi_only"
    assert r.confidence == "low"
    assert r.body_fat_pct == pytest.approx(17.9693, 1e-4)
    navy = _est(r, "navy_dod_hodgdon_beckett_1984")
    assert not navy.valid and "low confidence" in navy.reason
    assert any("falls back" in w for w in r.warnings)


def test_measurement_error_widens_the_uncertainty():
    exact = bc.estimate_composition(MALE, _m(waist_circ_iliac=85.0, neck_circ=38.0))
    noisy = bc.estimate_composition(
        MALE,
        {
            "waist_circ_iliac": bc.MeasureInput(85.0, 3.0, "medium"),
            "neck_circ": bc.MeasureInput(38.0, 1.5, "medium"),
        },
    )
    navy_exact = _est(exact, "navy_dod_hodgdon_beckett_1984")
    navy_noisy = _est(noisy, "navy_dod_hodgdon_beckett_1984")
    assert navy_exact.sd_measure_pct == 0.0
    assert navy_exact.sd_total_pct == pytest.approx(3.52)
    assert navy_noisy.sd_measure_pct > 1.0
    assert navy_noisy.sd_total_pct > navy_exact.sd_total_pct
    # Fixed seed: the same call gives the same number.
    again = bc.estimate_composition(
        MALE,
        {
            "waist_circ_iliac": bc.MeasureInput(85.0, 3.0, "medium"),
            "neck_circ": bc.MeasureInput(38.0, 1.5, "medium"),
        },
    )
    assert _est(again, "navy_dod_hodgdon_beckett_1984").sd_measure_pct == navy_noisy.sd_measure_pct


def test_invalid_inputs_are_reported_not_raised():
    r = bc.estimate_composition(MALE, _m(waist_circ_iliac=30.0, neck_circ=38.0), n_mc=0)
    navy = _est(r, "navy_dod_hodgdon_beckett_1984")
    assert not navy.valid and "domain error" in navy.reason  # log10 of a negative number
    missing = _est(r, "lean_han_deurenberg_1996")
    assert not missing.valid and missing.reason == "missing waist_circ_who"


def test_bad_subject_raises_and_age_outside_population_warns():
    with pytest.raises(ValueError, match="sex"):
        bc.estimate_composition(
            bc.SubjectInfo(sex="x", age_years=30, mass_kg=70, height_cm=170), {}
        )
    teen = bc.SubjectInfo(sex="male", age_years=16, mass_kg=60, height_cm=170)
    r = bc.estimate_composition(teen, _m(waist_circ_iliac=75.0, neck_circ=35.0), n_mc=0)
    assert any("outside" in w for w in r.warnings)


def test_indices_and_version_are_reported():
    r = bc.estimate_composition(MALE, _m(waist_circ_who=84.0, hip_circ=96.0), n_mc=0)
    idx = r.indices
    assert idx["bmi"] == pytest.approx(72 / 1.78**2)
    assert idx["whr"] == pytest.approx(84 / 96)
    assert idx["whtr"] == pytest.approx(84 / 178)
    b = idx["bmi"]
    assert b is not None
    assert idx["absi"] == pytest.approx(0.84 / (b ** (2 / 3) * math.sqrt(1.78)))
    assert idx["conicity"] == pytest.approx(0.84 / (0.109 * math.sqrt(72 / 1.78)))
    d = r.to_dict()
    assert d["equations_version"] == bc.EQUATIONS_VERSION
    assert {row["id"] for row in bc.equations_table()} == set(bc.EQUATIONS_BY_ID)


def test_confidence_label_rules():
    assert bc.confidence_label(3.6, qc_passed=True, fallback=None) == "high"
    assert bc.confidence_label(3.6, qc_passed=False, fallback=None) == "medium"
    assert bc.confidence_label(6.0, qc_passed=True, fallback=None) == "low"
    assert bc.confidence_label(3.0, qc_passed=True, fallback="bmi_only") == "low"
