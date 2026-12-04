"""
Unit tests for vaila/vaila_and_jump.py — pure calculation functions.

Update Date: 02 December 2026
Version: 0.4.19

These tests verify each atomic calculation function in isolation,
using known inputs and expected outputs based on physics formulas.
No GUI, no I/O, no external dependencies beyond numpy/pandas.
"""

import math
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

# Ensure the project root is on sys.path so we can import vaila.*
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaila import vaila_and_jump as vaj
from vaila.vaila_and_jump import (
    _cmj_height_quality_check,
    _get_fppa_risk_classification,
    _gravity_consistency_check,
    _iter_jump_data_dirs,
    _jump_context_from_cfg,
    _load_jump_context_from_file,
    _load_jump_context_from_toml,
    _looks_like_vaila_output_csv,
    _lowpass_com,
    _parse_locale_float,
    _team_summary_table,
    calculate_average_power,
    calculate_baseline,
    calculate_force,
    calculate_jump_height,
    calculate_kinematics,
    calculate_kinetic_energy,
    calculate_liftoff_force,
    calculate_potential_energy,
    calculate_power,
    calculate_time_of_flight,
    calculate_velocity,
    identify_jump_phases,
)


# ──────────────────────────────────────────────
# 1. calculate_force
# ──────────────────────────────────────────────
class TestCalculateForce:
    def test_default_gravity(self):
        assert calculate_force(75.0) == pytest.approx(75.0 * 9.81)

    def test_custom_gravity(self):
        assert calculate_force(80.0, gravity=10.0) == pytest.approx(800.0)

    def test_zero_mass(self):
        assert calculate_force(0) == pytest.approx(0.0)

    def test_negative_mass(self):
        # Physics edge case — function should still compute m*g
        assert calculate_force(-50.0) == pytest.approx(-50.0 * 9.81)


# ──────────────────────────────────────────────
# 2. calculate_jump_height
# ──────────────────────────────────────────────
class TestCalculateJumpHeight:
    def test_known_value(self):
        # h = g * t^2 / 8;  t=0.45s => h = 9.81*0.2025/8 = 0.24826...
        expected = 9.81 * 0.45**2 / 8
        assert calculate_jump_height(0.45) == pytest.approx(expected)

    def test_zero_flight(self):
        assert calculate_jump_height(0) == pytest.approx(0.0)

    def test_custom_gravity(self):
        expected = 10.0 * 0.5**2 / 8
        assert calculate_jump_height(0.5, gravity=10.0) == pytest.approx(expected)


# ──────────────────────────────────────────────
# 3. calculate_velocity
# ──────────────────────────────────────────────
class TestCalculateVelocity:
    def test_known_height(self):
        h = 0.25
        expected = math.sqrt(2 * 9.81 * h)
        assert calculate_velocity(h) == pytest.approx(expected)

    def test_zero_height(self):
        assert calculate_velocity(0) == pytest.approx(0.0)

    def test_custom_gravity(self):
        h = 0.30
        g = 10.0
        expected = math.sqrt(2 * g * h)
        assert calculate_velocity(h, gravity=g) == pytest.approx(expected)


# ──────────────────────────────────────────────
# 4. calculate_kinetic_energy
# ──────────────────────────────────────────────
class TestCalculateKineticEnergy:
    def test_known_values(self):
        # KE = 0.5 * m * v^2
        assert calculate_kinetic_energy(75.0, 2.21) == pytest.approx(0.5 * 75.0 * 2.21**2)

    def test_zero_velocity(self):
        assert calculate_kinetic_energy(75.0, 0) == pytest.approx(0.0)

    def test_zero_mass(self):
        assert calculate_kinetic_energy(0, 5.0) == pytest.approx(0.0)


# ──────────────────────────────────────────────
# 5. calculate_potential_energy
# ──────────────────────────────────────────────
class TestCalculatePotentialEnergy:
    def test_known_values(self):
        # PE = m * g * h
        assert calculate_potential_energy(75.0, 0.25) == pytest.approx(75.0 * 9.81 * 0.25)

    def test_zero_height(self):
        assert calculate_potential_energy(75.0, 0) == pytest.approx(0.0)

    def test_custom_gravity(self):
        assert calculate_potential_energy(80.0, 0.30, gravity=10.0) == pytest.approx(
            80.0 * 10.0 * 0.30
        )


# ──────────────────────────────────────────────
# 6. calculate_average_power
# ──────────────────────────────────────────────
class TestCalculateAveragePower:
    def test_known_values(self):
        pe = 184.0
        ct = 0.22
        assert calculate_average_power(pe, ct) == pytest.approx(pe / ct)

    def test_small_contact_time(self):
        pe = 100.0
        ct = 0.01
        assert calculate_average_power(pe, ct) == pytest.approx(10000.0)


# ──────────────────────────────────────────────
# 7. calculate_power
# ──────────────────────────────────────────────
class TestCalculatePower:
    def test_known_values(self):
        force = 735.75
        height = 0.25
        ct = 0.22
        expected = (force * height) / ct
        assert calculate_power(force, height, ct) == pytest.approx(expected)


# ──────────────────────────────────────────────
# 8. calculate_liftoff_force
# ──────────────────────────────────────────────
class TestCalculateLiftoffForce:
    def test_known_values(self):
        m, v, ct = 75.0, 2.21, 0.22
        expected = m * 9.81 + (m * v) / ct
        assert calculate_liftoff_force(m, v, ct) == pytest.approx(expected)

    def test_custom_gravity(self):
        m, v, ct, g = 80.0, 2.5, 0.25, 10.0
        expected = m * g + (m * v) / ct
        assert calculate_liftoff_force(m, v, ct, gravity=g) == pytest.approx(expected)


# ──────────────────────────────────────────────
# 9. calculate_time_of_flight
# ──────────────────────────────────────────────
class TestCalculateTimeOfFlight:
    def test_known_height(self):
        h = 0.25
        expected = math.sqrt(8 * h / 9.81)
        assert calculate_time_of_flight(h) == pytest.approx(expected)

    def test_zero_height(self):
        assert calculate_time_of_flight(0) == pytest.approx(0.0)

    def test_roundtrip_with_jump_height(self):
        """height → time_of_flight → height should give back original height."""
        original_h = 0.30
        tof = calculate_time_of_flight(original_h)
        recovered_h = calculate_jump_height(tof)
        assert recovered_h == pytest.approx(original_h, rel=1e-9)


# ──────────────────────────────────────────────
# 10. TOML context loading
# ──────────────────────────────────────────────
class TestParseLocaleFloat:
    def test_dot_decimal(self):
        assert _parse_locale_float("0.40") == pytest.approx(0.40)

    def test_comma_decimal(self):
        assert _parse_locale_float("0,42") == pytest.approx(0.42)

    def test_leading_dot(self):
        assert _parse_locale_float(".40") == pytest.approx(0.40)

    def test_numeric_input(self):
        assert _parse_locale_float(0.38) == pytest.approx(0.38)


class TestTomlContextLoading:
    def _write_toml(self, path: Path, mass: float, fps: float, shank: float):
        content = f"[jump_context]\nmass_kg = {mass}\nfps = {fps}\nshank_length_m = {shank}\n"
        path.write_text(content, encoding="utf-8")

    def test_load_from_file_valid(self, tmp_path):
        toml_path = tmp_path / "config.toml"
        self._write_toml(toml_path, 75.0, 240.0, 0.40)
        ctx = _load_jump_context_from_file(toml_path)
        assert ctx is not None
        assert ctx["mass_kg"] == pytest.approx(75.0)
        assert ctx["fps"] == pytest.approx(240.0)
        assert ctx["shank_length_m"] == pytest.approx(0.40)

    def test_jump_context_from_cfg_comma_string_shank(self):
        ctx = _jump_context_from_cfg({"mass_kg": 75.0, "fps": 240.0, "shank_length_m": "0,43"})
        assert ctx is not None
        assert ctx["shank_length_m"] == pytest.approx(0.43)

    def test_load_from_file_missing(self):
        ctx = _load_jump_context_from_file("/nonexistent/path.toml")
        assert ctx is None

    def test_load_from_file_invalid_values(self, tmp_path):
        toml_path = tmp_path / "config.toml"
        self._write_toml(toml_path, 0, 0, 0)  # all zeros → should return None
        ctx = _load_jump_context_from_file(toml_path)
        assert ctx is None

    def test_load_from_toml_directory(self, tmp_path):
        toml_path = tmp_path / "vaila_and_jump_config.toml"
        self._write_toml(toml_path, 80.0, 120.0, 0.38)
        ctx = _load_jump_context_from_toml(base_dir=tmp_path)
        assert ctx is not None
        assert ctx["mass_kg"] == pytest.approx(80.0)

    def test_load_from_toml_no_file(self, tmp_path):
        # tmp_path has no config file → falls through to package dir
        # which also shouldn't have one → returns None
        ctx = _load_jump_context_from_toml(base_dir=tmp_path)
        # May return None or find a config in the package dir;
        # we just verify it doesn't crash
        assert ctx is None or isinstance(ctx, dict)


# ──────────────────────────────────────────────
# 11. calculate_baseline
# ──────────────────────────────────────────────
class TestCalculateBaseline:
    def test_with_synthetic_data(self):
        n = 20
        data = pd.DataFrame(
            {
                "right_foot_index_y": np.full(n, 0.85),
                "left_foot_index_y": np.full(n, 0.87),
                "cg_y": np.full(n, 0.50),
            }
        )
        feet_bl, cg_bl = calculate_baseline(data, n_frames=10)
        assert feet_bl == pytest.approx((0.85 + 0.87) / 2)
        assert cg_bl == pytest.approx(0.50)

    def test_with_varying_data(self):
        n = 20
        rng = np.random.default_rng(42)
        rf = rng.normal(0.85, 0.01, n)
        lf = rng.normal(0.87, 0.01, n)
        cg = rng.normal(0.50, 0.01, n)
        data = pd.DataFrame(
            {
                "right_foot_index_y": rf,
                "left_foot_index_y": lf,
                "cg_y": cg,
            }
        )
        feet_bl, cg_bl = calculate_baseline(data, n_frames=10)
        expected_feet = (rf[:10].mean() + lf[:10].mean()) / 2
        assert feet_bl == pytest.approx(expected_feet, rel=1e-6)
        assert cg_bl == pytest.approx(cg[:10].mean(), rel=1e-6)


class TestIdentifyJumpPhases:
    @staticmethod
    def _cmj_with_late_landing_dip():
        cg = np.zeros(120, dtype=float)
        cg[20:36] = np.linspace(0.0, -0.22, 16)
        cg[36:66] = np.linspace(-0.22, 0.52, 30)
        cg[66:90] = np.linspace(0.52, 0.0, 24)
        cg[90:120] = np.linspace(0.0, -0.55, 30)
        return pd.DataFrame({"cg_y_normalized": cg})

    def test_propulsion_is_anchored_before_com_peak(self):
        data = self._cmj_with_late_landing_dip()
        results = identify_jump_phases(data, feet_baseline=0.0, _cg_baseline=0.0, fps=60)

        assert results["propulsion_start_frame"] < results["max_height_frame"]
        assert results["takeoff_frame"] <= results["max_height_frame"]
        assert results["propulsion_start_frame"] < 90
        assert results["ascent_time_s"] > 0

    def test_single_frame_initial_spike_does_not_define_propulsion(self):
        data = self._cmj_with_late_landing_dip()
        data.loc[5, "cg_y_normalized"] = -0.70
        results = identify_jump_phases(data, feet_baseline=0.0, _cg_baseline=0.0, fps=60)

        assert 20 <= results["propulsion_start_frame"] <= 40
        assert results["takeoff_frame"] <= results["max_height_frame"]


class TestCalculateKinematics:
    @staticmethod
    def _valid_lower_limb_data():
        row = {
            "left_hip_x": -1.0,
            "left_hip_y": 2.0,
            "left_knee_x": -0.9,
            "left_knee_y": 1.0,
            "left_ankle_x": -1.2,
            "left_ankle_y": 0.1,
            "right_hip_x": 1.0,
            "right_hip_y": 2.0,
            "right_knee_x": 0.9,
            "right_knee_y": 1.0,
            "right_ankle_x": 1.2,
            "right_ankle_y": 0.1,
            "cg_x": 0.0,
            "cg_y": 1.0,
        }
        return pd.DataFrame([row, row, row])

    def test_squat_fppa_uses_propulsion_start_frame(self):
        data = self._valid_lower_limb_data()
        results = {"fps": 60, "propulsion_start_frame": 1, "landing_frame": 2}

        kinematics = calculate_kinematics(data, results)

        assert kinematics["fppa_left_squat_deg"] is not None
        assert kinematics["fppa_right_squat_deg"] is not None

    def test_squat_fppa_accepts_legacy_squat_frame_alias(self):
        data = self._valid_lower_limb_data()
        results = {"fps": 60, "squat_frame": 1, "landing_frame": 2}

        kinematics = calculate_kinematics(data, results)

        assert kinematics["fppa_left_squat_deg"] is not None
        assert kinematics["fppa_right_squat_deg"] is not None


class TestCmjHeightQualityCheck:
    def test_probable_error_uses_foot_contact_correction(self):
        phase_results = {
            "height_cg_method_m": 1.000291,
            "landing_frame": 78,
            "left_takeoff_frame": 33,
            "right_takeoff_frame": 34,
            "left_landing_frame": 70,
            "right_landing_frame": 69,
        }

        qc = _cmj_height_quality_check(phase_results, fps=59.627)

        assert qc["height_qc_status"] == "probable_error"
        assert qc["height_qc_correction_applied"] is True
        assert qc["height_qc_recommended_source"] == "foot_contact_flight_time"
        assert qc["height_qc_recommended_m"] == pytest.approx(0.423, abs=0.002)
        assert qc["takeoff_frame_foot_contact"] == 34
        assert qc["landing_frame_foot_contact"] == 69

    def test_high_but_plausible_height_is_not_corrected(self):
        phase_results = {
            "height_cg_method_m": 0.70,
            "left_takeoff_frame": 10,
            "right_takeoff_frame": 10,
            "left_landing_frame": 40,
            "right_landing_frame": 40,
        }

        qc = _cmj_height_quality_check(phase_results, fps=60)

        assert qc["height_qc_status"] == "very_high_plausible"
        assert qc["height_qc_correction_applied"] is False
        assert qc["height_qc_recommended_m"] == pytest.approx(0.70)


# ──────────────────────────────────────────────
# 12. Edge cases / consistency checks
# ──────────────────────────────────────────────
class TestEdgeCases:
    def test_energy_conservation(self):
        """At peak height, KE at takeoff ≈ PE at peak (energy conservation)."""
        m = 75.0
        h = 0.25
        v = calculate_velocity(h)
        ke = calculate_kinetic_energy(m, v)
        pe = calculate_potential_energy(m, h)
        assert ke == pytest.approx(pe, rel=1e-9)

    def test_time_of_flight_symmetry(self):
        """Ascending time should equal descending time in ballistic flight."""
        h = 0.30
        tof = calculate_time_of_flight(h)
        # Max height reached at tof/2
        v0 = calculate_velocity(h)
        t_up = v0 / 9.81
        assert t_up == pytest.approx(tof / 2, rel=1e-6)


# ──────────────────────────────────────────────
# 13. Team batch helpers
# ──────────────────────────────────────────────
class TestTeamBatchHelpers:
    def test_looks_like_vaila_output_csv(self):
        assert _looks_like_vaila_output_csv(Path("S01_jump_results_20260101_000000.csv"))
        assert _looks_like_vaila_output_csv(Path("S01_calibrated_20260101_000000.csv"))
        assert _looks_like_vaila_output_csv(Path("S01_jump_timeseries_20260101.csv"))
        assert not _looks_like_vaila_output_csv(Path("salto_mp_norm_savgol.csv"))

    def test_iter_jump_data_dirs_finds_only_configured_folders(self, tmp_path):
        # Athlete folder with TOML + raw CSV → should be found
        a = tmp_path / "S01"
        a.mkdir()
        (a / "S01.csv").write_text("frame_index\n0\n")
        (a / "vaila_and_jump_config.toml").write_text(
            "[jump_context]\nmass_kg = 70\nfps = 30\nshank_length_m = 0.4\n"
        )
        # Folder with CSV but no TOML → ignored
        b = tmp_path / "no_config"
        b.mkdir()
        (b / "data.csv").write_text("frame_index\n0\n")
        # Folder with TOML but only an output CSV → ignored
        c = tmp_path / "only_outputs"
        c.mkdir()
        (c / "vaila_and_jump_config.toml").write_text(
            "[jump_context]\nmass_kg = 70\nfps = 30\nshank_length_m = 0.4\n"
        )
        (c / "x_jump_results_20260101_000000.csv").write_text("a\n1\n")
        # A vailá output directory should be pruned from the walk
        out = tmp_path / "vaila_team_jump_20260101_000000" / "S01"
        out.mkdir(parents=True)
        (out / "vaila_and_jump_config.toml").write_text(
            "[jump_context]\nmass_kg = 70\nfps = 30\nshank_length_m = 0.4\n"
        )
        (out / "S01.csv").write_text("frame_index\n0\n")

        found = _iter_jump_data_dirs(tmp_path)
        assert found == [a]

    def test_team_summary_table_stats(self):
        df = pd.DataFrame(
            [
                {"height_cg_method_m": 0.30, "mass_kg": 70.0},
                {"height_cg_method_m": 0.40, "mass_kg": 80.0},
            ]
        )
        summary = _team_summary_table(df)
        height_row = summary[summary["metric"] == "Jump height (CG raw) [m]"].iloc[0]
        assert int(height_row["n"]) == 2
        assert height_row["mean"] == pytest.approx(0.35)
        assert height_row["min"] == pytest.approx(0.30)
        assert height_row["max"] == pytest.approx(0.40)


# ──────────────────────────────────────────────
# 13. Regression tests for the 2026-08-27 correctness fixes
# ──────────────────────────────────────────────
class TestFppaSignConvention:
    """FPPA must use one anatomical sign convention for both limbs.

    A cross-product sign flips between the left and the right limb for the same
    anatomical direction, so a symmetric posture used to come out with mirrored
    signs (e.g. left -34 deg, right +21 deg) and valgus could not be told from
    varus.
    """

    @staticmethod
    def _posture(left_knee_x, right_knee_x):
        # Subject faces the camera: left hip at +x, right hip at -x, midline x=0.
        row = {
            "left_hip_x": 0.10,
            "left_hip_y": 1.00,
            "left_knee_x": left_knee_x,
            "left_knee_y": 0.55,
            "left_ankle_x": 0.10,
            "left_ankle_y": 0.10,
            "right_hip_x": -0.10,
            "right_hip_y": 1.00,
            "right_knee_x": right_knee_x,
            "right_knee_y": 0.55,
            "right_ankle_x": -0.10,
            "right_ankle_y": 0.10,
            "cg_x": 0.0,
            "cg_y": 0.9,
        }
        return pd.DataFrame([row, row, row])

    def test_symmetric_valgus_is_positive_on_both_sides(self):
        # Both knees pulled towards the midline (x = 0) => valgus on both sides.
        data = self._posture(left_knee_x=0.02, right_knee_x=-0.02)
        results = {"fps": 60, "propulsion_start_frame": 1, "landing_frame": 2}

        kinematics = calculate_kinematics(data, results)

        assert kinematics["fppa_left_squat_deg"] > 0
        assert kinematics["fppa_right_squat_deg"] > 0
        assert kinematics["fppa_left_squat_deg"] == pytest.approx(
            kinematics["fppa_right_squat_deg"], abs=1e-6
        )

    def test_symmetric_varus_is_negative_on_both_sides(self):
        # Both knees pushed away from the midline => varus on both sides.
        data = self._posture(left_knee_x=0.18, right_knee_x=-0.18)
        results = {"fps": 60, "propulsion_start_frame": 1, "landing_frame": 2}

        kinematics = calculate_kinematics(data, results)

        assert kinematics["fppa_left_squat_deg"] < 0
        assert kinematics["fppa_right_squat_deg"] < 0
        assert kinematics["fppa_left_squat_deg"] == pytest.approx(
            kinematics["fppa_right_squat_deg"], abs=1e-6
        )

    def test_knee_angle_is_not_a_copy_of_fppa(self):
        data = self._posture(left_knee_x=0.02, right_knee_x=-0.02)
        results = {"fps": 60, "propulsion_start_frame": 1, "landing_frame": 2}

        kinematics = calculate_kinematics(data, results)

        knee_angle = kinematics["knee_angle_left_squat_deg"]
        fppa = kinematics["fppa_left_squat_deg"]
        # The included hip-knee-ankle angle is near-extended, i.e. near 180 deg,
        # and is a completely different quantity from the FPPA deviation.
        assert knee_angle != pytest.approx(fppa)
        assert 90.0 < knee_angle <= 180.0
        assert knee_angle == pytest.approx(180.0 - abs(fppa), abs=1e-6)

    def test_peak_varus_is_tracked_separately_from_peak_valgus(self):
        # A limb that stays in varus for the whole landing window must not be
        # reported as having a "max valgus" equal to its least-varus frame.
        rows = []
        for knee_offset in (0.16, 0.18, 0.22, 0.19):
            rows.append(
                {
                    "left_hip_x": 0.10,
                    "left_hip_y": 1.00,
                    "left_knee_x": knee_offset,
                    "left_knee_y": 0.55,
                    "left_ankle_x": 0.10,
                    "left_ankle_y": 0.10,
                    "right_hip_x": -0.10,
                    "right_hip_y": 1.00,
                    "right_knee_x": -knee_offset,
                    "right_knee_y": 0.55,
                    "right_ankle_x": -0.10,
                    "right_ankle_y": 0.10,
                    "cg_x": 0.0,
                    "cg_y": 0.9,
                }
            )
        data = pd.DataFrame(rows)
        results = {"fps": 60, "propulsion_start_frame": 0, "landing_frame": 0}

        kinematics = calculate_kinematics(data, results)

        # Never valgus, so the peak "valgus" value stays negative...
        assert kinematics["max_valgus_angle_left_deg"] < 0
        # ...and the true peak excursion is the most-varus frame (index 2).
        assert kinematics["max_varus_frame_left"] == 2
        assert kinematics["max_varus_angle_left_deg"] < kinematics["max_valgus_angle_left_deg"]
        assert kinematics["peak_fppa_deviation_frame_left"] == 2


class TestFppaRiskClassification:
    def test_valgus_and_varus_are_not_collapsed_into_one_label(self):
        valgus_label, _ = _get_fppa_risk_classification(20.0)
        varus_label, _ = _get_fppa_risk_classification(-20.0)

        assert valgus_label != varus_label
        assert "Valgus" in valgus_label
        assert "Varus" in varus_label

    def test_small_deviation_is_good_alignment(self):
        assert _get_fppa_risk_classification(2.0)[0] == "Good Alignment"
        assert _get_fppa_risk_classification(-2.0)[0] == "Good Alignment"


class TestGravityConsistencyCheck:
    @staticmethod
    def _projectile(fps, g, n=60, v0=2.5):
        t = np.arange(n) / fps
        return 1.0 + v0 * t - 0.5 * g * t**2

    def test_correct_calibration_passes(self):
        fps = 240.0
        y = self._projectile(fps, 9.81)

        check = _gravity_consistency_check(y, 0, len(y) - 1, fps)

        assert check["gravity_check_status"] == "ok"
        assert check["gravity_check_g_measured_m_s2"] == pytest.approx(9.81, abs=0.05)

    def test_frame_rate_entered_at_half_the_true_value_is_caught(self):
        # Trajectory really sampled at 240 Hz but analysed as if it were 120 Hz.
        true_fps = 240.0
        y = self._projectile(true_fps, 9.81)

        check = _gravity_consistency_check(y, 0, len(y) - 1, fps=120.0)

        assert check["gravity_check_status"] == "suspect_fps_or_scale"
        # Halving the frame rate quarters the measured g.
        assert check["gravity_check_g_measured_m_s2"] == pytest.approx(9.81 / 4, abs=0.05)
        assert check["gravity_check_fps_implied"] == pytest.approx(true_fps, rel=0.02)

    def test_scale_error_reports_the_correction_factor(self):
        fps = 240.0
        y = self._projectile(fps, 9.81) / 2.0  # metres-per-pixel too small by 2x

        check = _gravity_consistency_check(y, 0, len(y) - 1, fps)

        assert check["gravity_check_status"] == "suspect_fps_or_scale"
        assert check["gravity_check_scale_factor"] == pytest.approx(2.0, rel=0.02)

    def test_short_window_is_reported_as_insufficient(self):
        check = _gravity_consistency_check(np.array([1.0, 1.1, 1.0]), 0, 2, 240.0)

        assert check["gravity_check_status"] == "insufficient_data"


class TestComKinematicsLowpass:
    def test_filter_removes_jitter_but_keeps_the_signal(self):
        fps = 240.0
        t = np.arange(240) / fps
        clean = np.sin(2 * np.pi * 1.5 * t)
        rng = np.random.default_rng(0)
        noisy = clean + rng.normal(0, 0.01, size=clean.shape)

        filtered = _lowpass_com(noisy, fps)

        # Compare on the interior: filtfilt padding distorts the very edges.
        interior = slice(20, -20)
        rms_before = np.sqrt(np.mean((noisy[interior] - clean[interior]) ** 2))
        rms_after = np.sqrt(np.mean((filtered[interior] - clean[interior]) ** 2))
        assert rms_after < rms_before

    def test_returns_input_when_cutoff_exceeds_nyquist(self):
        signal = np.array([0.0, 1.0, 2.0, 3.0])

        assert np.array_equal(_lowpass_com(signal, fps=10.0), signal)


class TestTakeoffReferencedHeight:
    """`height_cg_method_m` measures the CoM peak above STANDING height.

    The jump height is the CoM rise after the feet leave the ground, so the two
    differ by the rise that happens during the push-off. Reporting the standing
    referenced value as the jump height overestimated it.
    """

    def test_qc_prefers_the_takeoff_referenced_height(self):
        phase_results = {
            "height_cg_method_m": 0.40,
            "height_com_takeoff_ref_m": 0.20,
            # 97 frames of flight at 240 fps => g*t^2/8 = 0.20 m, so the two
            # methods agree and no correction is triggered.
            "left_takeoff_frame": 20,
            "right_takeoff_frame": 20,
            "left_landing_frame": 117,
            "right_landing_frame": 117,
        }

        qc = _cmj_height_quality_check(phase_results, fps=240)

        assert qc["height_qc_recommended_source"] == "com_takeoff_ref"
        assert qc["height_qc_recommended_m"] == pytest.approx(0.20)
        assert qc["height_qc_comparison_source"] == "height_com_takeoff_ref_m"

    def test_agreeing_methods_produce_a_small_discrepancy(self):
        # 48 frames of flight at 240 fps => 0.2 s => g*t^2/8 = 0.049 m.
        phase_results = {
            "height_cg_method_m": 0.25,
            "height_com_takeoff_ref_m": 0.049,
            "left_takeoff_frame": 20,
            "right_takeoff_frame": 20,
            "left_landing_frame": 68,
            "right_landing_frame": 68,
        }

        qc = _cmj_height_quality_check(phase_results, fps=240)

        assert qc["height_qc_discrepancy_m"] == pytest.approx(0.0, abs=0.005)
        assert qc["height_qc_correction_applied"] is False


class TestEnergyBookkeeping:
    def test_potential_and_kinetic_energy_are_the_same_energy(self):
        # v_takeoff is derived from h, so KE at take-off == PE at the apex.
        mass, height = 80.0, 0.35
        velocity = calculate_velocity(height)

        potential = calculate_potential_energy(mass, height)
        kinetic = calculate_kinetic_energy(mass, velocity)

        assert kinetic == pytest.approx(potential)
        # Therefore the total mechanical energy of the jump is m*g*h, NOT their sum.
        assert potential == pytest.approx(mass * 9.81 * height)


# ──────────────────────────────────────────────
# Synthetic CMJ in pixels (vertical-reference scale)
# ──────────────────────────────────────────────
_LANDMARK_HEIGHTS_M = {  # standing height above the floor of a 1.1 m-eye-level child
    "nose": 1.07,
    "left_eye_inner": 1.10,
    "left_eye": 1.10,
    "left_eye_outer": 1.10,
    "right_eye_inner": 1.10,
    "right_eye": 1.10,
    "right_eye_outer": 1.10,
    "left_ear": 1.09,
    "right_ear": 1.09,
    "mouth_left": 1.03,
    "mouth_right": 1.03,
    "left_shoulder": 0.95,
    "right_shoulder": 0.95,
    "left_elbow": 0.75,
    "right_elbow": 0.75,
    "left_wrist": 0.58,
    "right_wrist": 0.58,
    "left_pinky": 0.52,
    "right_pinky": 0.52,
    "left_index": 0.52,
    "right_index": 0.52,
    "left_thumb": 0.53,
    "right_thumb": 0.53,
    "left_hip": 0.62,
    "right_hip": 0.62,
    "left_knee": 0.33,
    "right_knee": 0.33,
    "left_ankle": 0.07,
    "right_ankle": 0.07,
    "left_heel": 0.03,
    "right_heel": 0.03,
    "left_foot_index": 0.02,
    "right_foot_index": 0.02,
}
_LANDMARK_X_M = {
    "left": 0.10,
    "right": -0.10,
}
_FPS = 119.88
_MPP = 0.0029
_FLOOR_ROW = 1000.0
_SPOT_X = 960.0
_W, _H = 1920, 1080
_TRUE_RISE_M = 0.20
_G = 9.81


def _scale_dict():
    return {
        "source": "vertical_reference",
        "meters_per_pixel": _MPP,
        "floor_row_px": _FLOOR_ROW,
        "spot_x_px": _SPOT_X,
        "video_width_px": _W,
        "video_height_px": _H,
        "calibration_video": "calib.mp4",
        "fit_residual_mm": 0.8,
        "rod_angle_deg": 0.3,
        "n_points": 40,
    }


def _synthetic_cmj(seed=0, noise_px=0.5, takeoff_frac=0.5, com_gain=None):
    """MediaPipe-like CMJ in PIXELS.

    Quiet stance, countermovement (CoM down), propulsion with the feet on the floor,
    then a rigid projectile with a true CoM rise of exactly 0.20 m, landing, recovery.
    Returns (DataFrame, info) with the exact foot-off/contact frames.
    """
    rng = np.random.default_rng(seed)
    v0 = math.sqrt(2 * _G * _TRUE_RISE_M)
    flight_s = 2 * v0 / _G
    n0 = int(round(1.35 * _FPS))
    t0 = (n0 - takeoff_frac) / _FPS  # foot-off instant (inside the frame before n0)
    t1 = t0 + flight_s
    n_frames = int(round((t1 + 1.6) * _FPS))
    t = np.arange(n_frames) / _FPS
    t_down, t_bottom, s_bottom, s_to = 0.6, 1.05, -0.15, 0.05

    s = np.zeros(n_frames)
    d = np.zeros(n_frames)
    for i, ti in enumerate(t):
        if ti < t_down:
            s[i] = 0.0
        elif ti < t_bottom:
            s[i] = s_bottom * 0.5 * (1 - math.cos(math.pi * (ti - t_down) / (t_bottom - t_down)))
        elif ti < t0:
            s[i] = s_bottom + (s_to - s_bottom) * 0.5 * (
                1 - math.cos(math.pi * (ti - t_bottom) / (t0 - t_bottom))
            )
        elif ti < t1:
            s[i] = s_to
            tau = ti - t0
            d[i] = v0 * tau - 0.5 * _G * tau**2
        elif ti < t1 + 0.35:
            s[i] = s_to + (-0.10 - s_to) * 0.5 * (1 - math.cos(math.pi * (ti - t1) / 0.35))
        elif ti < t1 + 0.85:
            s[i] = -0.10 * 0.5 * (1 + math.cos(math.pi * (ti - t1 - 0.35) / 0.5))
        else:
            s[i] = 0.0

    cols: dict[str, np.ndarray] = {"frame_index": np.arange(n_frames)}
    weights = {}
    for name, h0 in _LANDMARK_HEIGHTS_M.items():
        w = float(np.clip((h0 - 0.07) / 0.55, 0.0, 1.0))
        weights[name] = w
        side = _LANDMARK_X_M["left"] if name.startswith("left") else _LANDMARK_X_M["right"]
        if name == "nose":
            side = 0.0
        height_m = h0 + w * s + d
        cols[f"{name}_x"] = _SPOT_X + side / _MPP + rng.normal(0, noise_px, n_frames)
        cols[f"{name}_y"] = _FLOOR_ROW - height_m / _MPP + rng.normal(0, noise_px, n_frames)
        cols[f"{name}_z"] = rng.normal(0, 0.002, n_frames)
    df = pd.DataFrame(cols)
    if com_gain is not None:
        # External (3D body-model-like) CoM: 0.60 m high with a scaled dynamic part.
        com_m = 0.60 + com_gain * (0.7 * s + d)
        df["cg_x"] = _SPOT_X + rng.normal(0, noise_px, n_frames)
        df["cg_y"] = _FLOOR_ROW - com_m / _MPP + rng.normal(0, noise_px, n_frames)
    first_contact = int(np.ceil(t1 * _FPS))
    info = {"takeoff_frame": n0, "landing_frame": first_contact, "t0": t0, "t1": t1}
    return df, info


def _run_synthetic(tmp_path, df, name, *, coords="pixel", scale=None, **kwargs):
    csv = tmp_path / f"{name}.csv"
    df.to_csv(csv, index=False)
    out = tmp_path / f"out_{name}"
    out.mkdir()
    kwargs.setdefault("context", {"mass_kg": 30.0, "fps": _FPS})
    ok = vaj.process_mediapipe_data(
        str(csv), str(out), coords=coords, scale=_scale_dict() if scale is None else scale, **kwargs
    )
    assert ok is True
    return pd.read_csv(next(out.glob("*_jump_results_*.csv"))).iloc[0]


def _opts(refine):
    return vaj._jump_phase_options_from_cfg({"foot_event_refine": refine})


@pytest.fixture(scope="module", autouse=False)
def light_rendering():
    """Skip the expensive figure/GIF rendering; computation and CSV/HTML export still run."""
    mp = pytest.MonkeyPatch()
    for name in (
        "generate_normalized_diagnostic_plot",
        "plot_jump_phases_analysis",
        "plot_jump_cg_feet_analysis",
    ):
        mp.setattr(vaj, name, lambda *a, **kw: "")
    for name in ("generate_jump_plots", "plot_valgus_event"):
        mp.setattr(vaj, name, lambda *a, **kw: [])
    for name in (
        "generate_jump_animation_gif",
        "plot_jump_stickfigures_subplot",
        "plot_jump_stickfigures_with_cg",
        "plot_valgus_ratio",
        "plot_fppa_time_series",
    ):
        mp.setattr(vaj, name, lambda *a, **kw: None)
    yield
    mp.undo()


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory, light_rendering):
    tmp = tmp_path_factory.mktemp("vref")
    df, info = _synthetic_cmj()
    ctx_before = vaj._JUMP_CONTEXT
    refined = _run_synthetic(tmp, df, "refined", phase_options=_opts(True))
    raw = _run_synthetic(tmp, df, "raw", phase_options=_opts(False))
    assert vaj._JUMP_CONTEXT is ctx_before  # an explicit context never touches the global
    return {"tmp": tmp, "df": df, "info": info, "refined": refined, "raw": raw}


def _to_metric(df):
    """The synthetic pixel CMJ as metres, y up (what a monocular depth backend returns)."""
    out = df.copy()
    for col in [c for c in out.columns if c.endswith("_x")]:
        out[col] = (out[col] - _SPOT_X) * _MPP
    for col in [c for c in out.columns if c.endswith("_y")]:
        out[col] = (_FLOOR_ROW - out[col]) * _MPP
    return out


class TestMetricCoords:
    """coords="metric": metres in, nothing scaled; the scale provenance is the depth network."""

    SCALE = {
        "source": "monocular_depth",
        "depth_model": "yolo26l-depth.pt",
        "focal_px": 2203.0,
        "focal_source": "guess: image diagonal",
        "meters_per_pixel": 0.00221,
    }

    def test_metric_input_gives_the_true_rise_and_valid_gravity(self, synthetic):
        metric = _to_metric(synthetic["df"])
        row = _run_synthetic(
            synthetic["tmp"],
            metric,
            "metric",
            coords="metric",
            scale=self.SCALE,
            phase_options=_opts(True),
        )
        assert abs(row["height_com_takeoff_ref_m"] - _TRUE_RISE_M) < 0.01
        assert abs(row["height_foot_contact_method_m"] - _TRUE_RISE_M) < 0.015
        assert row["gravity_check_status"] == "ok"
        assert row["gravity_check_g_measured_m_s2"] == pytest.approx(9.81, rel=0.05)
        assert row["conversion_factor"] == pytest.approx(1.0)
        ref = synthetic["refined"]
        for key in ("height_com_takeoff_ref_m", "height_foot_contact_method_m"):
            assert row[key] == pytest.approx(ref[key], abs=1e-3)  # same data as the pixel run

    def test_metric_provenance_is_recorded_and_not_the_pole(self, synthetic):
        row = _run_synthetic(
            synthetic["tmp"],
            _to_metric(synthetic["df"]),
            "metric_prov",
            coords="metric",
            scale=self.SCALE,
            phase_options=_opts(True),
        )
        assert row["scale_method"] == "monocular_depth"
        assert row["scale_depth_model"] == "yolo26l-depth.pt"
        assert row["scale_focal_px"] == pytest.approx(2203.0)
        assert row["meters_per_pixel"] == pytest.approx(0.00221)
        report = next((synthetic["tmp"] / "out_metric_prov").glob("*_report_*.html")).read_text()
        assert "monocular depth network (not the pole)" in report
        assert "vertical reference (calibration video)" not in report
        assert "yolo26l-depth.pt" in report

    def test_metric_without_scale_defaults_to_monocular_depth(self, synthetic, tmp_path):
        csv = tmp_path / "m.csv"
        _to_metric(synthetic["df"]).to_csv(csv, index=False)
        out = tmp_path / "out_m"
        out.mkdir()
        ok = vaj.process_mediapipe_data(
            str(csv),
            str(out),
            coords="metric",
            context={"mass_kg": 30.0, "fps": _FPS},
            phase_options=_opts(True),
        )
        assert ok is True
        row = pd.read_csv(next(out.glob("*_jump_results_*.csv"))).iloc[0]
        assert row["scale_method"] == "monocular_depth"
        assert abs(row["height_com_takeoff_ref_m"] - _TRUE_RISE_M) < 0.01

    def test_unknown_coords_is_rejected_with_the_three_options(self, synthetic, tmp_path):
        csv = tmp_path / "x.csv"
        synthetic["df"].to_csv(csv, index=False)
        # process_mediapipe_data reports errors by returning False after printing them
        ok = vaj.process_mediapipe_data(
            str(csv), str(tmp_path), coords="meters", context={"mass_kg": 30.0, "fps": _FPS}
        )
        assert ok is False


class TestVerticalReferenceScale:
    def test_gravity_check_validates_the_scale(self, synthetic):
        row = synthetic["refined"]
        assert row["gravity_check_status"] == "ok"
        assert row["gravity_check_g_measured_m_s2"] == pytest.approx(9.81, rel=0.05)

    def test_com_takeoff_referenced_height_is_the_true_rise(self, synthetic):
        assert abs(synthetic["refined"]["height_com_takeoff_ref_m"] - _TRUE_RISE_M) < 0.01

    def test_foot_contact_height_with_refinement(self, synthetic):
        assert abs(synthetic["refined"]["height_foot_contact_method_m"] - _TRUE_RISE_M) < 0.015

    def test_unrefined_foot_events_under_estimate_the_jump(self, synthetic):
        refined = synthetic["refined"]["height_foot_contact_method_m"]
        raw = synthetic["raw"]["height_foot_contact_method_m"]
        assert raw < refined - 0.008
        assert (
            synthetic["raw"]["height_com_takeoff_ref_m"]
            < (synthetic["refined"]["height_com_takeoff_ref_m"])
        )
        assert synthetic["raw"]["foot_event_tolerance_m"] == pytest.approx(0.02)

    def test_refined_events_enclose_the_raw_crossings(self, synthetic):
        r = synthetic["refined"]
        assert r["left_takeoff_frame"] <= r["left_takeoff_frame_thr2cm"]
        assert r["left_landing_frame"] >= r["left_landing_frame_thr2cm"]
        assert r["foot_event_refine"]
        assert 0.005 <= r["foot_event_tolerance_m"] < 0.02
        assert r["foot_event_source"] == "keypoints"

    def test_results_carry_the_scale_provenance(self, synthetic):
        r = synthetic["refined"]
        assert r["scale_method"] == "vertical_reference"
        assert r["meters_per_pixel"] == pytest.approx(_MPP)
        assert r["calibration_video"] == "calib.mp4"
        assert r["fit_residual_mm"] == pytest.approx(0.8)
        assert r["rod_angle_deg"] == pytest.approx(0.3)
        assert r["com_model"] == "winter2009_2d"
        assert r["conversion_factor"] == pytest.approx(1.0)
        report = next((synthetic["tmp"] / "out_refined").glob("*_report_*.html")).read_text()
        assert "<h2>Calibration</h2>" in report
        assert "independent validation" in report

    def test_normalized_coordinates_give_the_same_heights(self, synthetic):
        tmp = synthetic["tmp"]
        df = synthetic["df"].copy()
        for col in df.columns:
            if col.endswith("_x"):
                df[col] = df[col] / _W
            elif col.endswith("_y"):
                df[col] = df[col] / _H
        norm = _run_synthetic(tmp, df, "norm", coords="normalized", phase_options=_opts(True))
        ref = synthetic["refined"]
        for key in ("height_com_takeoff_ref_m", "height_foot_contact_method_m"):
            assert norm[key] == pytest.approx(ref[key], abs=1e-3)

    def test_scale_object_with_to_scale_dict(self, synthetic):
        class _Calib:
            def to_scale_dict(self):
                return _scale_dict()

        row = _run_synthetic(
            synthetic["tmp"], synthetic["df"], "obj", scale=_Calib(), phase_options=_opts(True)
        )
        assert row["height_com_takeoff_ref_m"] == pytest.approx(
            synthetic["refined"]["height_com_takeoff_ref_m"], abs=1e-9
        )

    def test_real_calibration_object_and_toml_context(self, synthetic):
        calib_mod = pytest.importorskip("vaila.cmj_calibration")
        points = [(_SPOT_X, _FLOOR_ROW), (_SPOT_X, _FLOOR_ROW - 1.0 / _MPP)]
        calib = calib_mod.VerticalCalibration.from_points(
            "calib.mp4", 0, _W, _H, points, [0.0, 1.0], point0_on_floor=True
        )
        ref = synthetic["refined"]
        row = _run_synthetic(
            synthetic["tmp"], synthetic["df"], "calobj", scale=calib, phase_options=_opts(True)
        )
        assert row["scale_method"] == "vertical_reference"
        assert row["height_com_takeoff_ref_m"] == pytest.approx(
            ref["height_com_takeoff_ref_m"], abs=2e-3
        )
        # Same calibration resolved from the TOML named in [jump_context], no explicit scale.
        folder = synthetic["tmp"] / "toml_ctx"
        folder.mkdir()
        calib.save_toml(folder / "vaila_cmj_calibration.toml")
        csv = folder / "trial.csv"
        synthetic["df"].to_csv(csv, index=False)
        out = folder / "out"
        out.mkdir()
        ctx = vaj._jump_context_from_cfg(
            {"mass_kg": 30, "fps": _FPS, "scale_method": "vertical_reference"}
        )
        assert vaj.process_mediapipe_data(
            str(csv), str(out), context=ctx, coords="pixel", phase_options=_opts(True)
        )
        from_toml = pd.read_csv(next(out.glob("*_jump_results_*.csv"))).iloc[0]
        assert from_toml["height_com_takeoff_ref_m"] == pytest.approx(
            row["height_com_takeoff_ref_m"], abs=1e-6
        )

    def test_provided_com_is_used(self, synthetic):
        tmp = synthetic["tmp"]
        df, _ = _synthetic_cmj(com_gain=0.5)
        row = _run_synthetic(tmp, df, "provided", phase_options=_opts(True))
        assert row["com_model"] == "provided"
        # The provided CoM rises 0.10 m in flight (gain 0.5), not the 0.20 m of the
        # Winter model computed from the keypoints.
        assert abs(row["height_com_takeoff_ref_m"] - 0.5 * _TRUE_RISE_M) < 0.01

    def test_external_foot_events_override_the_keypoints(self, synthetic):
        info = synthetic["info"]
        row = _run_synthetic(
            synthetic["tmp"],
            synthetic["df"],
            "external",
            phase_options=_opts(True),
            foot_events={
                "takeoff_frame": info["takeoff_frame"],
                "landing_frame": info["landing_frame"],
                "source": "sam3_silhouette",
            },
        )
        assert abs(row["height_foot_contact_method_m"] - _TRUE_RISE_M) < 0.005
        assert row["foot_event_source"] == "sam3_silhouette"
        assert row["left_takeoff_frame"] == info["takeoff_frame"]
        assert row["right_landing_frame"] == info["landing_frame"]
        assert row["left_takeoff_frame_keypoints"] == synthetic["refined"]["left_takeoff_frame"]
        assert abs(row["height_com_takeoff_ref_m"] - _TRUE_RISE_M) < 0.01

    def test_invalid_scale_returns_false(self, synthetic):
        csv = synthetic["tmp"] / "bad.csv"
        synthetic["df"].to_csv(csv, index=False)
        out = synthetic["tmp"] / "out_bad"
        out.mkdir()
        ok = vaj.process_mediapipe_data(
            str(csv),
            str(out),
            context={"mass_kg": 30.0, "fps": _FPS},
            scale={"meters_per_pixel": 0.0, "video_width_px": 1, "video_height_px": 1},
            coords="pixel",
        )
        assert ok is False


class TestScaleMethodContext:
    def test_shank_config_returns_exactly_the_legacy_dict(self):
        ctx = _jump_context_from_cfg({"mass_kg": 75, "fps": 240, "shank_length_m": 0.4})
        assert ctx == {"mass_kg": 75.0, "fps": 240.0, "shank_length_m": 0.4}
        explicit = _jump_context_from_cfg(
            {"mass_kg": 75, "fps": 240, "shank_length_m": 0.4, "scale_method": "shank"}
        )
        assert explicit == ctx

    def test_vertical_reference_without_shank(self):
        ctx = _jump_context_from_cfg(
            {"mass_kg": 30, "fps": 119.88, "scale_method": "vertical_reference"}
        )
        assert ctx is not None
        assert ctx["scale_method"] == "vertical_reference"
        assert "shank_length_m" not in ctx
        assert ctx["calibration_toml"] == "vaila_cmj_calibration.toml"

    def test_vertical_reference_with_shank_and_calibration_file(self):
        ctx = _jump_context_from_cfg(
            {
                "mass_kg": 30,
                "fps": 119.88,
                "shank_length_m": 0.31,
                "scale_method": "vertical_reference",
                "calibration_toml": "my_calib.toml",
            }
        )
        assert ctx is not None
        assert ctx["shank_length_m"] == pytest.approx(0.31)
        assert ctx["calibration_toml"] == "my_calib.toml"

    def test_vertical_reference_still_needs_mass_and_fps(self):
        assert (
            _jump_context_from_cfg({"mass_kg": 0, "fps": 120, "scale_method": "vertical_reference"})
            is None
        )
        assert (
            _jump_context_from_cfg({"mass_kg": 30, "fps": 0, "scale_method": "vertical_reference"})
            is None
        )

    def test_unknown_scale_method_is_rejected(self):
        assert (
            _jump_context_from_cfg(
                {"mass_kg": 30, "fps": 120, "shank_length_m": 0.4, "scale_method": "magic"}
            )
            is None
        )

    def test_loaded_from_toml_file(self, tmp_path):
        toml_path = tmp_path / "config.toml"
        toml_path.write_text(
            '[jump_context]\nmass_kg = 30\nfps = 119.88\nscale_method = "vertical_reference"\n',
            encoding="utf-8",
        )
        ctx = _load_jump_context_from_file(toml_path)
        assert ctx is not None and ctx["scale_method"] == "vertical_reference"

    def test_foot_event_refine_option_parsing(self):
        assert vaj._jump_phase_options_from_cfg(None)["foot_event_refine"] is True
        assert (
            vaj._jump_phase_options_from_cfg({"foot_event_refine": False})["foot_event_refine"]
            is False
        )
        assert (
            vaj._jump_phase_options_from_cfg({"foot_event_refine": "no"})["foot_event_refine"]
            is False
        )

    def test_qc_note_mentions_the_calibration_in_vertical_reference_mode(self):
        phase_results = {
            "height_cg_method_m": 0.95,
            "height_com_takeoff_ref_m": 0.95,
            "left_takeoff_frame": None,
            "right_takeoff_frame": None,
        }
        shank = _cmj_height_quality_check(phase_results, fps=240)
        vref = _cmj_height_quality_check(phase_results, fps=240, scale_method="vertical_reference")
        shank_note = str(shank["height_qc_note"])
        vref_note = str(vref["height_qc_note"])
        assert "shank_length_m" in shank_note
        assert "shank_length_m" not in vref_note
        assert "vertical-reference calibration" in vref_note


_FIXTURE_CSV = Path(__file__).parent / "vaila_and_jump/vaila_mediapipe/salto_mp_norm_savgol.csv"


@pytest.mark.usefixtures("light_rendering")
class TestShankModeRegression:
    """Golden values captured by running the pre-change HEAD code on the sample CSV."""

    def test_shank_path_unchanged_with_raw_foot_events(self, tmp_path):
        out = tmp_path / "out"
        out.mkdir()
        ok = vaj.process_mediapipe_data(
            str(_FIXTURE_CSV),
            str(out),
            phase_options=_opts(False),
            context={"mass_kg": 75.0, "fps": 240.0, "shank_length_m": 0.40},
        )
        assert ok is True
        row = pd.read_csv(next(out.glob("*_jump_results_*.csv"))).iloc[0]
        golden = {
            "height_cg_method_m": 0.348161,
            "height_com_takeoff_ref_m": 0.171065,
            "gravity_check_g_measured_m_s2": 605.368784,
            "max_power_W": 256296.553515,
            "takeoff_frame": 99,
            "landing_frame": 116,
            "left_takeoff_frame": 102,
            "right_takeoff_frame": 101,
            "left_landing_frame": 114,
            "right_landing_frame": 115,
            "conversion_factor": 3.505318,
        }
        for key, expected in golden.items():
            assert row[key] == pytest.approx(expected, rel=1e-6), key
        assert row["scale_method"] == "shank"
        assert row["com_model"] == "winter2009_2d"
        assert row["foot_event_refine"] == False  # noqa: E712 (numpy bool from CSV)

    def test_refinement_only_moves_events_outwards_on_the_sample(self, tmp_path):
        rows = {}
        for refine in (False, True):
            out = tmp_path / f"out_{int(refine)}"
            out.mkdir()
            assert vaj.process_mediapipe_data(
                str(_FIXTURE_CSV),
                str(out),
                phase_options=_opts(refine),
                context={"mass_kg": 75.0, "fps": 240.0, "shank_length_m": 0.40},
            )
            rows[refine] = pd.read_csv(next(out.glob("*_jump_results_*.csv"))).iloc[0]
        assert rows[True]["left_takeoff_frame"] <= rows[False]["left_takeoff_frame"]
        assert rows[True]["left_landing_frame"] >= rows[False]["left_landing_frame"]
        assert rows[True]["left_takeoff_frame_thr2cm"] == rows[False]["left_takeoff_frame"]

    def test_shank_scale_measured_in_pixel_units_with_image_size(self, tmp_path):
        out = tmp_path / "out_px"
        out.mkdir()
        ctx = {
            "mass_kg": 75.0,
            "fps": 240.0,
            "shank_length_m": 0.40,
            "image_width_px": 1920,
            "image_height_px": 1080,
        }
        assert vaj.process_mediapipe_data(
            str(_FIXTURE_CSV), str(out), phase_options=_opts(False), context=ctx
        )
        row = pd.read_csv(next(out.glob("*_jump_results_*.csv"))).iloc[0]
        assert row["conversion_factor_unit"] == "px"
        # metres per pixel of a ~0.4 m shank that spans roughly 100-400 px
        assert 0.0005 < row["conversion_factor_m_per_unit"] < 0.01
