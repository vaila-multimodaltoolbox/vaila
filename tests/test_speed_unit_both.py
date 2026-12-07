"""
Version: 0.4.19
Update Date: 07 December 2026

Tests of the three-state speed display unit (``both`` / ``m/s`` / ``km/h``) of
``vaila/quickmeasure.py``. The unit is DISPLAY ONLY: stored result values, CSVs and
exports stay in m/s. ``both`` reads ``11.2 m/s (40.3 km/h)``.
"""

import os
from pathlib import Path

import pandas as pd
import pytest

from vaila.quickmeasure import (
    SPEED_DISPLAY_UNITS,
    SPEED_UNIT_CYCLE,
    QuickMeasureCalibration,
    QuickMeasureSession,
    draw_quickmeasure_overlay,
    format_accel,
    format_result,
    format_speed,
    next_speed_unit,
    speed_unit_button_label,
    speed_unit_title,
)

FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "fixtures", "quickmeasure")


def _session(**kwargs) -> QuickMeasureSession:
    calib = QuickMeasureCalibration.from_dlt2d_file(os.path.join(FIXTURES_DIR, "sample.dlt2d"))
    return QuickMeasureSession(calibration=calib, **kwargs)


def _velocity_session() -> tuple[QuickMeasureSession, dict]:
    session = _session(fps=5.0)
    session.add_point(0, 100, 100)
    session.add_point(5, 200, 100)  # 1 m in 1 s -> 1 m/s
    return session, session.measure("velocity")


# ------------------------------------------------------------------ format_speed / accel
def test_format_speed_three_states():
    assert format_speed(11.2, unit="both") == "11.2 m/s (40.3 km/h)"
    assert format_speed(10.0, unit="both", digits=1) == "10.0 m/s (36.0 km/h)"
    assert format_speed(10.0, unit="m/s", digits=1) == "10.0 m/s"
    assert format_speed(10.0, unit="km/h", digits=1) == "36.0 km/h"
    assert format_speed(1.0, unit="both", digits=3) == "1.000 m/s (3.600 km/h)"


def test_format_speed_default_is_both_and_unknown_behaves_like_both():
    assert format_speed(10.0) == "10.0 m/s (36.0 km/h)"
    assert format_speed(10.0, unit="mph") == "10.0 m/s (36.0 km/h)"
    assert format_accel(1.0) == "1.0 m/s² (3.6 km/h/s)"
    assert format_accel(1.0, unit="") == "1.0 m/s² (3.6 km/h/s)"


def test_format_speed_nan_is_dash_in_every_state():
    for unit in ("both", "m/s", "km/h", "other"):
        assert format_speed(float("nan"), unit=unit) == "—"
        assert format_accel(float("inf"), unit=unit) == "—"


def test_format_accel_three_states():
    assert format_accel(1.0, unit="both", digits=1) == "1.0 m/s² (3.6 km/h/s)"
    assert format_accel(1.0, unit="m/s", digits=1) == "1.0 m/s²"
    assert format_accel(1.0, unit="km/h", digits=1) == "3.6 km/h/s"


# ------------------------------------------------------------------ cycle and labels
def test_speed_unit_cycle_of_three_and_unknown():
    assert SPEED_UNIT_CYCLE == ("both", "m/s", "km/h")
    assert next_speed_unit("both") == "m/s"
    assert next_speed_unit("m/s") == "km/h"
    assert next_speed_unit("km/h") == "both"
    for bad in ("", "mph", None, 3):
        assert next_speed_unit(bad) == "both"  # type: ignore[arg-type]


def test_speed_display_units_keeps_its_old_members():
    assert "m/s" in SPEED_DISPLAY_UNITS and "km/h" in SPEED_DISPLAY_UNITS


def test_speed_unit_titles_and_button_labels():
    assert speed_unit_title("both") == "m/s · km/h"
    assert speed_unit_title("m/s") == "m/s"
    assert speed_unit_title("km/h") == "km/h"
    assert speed_unit_title("weird") == "m/s · km/h"
    assert speed_unit_button_label("both") == "Spd: m/s · km/h"
    assert speed_unit_button_label("m/s") == "Spd: m/s"
    assert speed_unit_button_label("km/h") == "Spd: km/h"
    assert speed_unit_button_label("both", compact=True) == "m/s·km/h"
    assert speed_unit_button_label("m/s", compact=True) == "m/s"
    assert speed_unit_button_label("km/h", compact=True) == "km/h"
    assert speed_unit_button_label("zzz") == "Spd: m/s · km/h"


# ------------------------------------------------------------------ format_result
def test_format_result_velocity_both_and_old_literals():
    _, result = _velocity_session()
    assert result["unit"] == "m/s"
    assert "1.0000 m/s (3.6000 km/h)" in format_result(result, speed_unit="both")
    assert "1.0000 m/s (3.6000 km/h)" in format_result(result)  # default is both
    # m/s and km/h: byte-identical to the pre-existing behaviour.
    assert format_result(result, speed_unit="m/s").startswith("Velocity: 1.0000 m/s")
    assert "(3.6000" not in format_result(result, speed_unit="m/s")
    assert "3.6000 km/h" in format_result(result, speed_unit="km/h")
    assert "m/s" not in format_result(result, speed_unit="km/h")


def test_format_result_acceleration_both():
    accel = {"type": "acceleration", "value": 2.0, "unit": "m/s^2"}
    assert format_result(accel, speed_unit="both") == "Acceleration: 2.0000 m/s^2 (7.2000 km/h/s)"
    assert "7.2000 km/h/s" in format_result(accel, speed_unit="km/h")
    assert format_result(accel, speed_unit="m/s") == "Acceleration: 2.0000 m/s^2"


def test_format_result_uncertainty_follows_two_unit_format():
    res = {
        "type": "velocity",
        "value": 2.0,
        "unit": "m/s",
        "extra": {"uncertainty": 0.5, "length_unit": "m"},
    }
    assert format_result(res, speed_unit="m/s") == "Velocity: 2.0000 m/s ± 0.5"
    assert format_result(res, speed_unit="km/h") == "Velocity: 7.2000 km/h ± 1.8"
    assert (
        format_result(res, speed_unit="both")
        == "Velocity: 2.0000 m/s (7.2000 km/h) ± 0.5 (1.8 km/h)"
    )
    # a non-speed result keeps its unitless bound
    dist = {"type": "distance", "value": 2.0, "unit": "m", "extra": {"uncertainty": 0.5}}
    assert format_result(dist, speed_unit="both") == "Distance: 2.0000 m ± 0.5"


def test_format_result_plane_point_extras_both():
    res = {
        "type": "plane_point",
        "value": 1.0,
        "unit": "m",
        "extra": {"length_unit": "m", "s": 3.0, "speed": 2.0, "accel": 1.0},
    }
    both = format_result(res, speed_unit="both")
    assert "speed 2.000 m/s (7.200 km/h)" in both
    assert "accel 1.000 m/s^2 (3.600 km/h/s)" in both
    kmh = format_result(res, speed_unit="km/h")
    assert "speed 7.200 km/h" in kmh and "accel 3.600 km/h/s" in kmh
    ms = format_result(res, speed_unit="m/s")
    assert "speed 2.000 m/s" in ms and "km/h" not in ms and "accel 1.000 m/s^2" in ms
    # extras in pixels are not speeds: unchanged in every state
    px = {**res, "extra": {**res["extra"], "length_unit": "px"}}
    for unit in ("both", "m/s", "km/h"):
        assert "speed 2.000 px/s" in format_result(px, speed_unit=unit)


def test_format_result_event_mean_speed_both():
    res = {
        "type": "event",
        "value": 0.4,
        "unit": "s",
        "extra": {"length_unit": "m", "speed": 5.0},
    }
    assert "mean speed 5.000 m/s (18.000 km/h)" in format_result(res, speed_unit="both")
    assert "mean speed 18.000 km/h" in format_result(res, speed_unit="km/h")
    assert "mean speed 5.000 m/s" in format_result(res, speed_unit="m/s")
    assert "km/h" not in format_result(res, speed_unit="m/s")


def test_format_result_non_speed_types_unchanged_by_the_unit():
    for res in (
        {"type": "distance", "value": 5.0, "unit": "px"},
        {"type": "height_line", "value": 2.44, "unit": "m"},
        {"type": "angle", "value": 90.0, "unit": "deg"},
    ):
        base = format_result(res, speed_unit="m/s")
        assert format_result(res, speed_unit="both") == base
        assert format_result(res, speed_unit="km/h") == base


def test_format_result_does_not_mutate_the_stored_result():
    session, result = _velocity_session()
    before = (result["value"], result["unit"], dict(result.get("extra") or {}))
    for unit in ("both", "m/s", "km/h"):
        format_result(result, speed_unit=unit)
    assert (result["value"], result["unit"], dict(result.get("extra") or {})) == before
    assert session.results[-1]["value"] == before[0]
    assert session.results[-1]["unit"] == "m/s"


# ------------------------------------------------------------------ overlay badge
def _badge_texts(speed_unit: str | None) -> list[str]:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    pygame.font.init()
    font = pygame.font.Font(None, 18)
    seen: list[str] = []

    class _Font:
        def render(self, text, *a, **k):
            seen.append(str(text))
            return font.render(text, *a, **k)

        def __getattr__(self, name):
            return getattr(font, name)

    session, _ = _velocity_session()
    surface = pygame.Surface((800, 600))
    kwargs = {} if speed_unit is None else {"speed_unit": speed_unit}
    draw_quickmeasure_overlay(surface, session, 1.0, 0, 0, _Font(), frame=0, **kwargs)
    return seen


def test_overlay_badge_text_in_the_three_states():
    both = [t for t in _badge_texts("both") if "Vel" in t or "vel" in t]
    assert any("1.000 m/s (3.600 km/h)" in t for t in both), both
    ms = _badge_texts("m/s")
    assert any("1.000 m/s" in t and "km/h" not in t for t in ms), ms
    kmh = _badge_texts("km/h")
    assert any("3.600 km/h" in t and "m/s" not in t for t in kmh), kmh
    # the default of the overlay is "both"
    default = _badge_texts(None)
    assert any("1.000 m/s (3.600 km/h)" in t for t in default), default


# ------------------------------------------------------------------ exports stay SI
def test_save_session_csv_keeps_m_per_s_whatever_the_display_unit(tmp_path):
    session, result = _velocity_session()
    format_result(result, speed_unit="both")
    format_result(result, speed_unit="km/h")
    paths = session.save_session(str(tmp_path), stem="clip")
    df = pd.read_csv(paths["results"])
    row = df[df["type"] == "velocity"].iloc[0]
    assert row["unit"] == "m/s"
    assert float(row["value"]) == pytest.approx(1.0, abs=1e-6)
    html_text = Path(paths["report"]).read_text(encoding="utf-8")
    assert "3.6000" not in html_text and "km/h" not in html_text
