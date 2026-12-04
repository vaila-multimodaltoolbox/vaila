"""Tests for vaila.cmj_calibration (vertical-reference scale for CMJ videos)."""

from __future__ import annotations

import json
import math
import os
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaila import cmj_calibration as cc

REAL_CALIB = Path(
    "/media/preto/Expansion/filipe/i9/saltoVertical/salto_vailacut_20261125_114115/"
    "cropped_resized_20261125_194652/test_new/calib_cmj_bastao_crop_687_3_637_1072_1x.mp4"
)


# ---------------------------------------------------------------- fit_vertical_scale
def test_two_points_vertical_pole():
    fit = cc.fit_vertical_scale([(100.0, 900.0), (100.0, 100.0)], [0.0, 1.6])
    assert fit.meters_per_pixel == pytest.approx(1.6 / 800.0)
    assert fit.residual_mm is None
    assert fit.rod_angle_deg == pytest.approx(0.0, abs=1e-9)
    assert fit.inliers == [True, True]
    assert fit.axis_unit[1] < 0  # points up


def test_two_points_slanted_pole_uses_euclidean_length_and_signs_angle():
    # top leans right: 3-4-5 triangle scaled by 100 -> 500 px for 1 m
    fit = cc.fit_vertical_scale([(100.0, 900.0), (400.0, 500.0)], [0.0, 1.0])
    assert fit.meters_per_pixel == pytest.approx(1.0 / 500.0)
    assert fit.rod_angle_deg == pytest.approx(math.degrees(math.atan2(300, 400)))
    assert fit.rod_angle_deg > 0
    # top leans left
    fit2 = cc.fit_vertical_scale([(400.0, 900.0), (100.0, 500.0)], [0.0, 1.0])
    assert fit2.rod_angle_deg < 0
    assert fit2.rod_angle_deg == pytest.approx(-fit.rod_angle_deg)


def test_two_points_order_does_not_matter():
    a = cc.fit_vertical_scale([(10.0, 900.0), (10.0, 100.0)], [0.0, 1.0])
    b = cc.fit_vertical_scale([(10.0, 100.0), (10.0, 900.0)], [1.0, 0.0])
    assert a.meters_per_pixel == pytest.approx(b.meters_per_pixel)
    assert a.rod_angle_deg == pytest.approx(b.rod_angle_deg)


def test_many_points_clean_line_small_residual():
    ys = np.array([1000.0, 800.0, 600.0, 400.0, 200.0])
    xs = 300.0 + 0.02 * (1000.0 - ys)  # slight lean
    pts = list(zip(xs, ys, strict=True))
    heights = ((1000.0 - ys) * 0.002 * math.hypot(1, 0.02)).tolist()  # true scale 0.002/px on y
    fit = cc.fit_vertical_scale(pts, heights)
    assert all(fit.inliers)
    assert fit.residual_mm is not None and fit.residual_mm < 0.1
    assert fit.meters_per_pixel == pytest.approx(0.002, rel=1e-3)
    assert fit.rod_angle_deg > 0


def test_many_points_one_bad_mark_is_rejected():
    ys = np.array([1000.0, 800.0, 600.0, 400.0, 200.0])
    pts = [(300.0, float(y)) for y in ys]
    heights = [0.0, 0.4, 0.8, 1.2, 1.6]
    pts[2] = (300.0, 520.0)  # mark placed 80 px off (16 cm)
    fit = cc.fit_vertical_scale(pts, heights)
    assert fit.inliers == [True, True, False, True, True]
    assert fit.meters_per_pixel == pytest.approx(0.002, rel=1e-6)
    assert fit.residual_mm is not None and fit.residual_mm < 0.01


def test_fit_error_cases():
    ok = [(0.0, 0.0), (0.0, 100.0)]
    with pytest.raises(ValueError):
        cc.fit_vertical_scale([(0.0, 0.0)], [0.0])
    with pytest.raises(ValueError):
        cc.fit_vertical_scale(ok, [0.0])  # length mismatch
    with pytest.raises(ValueError):
        cc.fit_vertical_scale([(0.0, 0.0), (5.0, 5.0)], [0.0, 1.0])  # < 20 px
    with pytest.raises(ValueError):
        cc.fit_vertical_scale(ok, [0.0, 0.01])  # < 0.05 m
    with pytest.raises(ValueError):
        cc.fit_vertical_scale([(0.0, 0.0), (0.0, float("nan"))], [0.0, 1.0])
    with pytest.raises(ValueError):
        cc.fit_vertical_scale(ok, [0.0, float("inf")])


# ---------------------------------------------------------------- locale float
def test_parse_locale_float():
    assert cc._parse_locale_float("1,0") == 1.0
    assert cc._parse_locale_float(" 0.25 ") == 0.25
    for bad in ("", "abc", "nan", "1,000.5"):
        with pytest.raises(ValueError):
            cc._parse_locale_float(bad)


# ---------------------------------------------------------------- crop geometry
def test_parse_crop_from_name():
    name = "calib_cmj_bastao_crop_687_3_637_1072_1x.mp4"
    assert cc.parse_crop_from_name(name) == (687, 3, 637, 1072, 1.0)
    assert cc.parse_crop_from_name("a_crop_1_2_3_4_0.5x.mp4") == (1, 2, 3, 4, 0.5)
    assert cc.parse_crop_from_name("plain.mp4") is None


def test_cropinfo_mapping_round_trip_and_filter():
    info = cc.CropInfo(x=687, y=3, w=637, h=1072, out_w=638, out_h=1072, full_w=1920, full_h=1080)
    assert info.ffmpeg_filter() == "crop=637:1072:687:3,scale=638:1072"
    xf, yf = info.calib_to_full(0, 0)
    assert (float(xf), float(yf)) == (687.0, 3.0)
    xf, yf = info.calib_to_full(638, 1072)
    assert float(xf) == pytest.approx(687 + 637)
    assert float(yf) == pytest.approx(3 + 1072)
    xs = np.array([0.0, 100.5, 638.0])
    ys = np.array([0.0, 500.25, 1072.0])
    xb, yb = info.full_to_calib(*info.calib_to_full(xs, ys))
    np.testing.assert_allclose(xb, xs)
    np.testing.assert_allclose(yb, ys)
    same = cc.CropInfo(x=10, y=20, w=100, h=50, out_w=100, out_h=50)
    assert same.ffmpeg_filter() == "crop=100:50:10:20"


def test_load_crop_metadata(tmp_path):
    meta = {
        "original_width": 1920,
        "original_height": 1080,
        "scale_factor": 1,
        "crop": {"x": 687, "y": 3, "width": 637, "height": 1072},
        "crop_applied": True,
        "output_width": 638,
        "output_height": 1072,
    }
    p = tmp_path / "x_metadata.json"
    p.write_text(json.dumps(meta))
    info = cc.load_crop_metadata(p)
    assert info is not None
    assert (info.x, info.y, info.w, info.h, info.out_w, info.out_h) == (
        687,
        3,
        637,
        1072,
        638,
        1072,
    )
    assert (info.full_w, info.full_h) == (1920, 1080)
    meta["crop_applied"] = False
    p.write_text(json.dumps(meta))
    assert cc.load_crop_metadata(p) is None
    assert cc.load_crop_metadata(tmp_path / "missing.json") is None
    (tmp_path / "bad.json").write_text("{not json")
    assert cc.load_crop_metadata(tmp_path / "bad.json") is None


def test_crop_info_for_video_sidecar_parent_and_name(tmp_path):
    sub = tmp_path / "sub"
    sub.mkdir()
    video = sub / "clip_crop_10_20_100_50_1x.mp4"
    # name only: out size is the actual video size
    info = cc.crop_info_for_video(video, 101, 50)
    assert info is not None and (info.x, info.w, info.out_w, info.full_w) == (10, 100, 101, None)
    # sidecar in the parent dir wins over the name
    meta = {
        "crop": {"x": 1, "y": 2, "width": 30, "height": 40},
        "crop_applied": True,
        "output_width": 30,
        "output_height": 40,
        "original_width": 640,
        "original_height": 480,
    }
    (tmp_path / "clip_crop_10_20_100_50_1x_metadata.json").write_text(json.dumps(meta))
    info = cc.crop_info_for_video(video, 30, 40)
    assert info is not None and (info.x, info.full_w) == (1, 640)
    assert cc.crop_info_for_video(sub / "nothing.mp4", 10, 10) is None


# ---------------------------------------------------------------- VerticalCalibration
def _calib(tmp_path, *, floor=True, crop=True, n=2):
    name = "calib_crop_687_3_637_1072_1x.mp4" if crop else "calib.mp4"
    if n == 2:
        pts = [(320.0, 1000.0), (322.0, 200.0)]
        hts = [0.0, 1.6]
    else:
        pts = [(320.0, 1000.0), (321.0, 600.0), (322.0, 200.0)]
        hts = [0.0, 0.8, 1.6]
    return cc.VerticalCalibration.from_points(
        tmp_path / name, 20, 638, 1072, pts, hts, point0_on_floor=floor, fps=119.88
    )


def test_pixels_to_metric_signs(tmp_path):
    cal = _calib(tmp_path)
    assert cal.floor_row_px == 1000.0
    assert cal.spot_x_px == 320.0  # x of the lowest point
    x, y = cal.pixels_to_metric(np.array([320.0, 420.0]), np.array([1000.0, 900.0]))
    np.testing.assert_allclose(y, [0.0, 100 * cal.meters_per_pixel])
    np.testing.assert_allclose(x, [0.0, 100 * cal.meters_per_pixel])
    _, y_hi = cal.pixels_to_metric(320.0, 500.0)
    _, y_lo = cal.pixels_to_metric(320.0, 700.0)
    assert float(y_hi) > float(y_lo) > 0
    import pandas as pd

    xs, ys = cal.pixels_to_metric(pd.Series([320.0]), pd.Series([800.0]))
    assert isinstance(ys, np.ndarray)
    # without floor mark the reference row is the bottom of the video
    cal2 = _calib(tmp_path, floor=False)
    assert cal2.floor_row_px is None
    _, y0 = cal2.pixels_to_metric(0.0, 1072.0)
    assert float(y0) == pytest.approx(0.0)


def test_scale_dict_exact_keys(tmp_path):
    d = _calib(tmp_path).to_scale_dict()
    assert set(d) == {
        "source",
        "meters_per_pixel",
        "floor_row_px",
        "spot_x_px",
        "video_width_px",
        "video_height_px",
        "calibration_video",
        "fit_residual_mm",
        "rod_angle_deg",
        "n_points",
    }
    assert d["source"] == "vertical_reference"
    assert d["n_points"] == 2
    assert d["calibration_video"] == "calib_crop_687_3_637_1072_1x.mp4"


@pytest.mark.parametrize("floor,crop,n", [(True, True, 2), (False, False, 3), (True, True, 3)])
def test_toml_round_trip(tmp_path, floor, crop, n):
    cal = _calib(tmp_path, floor=floor, crop=crop, n=n)
    out = cal.save_toml(tmp_path / "out" / cc.CALIB_TOML_NAME)
    assert out.is_file()
    with open(out, "rb") as fh:
        raw = tomllib.load(fh)  # valid TOML, no null values
    assert "vertical_reference" in raw
    back = cc.VerticalCalibration.load_toml(out)
    assert back.to_dict() == cal.to_dict()
    assert back.floor_row_px == cal.floor_row_px
    assert back.fit_residual_mm == cal.fit_residual_mm
    assert (back.crop is None) == (not crop)
    if crop:
        assert back.crop is not None and back.crop.ffmpeg_filter() == cal.crop.ffmpeg_filter()
        assert back.crop.full_w is None


def test_toml_load_errors(tmp_path):
    with pytest.raises(ValueError):
        cc.VerticalCalibration.load_toml(tmp_path / "nope.toml")
    bad = tmp_path / "bad.toml"
    bad.write_text("this is = = not toml")
    with pytest.raises(ValueError):
        cc.VerticalCalibration.load_toml(bad)
    other = tmp_path / "other.toml"
    other.write_text("[something]\na = 1\n")
    with pytest.raises(ValueError, match="vertical_reference"):
        cc.VerticalCalibration.load_toml(other)
    partial = tmp_path / "partial.toml"
    partial.write_text("[vertical_reference]\nframe_index = 1\n")
    with pytest.raises(ValueError, match="missing"):
        cc.VerticalCalibration.load_toml(partial)


def test_describe_warns_on_tilt_and_residual(tmp_path):
    cal = _calib(tmp_path)
    cal.rod_angle_deg = 7.0
    cal.fit_residual_mm = 9.0
    _info, warns = cc.describe_calibration(cal)
    assert len(warns) == 2
    cal.rod_angle_deg = 1.0
    cal.fit_residual_mm = 1.0
    assert cc.describe_calibration(cal)[1] == []


# ---------------------------------------------------------------- view transform
def test_view_transform_round_trip_and_zoom_anchor():
    v = cc.ViewTransform(638, 1072, 400, 600)
    assert v.zoom == pytest.approx(min(400 / 638, 600 / 1072))
    p = (123.4, 777.7)
    assert v.canvas_to_image(*v.image_to_canvas(*p)) == pytest.approx(p)
    cx, cy = 200.0, 300.0
    before = v.canvas_to_image(cx, cy)
    v.zoom_at(cx, cy, 4.0)
    assert v.canvas_to_image(cx, cy) == pytest.approx(before)
    v.pan(50, -20)
    assert v.canvas_to_image(cx + 50, cy - 20) == pytest.approx(before)
    for _ in range(50):
        v.zoom_at(cx, cy, 2.0)
    assert v.zoom <= v.ZOOM_MAX
    x0, y0, x1, y1 = v.visible_rect()
    assert 0 <= x0 <= x1 <= 638 and 0 <= y0 <= y1 <= 1072


# ---------------------------------------------------------------- video + CLI
def _make_video(path: Path, w=64, h=96, n=6, fps=30.0) -> None:
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened()
    for i in range(n):
        frame = np.full((h, w, 3), 20 * i, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_cli_non_interactive_writes_toml(tmp_path, capsys):
    video = tmp_path / "calib_test_crop_100_20_64_96_1x.mp4"
    _make_video(video)
    assert cc.video_geometry(video)[:2] == (64, 96)
    assert cc.read_video_frame(video, 2).shape == (96, 64, 3)
    out = tmp_path / "result.toml"
    rc = cc.main(
        [
            "-i",
            str(video),
            "--points",
            "10,90;10,10",
            "--distance",
            "1,0",
            "--frame",
            "1",
            "-o",
            str(out),
        ]
    )
    assert rc == 0
    printed = capsys.readouterr().out
    assert "m/px" in printed and "crop=64:96:100:20" in printed
    cal = cc.VerticalCalibration.load_toml(out)
    assert cal.meters_per_pixel == pytest.approx(1.0 / 80.0)
    assert cal.frame_index == 1
    assert cal.crop is not None and cal.crop.x == 100
    assert (cal.video_width_px, cal.video_height_px) == (64, 96)
    assert cal.floor_row_px == 90.0
    # --show reads it back
    assert cc.main(["--show", str(out)]) == 0
    assert "Scale" in capsys.readouterr().out


def test_cli_heights_and_errors(tmp_path, capsys):
    video = tmp_path / "v.mp4"
    _make_video(video)
    out = tmp_path / "h.toml"
    rc = cc.main(
        [
            "-i",
            str(video),
            "--points",
            "10,90;11,60;12,30;13,10",
            "--heights",
            "0,0.375,0.75,1.0",
            "--no-floor",
            "-o",
            str(out),
        ]
    )
    assert rc == 0
    cal = cc.VerticalCalibration.load_toml(out)
    assert cal.floor_row_px is None and cal.fit_residual_mm is not None
    # missing distance, bad video, bad points -> exit code 1
    assert cc.main(["-i", str(video), "--points", "10,90;10,10"]) == 1
    assert (
        cc.main(["-i", str(tmp_path / "missing.mp4"), "--points", "1,1;2,2", "--distance", "1"])
        == 1
    )
    assert cc.main(["-i", str(video), "--points", "10;10,10", "--distance", "1"]) == 1
    assert cc.main(["--show", str(tmp_path / "missing.toml")]) == 1
    assert cc.main([]) == 1
    capsys.readouterr()


@pytest.mark.skipif(not REAL_CALIB.exists(), reason="real calibration video not available")
def test_real_calibration_video_geometry():
    frame = cc.read_video_frame(REAL_CALIB, 0)
    assert frame.shape[:2] == (1072, 638)
    info = cc.crop_info_for_video(REAL_CALIB, 638, 1072)
    assert info is not None
    assert info.ffmpeg_filter() == "crop=637:1072:687:3,scale=638:1072"


# ---------------------------------------------------------------- GUI smoke (needs a display)
def _tk_available() -> bool:
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        return False
    try:
        import tkinter

        root = tkinter.Tk()
        root.destroy()
        return True
    except Exception:  # noqa: BLE001 - any Tk failure means no usable display
        return False


@pytest.mark.skipif(not _tk_available(), reason="no usable Tk display")
def test_gui_window_logic(tmp_path):
    video = tmp_path / "gui_crop_1_2_64_96_1x.mp4"
    _make_video(video)
    answers = iter([0.5])
    app = cc._CalibrationWindow(
        video, output_path=tmp_path / "gui.toml", ask_float=lambda *a, **k: next(answers)
    )
    app.win.withdraw()
    app.win.update()
    # click two marks (canvas coords -> image coords), undo one, add again
    for pos in [(app.view.image_to_canvas(32, 90)), (app.view.image_to_canvas(32, 10))]:
        app.add_point_canvas(*pos)
    assert len(app.points) == 2
    app.undo()
    assert len(app.points) == 1
    app.add_point_canvas(*app.view.image_to_canvas(32, 10))
    app._zoom(100, 100, 2.0)  # redraw with zoom must not raise
    calib = app.compute()
    assert calib is not None and calib.meters_per_pixel == pytest.approx(0.5 / 80.0)
    app.save()
    assert app.result is calib
    assert (tmp_path / "gui.toml").is_file()
