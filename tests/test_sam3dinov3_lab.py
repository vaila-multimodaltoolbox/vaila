"""CPU tests of the laboratory-frame copy of the SAM3+DINOv3 3D."""

from __future__ import annotations

import json

import ezc3d
import numpy as np
import pandas as pd
import pytest
from test_sam3dinov3_calib import (
    FLOOR,
    _body,
    _floor_pixels,
    _synthetic_dlt,
    _wide,
    _wide2,
    dlt_project,
)

from vaila import sam3dinov3 as s3d
from vaila import sam3dinov3_calib as calib
from vaila import sam3dinov3_lab as lab

WORLD_AT = np.array([1.2, 2.0, 0.0])


def _summary(folder, fps=60.0):
    data = {"fps": fps, "width": 1920, "height": 1080, "status": "complete"}
    (folder / "sam3dinov3_summary.json").write_text(json.dumps(data), encoding="utf-8")


def _xyz(path):
    return pd.read_csv(path).drop(columns="frame").to_numpy().reshape(-1, 70, 3)


def _standing_run(folder, n_frames=12):
    """A standing body seen by a tilted camera; returns the DLT2D pixel projection."""
    L, R, C, _ = _synthetic_dlt()
    body = _body(seed=3)
    body[:, 2] = np.abs(body[:, 2]) * 0.3 + 0.2
    body[[15, 16, 18, 19], :] = [
        [-0.1, 0.15, 0.0],
        [-0.12, 0.1, 0.0],
        [0.1, 0.15, 0.0],
        [0.12, 0.1, 0.0],
    ]
    body[17], body[20] = [-0.1, 0.0, 0.0], [0.1, 0.0, 0.0]
    body[0], body[[1, 2], 2], body[[9, 10], 2] = [0.0, 0.0, 1.72], 1.7, 0.95
    world = np.stack([body + WORLD_AT] * n_frames)
    frames = list(range(n_frames))
    _wide(folder / "v_id_01_mhr70_rec3d.csv", frames, np.stack([(w - C) @ R.T for w in world]))
    _wide(folder / "v_id_01_markers.csv", frames, np.stack([dlt_project(L, w) for w in world]))
    _summary(folder)
    return _floor_pixels(L)


def _floor_calibration(folder, pixels, ref=FLOOR):
    folder.mkdir(exist_ok=True)
    _wide2(folder / "floor.ref2d", ref)
    _wide2(folder / "floor_1_line.csv", pixels)
    return folder


def test_rotation_is_proper_and_z_points_up():
    assert np.isclose(np.linalg.det(lab.CAMERA_TO_LAB), 1.0)
    # camera: 1 right, 2 down, 3 away -> lab: 1 right, 3 forward, 2 below
    assert lab.camera_to_lab(np.array([1.0, 2.0, 3.0])).tolist() == [1.0, 3.0, -2.0]


def test_approximate_keeps_people_apart_and_leaves_the_camera_file(tmp_path):
    cam = np.zeros((3, 70, 3))
    cam[:, :, 2] = 10.0
    cam[:, 0, 1] = -0.7  # head is up, i.e. camera -y
    cam[:, 1:, 1] = 0.8
    other = cam + [2.0, 0.0, 0.0]
    other[1] = np.nan
    _wide(tmp_path / "v_id_01_mhr70_rec3d.csv", [0, 1, 2], cam)
    _wide(tmp_path / "v_id_02_mhr70_rec3d.csv", [0, 1, 2], other)
    _summary(tmp_path)
    before = (tmp_path / "v_id_01_mhr70_rec3d.csv").read_bytes()
    info = lab.write_lab_outputs(tmp_path)
    assert info is not None and info["mode"] == "approximate" and info["warnings"]
    assert (tmp_path / "v_id_01_mhr70_rec3d.csv").read_bytes() == before
    one = _xyz(tmp_path / "v_id_01_mhr70_rec3d_lab.csv")
    two = _xyz(tmp_path / "v_id_02_mhr70_rec3d_lab.csv")
    assert np.allclose(two[0] - one[0], [2.0, 0.0, 0.0])  # one shared origin
    assert one[0, 0, 2] > one[0, 1, 2] and np.isclose(one[:, 1:, 2].min(), 0.0, atol=1e-6)
    assert np.isnan(two[1]).all()
    c3d = ezc3d.c3d(str(tmp_path / "v_id_02_mhr70_rec3d_lab_m.c3d"))
    assert c3d["parameters"]["POINT"]["UNITS"]["value"] == ["m"]
    assert c3d["parameters"]["POINT"]["RATE"]["value"][0] == 60.0
    points = c3d["data"]["points"]
    assert np.isnan(points[:3, :, 1]).all()  # missing, never a marker at the origin
    assert np.allclose(points[:3, 0, 0], two[0, 0], atol=1e-4)


def test_floor_calibration_gives_known_positions_and_rerun_rules(tmp_path):
    pixels = _standing_run(tmp_path)
    first = lab.write_lab_outputs(tmp_path)
    assert first is not None and first["mode"] == "approximate"
    options = {"calib_dir": _floor_calibration(tmp_path / "floor", pixels)}
    assert not lab.is_up_to_date(tmp_path, options)  # a calibration was added
    info = lab.write_lab_outputs(tmp_path, **options)
    assert info is not None and info["mode"] == "calibrated", info
    got = _xyz(tmp_path / "v_id_01_mhr70_rec3d_lab.csv")
    assert abs(np.nanmean(got[:, [17, 20], 2])) < 0.1
    assert np.nanmean(got[:, 0, 2]) > 1.4
    assert np.linalg.norm(got[0, [9, 10], :2].mean(axis=0) - WORLD_AT[:2]) < 0.35
    assert lab.is_up_to_date(tmp_path, options)
    assert lab.is_up_to_date(tmp_path, {})  # no options: never downgrade a calibrated file
    _wide2(tmp_path / "floor" / "floor.ref2d", FLOOR + 1.0)
    assert not lab.is_up_to_date(tmp_path, options)


def test_wrong_floor_axes_or_broken_calibration_fall_back_and_say_so(tmp_path):
    pixels = _standing_run(tmp_path)
    swapped = _floor_calibration(tmp_path / "swapped", pixels, ref=FLOOR[:, ::-1])
    info = lab.write_lab_outputs(tmp_path, calib_dir=swapped)
    assert info is not None and info["mode"] == "approximate"
    assert "calibration failed" in info["warnings"][0] and info["request"] is None
    info = lab.write_lab_outputs(tmp_path, dlt2d=tmp_path / "nothing.dlt2d")
    assert info is not None and info["mode"] == "approximate"


def test_target_pixel_csv_is_never_taken_as_calibration_clicks(tmp_path):
    _wide2(tmp_path / "floor.ref2d", FLOOR)
    _wide2(tmp_path / "v_targets_pixel.csv", _floor_pixels(_synthetic_dlt()[0]))
    assert calib.find_calib_inputs(tmp_path, tmp_path).pixels is None


def test_batch_lab_step_and_gui_cli(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(lab, "is_up_to_date", lambda *_a: False)
    monkeypatch.setattr(
        lab, "write_lab_outputs", lambda out, **kw: calls.append(kw) or {"mode": "approximate"}
    )
    parser = s3d._build_parser()
    args = parser.parse_args(["-i", "v.mp4", "--calib-dir", str(tmp_path)])
    assert s3d._lab_outputs(tmp_path, args, fresh=False) == "approximate"
    assert calls[0]["calib_dir"] == tmp_path
    args = parser.parse_args(["-i", "v.mp4", "--no-lab"])
    assert s3d._lab_outputs(tmp_path, args, fresh=True) is None and len(calls) == 1
    with pytest.raises(SystemExit):
        monkeypatch.setattr(
            "sys.argv", ["x", "-i", str(tmp_path), "-o", "o", "--dlt2d", "no.dlt2d"]
        )
        s3d.main()
