"""Synthetic tests: moving-camera placement and calib discovery for sam3dinov3_visualize."""

import numpy as np
import pandas as pd

from vaila import sam3dinov3_calib as calib
from vaila.monocular_dlt_align import align_monocular_to_world, dlt_project

try:
    from tests.test_monocular_dlt_align import _body, _synthetic_dlt
except ImportError:  # run from inside tests/
    from test_monocular_dlt_align import _body, _synthetic_dlt  # ty: ignore[unresolved-import]

REF = np.array(
    [
        [0, 0, 0.07], [0, 0, 1.6], [0, 5, 0.07], [0, 5, 1.6], [2.5, 5, 0.07], [2.5, 5, 1.6],
        [2.5, 0, 0.07], [2.5, 0, 1.6], [2.5, -5, 0.07], [2.5, -5, 1.6], [0, -5, 0.07], [0, -5, 1.6],
    ]
)  # fmt: skip


def _wide(path, frames, arr):
    n = arr.shape[1]
    cols = ["frame"] + [f"p{i}_{a}" for i in range(n) for a in "xyz"[: arr.shape[2]]]
    rows = [[f, *arr[k].ravel()] for k, f in enumerate(frames)]
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)


def _write_ref(path):
    _wide(path, [0], REF[None])


def test_moving_camera_uses_each_frames_rotation(tmp_path):
    n_frames = 12
    body = _body()
    cams = []
    for f in range(n_frames):
        L, R, C, _ = _synthetic_dlt(centre=(5.0 + 0.4 * f, 4.0 - 0.3 * f, 1.5))
        cams.append((L, R, C))
    world = np.stack([body + np.array([0.5 + 0.05 * f, 0.2, 1.0]) for f in range(n_frames)])
    cam_pts = np.stack([(world[f] - cams[f][2]) @ cams[f][1].T for f in range(n_frames)])
    pix = np.stack([dlt_project(cams[f][0], world[f]) for f in range(n_frames)])
    frames = list(range(n_frames))
    _wide(tmp_path / "mono.csv", frames, cam_pts)
    _wide(tmp_path / "px.csv", frames, pix)
    dlt = pd.DataFrame(
        [[f, *cams[f][0]] for f in frames], columns=["frame", *[f"L{i}" for i in range(1, 12)]]
    )
    dlt.to_csv(tmp_path / "m.dlt3d", index=False)
    out = align_monocular_to_world(
        tmp_path / "mono.csv",
        tmp_path / "m.dlt3d",
        tmp_path / "out",
        pixels_path=tmp_path / "px.csv",
        smooth_hz=0.0,
        export_mesh="none",
    )
    assert out
    result = pd.read_csv(next((tmp_path / "out").rglob("mono_dlt_*[0-9].csv")))
    got = result.drop(columns="frame").to_numpy().reshape(n_frames, -1, 3)
    assert np.nanmax(np.abs(got - world)) < 0.02


def test_build_dlt3d_and_discovery_rejects_body_markers(tmp_path):
    L, _, _, _ = _synthetic_dlt()
    run = tmp_path / "run"
    (run / "calib").mkdir(parents=True)
    _write_ref(run / "calib" / "c.ref3d")
    _wide(run / "clicks_1_line.csv", [0], dlt_project(L, REF)[None])
    body_px = np.tile(dlt_project(L, REF)[None], (1, 6, 1))[:, :70, :]
    _wide(run / "v_id_00_markers.csv", [0], body_px)
    found = calib.find_calib_inputs(run, run)
    assert found.ref3d is not None and found.ref3d.name == "c.ref3d"
    assert found.pixels is not None and found.pixels.name == "clicks_1_line.csv"
    path, rows = calib.build_dlt3d(found.ref3d, found.pixels, tmp_path / "o" / "x.dlt3d")
    assert rows == 1 and path.is_file()


def test_ready_dlt3d_and_no_calib(tmp_path):
    assert not calib.find_calib_inputs(tmp_path, tmp_path).usable
    (tmp_path / "calib").mkdir()
    (tmp_path / "calib" / "a.dlt3d").write_text("frame,L1\n0,1\n")
    found = calib.find_calib_inputs(tmp_path, tmp_path)
    assert found.dlt3d is not None and found.usable


# ---------------------------------------------------------------- planar family
FLOOR = np.array([[0, 0], [0, 4], [3, 4], [3, 0], [1.5, 2], [0, 2]], dtype=float)


def _wide2(path, arr, names=None):
    n = arr.shape[0]
    names = names if names is not None else list(range(n))
    cols = ["frame"] + [f"p{i}_{a}" for i in names for a in "xy"]
    pd.DataFrame([[0, *arr.ravel()]], columns=cols).to_csv(path, index=False)


def _floor_pixels(L):
    return dlt_project(L, np.column_stack([FLOOR, np.zeros(len(FLOOR))]))


def test_discovery_planar_ref2d_dlt2d_homographies_and_priority(tmp_path):
    L, _, _, _ = _synthetic_dlt()
    d = tmp_path / "calib"
    d.mkdir()
    _wide2(d / "floor.ref2d", FLOOR)
    _wide2(d / "floor_1_line.csv", _floor_pixels(L))
    _wide(d / "v_id_00_markers.csv", [0], np.zeros((1, 70, 2)))
    found = calib.find_calib_inputs(tmp_path, tmp_path)
    assert found.kind == "planar" and found.ref2d is not None
    assert found.pixels is not None and found.pixels.name == "floor_1_line.csv"
    (d / "x.dlt2d").write_text("frame,dlt_param_1\n0,1\n")
    assert calib.find_calib_inputs(tmp_path, tmp_path).dlt2d is not None
    np.savez(d / "homographies.npz", H=np.eye(3)[None], frame_ids=np.array([0]))
    assert calib.find_calib_inputs(tmp_path, tmp_path).homographies is not None
    # a ref3d (+ matching pixels) wins over the planar family
    _write_ref(d / "c.ref3d")
    _wide(d / "c_1_line.csv", [0], dlt_project(L, REF)[None])
    both = calib.find_calib_inputs(tmp_path, tmp_path)
    assert both.kind == "dlt3d"


def test_build_dlt2d_reproduces_the_floor_homography(tmp_path):
    L, _, _, _ = _synthetic_dlt()
    _wide2(tmp_path / "f.ref2d", FLOOR)
    px = _floor_pixels(L)
    _wide2(tmp_path / "f.csv", px)
    out, rows = calib.build_dlt2d(tmp_path / "f.ref2d", tmp_path / "f.csv", tmp_path / "o.dlt2d")
    assert rows == 1
    row = pd.read_csv(out).iloc[0, 1:9].to_numpy(float)
    L1, L2, L3, L4, L5, L6, L7, L8 = row
    X, Y = FLOOR[:, 0], FLOOR[:, 1]
    den = L7 * X + L8 * Y + 1
    u = (L1 * X + L2 * Y + L3) / den
    v = (L4 * X + L5 * Y + L6) / den
    assert np.abs(np.column_stack([u, v]) - px).max() < 1e-3


def test_planar_end_to_end_puts_a_standing_body_on_the_floor(tmp_path):
    L, R, C, _ = _synthetic_dlt()
    n_frames, stem = 12, "v"
    body = _body(seed=3)
    body[:, 2] = np.abs(body[:, 2]) * 0.3 + 0.2
    body[[15, 16, 17, 18, 19, 20], 2] = 0.0
    body[17], body[20] = [-0.1, 0.0, 0.0], [0.1, 0.0, 0.0]
    body[15], body[16], body[18], body[19] = (
        [-0.1, 0.15, 0.0],
        [-0.12, 0.1, 0.0],
        [0.1, 0.15, 0.0],
        [0.12, 0.1, 0.0],
    )
    body[[1, 2], 2] = 1.7
    body[0] = [0.0, 0.0, 1.72]
    body[[9, 10], 2] = 0.95
    world = np.stack([body + np.array([1.2, 2.0, 0.0])] * n_frames)
    cam = np.stack([(w - C) @ R.T for w in world])
    pix = np.stack([dlt_project(L, w) for w in world])
    frames = list(range(n_frames))
    _wide(tmp_path / f"{stem}_id_00_mhr70_rec3d.csv", frames, cam)
    _wide(tmp_path / f"{stem}_id_00_markers.csv", frames, pix)
    cdir = tmp_path / "calib"
    cdir.mkdir()
    _wide2(cdir / "floor.ref2d", FLOOR)
    _wide2(cdir / "floor_1_line.csv", _floor_pixels(L))
    found = calib.find_calib_inputs(tmp_path, tmp_path)
    assert found.kind == "planar"
    summary = calib.calibrate_selected_id(
        tmp_path,
        0,
        found,
        stem=stem,
        fps=30.0,
        export_mesh="none",
        make_blend=False,
        image_size=(1920, 1080),
    )
    assert summary is not None and summary["mode"] == "planar"
    out = next((tmp_path / "calibrated").rglob("mono_planar_*[0-9].csv"))
    got = pd.read_csv(out).drop(columns="frame").to_numpy().reshape(n_frames, -1, 3)
    assert abs(np.nanmean(got[:, [17, 20], 2])) < 0.1
    hip_xy = got[:, [9, 10], :2].mean(axis=1).mean(axis=0)
    assert np.linalg.norm(hip_xy - np.array([1.2, 2.0])) < 0.35
    assert (next((tmp_path / "calibrated").rglob("calibration_report.json"))).is_file()


def test_coplanar_ref3d_routes_to_planar_and_writes_a_report(tmp_path):
    L, R, C, _ = _synthetic_dlt()
    stem, n_frames = "v", 8
    body = _body(seed=3)
    body[:, 2] = np.abs(body[:, 2]) * 0.3 + 0.2
    body[[15, 16, 17, 18, 19, 20], 2] = 0.0
    body[[1, 2], 2] = 1.7
    body[0] = [0.0, 0.0, 1.72]
    body[[9, 10], 2] = 0.95
    world = np.stack([body + np.array([1.2, 2.0, 0.0])] * n_frames)
    cam = np.stack([(w - C) @ R.T for w in world])
    pix = np.stack([dlt_project(L, w) for w in world])
    frames = list(range(n_frames))
    _wide(tmp_path / f"{stem}_id_00_mhr70_rec3d.csv", frames, cam)
    _wide(tmp_path / f"{stem}_id_00_markers.csv", frames, pix)
    cdir = tmp_path / "calib"
    cdir.mkdir()
    flat = np.column_stack([FLOOR, np.zeros(len(FLOOR))])
    _wide(cdir / "flat.ref3d", [0], flat[None])
    _wide(cdir / "flat_1_line.csv", [0], _floor_pixels(L)[None])
    found = calib.find_calib_inputs(tmp_path, tmp_path)
    assert found.kind == "dlt3d"
    summary = calib.calibrate_selected_id(
        tmp_path, 0, found, stem=stem, fps=30.0, export_mesh="none", make_blend=False
    )
    assert summary is not None
    assert next((tmp_path / "calibrated").rglob("calibration_report.json")).is_file()


# ---------------------------------------------------------------- body-size factor
def _static_fixture(tmp_path, shrink):
    """One fixed camera; the camera-frame body is `shrink` times too small."""
    L, R, C, _ = _synthetic_dlt()
    world = _body() + np.array([0.5, 0.2, 1.0])
    cam_pts = (world - C) @ R.T
    pix = dlt_project(L, world)
    _wide(tmp_path / "mono.csv", [0], (cam_pts / shrink)[None])
    _wide(tmp_path / "px.csv", [0], pix[None])
    pd.DataFrame([[0, *L]], columns=["frame", *[f"L{i}" for i in range(1, 12)]]).to_csv(
        tmp_path / "m.dlt3d", index=False
    )
    return world


def _run_aligned(tmp_path, tag, **kw):
    out = align_monocular_to_world(
        tmp_path / "mono.csv",
        tmp_path / "m.dlt3d",
        tmp_path / tag,
        pixels_path=tmp_path / "px.csv",
        smooth_hz=0.0,
        export_mesh="none",
        **kw,
    )
    assert out
    res = pd.read_csv(next((tmp_path / tag).rglob("mono_dlt_*[0-9].csv")))
    return res.drop(columns="frame").to_numpy().reshape(1, -1, 3)[0]


def test_mono_scale_recovers_a_body_that_is_too_small(tmp_path):
    world = _static_fixture(tmp_path, shrink=1.05)
    native = _run_aligned(tmp_path, "a")
    scaled = _run_aligned(tmp_path, "b", mono_scale=1.05)
    # the placement is pixel-driven, so a too-small body ends up too near the camera
    assert np.abs(native - world).max() > 0.05
    assert np.abs(scaled - world).max() < 0.02


def test_stature_from_height_gives_the_same_factor(tmp_path):
    from vaila.monocular_dlt_align import EYE_TO_ANKLE_FRACTION, estimate_mono_scale_from_height

    n = 30
    pts = np.full((n, 70, 3), np.nan)
    pts[:, 1] = pts[:, 2] = [0.0, -1.55, 6.0]  # eyes (camera Y is down, so up is -Y)
    pts[:, 13] = pts[:, 14] = [0.0, -0.05, 6.0]  # ankles
    stature = 1.50 / EYE_TO_ANKLE_FRACTION
    est = estimate_mono_scale_from_height(pts, 1.75)
    assert est["mono_height_m"] == np.float64(stature) or abs(est["mono_height_m"] - stature) < 1e-9
    assert abs(est["scale"] - 1.75 / stature) < 1e-9
    # too few upright frames -> no estimate
    assert estimate_mono_scale_from_height(pts[:5], 1.75)["scale"] is None


def test_absurd_body_size_factor_is_refused(tmp_path):
    _static_fixture(tmp_path, shrink=1.0)
    out = align_monocular_to_world(
        tmp_path / "mono.csv",
        tmp_path / "m.dlt3d",
        tmp_path / "bad",
        pixels_path=tmp_path / "px.csv",
        export_mesh="none",
        mono_scale=2.5,
    )
    assert not out


def test_focal_mismatch_note(tmp_path):
    L, _, _, _ = _synthetic_dlt(focal=900.0)  # DLT camera ~900 px
    pd.DataFrame([[0, *L]], columns=["frame", *[f"L{i}" for i in range(1, 12)]]).to_csv(
        tmp_path / "m.dlt3d", index=False
    )

    def cam_csv(focal):
        pd.DataFrame({"frame": [0, 1], "person_id": [3, 3], "focal_length_px": [focal] * 2}).to_csv(
            tmp_path / "cam.csv", index=False
        )

    cam_csv(2203.0)
    note = calib.focal_mismatch_note(tmp_path / "cam.csv", tmp_path / "m.dlt3d", 3)
    assert note and "--focal-px 9" in note
    cam_csv(950.0)  # within tolerance
    assert calib.focal_mismatch_note(tmp_path / "cam.csv", tmp_path / "m.dlt3d", 3) is None
    assert calib.focal_mismatch_note(tmp_path / "missing.csv", tmp_path / "m.dlt3d", 3) is None


def test_focal_from_dlt3d_helper(tmp_path):
    import argparse

    from vaila import sam3dinov3

    L, _, _, _ = _synthetic_dlt(focal=870.0)
    pd.DataFrame([[0, *L]], columns=["frame", *[f"L{i}" for i in range(1, 12)]]).to_csv(
        tmp_path / "m.dlt3d", index=False
    )
    parser = argparse.ArgumentParser()
    assert abs(sam3dinov3._focal_from_dlt3d(tmp_path / "m.dlt3d", parser) - 870.0) < 1.0
