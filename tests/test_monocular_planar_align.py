"""Synthetic CPU-only tests for vaila.monocular_planar_align."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

try:
    from vaila.monocular_planar_align import (
        align_monocular_to_planar_world,
        pixels_to_floor_xy,
        smooth_scales,
        solve_planar_similarity,
    )
    from vaila.planar_geometry_tracker import project_points
except ImportError:
    from monocular_planar_align import (  # ty: ignore[unresolved-import]
        align_monocular_to_planar_world,
        pixels_to_floor_xy,
        smooth_scales,
        solve_planar_similarity,
    )
    from planar_geometry_tracker import project_points  # ty: ignore[unresolved-import]


def test_pixels_to_floor_xy_identity_homography():
    h_inv = np.eye(3)
    uv = np.array([[1.5, 2.5], [0.0, 0.0]], dtype=np.float64)
    xy = pixels_to_floor_xy(h_inv, uv)
    np.testing.assert_allclose(xy, uv, atol=1e-12)


def test_solve_planar_similarity_recovers_known_similarity():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(8, 3))
    # Non-planar source cloud.
    src[:, 2] += np.linspace(-0.2, 0.2, 8)
    r_true = Rotation.from_euler("xyz", [10, -5, 30], degrees=True).as_matrix()
    s_true = 1.37
    t_true = np.array([0.4, -0.2, 0.05])
    tgt = (s_true * (src @ r_true.T)) + t_true

    out = solve_planar_similarity(src, tgt, min_points=4)
    assert out is not None
    r_fit, s_fit, t_fit = out
    assert s_fit == pytest.approx(s_true, rel=1e-6)
    np.testing.assert_allclose(r_fit, r_true, atol=1e-6)
    np.testing.assert_allclose(t_fit, t_true, atol=1e-6)


def test_smooth_scales_keeps_positive_and_reduces_jitter():
    scales = np.array([1.0, 1.4, 0.9, 1.3, 1.0, 1.2, 0.95, 1.15, 1.05, 1.1] * 5)
    smoothed = smooth_scales(scales, cutoff_hz=3.0, fps=60.0)
    assert np.all(smoothed > 0)
    assert float(np.std(smoothed)) < float(np.std(scales))


def test_align_monocular_to_planar_world_end_to_end(tmp_path: Path):
    """Synthetic body + identity H recovers feet near Z=0 and known XY."""
    try:
        from vaila.monocular_planar_align import _rotation_camera_up_to_world_z
    except ImportError:
        from monocular_planar_align import (  # ty: ignore[unresolved-import]
            _rotation_camera_up_to_world_z,
        )

    n_frames = 20
    n_markers = 70
    body = np.zeros((n_markers, 3), dtype=np.float64)
    body[0] = [0.0, -0.9, 2.0]
    body[9] = [-0.10, -0.10, 2.0]
    body[10] = [0.10, -0.10, 2.0]
    body[13] = [-0.12, 0.85, 1.95]
    body[14] = [0.12, 0.85, 1.95]
    body[17] = [-0.12, 0.90, 1.90]
    body[20] = [0.12, 0.90, 1.90]

    r_up = _rotation_camera_up_to_world_z()
    s_true = 0.85
    t_true = np.array([0.30, 0.40, 0.0])
    origin = 0.5 * (body[9] + body[10])
    shape = body - origin
    world_body = s_true * (shape @ r_up.T) + t_true
    for mi in (13, 14, 17, 20):
        world_body[mi, 2] = 0.0
        # Rebuild targets as the exact Umeyama destination for camera feet:
        # use planted XY but keep correspondence consistent with a fresh solve.
    # Recompute targets from planted XY (Z=0) — pixels = those XY under identity H.
    planted = {
        13: np.array([0.18, 0.22, 0.0]),
        14: np.array([0.42, 0.22, 0.0]),
        17: np.array([0.16, 0.05, 0.0]),
        20: np.array([0.44, 0.05, 0.0]),
    }
    # Fit known similarity from camera foot shapes onto planted targets, apply to body.
    src_feet = np.stack([shape[mi] for mi in planted])
    tgt_feet = np.stack([planted[mi] for mi in planted])
    solved = solve_planar_similarity(src_feet, tgt_feet, min_points=4)
    assert solved is not None
    r_true, s_true, t_true = solved
    world_body = s_true * (shape @ r_true.T) + t_true

    h = np.eye(3)
    h_inv = np.eye(3)
    frames = np.arange(n_frames, dtype=np.int64)
    cam_stack = np.tile(body[None, :, :], (n_frames, 1, 1))
    uv_stack = np.full((n_frames, n_markers, 2), np.nan)
    for mi, xyz in planted.items():
        uv_stack[:, mi, :] = xyz[:2]

    mono_path = tmp_path / "toy_mhr70_rec3d.csv"
    pix_path = tmp_path / "toy_markers.csv"
    header3 = ["frame"] + [f"p{m}_{a}" for m in range(1, n_markers + 1) for a in "xyz"]
    header2 = ["frame"] + [f"p{m}_{a}" for m in range(1, n_markers + 1) for a in "xy"]
    rows3 = np.column_stack([frames.astype(float), cam_stack.reshape(n_frames, -1)])
    rows2 = np.column_stack([frames.astype(float), uv_stack.reshape(n_frames, -1)])
    pd.DataFrame(rows3, columns=header3).to_csv(mono_path, index=False)
    pd.DataFrame(rows2, columns=header2).to_csv(pix_path, index=False)

    npz_path = tmp_path / "homographies.npz"
    np.savez_compressed(
        npz_path,
        H=np.stack([h] * n_frames),
        H_inv=np.stack([h_inv] * n_frames),
        frame_ids=frames,
    )

    result = align_monocular_to_planar_world(
        mono_path,
        npz_path,
        tmp_path / "out",
        pixels_path=pix_path,
        point_rate=60.0,
        smooth_hz=0.0,
        export_mesh="none",
        expected_height_m=None,
        gui=False,
    )
    assert result is not None
    out_dir, file_base = result
    df = pd.read_csv(Path(out_dir) / f"{file_base}.csv")
    # 0-based like rec3d / monocular_dlt_align: p13 = marker 13 (left ankle)
    assert float(np.nanmean(np.abs(df["p13_z"].to_numpy()))) < 0.08
    np.testing.assert_allclose(df["p13_x"].mean(), planted[13][0], atol=0.08)
    np.testing.assert_allclose(df["p13_y"].mean(), planted[13][1], atol=0.08)
    assert (Path(out_dir) / "README_monocular_planar_align.txt").is_file()
    # Recovered scale should be near the planted similarity.
    align_csv = pd.read_csv(Path(out_dir) / f"{file_base}_alignment.csv")
    assert float(align_csv["scale"].mean()) == pytest.approx(s_true, rel=0.05)


def test_project_points_roundtrip_with_npz_style_h():
    """H world→pixel and H_inv pixel→world round-trip."""
    # Simple scale+translate H.
    h = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 20.0], [0.0, 0.0, 1.0]])
    h_inv = np.linalg.inv(h)
    world = np.array([[0.0, 0.0], [0.5, 0.25], [1.0, 1.0]])
    pix = project_points(h, world)
    back = pixels_to_floor_xy(h_inv, pix)
    np.testing.assert_allclose(back, world, atol=1e-10)


# --------------------------------------------------------------------------- #
# Floor DLT2D (.dlt2d + .ref2d) mode: camera pose from H, stance anchoring
# --------------------------------------------------------------------------- #
def _synthetic_ground_scene(tmp_path: Path, *, mono_scale: float = 0.85, depth_mult: float = 1.6):
    """Walker on a floor seen by a pitched/rolled camera; mono has wrong size/depth."""
    focal, cx, cy = 1000.0, 960.0, 540.0
    pitch, roll = np.radians(8.0), np.radians(2.0)
    cam_c = np.array([0.5, -8.0, 1.4])
    fwd = np.array([0.0, np.cos(pitch), -np.sin(pitch)])
    right = np.array([np.cos(roll), 0.0, np.sin(roll)])
    right -= fwd * (right @ fwd)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    r_cam = np.stack([right, down, fwd])  # world -> camera rows
    k_mat = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1.0]])

    def to_cam(x_w):
        return (np.atleast_2d(x_w) - cam_c) @ r_cam.T

    def to_pix(x_w):
        p = to_cam(x_w) @ k_mat.T
        return p[:, :2] / p[:, 2:3]

    # Floor calibration: 1.4 x 4 m rectangle, counter-clockwise seen from above.
    ref = np.array([[0.0, 0.0], [1.4, 0.0], [1.4, 4.0], [0.0, 4.0]])
    pix = to_pix(np.column_stack([ref, np.zeros(4)]))
    a = np.zeros((8, 8))
    b = np.zeros(8)
    for i, ((x, y), (u, v)) in enumerate(zip(ref, pix, strict=True)):
        a[2 * i] = [x, y, 1, 0, 0, 0, -x * u, -y * u]
        a[2 * i + 1] = [0, 0, 0, x, y, 1, -x * v, -y * v]
        b[2 * i], b[2 * i + 1] = u, v
    coeffs = np.linalg.solve(a, b)
    dlt = tmp_path / "floor.dlt2d"
    pd.DataFrame(
        [[0, *coeffs]], columns=["frame"] + [f"dlt_param_{i}" for i in range(1, 9)]
    ).to_csv(dlt, index=False)
    ref_df = pd.DataFrame(
        [[0, *ref.reshape(-1)]], columns=["frame"] + [f"p{i}_{c}" for i in range(4) for c in "xy"]
    )
    ref_path = tmp_path / "floor.ref2d"
    ref_df.to_csv(ref_path, index=False)

    n_frames, fps = 360, 60.0
    n_markers = 70
    cycle, swing = 60, 20
    step = 1.0
    world = np.zeros((n_frames, n_markers, 3))
    heel_h, toe_h = 0.04, 0.02

    def foot_y(f, offset):
        ph = (f + offset) % cycle
        n_cycle = (f + offset) // cycle
        y0 = 0.3 + step * 2 * n_cycle
        if ph < cycle - swing:
            return y0, 0.0
        u = (ph - (cycle - swing)) / swing
        return y0 + step * 2 * u, 0.12 * np.sin(np.pi * u)

    for f in range(n_frames):
        yl, zl = foot_y(f, 0)
        yr, zr = foot_y(f, 30)
        xl, xr = 0.55, 0.85
        pel = np.array([0.70, 0.5 * (yl + yr), 0.95])
        world[f, :] = pel
        world[f, 0] = pel + [0, 0, 0.72]
        world[f, 1] = pel + [-0.03, 0, 0.70]
        world[f, 2] = pel + [0.03, 0, 0.70]
        world[f, 9] = pel + [-0.1, 0, 0]
        world[f, 10] = pel + [0.1, 0, 0]
        for mi, (x, y, z, dy) in {
            13: (xl, yl, zl + 0.08, 0.0),
            14: (xr, yr, zr + 0.08, 0.0),
            17: (xl, yl, zl + heel_h, -0.03),
            20: (xr, yr, zr + heel_h, -0.03),
            15: (xl - 0.03, yl, zl + toe_h, 0.2),
            16: (xl + 0.03, yl, zl + toe_h, 0.2),
            18: (xr - 0.03, yr, zr + toe_h, 0.2),
            19: (xr + 0.03, yr, zr + toe_h, 0.2),
        }.items():
            world[f, mi] = [x, y + dy, z]
    cam = np.stack([to_cam(world[f]) for f in range(n_frames)])
    pel_cam = cam[:, [9, 10], :].mean(axis=1, keepdims=True)
    mono = mono_scale * (cam - pel_cam) + pel_cam * np.array([1.0, 1.0, depth_mult])
    uv = np.stack([to_pix(world[f]) for f in range(n_frames)])

    frames = np.arange(n_frames)
    mono_path, pix_path = tmp_path / "toy_mhr70_rec3d.csv", tmp_path / "toy_markers.csv"
    h3 = ["frame"] + [f"p{m}_{a}" for m in range(n_markers) for a in "xyz"]
    h2 = ["frame"] + [f"p{m}_{a}" for m in range(n_markers) for a in "xy"]
    pd.DataFrame(np.column_stack([frames, mono.reshape(n_frames, -1)]), columns=h3).to_csv(
        mono_path, index=False
    )
    pd.DataFrame(np.column_stack([frames, uv.reshape(n_frames, -1)]), columns=h2).to_csv(
        pix_path, index=False
    )
    return {
        "mono": mono_path,
        "pix": pix_path,
        "dlt": dlt,
        "ref": ref_path,
        "world": world,
        "focal": focal,
        "r_cam": r_cam,
        "fps": fps,
        "size": (1920, 1080),
        "mono_scale": mono_scale,
    }


def test_dlt2d_homography_reproduces_ref2d(tmp_path: Path):
    from vaila.monocular_planar_align import (
        load_dlt2d_file,
        planar_homography_from_dlt2d,
        read_ref2d_points,
    )

    scene = _synthetic_ground_scene(tmp_path)
    _, coeffs = load_dlt2d_file(scene["dlt"])
    h = planar_homography_from_dlt2d(coeffs[0])
    world = read_ref2d_points(scene["ref"])
    assert world.shape == (4, 2)
    back = project_points(np.linalg.inv(h), project_points(h, world))
    np.testing.assert_allclose(back, world, atol=1e-8)


def test_camera_pose_from_plane_homography_recovers_vertical_and_focal(tmp_path: Path):
    from vaila.monocular_planar_align import (
        camera_pose_from_plane_homography,
        estimate_focal_from_homography,
        load_dlt2d_file,
        planar_homography_from_dlt2d,
    )

    scene = _synthetic_ground_scene(tmp_path)
    _, coeffs = load_dlt2d_file(scene["dlt"])
    h = planar_homography_from_dlt2d(coeffs[0])
    f_est, cost = estimate_focal_from_homography(h, 960.0, 540.0)
    assert cost < 1e-3
    assert f_est == pytest.approx(scene["focal"], rel=0.02)
    pose = camera_pose_from_plane_homography(h, scene["focal"], 960.0, 540.0)
    up_true = scene["r_cam"][:, 2]  # world Z (0,0,1) expressed in camera axes
    cosang = float(np.clip(pose["R_wc"][:, 2] @ up_true, -1, 1))
    assert np.degrees(np.arccos(cosang)) < 0.5
    assert pose["camera_height_m"] == pytest.approx(1.4, abs=0.03)


def test_camera_pose_rejects_mirrored_calibration(tmp_path: Path):
    from vaila.monocular_planar_align import (
        camera_pose_from_plane_homography,
        planar_homography_from_dlt2d,
    )

    scene = _synthetic_ground_scene(tmp_path)
    _, coeffs = __import__("vaila.monocular_planar_align", fromlist=["x"]).load_dlt2d_file(
        scene["dlt"]
    )
    h = planar_homography_from_dlt2d(coeffs[0]) @ np.diag([1.0, -1.0, 1.0])  # Y mirrored
    with pytest.raises(ValueError, match="clockwise"):
        camera_pose_from_plane_homography(h, scene["focal"], 960.0, 540.0)


def test_ground_plane_alignment_corrects_depth_and_mediolateral(tmp_path: Path):
    scene = _synthetic_ground_scene(tmp_path)
    result = align_monocular_to_planar_world(
        scene["mono"],
        scene["dlt"],
        tmp_path / "out",
        pixels_path=scene["pix"],
        point_rate=scene["fps"],
        smooth_hz=0.0,
        export_mesh="none",
        expected_height_m=float(np.median(scene["world"][:, 9, 2]) + 0.70) / 0.93,
        ground_options={
            "ref2d_path": scene["ref"],
            "image_size": scene["size"],
            "focal_source": "homography",
        },
        gui=False,
    )
    assert result is not None
    out_dir, base = result
    df = pd.read_csv(Path(out_dir) / f"{base}.csv")
    truth = scene["world"]
    got = df.to_numpy()[:, 1:].reshape(len(df), -1, 3)
    pel_got = got[:, [9, 10], :].mean(axis=1)
    pel_true = truth[:, [9, 10], :].mean(axis=1)
    # ML (X), AP (Y) and vertical (Z) of the pelvis, all frames incl. swing.
    assert float(np.abs(pel_got[:, 0] - pel_true[:, 0]).mean()) < 0.03
    assert float(np.abs(pel_got[:, 1] - pel_true[:, 1]).mean()) < 0.08
    assert float(np.abs(pel_got[:, 2] - pel_true[:, 2]).mean()) < 0.05
    # Global scale recovers the planted mono size error.
    al = pd.read_csv(Path(out_dir) / f"{base}_alignment.csv")
    assert float(al["scale"].mean()) == pytest.approx(1.0 / scene["mono_scale"], rel=0.06)
    # A swing foot must not be dragged to the floor by parallax.
    assert float(got[:, 13, 2].max()) > 0.08


def _run_ground(scene, tmp_path, expected_height_m=None, **kwargs):
    return align_monocular_to_planar_world(
        scene["mono"],
        scene["dlt"],
        tmp_path / "out",
        pixels_path=scene["pix"],
        point_rate=scene["fps"],
        smooth_hz=0.0,
        export_mesh="none",
        expected_height_m=expected_height_m,
        ground_options={"image_size": scene["size"], "focal_source": "homography"},
        gui=False,
        **kwargs,
    )


def test_ground_plane_uses_sibling_ref2d_and_accepts_ref2d_in_ref3d_slot(tmp_path: Path, capsys):
    scene = _synthetic_ground_scene(tmp_path)
    # floor.ref2d sits next to floor.dlt2d: auto-detected without any ref argument.
    assert _run_ground(scene, tmp_path) is not None
    assert "floor.ref2d" in capsys.readouterr().out
    # A .ref2d handed over as ref3d_path is treated as the floor reference.
    assert _run_ground(scene, tmp_path, ref3d_path=scene["ref"]) is not None


def test_gui_asks_ref2d_not_ref3d_for_dlt2d(tmp_path: Path, monkeypatch):
    import tkinter
    from tkinter import filedialog, messagebox, simpledialog

    import vaila.monocular_planar_align as mod

    scene = _synthetic_ground_scene(tmp_path)
    scene["ref"].rename(tmp_path / "other.ref2d")  # no sibling -> the GUI must ask for .ref2d
    asked: list[str] = []
    answers = {
        "Monocular 3D": str(scene["mono"]),
        "Same person": str(scene["pix"]),
        "Planar homographies": str(scene["dlt"]),
        "Floor .ref2d": str(tmp_path / "other.ref2d"),
    }

    def fake_open(**kw):
        title = kw["title"]
        asked.append(title)
        return next((v for k, v in answers.items() if title.startswith(k)), "")

    class _Root:
        def withdraw(self):
            pass

        def destroy(self):
            pass

    monkeypatch.setattr(tkinter, "Tk", _Root)
    monkeypatch.setattr(filedialog, "askopenfilename", fake_open)
    monkeypatch.setattr(mod, "ask_output_directory", lambda *a, **k: str(tmp_path / "gui_out"))
    float_titles: list[str] = []

    def fake_float(title, prompt, **k):
        float_titles.append(title)
        return 1.7 if title.startswith("Subject height") else k.get("initialvalue")

    monkeypatch.setattr(simpledialog, "askfloat", fake_float)
    monkeypatch.setattr(messagebox, "showinfo", lambda *a, **k: None)
    monkeypatch.setattr(messagebox, "askyesno", lambda *a, **k: False)
    monkeypatch.setattr(filedialog, "askdirectory", lambda **k: "")
    seen: dict = {}
    monkeypatch.setattr(
        mod, "align_monocular_to_planar_world", lambda *a, **k: seen.update(k) or ("x", "y")
    )
    assert mod.run_monocular_planar_align_gui() == ("x", "y")
    assert not any("ref3d" in t for t in asked)
    assert any(t.startswith("Floor .ref2d") for t in asked)
    assert str(seen["ground_options"]["ref2d_path"]).endswith("other.ref2d")
    assert seen["expected_height_m"] == pytest.approx(1.7)
    assert float_titles[0].startswith("Subject height")  # asked before fps/smoothing


def test_ground_plane_subject_height_sets_scale_via_eye_height(tmp_path: Path, capsys):
    scene = _synthetic_ground_scene(tmp_path)
    eye_true = float(np.median(scene["world"][:, 9, 2]) + 0.70)  # eyes 0.70 m above the pelvis
    result = _run_ground(scene, tmp_path, expected_height_m=eye_true / 0.93)
    assert result is not None
    assert "subject height" in capsys.readouterr().out
    out_dir, base = result
    df = pd.read_csv(Path(out_dir) / f"{base}.csv")
    eyes = df[["p1_z", "p2_z"]].to_numpy().mean(axis=1)  # markers 1, 2 (0-based)
    assert float(np.median(eyes)) == pytest.approx(eye_true, abs=0.03)
    al = pd.read_csv(Path(out_dir) / f"{base}_alignment.csv")
    assert float(al["scale"].mean()) == pytest.approx(1.0 / scene["mono_scale"], rel=0.05)
    assert float(al["subject_height_m"].iloc[0]) == pytest.approx(eye_true / 0.93)


def test_ground_plane_without_height_uses_native_scale(tmp_path: Path, capsys):
    scene = _synthetic_ground_scene(tmp_path)
    result = _run_ground(scene, tmp_path)
    assert result is not None
    out = capsys.readouterr().out
    assert "No subject height given" in out
    assert "monocular_planar_align v0.4.19" in out  # build banner
    out_dir, base = result
    al = pd.read_csv(Path(out_dir) / f"{base}_alignment.csv")
    assert float(al["scale"].iloc[0]) == pytest.approx(1.0)
    assert "native" in str(al["scale_source"].iloc[0])


def test_ground_plane_wrong_height_warns_when_scales_disagree(tmp_path: Path, capsys):
    scene = _synthetic_ground_scene(tmp_path)
    assert _run_ground(scene, tmp_path, expected_height_m=3.0) is not None
    assert "differ by" in capsys.readouterr().out


def test_cli_subject_height_alias():
    from vaila.monocular_planar_align import build_arg_parser

    args = build_arg_parser().parse_args(["--subject-height-m", "1.7"])
    assert args.expected_height_m == pytest.approx(1.7)
    args = build_arg_parser().parse_args(["--expected-height-m", "1.6"])
    assert args.expected_height_m == pytest.approx(1.6)
