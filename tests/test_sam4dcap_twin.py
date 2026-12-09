"""Synthetic, CPU-only tests for vaila.sam4dcap_twin (+ the OpenSim runner).

Each test builds a KNOWN input and asserts recovery of a ground truth. The
real-data behaviour these back up (marcha run, 644 frames @ 30 fps,
2026-12-09):
  * mapped OpenCap skin markers sat 5.7 cm (lateral knee) and 3.3 cm
    (lateral malleolus) from the MHR70 joint centres -- the MHR LOD1 topology
    matches Meta's mhr2smpl_mapping.npz;
  * case A (mono DLT) and case B (camera frame) gave the same joint angles
    (median |diff| <= 0.6 deg); OpenSim IK marker RMS 1.3 cm mean.

The OpenSim smoke test only runs when ``opensim`` is importable and the
opencap-core files from ``bin/setup_sam4dcap.sh`` are present.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from vaila.sam3dinov3 import MHR70_NAMES
from vaila.sam4dcap_twin import (
    DEFAULT_OPENCAP_DIR,
    DEFAULT_SAM4DCAP_DIR,
    OPENCAP43_YAML,
    OPENPOSE_FROM_MHR70,
    R_CAMERA_TO_OPENSIM,
    R_LAB_TO_OPENSIM,
    BarycentricSampler,
    detect_source,
    fill_gaps,
    harrington_hjc,
    load_marker_yaml,
    lowpass_segments,
    mhr70_to_openpose,
    quietest_window,
    run_opensim_stage,
    run_twin,
    to_uniform_timeline,
    transform_points,
    write_trc,
)


# --------------------------------------------------------------------------- #
# coordinates
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("rotation", "up_source"),
    [(R_LAB_TO_OPENSIM, [0.0, 0.0, 1.0]), (R_CAMERA_TO_OPENSIM, [0.0, -1.0, 0.0])],
)
def test_axis_rotations_are_proper_and_map_up_to_y(rotation, up_source):
    assert np.allclose(rotation @ rotation.T, np.eye(3))
    assert np.isclose(np.linalg.det(rotation), 1.0)
    assert np.allclose(rotation @ np.asarray(up_source), [0.0, 1.0, 0.0])


def test_lab_rotation_keeps_right_and_forward():
    # lab +X right -> OpenSim +Z right; lab +Y forward -> OpenSim +X anterior
    assert np.allclose(R_LAB_TO_OPENSIM @ [1, 0, 0], [0, 0, 1])
    assert np.allclose(R_LAB_TO_OPENSIM @ [0, 1, 0], [1, 0, 0])


def test_transform_points_scale_rotate_translate():
    pts = np.array([[[1.0, 2.0, 3.0]]])
    out = transform_points(pts, R_LAB_TO_OPENSIM, np.array([0.5, 0.0, -1.0]), scale=2.0)
    assert np.allclose(out[0, 0], [2 * 2 + 0.5, 2 * 3, 2 * 1 - 1.0])


# --------------------------------------------------------------------------- #
# barycentric markers
# --------------------------------------------------------------------------- #
def test_barycentric_sampler_matches_manual_interpolation(tmp_path):
    rng = np.random.default_rng(0)
    vertices = rng.normal(size=(6, 3))
    faces = np.array([[0, 1, 2], [2, 3, 4], [1, 4, 5]])
    triangle_ids = np.array([2, 0, 1])  # SMPL vertex k -> MHR triangle
    bary = np.array([[0.2, 0.3, 0.5], [1.0, 0.0, 0.0], [0.25, 0.25, 0.5]])
    mapping = tmp_path / "map.npz"
    np.savez(mapping, triangle_ids=triangle_ids, baryc_coords=bary)

    sampler = BarycentricSampler(mapping, faces, [0, 2])
    got = sampler.sample(vertices)
    expected0 = 0.2 * vertices[1] + 0.3 * vertices[4] + 0.5 * vertices[5]
    expected2 = 0.25 * vertices[2] + 0.25 * vertices[3] + 0.5 * vertices[4]
    assert np.allclose(got, [expected0, expected2])


def test_barycentric_sampler_rejects_foreign_topology(tmp_path):
    mapping = tmp_path / "map.npz"
    np.savez(mapping, triangle_ids=np.array([7]), baryc_coords=np.array([[1.0, 0.0, 0.0]]))
    with pytest.raises(ValueError, match="faces"):
        BarycentricSampler(mapping, np.array([[0, 1, 2]]), [0])


def test_load_marker_yaml_accepts_both_sam4dcap_layouts(tmp_path):
    lai = tmp_path / "lai.yaml"
    lai.write_text(
        "C7_study:\n  type: vertex\n  index: 1306\nRHJC_study:\n  type: joint\n  index: 2\n"
    )
    bsm = tmp_path / "bsm.yaml"
    bsm.write_text("# comment\nBLTI: 1131\nC7: 1306  #spine\n")
    assert load_marker_yaml(lai) == [("C7_study", "vertex", 1306), ("RHJC_study", "joint", 2)]
    assert load_marker_yaml(bsm) == [("BLTI", "vertex", 1131), ("C7", "vertex", 1306)]


def _ik_task_names(setup: Path) -> list[str]:
    import xml.etree.ElementTree as ET

    return [t.get("name", "") for t in ET.parse(setup).getroot().iter("IKMarkerTask")]


def test_marker_names_match_opencap_ik_setups():
    ik_dir = DEFAULT_OPENCAP_DIR / "opensimPipeline" / "IK"
    yml = DEFAULT_SAM4DCAP_DIR / OPENCAP43_YAML
    if not (ik_dir / "Setup_IK.xml").is_file() or not yml.is_file():
        pytest.skip("SAM4Dcap/opencap-core files not set up (bash bin/setup_sam4dcap.sh)")
    names43 = [name for name, _, _ in load_marker_yaml(yml)]
    assert len(names43) == 43
    assert sorted(names43) == sorted(_ik_task_names(ik_dir / "Setup_IK.xml"))
    names_op, _ = mhr70_to_openpose(np.zeros((1, 70, 3)))
    assert sorted(names_op[: len(OPENPOSE_FROM_MHR70)]) == sorted(
        _ik_task_names(ik_dir / "Setup_IK_openpose.xml")
    )


# --------------------------------------------------------------------------- #
# hip joint centre + MHR70 markers
# --------------------------------------------------------------------------- #
def _pelvis():
    # OpenSim-like frame: +X anterior, +Y up, +Z right; PW = 0.25 m, PD = 0.15 m.
    return (
        np.array([0.0, 0.0, 0.125]),
        np.array([0.0, 0.0, -0.125]),
        np.array([-0.15, 0.0, 0.05]),
        np.array([-0.15, 0.0, -0.05]),
    )


def test_harrington_hjc_matches_the_regression():
    r_hjc, l_hjc = harrington_hjc(*_pelvis())
    expected_r = [-0.24 * 0.15 - 0.0099, -0.30 * 0.25 - 0.0109, 0.33 * 0.25 + 0.0073]
    assert np.allclose(r_hjc[0], expected_r, atol=1e-9)
    assert np.allclose(l_hjc[0], [expected_r[0], expected_r[1], -expected_r[2]], atol=1e-9)


def test_harrington_hjc_is_frame_invariant():
    from scipy.spatial.transform import Rotation

    rot = Rotation.from_euler("xyz", [30, -50, 110], degrees=True).as_matrix()
    shift = np.array([3.0, -1.0, 12.0])
    moved = [rot @ p + shift for p in _pelvis()]
    r0, l0 = harrington_hjc(*_pelvis())
    r1, l1 = harrington_hjc(*moved)
    assert np.allclose(r1[0], rot @ r0[0] + shift)
    assert np.allclose(l1[0], rot @ l0[0] + shift)


def test_mhr70_to_openpose_names_and_midhip():
    kp = np.random.default_rng(1).normal(size=(4, 70, 3))
    names, data = mhr70_to_openpose(kp)
    assert names[: len(OPENPOSE_FROM_MHR70)] == [
        "Neck", "RShoulder", "LShoulder", "RHip", "LHip", "midHip", "RKnee", "LKnee",
        "RAnkle", "LAnkle", "RHeel", "LHeel", "RSmallToe", "LSmallToe", "RBigToe",
        "LBigToe", "RElbow", "LElbow", "RWrist", "LWrist",
    ]  # fmt: skip
    assert data.shape == (4, 20 + 70, 3)
    i = MHR70_NAMES.index
    assert np.allclose(
        data[:, names.index("midHip")], kp[:, [i("left-hip"), i("right-hip")]].mean(1)
    )
    assert np.allclose(data[:, names.index("RBigToe")], kp[:, i("right-big-toe-tip")])
    assert names[20] == "mhr_nose"


# --------------------------------------------------------------------------- #
# cleaning and timing
# --------------------------------------------------------------------------- #
def test_fill_gaps_short_interior_only():
    x = np.arange(20, dtype=float)
    x[[0, 5, 6, 12, 13, 14, 15]] = np.nan  # leading gap, 2-gap, 4-gap
    out = fill_gaps(x.reshape(20, 1, 1), max_gap=3)[:, 0, 0]
    assert np.isnan(out[0])  # never extrapolate
    assert np.allclose(out[5:7], [5.0, 6.0])  # short gap filled linearly
    assert np.isnan(out[12:16]).all()  # long gap kept


def test_lowpass_keeps_constants_and_nan_runs():
    data = np.full((120, 2, 3), 1.5)
    data[40:50, 1, :] = np.nan
    out = lowpass_segments(data, rate=60.0, cutoff_hz=6.0)
    assert np.isnan(out[40:50, 1]).all()
    finite = np.isfinite(out)
    assert np.allclose(out[finite], 1.5)


def test_lowpass_attenuates_high_frequency():
    t = np.arange(300) / 100.0
    signal = np.sin(2 * np.pi * 1.0 * t) + 0.3 * np.sin(2 * np.pi * 30.0 * t)
    data = np.repeat(signal[:, None, None], 3, axis=2)
    out = lowpass_segments(data, rate=100.0, cutoff_hz=6.0)[:, 0, 0]
    mid = slice(50, 250)
    assert np.max(np.abs(out[mid] - np.sin(2 * np.pi * t[mid]))) < 0.05


def test_uniform_timeline_respects_stride_and_holes():
    frames = np.array([0, 2, 4, 10])
    data = np.arange(4, dtype=float).reshape(4, 1, 1) * np.ones((1, 1, 3))
    grid, full, _, step = to_uniform_timeline(frames, data)
    assert step == 2
    assert grid.tolist() == [0, 2, 4, 6, 8, 10]
    assert np.isnan(full[3:5]).all() and full[5, 0, 0] == 3.0


def test_quietest_window_finds_the_still_phase():
    rate = 30.0
    t = np.arange(300) / rate
    data = np.zeros((300, 3, 3))
    data[:, 0, 0] = 0.2 * np.sin(2 * np.pi * 1.2 * t)  # a moving limb...
    data[150:200, 0, 0] = data[150, 0, 0]  # ...that stops for 50 frames
    start, end, spread = quietest_window(data, rate, duration_s=1.0)
    assert start >= 150 and end <= 199
    assert spread < 1e-9


# --------------------------------------------------------------------------- #
# TRC writer
# --------------------------------------------------------------------------- #
def test_write_trc_header_counts_and_nan(tmp_path):
    data = np.arange(2 * 2 * 3, dtype=float).reshape(2, 2, 3)
    data[1, 1] = np.nan
    path = tmp_path / "x.trc"
    write_trc(path, ["A", "B"], data, np.array([0.0, 0.04]), 25.0)
    lines = path.read_text().splitlines()
    assert lines[0].startswith("PathFileType\t4\t(X/Y/Z)")
    assert lines[2].split("\t")[2:5] == ["2", "2", "m"]
    assert lines[3].split("\t")[:3] == ["Frame#", "Time", "A"]
    assert lines[4].split("\t")[2:5] == ["X1", "Y1", "Z1"]
    assert lines[6].split("\t")[-3:] == ["NaN", "NaN", "NaN"]


def test_write_trc_reads_back_in_opensim(tmp_path):
    osim = pytest.importorskip("opensim")
    data = np.random.default_rng(2).normal(size=(5, 3, 3))
    data[2, 0] = np.nan
    path = tmp_path / "x.trc"
    write_trc(path, ["A", "B", "C"], data, np.arange(5) / 50.0, 50.0)
    table = osim.TimeSeriesTableVec3(str(path))
    assert table.getNumRows() == 5 and list(table.getColumnLabels()) == ["A", "B", "C"]
    assert np.isclose(table.getRowAtIndex(4)[1].get(2), data[4, 1, 2], atol=1e-6)
    assert np.isnan(table.getRowAtIndex(2)[0].get(0))


# --------------------------------------------------------------------------- #
# detection + end-to-end (synthetic, TRC only)
# --------------------------------------------------------------------------- #
def _write_wide_csv(path: Path, frames, kp):
    header = ["frame"] + [f"p{m}_{a}" for m in range(kp.shape[1]) for a in "xyz"]
    rows = [[f] + list(k.ravel()) for f, k in zip(frames, kp, strict=True)]
    np.savetxt(path, np.asarray(rows), delimiter=",", header=",".join(header), comments="")


def _synthetic_camera_run(root: Path, n_frames=40, person=3, kp_offset=0.0):
    """Camera-frame sam3dinov3-like folder with a 6-vertex 'mesh'."""
    run = root / "clip_sam3dinov3_visualized_id_03"
    (run / "meshes").mkdir(parents=True)
    faces = np.array([[0, 1, 2], [2, 3, 4], [1, 4, 5]])
    np.save(run / "mesh_faces.npy", faces)
    base = np.array(
        [[0, -1.7, 0], [0.1, -1.0, 0], [-0.1, -1.0, 0], [0.1, -0.5, 0], [-0.1, -0.5, 0], [0, 0, 0]],
        dtype=np.float32,
    )
    kp = np.zeros((n_frames, 70, 3))
    for f in range(n_frames):
        np.savez_compressed(
            run / "meshes" / f"frame_{f:06d}.npz",
            obj_ids=np.array([person], dtype=np.int32),
            vertices=base[None],
            cam_t=np.array([[0.01 * f, 0.0, 5.0]], dtype=np.float32),
        )
        kp[f] = base.mean(0) + [0.01 * f, 0.0, 5.0] + kp_offset
    _write_wide_csv(run / f"clip_id_{person:02d}_mhr70_rec3d.csv", np.arange(n_frames), kp)
    (run / "sam3dinov3_selected_id_manifest.json").write_text(
        json.dumps({"fps": 25.0, "selected_ids": [person], "source_video": "/x/clip.mp4"})
    )
    return run


def _synthetic_resources(root: Path, extra_yaml: str = "") -> tuple[Path, Path]:
    s4d = root / "SAM4Dcap-core"
    yml = s4d / "SAM4Dcap" / "align_43marks" / "markers_lai_43.yaml"
    yml.parent.mkdir(parents=True)
    yml.write_text(
        "A_study:\n  type: vertex\n  index: 0\nB_study:\n  type: vertex\n  index: 1\n"
        "RHJC_study:\n  type: joint\n  index: 2\nLHJC_study:\n  type: joint\n  index: 1\n"
        + extra_yaml
    )
    mapping = root / "map.npz"
    np.savez(
        mapping,
        triangle_ids=np.array([0, 2]),
        baryc_coords=np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    )
    return s4d, mapping


def test_detect_camera_run(tmp_path):
    run = _synthetic_camera_run(tmp_path)
    src = detect_source(run)
    assert src.kind == "camera" and src.has_meshes
    assert src.fps == 25.0 and src.person_ids == [3] and src.stem == "clip"
    # the parent folder holds exactly one run -> found by descending one level
    assert detect_source(tmp_path).root == run


def test_detect_aligned_run(tmp_path):
    run = tmp_path / "vaila_mono_dlt_20260101_000000"
    (run / "meshes_obj").mkdir(parents=True)
    _write_wide_csv(run / "mono_dlt_x.csv", np.arange(3), np.zeros((3, 70, 3)))
    (run / "mono_dlt_x_alignment.csv").write_text("frame,reprojection_px\n0,0.5\n")
    (run / "README_monocular_dlt_align.txt").write_text("point rate          : 50.0 Hz\n")
    (run / "meshes_obj" / "frame_000000.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    src = detect_source(run)
    assert src.kind == "aligned" and src.mesh_format == "obj"
    assert src.stem == "mono_dlt_x" and src.fps == 50.0


def test_run_twin_camera_opencap43_trc_only(tmp_path):
    run = _synthetic_camera_run(tmp_path / "in")
    s4d, mapping = _synthetic_resources(tmp_path)
    meta = run_twin(
        run,
        tmp_path / "out",
        marker_set="opencap43",
        run_opensim=False,
        cutoff_hz=0.0,
        sam4dcap_dir=s4d,
        mhr_mapping=mapping,
    )
    assert meta["marker_names"] == ["A_study", "B_study", "RHJC_study", "LHJC_study"]
    assert meta["input"]["person_id"] == 3
    assert np.allclose(meta["coordinates"]["R"], R_CAMERA_TO_OPENSIM)
    trc = Path(meta["outputs"]["trc"])
    rows = np.loadtxt(trc, skiprows=5)
    assert rows.shape == (40, 2 + 4 * 3)
    y = rows[:, 3::3]
    assert np.isclose(np.percentile(y.min(axis=1), 5), 0.0, atol=1e-6)  # floor at y = 0
    # A_study = vertex 0 (the 'head', 1.7 m above vertex 5 at the floor)
    assert np.allclose(rows[:, 3], 1.7, atol=1e-5)


def test_run_twin_rejects_wrong_topology(tmp_path):
    # a skin marker named like the knee QC pair, 1 m away from the MHR70 knee
    run = _synthetic_camera_run(tmp_path / "in", kp_offset=1.0)
    s4d, mapping = _synthetic_resources(
        tmp_path, extra_yaml="r_knee_study:\n  type: vertex\n  index: 0\n"
    )
    with pytest.raises(ValueError, match="topology"):
        run_twin(
            run,
            tmp_path / "out",
            marker_set="opencap43",
            run_opensim=False,
            sam4dcap_dir=s4d,
            mhr_mapping=mapping,
        )


def test_run_twin_requires_mass_for_opensim(tmp_path):
    run = _synthetic_camera_run(tmp_path / "in")
    with pytest.raises(ValueError, match="mass"):
        run_twin(run, tmp_path / "out", marker_set="mhr70_native", run_opensim=True)


# --------------------------------------------------------------------------- #
# OpenSim runner smoke test (model markers at the default pose -> RMS ~ 0)
# --------------------------------------------------------------------------- #
def test_opensim_runner_recovers_model_markers(tmp_path):
    osim = pytest.importorskip("opensim")
    models = DEFAULT_OPENCAP_DIR / "opensimPipeline" / "Models"
    if not (models / "LaiUhlrich2022.osim").is_file():
        pytest.skip("opencap-core not set up (bash bin/setup_sam4dcap.sh)")
    osim.Logger.setLevelString("error")
    model = osim.Model(str(models / "LaiUhlrich2022.osim"))
    model.set_MarkerSet(osim.MarkerSet(str(models / "LaiUhlrich2022_markers_augmenter.xml")))
    state = model.initSystem()
    names = [m.getName() for m in model.getMarkerSet()]
    static = np.array([m.getLocationInGround(state).to_numpy() for m in model.getMarkerSet()])
    n = 40
    data = np.repeat(static[None], n, axis=0)
    data[:, :, 0] += np.linspace(0.0, 0.2, n)[:, None]  # slow forward drift
    trc = tmp_path / "model_markers.trc"
    times = np.arange(n) / 20.0
    write_trc(trc, names, data, times, 20.0)

    result = run_opensim_stage(
        out_dir=tmp_path / "opensim",
        stem="synthetic",
        trc_path=trc,
        marker_set="opencap43",
        opencap_dir=DEFAULT_OPENCAP_DIR,
        scaling_setup="any_pose",
        mass_kg=75.0,
        height_m=1.8,
        scale_range=(0.0, 1.0),
        ik_range=(float(times[0]), float(times[-1])),
        opensim_python=__import__("sys").executable,
    )
    assert result["status"] == "ok", result.get("error")
    assert 0.9 < result["scale_factor_min"] <= result["scale_factor_max"] < 1.1
    assert result["ik_rms_max_m"] < 0.005
    assert Path(result["ik_motion"]).is_file()
