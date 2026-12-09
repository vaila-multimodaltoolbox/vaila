"""
Tests for vaila/sam4dcap_scene.py (Blender / mkvis3d scene of a SAM4Dcap Twin)
and the scene-data step of vaila/sam4dcap_opensim_runner.py.

Synthetic data only; the OpenSim replay test needs the opensim extra plus
``bash bin/setup_sam4dcap.sh`` (opencap-core model + opensim-models Geometry)
and is skipped otherwise.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from vaila.sam4dcap_scene import (
    AXIS_LENGTH_M,
    DEFAULT_GEOMETRY_DIR,
    LAI_UHLRICH_BODIES,
    OPENSIM_TO_LAB,
    blender_script_text,
    build_scene,
    canonical_template,
    fill_nan_nearest,
    quaternions_wxyz,
    read_trc,
    scene_edges,
    scene_labels,
    source_to_lab_matrix,
    to_lab,
    write_mkvis3d_templates,
)
from vaila.sam4dcap_twin import (
    DEFAULT_OPENCAP_DIR,
    DEFAULT_SAM4DCAP_DIR,
    OPENCAP43_YAML,
    R_LAB_TO_OPENSIM,
    write_trc,
)

# num_keypoints of the templates that ship in mkvis3d/skeleton_templates (2026-12-09)
MKVIS3D_EXISTING_SIZES = {15, 17, 21, 25, 26, 29, 32, 33, 42, 49, 70, 75, 133, 308}
BODY_NAMES = [b for b, _ in LAI_UHLRICH_BODIES]
BODY_PARENTS = [BODY_NAMES.index(p) if p else -1 for _, p in LAI_UHLRICH_BODIES]


def _mkvis3d_side(label: str) -> str | None:
    """Port of mkvis3d viewer.js getMarkerSide (prefix, suffix, infix)."""
    low = label.lower()
    for side in ("r", "l"):
        if low.startswith(f"{side}_") or low.endswith(f"_{side}") or f"_{side}_" in low:
            return side
    return None


# --------------------------------------------------------------------------- #
# frames
# --------------------------------------------------------------------------- #
def test_opensim_to_lab_is_proper_and_up_is_z():
    assert np.isclose(np.linalg.det(OPENSIM_TO_LAB), 1.0)
    assert np.allclose(OPENSIM_TO_LAB @ OPENSIM_TO_LAB.T, np.eye(3))
    np.testing.assert_allclose(to_lab(np.array([0.0, 1.0, 0.0])), [0.0, 0.0, 1.0], atol=1e-12)
    # inverse of the twin's lab -> OpenSim rotation: a case-A twin returns to its lab frame
    p = np.array([0.3, -1.2, 0.9])
    np.testing.assert_allclose(to_lab(R_LAB_TO_OPENSIM @ p), p, atol=1e-12)


def test_source_to_lab_matrix_matches_the_twin_formula():
    rng = np.random.default_rng(1)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rotation = q * np.sign(np.linalg.det(q))
    coords = {"R": rotation.tolist(), "t": [0.1, 0.9, -0.4], "scale": 1.2}
    m = source_to_lab_matrix(coords)
    p = rng.normal(size=3)
    expected = OPENSIM_TO_LAB @ (1.2 * rotation @ p + np.array([0.1, 0.9, -0.4]))
    np.testing.assert_allclose(m[:3, :3] @ p + m[:3, 3], expected, atol=1e-12)
    np.testing.assert_allclose(m[3], [0, 0, 0, 1])


def test_quaternions_are_continuous_and_round_trip():
    from scipy.spatial.transform import Rotation

    angles = np.linspace(0.0, 4.0 * np.pi, 50)  # two full turns: sign flips without the fix
    mats = Rotation.from_rotvec(np.outer(angles, [0.0, 0.0, 1.0])).as_matrix()[:, None]
    quats = quaternions_wxyz(mats)
    assert quats.shape == (50, 1, 4)
    assert np.all(np.einsum("fi,fi->f", quats[1:, 0], quats[:-1, 0]) > 0)
    back = Rotation.from_quat(np.concatenate([quats[..., 1:], quats[..., :1]], -1)[:, 0])
    np.testing.assert_allclose(back.as_matrix(), mats[:, 0], atol=1e-9)


def test_fill_nan_nearest_holds_edges_and_gaps():
    data = np.arange(5 * 1 * 3, dtype=float).reshape(5, 1, 3)
    data[0] = np.nan
    data[2] = np.nan
    out = fill_nan_nearest(data)
    np.testing.assert_allclose(out[0], data[1])
    np.testing.assert_allclose(out[2], data[1])
    np.testing.assert_allclose(out[4], data[4])


# --------------------------------------------------------------------------- #
# labels, edges, mkvis3d templates
# --------------------------------------------------------------------------- #
def test_scene_labels_and_edges_layout():
    exp = ["A_r", "B"]
    model = ["B"]
    labels = scene_labels(BODY_NAMES, exp, model)
    n = len(BODY_NAMES)
    assert len(labels) == 4 * n + 3
    assert labels[n : n + 3] == ["seg_pelvis_X", "seg_pelvis_Y", "seg_pelvis_Z"]
    edges = scene_edges(BODY_NAMES, BODY_PARENTS, exp, model)
    assert (0, BODY_NAMES.index("femur_r")) in edges  # skeleton
    assert (0, n) in edges  # pelvis LCS tip
    assert edges[-1] == (4 * n + 1, 4 * n + 2)  # exp B <-> mdl_B
    assert len(edges) == (n - 1) + 3 * n + 1


@pytest.mark.parametrize("marker_set,size", [("opencap43", 166), ("mhr70_native", 190)])
def test_canonical_templates_are_valid_and_auto_pickable(marker_set, size):
    if marker_set == "opencap43" and not (DEFAULT_SAM4DCAP_DIR / OPENCAP43_YAML).is_file():
        pytest.skip("SAM4Dcap marker YAML not set up (bash bin/setup_sam4dcap.sh)")
    t = canonical_template(marker_set)
    labels = t["keypoints"]
    assert t["num_keypoints"] == len(labels) == size
    assert size not in MKVIS3D_EXISTING_SIZES  # mkvis3d picks a template by unique size
    assert len(set(labels)) == len(labels)
    assert not [lb for lb in labels if re.match(r"^(.+)_p\d+$", lb)]  # mkvis3d person groups
    pairs = set()
    for a, b in t["connections"]:
        ia, ib = int(a[1:]), int(b[1:])
        assert 0 <= ia < size and 0 <= ib < size and ia != ib
        pairs.add(tuple(sorted((ia, ib))))
    assert len(pairs) == len(t["connections"])
    for body in BODY_NAMES:  # right/left colours in mkvis3d
        expected = body[-1] if body[-2:] in ("_r", "_l") else None
        assert _mkvis3d_side(f"seg_{body}") == expected
        assert _mkvis3d_side(f"seg_{body}_X") == expected


def test_write_mkvis3d_templates(tmp_path):
    if not (DEFAULT_SAM4DCAP_DIR / OPENCAP43_YAML).is_file():
        pytest.skip("SAM4Dcap marker YAML not set up (bash bin/setup_sam4dcap.sh)")
    paths = write_mkvis3d_templates(tmp_path)
    assert sorted(p.name for p in paths) == [
        "opensim_twin_mhr70_native.json",
        "opensim_twin_opencap43.json",
    ]
    for p in paths:
        assert json.loads(p.read_text())["schema"] == p.stem


# --------------------------------------------------------------------------- #
# build_scene on a synthetic twin run
# --------------------------------------------------------------------------- #
def _synthetic_twin(root: Path, n_frames: int = 6) -> Path:
    """A processed_sam4dcap_* folder with the scene data already present."""
    run = root / "processed_sam4dcap_20261209_000000"
    (run / "scene").mkdir(parents=True)
    source = root / "source"
    (source / "meshes").mkdir(parents=True)
    fps = 30.0
    frames = np.arange(n_frames) * 2  # stride 2
    times = frames / fps
    names = ["M1_r", "M2", "M3_l"]
    rng = np.random.default_rng(0)

    # OpenSim-ground data: pelvis walks along +X (anterior)
    n_b = len(BODY_NAMES)
    body_pos = rng.normal(scale=0.3, size=(n_frames, n_b, 3))
    body_pos[:, 0] = np.c_[
        np.linspace(0, 0.5, n_frames), np.full(n_frames, 0.95), np.zeros(n_frames)
    ]
    body_rot = np.repeat(np.eye(3)[None, None], n_frames, 0).repeat(n_b, 1)
    exp = rng.normal(size=(n_frames, 3, 3))
    exp[3, 1] = np.nan
    model = exp[:, :2] + 0.01  # M3_l has no model marker
    model[3, 1] = exp[2, 1] + 0.01
    np.savez(
        run / "scene" / "twin_motion.npz",
        times=times,
        body_names=np.array(BODY_NAMES),
        body_parent=np.array(BODY_PARENTS, dtype=np.int32),
        body_pos=body_pos,
        body_rot=body_rot,
        marker_names=np.array(names[:2]),
        model_markers=model,
        frame="opensim_ground",
    )
    np.savez(
        run / "scene" / "bones.npz",
        vertices=np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]], float),
        faces=np.array([[0, 1, 2]]),
        vert_start=np.array([0]),
        face_start=np.array([0]),
        mesh_body=np.array([0]),
        mesh_names=np.array(["r_pelvis.vtp"]),
    )
    trc = run / "synthetic_opencap43.trc"
    write_trc(trc, names, exp, times, fps / 2)

    np.save(source / "mesh_faces.npy", np.array([[0, 1, 2]]))
    for f in frames[:4]:  # surface for the first 4 frames only
        np.savez(
            source / "meshes" / f"frame_{f:06d}.npz",
            obj_ids=np.array([7, 3]),
            vertices=rng.normal(size=(2, 3, 3)),
            cam_t=rng.normal(size=(2, 3)),
        )
    meta = {
        "marker_set": "opencap43",
        "input": {"folder": str(source), "mesh_format": "npz", "person_id": 3},
        "timing": {"video_fps": fps, "data_rate_hz": fps / 2},
        "coordinates": {"R": np.eye(3).tolist(), "t": [0, 0, 0], "scale": 1.0},
        "outputs": {"trc": str(trc)},
        "opensim": {"status": "ok"},
    }
    (run / "sam4dcap_twin_metadata.json").write_text(json.dumps(meta))
    return run


def test_build_scene_writes_c3d_skeleton_and_blender_script(tmp_path):
    ezc3d = pytest.importorskip("ezc3d")
    run = _synthetic_twin(tmp_path)
    info = build_scene(run)

    n_b = len(BODY_NAMES)
    assert info["n_labels"] == 4 * n_b + 3 + 2
    assert info["mkvis3d_template"] == "opensim_twin_custom"
    assert info["surface_frames"] == 4

    c3d = ezc3d.c3d(info["c3d"])
    labels = c3d["parameters"]["POINT"]["LABELS"]["value"]
    assert labels[:2] == ["seg_pelvis", "seg_femur_r"]
    assert labels[-2:] == ["mdl_M1_r", "mdl_M2"]
    pts = c3d["data"]["points"][:3]  # (3, n_labels, n_frames), metres as written
    motion = np.load(run / "scene" / "twin_motion.npz")
    np.testing.assert_allclose(pts[:, 0, :].T, to_lab(motion["body_pos"][:, 0]), atol=1e-5)
    # LCS tip = origin + 0.1 m along the body's lab axis (identity rotation -> OpenSim X)
    np.testing.assert_allclose(
        pts[:, n_b, 0], to_lab(motion["body_pos"][0, 0] + [AXIS_LENGTH_M, 0, 0]), atol=1e-5
    )
    # the NaN TRC sample is held from the previous frame for the animation
    exp_m2 = pts[:, 4 * n_b + 1, :].T
    np.testing.assert_allclose(exp_m2[3], exp_m2[2], atol=1e-6)

    skeleton = json.loads(Path(info["mkvis3d_skeleton"]).read_text())
    assert skeleton["num_keypoints"] == len(labels) == len(skeleton["keypoints"])
    assert ["p0", "p1"] in skeleton["connections"]

    blender = np.load(info["blender_npz"])
    assert blender["body_quat"].shape == (6, n_b, 4)
    script = Path(info["blender_script"]).read_text()
    assert "@CONFIG@" not in script
    compile(script, "opensim_twin_blender.py", "exec")
    meta = json.loads((run / "sam4dcap_twin_metadata.json").read_text())
    assert meta["scene"]["c3d"] == info["c3d"]


def test_build_scene_without_surface_and_trc_reader(tmp_path):
    run = _synthetic_twin(tmp_path)
    info = build_scene(run, surface=False)
    assert info["surface_frames"] == 0
    names, times, data = read_trc(run / "synthetic_opencap43.trc")
    assert names == ["M1_r", "M2", "M3_l"]
    assert data.shape == (6, 3, 3) and np.isnan(data[3, 1]).all()
    np.testing.assert_allclose(times, np.arange(6) * 2 / 30.0, atol=1e-6)


def test_build_scene_refuses_a_twin_without_ik(tmp_path):
    run = _synthetic_twin(tmp_path)
    for f in (run / "scene").iterdir():
        f.unlink()
    meta = json.loads((run / "sam4dcap_twin_metadata.json").read_text())
    meta["opensim"] = {}
    (run / "sam4dcap_twin_metadata.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="no OpenSim IK"):
        build_scene(run)


def test_blender_script_text_embeds_valid_json():
    config = {"stem": "x", "fps": 30, "fps_base": 1.0, "n_frames": 2, "surface": None}
    text = blender_script_text(config)
    start = text.index('json.loads(r"""') + len('json.loads(r"""')
    assert json.loads(text[start : text.index('""")', start)]) == config


# --------------------------------------------------------------------------- #
# OpenSim replay (runner scene step)
# --------------------------------------------------------------------------- #
def test_runner_scene_data_replays_the_generic_model(tmp_path):
    osim = pytest.importorskip("opensim")
    from vaila.sam4dcap_opensim_runner import export_scene_data

    generic = DEFAULT_OPENCAP_DIR / "opensimPipeline" / "Models" / "LaiUhlrich2022.osim"
    if not generic.is_file() or not DEFAULT_GEOMETRY_DIR.is_dir():
        pytest.skip("opencap-core / opensim-models not set up (bash bin/setup_sam4dcap.sh)")
    osim.Logger.setLevelString("error")
    model_path = tmp_path / "model" / "generic.osim"
    model_path.parent.mkdir()
    shutil.copy(generic, model_path)
    model = osim.Model(str(model_path))
    coords = [c.getName() for c in model.getCoordinateSet()]

    times = np.array([0.0, 0.1, 0.2])
    values = np.zeros((3, len(coords)))
    tx, ty, tz = (coords.index(n) for n in ("pelvis_tx", "pelvis_ty", "pelvis_tz"))
    values[:, tx] = [0.0, 0.1, 0.2]
    values[:, ty] = 0.95
    values[:, tz] = [0.0, -0.05, 0.05]
    values[:, coords.index("knee_angle_r")] = 30.0  # degrees in the .mot
    mot = tmp_path / "ik.mot"
    header = (
        f"ik\nversion=1\nnRows={len(times)}\nnColumns={len(coords) + 1}\ninDegrees=yes\nendheader\n"
    )
    rows = ["\t".join(["time", *coords])]
    rows += ["\t".join(f"{v:.6f}" for v in (t, *row)) for t, row in zip(times, values, strict=True)]
    mot.write_text(header + "\n".join(rows) + "\n")

    result = export_scene_data(osim, model_path, mot, tmp_path / "scene", [DEFAULT_GEOMETRY_DIR])
    assert result["scene_frames"] == 3
    assert result["scene_bone_meshes"] > 70 and not result["scene_bone_meshes_skipped"]
    motion = np.load(tmp_path / "scene" / "twin_motion.npz")
    names = list(motion["body_names"])
    np.testing.assert_allclose(
        motion["body_pos"][:, names.index("pelvis")], values[:, [tx, ty, tz]], atol=1e-9
    )
    rot = motion["body_rot"]
    np.testing.assert_allclose(
        np.einsum("fbij,fbkj->fbik", rot, rot), np.broadcast_to(np.eye(3), rot.shape), atol=1e-9
    )
    bones = np.load(tmp_path / "scene" / "bones.npz")
    assert len(bones["mesh_names"]) == result["scene_bone_meshes"]
    copied = model_path.parent / "Geometry"
    assert (copied / str(bones["mesh_names"][0])).is_file()
