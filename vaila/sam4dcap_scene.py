"""
Project: vailá
Script: sam4dcap_scene.py
Authors: Paulo Santiago
Email: paulosantiago@usp.br
GitHub: https://github.com/vaila-multimodaltoolbox/vaila

Creation Date: 09 December 2026
Update Date: 09 December 2026
Version: 0.4.19

Description:
    3D scene of a SAM4Dcap Twin run (``processed_sam4dcap_*``) for vailá's own
    viewers, so the OpenSim result can be inspected without the OpenSim GUI:

    * **Blender** -- ``scene/opensim_twin_blender.py``: the scaled model's bones
      (.vtp) animated by the IK, the local coordinate system (RGB axes) of every
      segment, experimental vs model markers with the IK error as a line, the
      skeleton through the joint centres, and the SAM 3D Body (MHR) surface as a
      semi-transparent shape-key sequence read from the original mesh files.
    * **mkvis3d** -- ``scene/<stem>_twin.c3d`` + ``<stem>_twin_skeleton.json``:
      segment origins, LCS axis tips, experimental and model markers. The same
      template ships in mkvis3d's ``skeleton_templates`` (``--write-mkvis3d-
      templates``), so mkvis3d draws the skeleton by itself.

    Output frame: vailá lab convention, metres, +Z up
    (``p_lab = R_LAB_TO_OPENSIM.T @ p_opensim``). A case-A (lab-frame) twin comes
    back exactly in its original lab frame.

    The body poses, model markers and bone meshes come from
    ``sam4dcap_opensim_runner.py`` (OpenSim API, child process); this module
    only needs numpy (+ ezc3d for the C3D).

Usage:
    uv run --no-sync python -u vaila/sam4dcap_scene.py -i /path/processed_sam4dcap_YYYYMMDD_HHMMSS
    uv run --no-sync python -u vaila/sam4dcap_scene.py -i RUN --open blender
    uv run --no-sync python -u vaila/sam4dcap_scene.py -i RUN --open mkvis3d
    uv run --no-sync python -u vaila/sam4dcap_scene.py --write-mkvis3d-templates ../mkvis3d/skeleton_templates

License:
    This program is licensed under the GNU Affero General Public License v3.0.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

try:
    from .sam4dcap_twin import (
        DEFAULT_SAM4DCAP_DIR,
        OPENCAP43_YAML,
        OPENPOSE_FROM_MHR70,
        R_LAB_TO_OPENSIM,
        RUNNER_PATH,
        THIRD_PARTY_DIR,
        load_marker_yaml,
        mhr70_to_openpose,
        resolve_opensim_python,
    )
except ImportError:
    from sam4dcap_twin import (  # ty: ignore[unresolved-import]
        DEFAULT_SAM4DCAP_DIR,
        OPENCAP43_YAML,
        OPENPOSE_FROM_MHR70,
        R_LAB_TO_OPENSIM,
        RUNNER_PATH,
        THIRD_PARTY_DIR,
        load_marker_yaml,
        mhr70_to_openpose,
        resolve_opensim_python,
    )

MODULE_LABEL = "vaila/sam4dcap_scene"
SCENE_SCHEMA = "vaila_sam4dcap_scene_v1"
DEFAULT_GEOMETRY_DIR = THIRD_PARTY_DIR / "opensim-models" / "Geometry"
OPENSIM_TO_LAB = R_LAB_TO_OPENSIM.T  # OpenSim (+X ant, +Y up, +Z right) -> lab (+Z up)
AXIS_LENGTH_M = 0.10
BLENDER_SCRIPT_NAME = "opensim_twin_blender.py"

# LaiUhlrich2022 without patellae (the IK model), in model order: (body, parent).
LAI_UHLRICH_BODIES: tuple[tuple[str, str | None], ...] = (
    ("pelvis", None),
    ("femur_r", "pelvis"),
    ("tibia_r", "femur_r"),
    ("talus_r", "tibia_r"),
    ("calcn_r", "talus_r"),
    ("toes_r", "calcn_r"),
    ("femur_l", "pelvis"),
    ("tibia_l", "femur_l"),
    ("talus_l", "tibia_l"),
    ("calcn_l", "talus_l"),
    ("toes_l", "calcn_l"),
    ("torso", "pelvis"),
    ("humerus_r", "torso"),
    ("ulna_r", "humerus_r"),
    ("radius_r", "ulna_r"),
    ("hand_r", "radius_r"),
    ("humerus_l", "torso"),
    ("ulna_l", "humerus_l"),
    ("radius_l", "ulna_l"),
    ("hand_l", "radius_l"),
)
TEMPLATE_NAMES = {
    "opencap43": "opensim_twin_opencap43",
    "mhr70_native": "opensim_twin_mhr70_native",
}


def _log(message: str) -> None:
    with contextlib.suppress(OSError, BrokenPipeError):
        print(f">> {MODULE_LABEL}: {message}", flush=True)


# --------------------------------------------------------------------------- #
# labels / skeleton (shared by the C3D, the run's JSON and the mkvis3d templates)
# --------------------------------------------------------------------------- #
def scene_labels(body_names: list[str], exp_names: list[str], model_names: list[str]) -> list[str]:
    """C3D label order: segment origins, LCS tips (X, Y, Z per segment),
    experimental markers, model markers (``mdl_`` + name)."""
    labels = [f"seg_{b}" for b in body_names]
    labels += [f"seg_{b}_{axis}" for b in body_names for axis in "XYZ"]
    labels += list(exp_names)
    labels += [f"mdl_{n}" for n in model_names]
    return labels


def scene_edges(
    body_names: list[str],
    body_parents: list[int],
    exp_names: list[str],
    model_names: list[str],
) -> list[tuple[int, int]]:
    """Index pairs into :func:`scene_labels`: skeleton (parent -> child origin),
    LCS (origin -> axis tips) and the IK error (experimental <-> model marker)."""
    n_bodies = len(body_names)
    edges = [(parent, child) for child, parent in enumerate(body_parents) if parent >= 0]
    for b in range(n_bodies):
        edges += [(b, n_bodies + 3 * b + axis) for axis in range(3)]
    exp_start = 4 * n_bodies
    model_start = exp_start + len(exp_names)
    exp_index = {name: i for i, name in enumerate(exp_names)}
    edges += [(exp_start + exp_index[name], model_start + j) for j, name in enumerate(model_names)]
    return edges


def mkvis3d_template(
    schema: str, labels: list[str], edges: list[tuple[int, int]], note: str
) -> dict:
    """mkvis3d ``skeleton_templates`` layout (0-based ``pN`` connections)."""
    return {
        "schema": schema,
        "num_keypoints": len(labels),
        "note": note,
        "keypoints": list(labels),
        "connections": [[f"p{a}", f"p{b}"] for a, b in edges],
    }


def _template_note(marker_set: str, n_bodies: int, n_exp: int, n_model: int) -> str:
    return (
        f"pN is 0-based index into vaila sam4dcap_scene.py <stem>_twin.c3d ({marker_set}): "
        f"p0..p{n_bodies - 1}=OpenSim LaiUhlrich2022 segment origins (seg_<body>, joint centres "
        f"from the IK), p{n_bodies}..p{4 * n_bodies - 1}=segment LCS axis tips at "
        f"{AXIS_LENGTH_M:g} m (seg_<body>_X/_Y/_Z), p{4 * n_bodies}..p{4 * n_bodies + n_exp - 1}"
        f"=experimental markers (TRC), p{4 * n_bodies + n_exp}..p{4 * n_bodies + n_exp + n_model - 1}"
        "=model markers after IK (mdl_<name>). Bones: skeleton parent->child, LCS origin->axis "
        "tips, experimental<->model marker (the IK error)."
    )


def canonical_marker_names(
    marker_set: str, sam4dcap_dir: str | Path | None = None
) -> tuple[list[str], list[str]]:
    """(experimental, model) marker names a twin of ``marker_set`` produces."""
    if marker_set == "opencap43":
        yml = Path(sam4dcap_dir or DEFAULT_SAM4DCAP_DIR) / OPENCAP43_YAML
        names = [name for name, _, _ in load_marker_yaml(yml)]
        return names, list(names)
    if marker_set == "mhr70_native":
        exp, _ = mhr70_to_openpose(np.zeros((1, 70, 3)))
        return list(exp), list(exp[: len(OPENPOSE_FROM_MHR70)])
    raise ValueError(f"no OpenSim scene for marker set {marker_set!r}")


def canonical_template(marker_set: str, sam4dcap_dir: str | Path | None = None) -> dict:
    body_names = [b for b, _ in LAI_UHLRICH_BODIES]
    parents = [body_names.index(p) if p else -1 for _, p in LAI_UHLRICH_BODIES]
    exp, model = canonical_marker_names(marker_set, sam4dcap_dir)
    labels = scene_labels(body_names, exp, model)
    edges = scene_edges(body_names, parents, exp, model)
    note = _template_note(marker_set, len(body_names), len(exp), len(model))
    return mkvis3d_template(TEMPLATE_NAMES[marker_set], labels, edges, note)


def write_mkvis3d_templates(dest: str | Path, sam4dcap_dir: str | Path | None = None) -> list[Path]:
    """Write the canonical OpenSim-twin templates into mkvis3d's skeleton_templates."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    written = []
    for marker_set, name in TEMPLATE_NAMES.items():
        path = dest / f"{name}.json"
        path.write_text(
            json.dumps(canonical_template(marker_set, sam4dcap_dir), indent=2) + "\n",
            encoding="utf-8",
        )
        written.append(path)
        _log(f"mkvis3d template {path}")
    return written


# --------------------------------------------------------------------------- #
# numeric helpers
# --------------------------------------------------------------------------- #
def to_lab(points: np.ndarray) -> np.ndarray:
    """OpenSim ground -> vailá lab (+Z up) for (..., 3) arrays."""
    return np.asarray(points, dtype=np.float64) @ OPENSIM_TO_LAB.T


def rotations_to_lab(rotations: np.ndarray) -> np.ndarray:
    """Body rotation matrices (..., 3, 3) expressed in the lab frame."""
    return np.einsum("ij,...jk->...ik", OPENSIM_TO_LAB, rotations)


def quaternions_wxyz(rotations: np.ndarray) -> np.ndarray:
    """(F, B, 3, 3) rotation matrices -> (F, B, 4) scalar-first quaternions,
    with the sign kept continuous along time (no flips between frames)."""
    from scipy.spatial.transform import Rotation

    shape = rotations.shape[:-2]
    xyzw = Rotation.from_matrix(rotations.reshape(-1, 3, 3)).as_quat()
    quats = np.concatenate([xyzw[:, 3:], xyzw[:, :3]], axis=1).reshape(*shape, 4)
    for f in range(1, quats.shape[0]):
        flip = np.einsum("...i,...i->...", quats[f], quats[f - 1]) < 0
        quats[f][flip] *= -1.0
    return quats


def source_to_lab_matrix(coordinates: dict) -> np.ndarray:
    """4x4 matrix taking the twin's source points (camera or aligned lab frame)
    to the scene lab frame: ``L @ (scale * R @ p + t)``."""
    rotation = np.asarray(coordinates["R"], dtype=np.float64)
    translation = np.asarray(coordinates["t"], dtype=np.float64)
    scale = float(coordinates.get("scale") or 1.0)
    matrix = np.eye(4)
    matrix[:3, :3] = OPENSIM_TO_LAB @ (scale * rotation)
    matrix[:3, 3] = OPENSIM_TO_LAB @ translation
    return matrix


def fill_nan_nearest(data: np.ndarray) -> np.ndarray:
    """Hold the nearest valid sample over NaN frames (per marker), for animation."""
    out = np.array(data, dtype=np.float64, copy=True)
    for m in range(out.shape[1]):
        valid = np.isfinite(out[:, m]).all(axis=1)
        if valid.all() or not valid.any():
            continue
        idx = np.where(valid, np.arange(out.shape[0]), -1)
        np.maximum.accumulate(idx, out=idx)
        first = int(np.argmax(valid))
        idx[idx < 0] = first
        out[:, m] = out[idx, m]
    return out


def read_trc(path: str | Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(names, times, data (F, M, 3)) of a PathFileType 4 TRC (as written by the twin)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    names = [n for n in lines[3].split("\t")[2:] if n.strip()]
    rows = [line.split("\t") for line in lines[5:] if line.strip()]
    table = np.array([[float(v) for v in r[1 : 2 + 3 * len(names)]] for r in rows])
    return names, table[:, 0], table[:, 1:].reshape(len(rows), len(names), 3)


def _match_times(reference: np.ndarray, wanted: np.ndarray, tol: float = 1e-4) -> np.ndarray:
    idx = np.clip(np.searchsorted(reference, wanted), 1, max(len(reference) - 1, 1))
    left = np.abs(reference[idx - 1] - wanted) <= np.abs(
        reference[np.minimum(idx, len(reference) - 1)] - wanted
    )
    idx = np.where(left, idx - 1, idx)
    if np.any(np.abs(reference[idx] - wanted) > tol):
        raise ValueError("IK times do not match the TRC times (was the TRC rewritten?)")
    return idx


# --------------------------------------------------------------------------- #
# scene data (OpenSim child process) and the scene itself
# --------------------------------------------------------------------------- #
def _read_meta(run_dir: Path) -> dict:
    path = run_dir / "sam4dcap_twin_metadata.json"
    if not path.is_file():
        raise FileNotFoundError(f"{run_dir} is not a SAM4Dcap Twin run (no {path.name})")
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_scene_data(
    run_dir: Path,
    meta: dict,
    *,
    geometry_dir: str | Path | None = None,
    opensim_python: str | None = None,
) -> Path:
    """``run_dir/scene`` with twin_motion.npz + bones.npz (runs the OpenSim child if missing)."""
    scene_dir = run_dir / "scene"
    if (scene_dir / "twin_motion.npz").is_file() and (scene_dir / "bones.npz").is_file():
        return scene_dir
    osim = meta.get("opensim") or {}
    if osim.get("status") != "ok" or not osim.get("ik_motion"):
        raise ValueError(
            "this twin has no OpenSim IK (marker set addb105, --no-opensim or a failed run); "
            "the 3D scene needs the IK motion"
        )
    model = Path(osim.get("ik_model_no_patella") or osim["scaled_model"])
    python = opensim_python or osim.get("python") or resolve_opensim_python(None)
    if not python:
        raise RuntimeError("no Python with opensim found; run: bash bin/setup_sam4dcap.sh")
    geo = Path(geometry_dir) if geometry_dir else DEFAULT_GEOMETRY_DIR
    cmd = [
        str(python), "-u", str(RUNNER_PATH),
        "--scene-model", str(model), "--scene-motion", str(osim["ik_motion"]),
        "--scene-out", str(scene_dir), "--geometry-dir", str(geo),
    ]  # fmt: skip
    _log("scene data: " + " ".join(cmd))
    subprocess.run(cmd, check=False)
    result_path = scene_dir / "scene_result.json"
    result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {}
    if result.get("status") != "ok":
        raise RuntimeError(f"scene data failed: {result.get('error', 'no result file')}")
    return scene_dir


def _surface_config(meta: dict, times: np.ndarray) -> dict | None:
    """Where the Blender script finds the MHR surface of each scene frame."""
    source = Path(meta["input"]["folder"])
    fmt = meta["input"].get("mesh_format")
    folder = {"npz": "meshes", "obj": "meshes_obj", "ply": "meshes_ply"}.get(fmt or "")
    if not folder or not (source / folder).is_dir():
        return None
    fps = float(meta["timing"]["video_fps"])
    frames = np.rint(times * fps).astype(int)
    files = []
    for i, frame in enumerate(frames):
        path = source / folder / f"frame_{frame:06d}.{fmt}"
        if path.is_file():
            files.append([i, str(path)])
    if not files:
        return None
    faces = None
    if fmt == "npz":
        for cand in (source / "mesh_faces.npy", source / "source_artifacts" / "mesh_faces.npy"):
            if cand.is_file():
                faces = str(cand)
                break
        if faces is None:
            return None
    return {
        "format": fmt,
        "files": files,
        "faces_npy": faces,
        "person_id": meta["input"].get("person_id"),
        "matrix": source_to_lab_matrix(meta["coordinates"]).tolist(),
    }


def build_scene(
    run_dir: str | Path,
    *,
    surface: bool = True,
    geometry_dir: str | Path | None = None,
    opensim_python: str | None = None,
) -> dict:
    """Write the Blender script + scene npz and the mkvis3d C3D + skeleton JSON."""
    try:
        from .freekiki_export import write_c3d
    except ImportError:
        from freekiki_export import write_c3d  # ty: ignore[unresolved-import]

    run_dir = Path(run_dir).expanduser().resolve()
    meta = _read_meta(run_dir)
    scene_dir = ensure_scene_data(
        run_dir, meta, geometry_dir=geometry_dir, opensim_python=opensim_python
    )
    motion = np.load(scene_dir / "twin_motion.npz")
    body_names = [str(n) for n in motion["body_names"]]
    body_parents = [int(p) for p in motion["body_parent"]]
    times = motion["times"]
    osim_marker_names = [str(n) for n in motion["marker_names"]]

    trc_names, trc_times, trc_data = read_trc(meta["outputs"]["trc"])
    rows = _match_times(trc_times, times)
    exp_names = list(trc_names)
    model_index = {n: i for i, n in enumerate(osim_marker_names)}
    model_names = [n for n in exp_names if n in model_index]

    exp_lab = fill_nan_nearest(to_lab(trc_data[rows]))
    model_lab = to_lab(motion["model_markers"][:, [model_index[n] for n in model_names]])
    origins = to_lab(motion["body_pos"])
    rot_lab = rotations_to_lab(motion["body_rot"])
    tips = origins[:, :, None, :] + AXIS_LENGTH_M * np.swapaxes(rot_lab, -1, -2)  # (F,B,3axes,3)

    labels = scene_labels(body_names, exp_names, model_names)
    edges = scene_edges(body_names, body_parents, exp_names, model_names)
    points = np.concatenate([origins, tips.reshape(len(times), -1, 3), exp_lab, model_lab], axis=1)
    stem = Path(meta["outputs"]["trc"]).stem
    rate = float(meta["timing"]["data_rate_hz"])
    c3d_path = write_c3d(scene_dir / f"{stem}_twin.c3d", labels, points, rate_hz=rate)

    marker_set = meta["marker_set"]
    schema = "opensim_twin_custom"
    with contextlib.suppress(Exception):
        canonical = canonical_template(marker_set)
        if canonical["keypoints"] == labels and canonical["connections"] == [
            [f"p{a}", f"p{b}"] for a, b in edges
        ]:
            schema = canonical["schema"]
    note = _template_note(marker_set, len(body_names), len(exp_names), len(model_names))
    skeleton_path = scene_dir / f"{stem}_twin_skeleton.json"
    skeleton_path.write_text(
        json.dumps(mkvis3d_template(schema, labels, edges, note), indent=2) + "\n",
        encoding="utf-8",
    )

    # Blender: one npz with everything already in the lab frame.
    blender_npz = scene_dir / "blender_scene.npz"
    np.savez_compressed(
        blender_npz,
        body_names=np.array(body_names),
        body_parent=np.array(body_parents, dtype=np.int32),
        body_pos=origins,
        body_quat=quaternions_wxyz(rot_lab),
        exp_names=np.array(exp_names),
        exp_markers=exp_lab,
        model_names=np.array(model_names),
        model_markers=model_lab,
        times=times,
    )
    surface_cfg = _surface_config(meta, times) if surface else None
    video_fps = rate
    fps_int = max(int(round(video_fps)), 1)
    config = {
        "stem": stem,
        "fps": fps_int,
        "fps_base": fps_int / video_fps,
        "n_frames": int(len(times)),
        "axis_length": AXIS_LENGTH_M,
        "scene_npz": str(blender_npz),
        "bones_npz": str(scene_dir / "bones.npz"),
        "surface": surface_cfg,
    }
    script_path = scene_dir / BLENDER_SCRIPT_NAME
    script_path.write_text(blender_script_text(config), encoding="utf-8")

    paired = exp_lab[:, [exp_names.index(n) for n in model_names]]
    ik_error = (
        float(np.nanmean(np.linalg.norm(paired - model_lab, axis=2))) if model_names else None
    )
    info = {
        "schema": SCENE_SCHEMA,
        "frame": "vaila lab, metres, +Z up (p_lab = R_LAB_TO_OPENSIM.T @ p_opensim)",
        "n_frames": int(len(times)),
        "c3d": str(c3d_path),
        "mkvis3d_skeleton": str(skeleton_path),
        "mkvis3d_template": schema,
        "n_labels": len(labels),
        "blender_script": str(script_path),
        "blender_npz": str(blender_npz),
        "surface_frames": len(surface_cfg["files"]) if surface_cfg else 0,
        "ik_error_mean_m": ik_error,
    }
    (scene_dir / "scene_manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    meta["scene"] = info
    (run_dir / "sam4dcap_twin_metadata.json").write_text(
        json.dumps(meta, indent=2, default=str), encoding="utf-8"
    )
    _log(
        f"scene: {len(times)} frames, {len(body_names)} segments, {len(labels)} C3D labels "
        f"(mkvis3d template {schema}), MHR surface "
        f"{str(info['surface_frames']) + ' frames' if surface_cfg else 'off'} -> {scene_dir}"
    )
    return info


# --------------------------------------------------------------------------- #
# viewers
# --------------------------------------------------------------------------- #
def _scene_info(run_dir: Path, **kwargs) -> dict:
    manifest = run_dir / "scene" / "scene_manifest.json"
    if manifest.is_file():
        info = json.loads(manifest.read_text(encoding="utf-8"))
        if Path(info.get("blender_script", "")).is_file() and Path(info.get("c3d", "")).is_file():
            return info
    return build_scene(run_dir, **kwargs)


def open_in_blender(
    run_dir: str | Path,
    *,
    background: bool = False,
    render_png: str | Path | None = None,
    gui: bool = False,
    **kwargs,
):
    """Start Blender on the scene script (non-blocking unless ``background``)."""
    try:
        from .blender_viz import build_blender_argv, find_blender_executable
    except ImportError:
        from blender_viz import (  # ty: ignore[unresolved-import]
            build_blender_argv,
            find_blender_executable,
        )
    info = _scene_info(Path(run_dir).expanduser().resolve(), **kwargs)
    exe = find_blender_executable(gui=gui)
    if not exe:
        raise RuntimeError("Blender not found: install it or set VAILA_BLENDER=/path/to/blender")
    argv = build_blender_argv(info["blender_script"], exe, background=background)
    env = dict(os.environ)
    if render_png:
        env["VAILA_TWIN_RENDER_TEST"] = str(render_png)
    _log(" ".join(argv))
    if background:
        return subprocess.run(argv, env=env, check=False)
    return subprocess.Popen(argv, env=env)


def open_in_mkvis3d(run_dir: str | Path, **kwargs):
    """Open the scene C3D in mkvis3d ($VAILA_MKVIS3D or ../mkvis3d/mkvis3d.py)."""
    try:
        from .kick_measure import mkvis3d_argv
    except ImportError:
        from kick_measure import mkvis3d_argv  # ty: ignore[unresolved-import]
    info = _scene_info(Path(run_dir).expanduser().resolve(), **kwargs)
    argv = mkvis3d_argv(info["c3d"])
    if not argv:
        raise RuntimeError(
            "mkvis3d not found: clone it next to vaila (../mkvis3d) or set VAILA_MKVIS3D"
        )
    _log(" ".join(argv))
    return subprocess.Popen(argv)


# --------------------------------------------------------------------------- #
# Blender script
# --------------------------------------------------------------------------- #
_BLENDER_SCRIPT = r'''# Auto-generated by vaila/sam4dcap_scene.py -- OpenSim twin scene for Blender.
#   blender --python opensim_twin_blender.py      (or Text Editor > Open > Run Script)
# vailá lab frame: metres, +Z up. Re-running rebuilds the "OpenSim twin" collection.
#
# Collections: Segments (empties with RGB axes = local coordinate systems, bones
# as children), Markers (blue = experimental TRC, pink = model after IK, grey
# lines = IK error), Skeleton (joint-centre lines), MHR surface (SAM 3D Body).
import json
import os

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = json.loads(r"""@CONFIG@""")
FRAME_START = 1


def _local(path):
    """The scene files next to this script win over the recorded absolute paths."""
    near = os.path.join(HERE, os.path.basename(path))
    return near if os.path.exists(near) else path


def _collection(name, parent):
    coll = bpy.data.collections.get(name)
    if coll is None:
        coll = bpy.data.collections.new(name)
    if coll.name not in [c.name for c in parent.children]:
        parent.children.link(coll)
    return coll


def _clear_collection(coll):
    for child in list(coll.children):
        _clear_collection(child)
        bpy.data.collections.remove(child)
    for obj in list(coll.objects):
        data = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if data is not None and data.users == 0:
            if isinstance(data, bpy.types.Mesh):
                bpy.data.meshes.remove(data)


def _material(name, rgba, alpha=1.0):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.diffuse_color = (rgba[0], rgba[1], rgba[2], alpha)
    if mat.node_tree is None:  # Blender 5.x materials already have nodes (use_nodes deprecated)
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF") if mat.node_tree else None
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (rgba[0], rgba[1], rgba[2], 1.0)
        if "Alpha" in bsdf.inputs:
            bsdf.inputs["Alpha"].default_value = alpha
    if alpha < 1.0:
        for attr, value in (("surface_render_method", "BLENDED"), ("blend_method", "BLEND")):
            try:
                setattr(mat, attr, value)
            except (AttributeError, TypeError):
                pass
    return mat


def _mesh_object(name, verts, faces, coll, material=None, edges=()):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(v) for v in verts], list(edges), [tuple(f) for f in faces])
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    coll.objects.link(obj)
    if material is not None:
        obj.data.materials.append(material)
    return obj


def _fcurves(obj, path):
    """F-curves of ``path`` on obj (layered Actions in Blender >= 4.4, else Action.fcurves)."""
    ad = obj.animation_data
    if ad is None or ad.action is None:
        return []
    curves = None
    try:
        slot = ad.action_slot
        for layer in ad.action.layers:
            for strip in layer.strips:
                bag = strip.channelbag(slot)
                if bag is not None:
                    curves = bag.fcurves
    except AttributeError:
        curves = getattr(ad.action, "fcurves", None)
    if curves is None:
        return []
    return sorted((fc for fc in curves if fc.data_path == path), key=lambda fc: fc.array_index)


def _animate(obj, path, values):
    """Keyframe obj.<path> with values (frames, k): one insert, then bulk foreach_set."""
    n = values.shape[0]
    setattr(obj, path, tuple(float(v) for v in values[0]))
    obj.keyframe_insert(data_path=path, frame=FRAME_START)
    curves = _fcurves(obj, path)
    if len(curves) == values.shape[1] and n > 1:
        frames = np.arange(FRAME_START, FRAME_START + n, dtype=np.float64)
        for k, fc in enumerate(curves):
            fc.keyframe_points.add(n - 1)
            co = np.empty(2 * n, dtype=np.float64)
            co[0::2] = frames
            co[1::2] = values[:, k]
            fc.keyframe_points.foreach_set("co", co)
            fc.update()
        return
    for f in range(1, n):  # portable fallback
        setattr(obj, path, tuple(float(v) for v in values[f]))
        obj.keyframe_insert(data_path=path, frame=FRAME_START + f)


def _octahedron(radius):
    r = radius
    verts = [(r, 0, 0), (-r, 0, 0), (0, r, 0), (0, -r, 0), (0, 0, r), (0, 0, -r)]
    faces = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
    return verts, faces


def _axis_bar(axis, length, half):
    """Thin box from the origin along +axis (0=X, 1=Y, 2=Z)."""
    verts = []
    for along in (0.0, length):
        for a in (-half, half):
            for b in (-half, half):
                p = [0.0, 0.0, 0.0]
                p[axis] = along
                others = [i for i in range(3) if i != axis]
                p[others[0]] = a
                p[others[1]] = b
                verts.append(tuple(p))
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return verts, faces


def _hook_lines(name, coll, pairs, targets, material, radius):
    """Edges whose vertices follow ``targets`` objects through Hook modifiers."""
    verts = [(0.0, 0.0, 0.0)] * (2 * len(pairs))
    edges = [(2 * i, 2 * i + 1) for i in range(len(pairs))]
    obj = _mesh_object(name, verts, [], coll, material, edges=edges)
    for i, (a, b) in enumerate(pairs):
        for vi, target in ((2 * i, targets[a]), (2 * i + 1, targets[b])):
            mod = obj.modifiers.new(f"hook_{vi}", "HOOK")
            mod.object = target
            mod.vertex_indices_set([vi])
    try:
        skin = obj.modifiers.new("skin", "SKIN")
        for sv in obj.data.skin_vertices[0].data:
            sv.radius = (radius, radius)
        for i in range(0, len(verts), 2):
            obj.data.skin_vertices[0].data[i].use_root = True
        skin.use_smooth_shade = True
    except Exception as exc:  # lines still show in the viewport without the skin
        print(f"skin modifier skipped on {name}: {exc}")
    return obj


def build_segments(data, bones, root):
    coll = _collection("Segments (LCS + bones)", root)
    names = [str(n) for n in data["body_names"]]
    pos, quat = data["body_pos"], data["body_quat"]
    bone_mat = _material("twin_bone", (0.89, 0.85, 0.74))
    axis_mats = [
        _material("twin_axis_X", (0.90, 0.10, 0.10)),
        _material("twin_axis_Y", (0.10, 0.75, 0.15)),
        _material("twin_axis_Z", (0.15, 0.35, 0.95)),
    ]
    axis_meshes = []
    for axis in range(3):
        v, f = _axis_bar(axis, CONFIG["axis_length"], 0.0025)
        mesh = bpy.data.meshes.new(f"twin_axis_{'XYZ'[axis]}")
        mesh.from_pydata(v, [], f)
        mesh.materials.append(axis_mats[axis])
        axis_meshes.append(mesh)
    empties = []
    for b, name in enumerate(names):
        empty = bpy.data.objects.new(f"seg_{name}", None)
        empty.empty_display_type = "ARROWS"
        empty.empty_display_size = CONFIG["axis_length"]
        empty.rotation_mode = "QUATERNION"
        coll.objects.link(empty)
        _animate(empty, "location", pos[:, b, :])
        _animate(empty, "rotation_quaternion", quat[:, b, :])
        for axis in range(3):
            bar = bpy.data.objects.new(f"lcs_{name}_{'XYZ'[axis]}", axis_meshes[axis])
            coll.objects.link(bar)
            bar.parent = empty
        empties.append(empty)
    if bones is not None:
        vs, fs = bones["vert_start"], bones["face_start"]
        nv, nf = len(bones["vertices"]), len(bones["faces"])
        for i, mesh_name in enumerate(bones["mesh_names"]):
            v0, v1 = int(vs[i]), int(vs[i + 1]) if i + 1 < len(vs) else nv
            f0, f1 = int(fs[i]), int(fs[i + 1]) if i + 1 < len(fs) else nf
            obj = _mesh_object(
                f"bone_{os.path.splitext(str(mesh_name))[0]}",
                bones["vertices"][v0:v1],
                bones["faces"][f0:f1],
                coll,
                bone_mat,
            )
            obj.parent = empties[int(bones["mesh_body"][i])]
            for poly in obj.data.polygons:
                poly.use_smooth = True
    return empties


def build_markers(data, root):
    coll = _collection("Markers (blue TRC, pink model)", root)
    exp_mat = _material("twin_marker_exp", (0.10, 0.35, 1.0))
    mdl_mat = _material("twin_marker_model", (1.0, 0.30, 0.65))
    err_mat = _material("twin_ik_error", (0.6, 0.6, 0.6))
    exp_mesh_v, exp_mesh_f = _octahedron(0.012)
    mdl_mesh_v, mdl_mesh_f = _octahedron(0.009)
    exp_mesh = bpy.data.meshes.new("twin_marker_exp")
    exp_mesh.from_pydata(exp_mesh_v, [], exp_mesh_f)
    exp_mesh.materials.append(exp_mat)
    mdl_mesh = bpy.data.meshes.new("twin_marker_model")
    mdl_mesh.from_pydata(mdl_mesh_v, [], mdl_mesh_f)
    mdl_mesh.materials.append(mdl_mat)
    objects = {}
    for kind, names, values, mesh in (
        ("exp", data["exp_names"], data["exp_markers"], exp_mesh),
        ("mdl", data["model_names"], data["model_markers"], mdl_mesh),
    ):
        for m, name in enumerate(names):
            obj = bpy.data.objects.new(f"{kind}_{name}", mesh)
            coll.objects.link(obj)
            _animate(obj, "location", values[:, m, :])
            objects[(kind, str(name))] = obj
    pairs = [(("exp", str(n)), ("mdl", str(n))) for n in data["model_names"]]
    if pairs:
        _hook_lines("ik_error_lines", coll, pairs, objects, err_mat, 0.0015)
    return objects


def build_skeleton(data, empties, root):
    coll = _collection("Skeleton (joint centres)", root)
    mat = _material("twin_skeleton", (1.0, 0.75, 0.10))
    pairs = [(int(p), c) for c, p in enumerate(data["body_parent"]) if int(p) >= 0]
    return _hook_lines("skeleton_lines", coll, pairs, empties, mat, 0.006)


def _read_obj(path):
    verts, faces = [], []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("v "):
                verts.append([float(v) for v in line.split()[1:4]])
            elif line.startswith("f "):
                faces.append([int(t.split("/")[0]) - 1 for t in line.split()[1:]])
    return np.asarray(verts, dtype=np.float64), faces


def _read_ply(path):
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    nv = nf = 0
    start = 0
    for i, line in enumerate(lines):
        if line.startswith("element vertex"):
            nv = int(line.split()[-1])
        elif line.startswith("element face"):
            nf = int(line.split()[-1])
        elif line.strip() == "end_header":
            start = i + 1
            break
    verts = np.array([[float(v) for v in lines[start + i].split()[:3]] for i in range(nv)])
    faces = [[int(v) for v in lines[start + nv + i].split()[1:]] for i in range(nf)]
    return verts, faces


def _surface_frame(cfg, path):
    if cfg["format"] == "npz":
        d = np.load(path)
        ids = list(d["obj_ids"])
        pid = cfg.get("person_id")
        k = ids.index(pid) if pid in ids else 0
        return d["vertices"][k] + d["cam_t"][k], None
    if cfg["format"] == "obj":
        return _read_obj(path)
    return _read_ply(path)


def build_surface(root):
    cfg = CONFIG.get("surface")
    if not cfg:
        print("MHR surface: off")
        return None
    files = [(int(i), p) for i, p in cfg["files"]]
    files = [(i, p) for i, p in files if os.path.exists(p)]
    if not files:
        print("MHR surface: source mesh files not found; skipped")
        return None
    coll = _collection("MHR surface (SAM 3D Body)", root)
    first, faces = _surface_frame(cfg, files[0][1])
    if cfg["format"] == "npz":
        faces = np.load(cfg["faces_npy"]).tolist()
    mat = _material("twin_mhr_surface", (0.95, 0.75, 0.62), alpha=0.35)
    obj = _mesh_object("mhr_surface", first, faces, coll, mat)
    obj.matrix_world = _matrix(cfg["matrix"])  # source frame -> lab, no vertex rewrite
    obj.shape_key_add(name="Basis", from_mix=False)
    keys = []
    for j, (i, path) in enumerate(files):
        verts, _ = _surface_frame(cfg, path)
        key = obj.shape_key_add(name=f"frame_{i:06d}", from_mix=False)
        key.data.foreach_set("co", np.asarray(verts, dtype=np.float64).ravel())
        keys.append((i, key))
        if (j + 1) % 100 == 0 or j + 1 == len(files):
            print(f"  MHR surface {j + 1}/{len(files)} frames")
    prefs = bpy.context.preferences.edit
    previous = prefs.keyframe_new_interpolation_type
    prefs.keyframe_new_interpolation_type = "CONSTANT"
    try:
        for j, (i, key) in enumerate(keys):
            frame = FRAME_START + i
            if j > 0:
                key.value = 0.0
                key.keyframe_insert(data_path="value", frame=frame - 1)
            key.value = 1.0
            key.keyframe_insert(data_path="value", frame=frame)
            if j + 1 < len(keys):
                key.value = 0.0
                key.keyframe_insert(data_path="value", frame=FRAME_START + keys[j + 1][0])
    finally:
        prefs.keyframe_new_interpolation_type = previous
    for poly in obj.data.polygons:
        poly.use_smooth = True
    print(f"MHR surface: {len(keys)} frames as shape keys")
    return obj


def _matrix(rows):
    from mathutils import Matrix

    return Matrix([list(r) for r in rows])


def setup_scene(data):
    scene = bpy.context.scene
    scene.render.fps = int(CONFIG["fps"])
    scene.render.fps_base = float(CONFIG["fps_base"])
    scene.frame_start = FRAME_START
    scene.frame_end = FRAME_START + int(CONFIG["n_frames"]) - 1
    scene.frame_set(FRAME_START)
    print(f"scene: {CONFIG['n_frames']} frames at {CONFIG['fps'] / CONFIG['fps_base']:.4f} fps")


def add_camera_and_light(data, root):
    centre = np.nanmean(data["body_pos"][:, 0, :], axis=0)
    target = bpy.data.objects.new("twin_target", None)
    target.location = tuple(float(v) for v in centre)
    root.objects.link(target)
    cam_data = bpy.data.cameras.new("twin_camera")
    cam_data.lens = 70.0
    cam = bpy.data.objects.new("twin_camera", cam_data)
    cam.location = (float(centre[0]) + 3.2, float(centre[1]) + 3.2, float(centre[2]) + 0.6)
    root.objects.link(cam)
    track = cam.constraints.new("TRACK_TO")
    track.target = target
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"
    sun_data = bpy.data.lights.new("twin_sun", "SUN")
    sun_data.energy = 3.0
    sun = bpy.data.objects.new("twin_sun", sun_data)
    sun.rotation_euler = (0.7, 0.2, 0.8)
    root.objects.link(sun)
    bpy.context.scene.camera = cam
    return cam, target


def render_test(png, cam, target, data):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "MATERIAL"
    scene.render.resolution_x, scene.render.resolution_y = 960, 960
    scene.render.film_transparent = False
    mid = FRAME_START + int(CONFIG["n_frames"]) // 2
    scene.frame_set(mid)
    centre = data["body_pos"][mid - FRAME_START, 0, :]
    target.location = tuple(float(v) for v in centre)
    base, ext = os.path.splitext(png)
    for suffix, offset in (("", (3.0, 3.0, 0.5)), ("_side", (3.8, 0.0, 0.4))):
        cam.location = tuple(float(c + o) for c, o in zip(centre, offset))
        scene.render.filepath = base + suffix + (ext or ".png")
        bpy.ops.render.render(write_still=True)
        print(f"render test: {scene.render.filepath} (frame {mid})")


def main():
    data = np.load(_local(CONFIG["scene_npz"]))
    bones_path = _local(CONFIG["bones_npz"])
    bones = np.load(bones_path) if os.path.exists(bones_path) else None
    cube = bpy.data.objects.get("Cube")
    if cube is not None and cube.type == "MESH" and len(cube.data.vertices) == 8:
        bpy.data.objects.remove(cube, do_unlink=True)
    root = _collection(f"OpenSim twin {CONFIG['stem']}", bpy.context.scene.collection)
    _clear_collection(root)
    empties = build_segments(data, bones, root)
    build_markers(data, root)
    build_skeleton(data, empties, root)
    build_surface(root)
    cam, target = add_camera_and_light(data, root)
    setup_scene(data)  # rate and frame range LAST (see vaila/rec3d.py companion script)
    png = os.environ.get("VAILA_TWIN_RENDER_TEST")
    if png:
        render_test(png, cam, target, data)


main()
'''


def blender_script_text(config: dict) -> str:
    return _BLENDER_SCRIPT.replace("@CONFIG@", json.dumps(config, indent=1))


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sam4dcap_scene.py",
        description="Blender / mkvis3d scene of a SAM4Dcap Twin run (processed_sam4dcap_*).",
    )
    p.add_argument("-i", "--input-dir", help="processed_sam4dcap_YYYYMMDD_HHMMSS folder")
    p.add_argument("--no-surface", action="store_true", help="leave out the MHR body surface")
    p.add_argument("--open", choices=("blender", "mkvis3d"), help="open the scene afterwards")
    p.add_argument("--rebuild", action="store_true", help="rebuild even if the scene exists")
    p.add_argument("--render-test", help="Blender in background: render PNG(s) and exit")
    p.add_argument("--geometry-dir", default=None, help=f"default {DEFAULT_GEOMETRY_DIR}")
    p.add_argument("--opensim-python", default=None, help="Python with opensim")
    p.add_argument(
        "--write-mkvis3d-templates",
        metavar="DIR",
        help="write the opensim_twin_* templates into mkvis3d/skeleton_templates",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.write_mkvis3d_templates:
        write_mkvis3d_templates(args.write_mkvis3d_templates)
        if not args.input_dir:
            return 0
    if not args.input_dir:
        build_parser().error("-i/--input-dir is required")
    run_dir = Path(args.input_dir)
    if args.rebuild or not (run_dir / "scene" / "scene_manifest.json").is_file():
        build_scene(
            run_dir,
            surface=not args.no_surface,
            geometry_dir=args.geometry_dir,
            opensim_python=args.opensim_python,
        )
    if args.render_test:
        done = open_in_blender(run_dir, background=True, render_png=args.render_test)
        return int(getattr(done, "returncode", 0) or 0)
    if args.open == "blender":
        open_in_blender(run_dir)
    elif args.open == "mkvis3d":
        open_in_mkvis3d(run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
