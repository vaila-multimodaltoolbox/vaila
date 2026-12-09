"""
Project: vailá
Script: sam4dcap_opensim_runner.py
Authors: Paulo Santiago
Email: paulosantiago@usp.br
GitHub: https://github.com/vaila-multimodaltoolbox/vaila

Creation Date: 09 December 2026
Update Date: 09 December 2026
Version: 0.4.19

Description:
    OpenSim Scale + Inverse Kinematics for ``vaila/sam4dcap_twin.py``.

    Deliberately standalone: it imports only the standard library, numpy and
    ``opensim``, so ``sam4dcap_twin.py`` can launch it with ANY Python that has
    OpenSim (the vailá venv after ``uv pip install opensim``, or an external
    conda/venv passed with ``--opensim-python``). It never imports vailá.

    Steps (driven by one ``job.json`` written by sam4dcap_twin.py):
        1. Put the chosen MarkerSet on the generic model.
        2. ScaleTool: disable IK tasks for locked coordinates / absent markers,
           drop measurement marker pairs that do not exist, optionally disable
           every IKCoordinateTask ("any pose" scaling), run, and reject the
           result when segment scale factors are anthropometrically absurd.
        3. Remove forces, patellae and patellofemoral constraints (they slow IK
           and are not used by it), then run InverseKinematicsTool with marker
           error reporting.
        4. Write ``opensim_result.json`` with file paths, scale factors and the
           IK marker RMS summary.
        5. Scene data for the Blender / mkvis3d viewers (``sam4dcap_scene.py``):
           replay the IK motion on the scaled model and save every body's pose,
           the model markers and the bone meshes (.vtp read with
           ``PolygonalMesh.loadFile``, already scaled, in body coordinates).
           The .vtp files used are copied next to the model (``Geometry/``) so
           the scaled .osim opens with bones in any OpenSim viewer.

    Adapted from opencap-core ``utilsOpenSim.py`` (``runScaleTool``,
    ``runIKTool``), Copyright Stanford University / OpenCap authors, licensed
    under the Apache License 2.0 (https://github.com/opencap-org/opencap-core).
    Unlike that code this runner calls the tools through the OpenSim API
    (``Tool.run()``) instead of the ``opensim-cmd`` executable, which the PyPI
    wheel does not always put on PATH.

Usage:
    python -u vaila/sam4dcap_opensim_runner.py --job /path/to/job.json
    # scene data only, for an existing twin run
    python -u vaila/sam4dcap_opensim_runner.py --scene-model M.osim --scene-motion M_ik.mot \
        --scene-out run/scene --geometry-dir .local/third_party/opensim-models/Geometry

License:
    This program is licensed under the GNU Affero General Public License v3.0.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

PATELLA_CONSTRAINTS = ("patellofemoral_knee_angle_r_con", "patellofemoral_knee_angle_l_con")
PATELLA_BODIES = ("patella_r", "patella_l")
PATELLA_JOINTS = ("patellofemoral_r", "patellofemoral_l")
MAX_SCALE_SPREAD = 1.0  # same sanity limit OpenCap uses


def _log(message: str) -> None:
    with contextlib.suppress(OSError, BrokenPipeError):
        print(f">> vaila/sam4dcap_opensim_runner: {message}", flush=True)


def read_sto_table(path: str | Path) -> tuple[list[str], np.ndarray]:
    """Read an OpenSim .sto/.mot text table (header ends at ``endheader``)."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    start = 0
    for i, line in enumerate(lines):
        if line.strip().lower() == "endheader":
            start = i + 1
            break
    columns = lines[start].split("\t") if start < len(lines) else []
    columns = [c.strip() for c in columns]
    rows = [
        [float(v) for v in line.split("\t")] for line in lines[start + 1 :] if line.strip() != ""
    ]
    data = np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, len(columns)))
    return columns, data


def _time_range(osim, t0: float, t1: float):
    tr = osim.ArrayDouble(float(t0), 0)
    tr.insert(1, float(t1))
    return tr


def geometry_scale_factors(osim, model_path: Path) -> dict[str, np.ndarray]:
    """Per-body scale factors of the first attached geometry (bodies without one skipped)."""
    model = osim.Model(str(model_path))
    out: dict[str, np.ndarray] = {}
    for body in model.getBodySet():
        with contextlib.suppress(Exception):
            if body.getPropertyByName("attached_geometry").size() > 0:
                factors = body.get_attached_geometry(0).get_scale_factors().to_numpy()
                out[body.getName()] = np.asarray(factors, dtype=np.float64)
    return out


def run_scale(osim, job: dict, out_dir: Path) -> dict:
    stem = job["stem"]
    generic_model = Path(job["generic_model"])
    marker_set_xml = Path(job["marker_set_xml"])
    setup_xml = Path(job["scale_setup_xml"])
    trc = Path(job["trc"])
    t0, t1 = job["scale_time_range"]

    scaled_name = f"{stem}_scaled"
    path_generic_upd = out_dir / f"{stem}_generic.osim"
    path_scaled = out_dir / f"{scaled_name}.osim"
    path_static_mot = out_dir / f"{scaled_name}_static_pose.mot"
    path_setup_out = out_dir / f"Setup_Scale_{stem}.xml"

    _log(f"generic model: {generic_model.name}  marker set: {marker_set_xml.name}")
    model = osim.Model(str(generic_model))
    model.set_MarkerSet(osim.MarkerSet(str(marker_set_xml)))
    model.printToXML(str(path_generic_upd))

    tool = osim.ScaleTool(str(setup_xml))
    tool.setName(scaled_name)
    tool.setSubjectMass(float(job["mass_kg"]))
    tool.setSubjectHeight(float(job.get("height_m") or 0.0))
    tool.getGenericModelMaker().setModelFileName(str(path_generic_upd))
    scaler = tool.getModelScaler()
    scaler.setMarkerFileName(str(trc))
    scaler.setOutputModelFileName("")
    scaler.setOutputScaleFileName("")
    scaler.setTimeRange(_time_range(osim, t0, t1))
    placer = tool.getMarkerPlacer()
    placer.setMarkerFileName(str(trc))
    placer.setOutputModelFileName(str(path_scaled))
    placer.setOutputMotionFileName(str(path_static_mot))
    placer.setOutputMarkerFileName("")
    placer.setTimeRange(_time_range(osim, t0, t1))

    upd = osim.Model(str(path_generic_upd))
    free_coords = {c.getName() for c in upd.getCoordinateSet() if not c.getDefaultLocked()}
    model_markers = {m.getName() for m in upd.getMarkerSet()}
    disable_coord_tasks = bool(job.get("disable_coordinate_tasks", False))
    n_off = 0
    for task in placer.getIKTaskSet():
        cls = task.getConcreteClassName()
        if (
            cls == "IKCoordinateTask"
            and (disable_coord_tasks or task.getName() not in free_coords)
            or cls == "IKMarkerTask"
            and task.getName() not in model_markers
        ):
            task.setApply(False)
            n_off += 1
    if n_off:
        _log(f"marker placer: {n_off} IK task(s) disabled (locked/absent or any-pose)")

    for meas in scaler.getMeasurementSet():
        pairs = meas.getMarkerPairSet()
        i = 0
        while i < meas.getNumMarkerPairs():
            names = [pairs.get(i).getMarkerName(k) for k in range(2)]
            if any(n not in model_markers for n in names):
                pairs.remove(i)
            else:
                i += 1
        if meas.getNumMarkerPairs() == 0:
            meas.setApply(False)

    tool.printToXML(str(path_setup_out))
    _log(f"ScaleTool over t = [{t0:.3f}, {t1:.3f}] s, mass {job['mass_kg']} kg")
    runner = osim.ScaleTool(str(path_setup_out))
    # Loading from XML sets pathToSubject to the setup folder, which OpenSim then
    # prepends even to absolute paths; clear it (as OpenCap does).
    runner.setPathToSubject("")
    ok = runner.run()
    if not ok or not path_scaled.exists():
        raise RuntimeError(f"ScaleTool failed (see opensim_log.txt); setup: {path_setup_out}")

    # Segment scale factors RELATIVE to the generic model: the generic geometry is
    # not all 1.0 (LaiUhlrich2022 hands ship at 0.85), so the absolute geometry
    # factor OpenCap checks mixes the model's own sizing into the subject's.
    generic_factors = geometry_scale_factors(osim, path_generic_upd)
    scaled_factors = geometry_scale_factors(osim, path_scaled)
    factors = [
        scaled_factors[name] / generic_factors[name]
        for name in scaled_factors
        if name in generic_factors
    ]
    factors_arr = np.asarray(factors, dtype=np.float64) if factors else np.ones((1, 3))
    spread = float(np.max(np.max(factors_arr, axis=0) - np.min(factors_arr, axis=0)))
    if spread > MAX_SCALE_SPREAD:
        raise RuntimeError(
            f"scaling rejected: segment scale factors span {spread:.2f} (> {MAX_SCALE_SPREAD}); "
            "segment sizes are not anthropometrically realistic (check the input scale/axes)"
        )
    return {
        "generic_model_with_markers": str(path_generic_upd),
        "scaled_model": str(path_scaled),
        "scale_setup": str(path_setup_out),
        "static_pose_mot": str(path_static_mot),
        "scale_factor_min": float(factors_arr.min()),
        "scale_factor_max": float(factors_arr.max()),
        "scale_factor_spread": spread,
    }


def strip_model_for_ik(osim, scaled_model: Path) -> Path:
    """Remove forces, patellae and their constraints (as OpenCap does for IK)."""
    model = osim.Model(str(scaled_model))
    model.getForceSet().setSize(0)
    cset = model.getConstraintSet()
    for name in PATELLA_CONSTRAINTS:
        idx = cset.getIndex(name, 0)
        if idx >= 0:
            cset.remove(idx)
    bset = model.getBodySet()
    for name in PATELLA_BODIES:
        idx = bset.getIndex(name, 0)
        if idx >= 0:
            bset.remove(idx)
    jset = model.getJointSet()
    for name in PATELLA_JOINTS:
        idx = jset.getIndex(name, 0)
        if idx >= 0:
            jset.remove(idx)
    # No finalizeConnections() here: after removing the patella bodies it
    # dereferences their dangling sockets and segfaults (OpenSim 4.6). OpenCap's
    # own line is the attribute without parentheses, i.e. never called.
    model.initSystem()
    out = scaled_model.with_name(scaled_model.stem + "_no_patella.osim")
    model.printToXML(str(out))
    return out


def run_ik(osim, job: dict, out_dir: Path, scaled_model: Path) -> dict:
    stem = job["stem"]
    trc = Path(job["trc"])
    ik_model = strip_model_for_ik(osim, scaled_model)
    path_mot = out_dir / f"{stem}_ik.mot"
    path_setup_out = out_dir / f"Setup_IK_{stem}.xml"

    tool = osim.InverseKinematicsTool(str(job["ik_setup_xml"]))
    tool.setName(stem)
    tool.set_model_file(str(ik_model))
    tool.set_marker_file(str(trc))
    ik_range = job.get("ik_time_range")
    if ik_range:
        tool.set_time_range(0, float(ik_range[0]))
        tool.set_time_range(1, float(ik_range[1]))
    tool.setResultsDir(str(out_dir))
    tool.set_report_errors(True)
    tool.set_report_marker_locations(False)
    tool.set_output_motion_file(str(path_mot))
    tool.printToXML(str(path_setup_out))
    _log(
        "InverseKinematicsTool"
        + (f" over t = [{ik_range[0]:.3f}, {ik_range[1]:.3f}] s" if ik_range else "")
    )
    ok = osim.InverseKinematicsTool(str(path_setup_out)).run()
    if not ok or not path_mot.exists():
        raise RuntimeError(
            f"InverseKinematicsTool failed (see opensim_log.txt); setup: {path_setup_out}"
        )

    errors_path = out_dir / f"{stem}_ik_marker_errors.sto"
    result = {
        "ik_model_no_patella": str(ik_model),
        "ik_setup": str(path_setup_out),
        "ik_motion": str(path_mot),
        "ik_marker_errors": str(errors_path) if errors_path.exists() else None,
    }
    if errors_path.exists():
        cols, data = read_sto_table(errors_path)
        if len(data) and "marker_error_RMS" in cols:
            rms = data[:, cols.index("marker_error_RMS")]
            mx = data[:, cols.index("marker_error_max")] if "marker_error_max" in cols else rms
            result.update(
                {
                    "n_ik_frames": int(len(data)),
                    "ik_rms_mean_m": float(np.nanmean(rms)),
                    "ik_rms_median_m": float(np.nanmedian(rms)),
                    "ik_rms_max_m": float(np.nanmax(rms)),
                    "ik_marker_error_max_m": float(np.nanmax(mx)),
                }
            )
    return result


# --------------------------------------------------------------------------- #
# scene data (bones + body poses + model markers) for sam4dcap_scene.py
# --------------------------------------------------------------------------- #
def _sto_in_degrees(path: Path) -> bool:
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines()[:40]:
        key, _, value = line.partition("=")
        if key.strip().lower() == "indegrees":
            return value.strip().lower().startswith("y")
        if line.strip().lower() == "endheader":
            break
    return True  # IK .mot files are written in degrees


def _find_geometry(name: str, dirs: list[Path]) -> Path | None:
    for folder in dirs:
        candidate = folder / name
        if candidate.is_file():
            return candidate
    return None


def _rotation_matrix(rotation) -> np.ndarray:
    mat = rotation.asMat33()
    return np.array([[mat.get(i, j) for j in range(3)] for i in range(3)], dtype=np.float64)


def _load_bone_mesh(osim, path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (n, 3) and fan-triangulated faces (m, 3) of a .vtp/.obj/.stl mesh."""
    mesh = osim.PolygonalMesh()
    mesh.loadFile(str(path))
    n_vertices = mesh.getNumVertices()
    vertices = np.array(
        [mesh.getVertexPosition(i).to_numpy() for i in range(n_vertices)], dtype=np.float64
    ).reshape(-1, 3)
    triangles: list[tuple[int, int, int]] = []
    for face in range(mesh.getNumFaces()):
        ring = [mesh.getFaceVertex(face, k) for k in range(mesh.getNumVerticesForFace(face))]
        triangles += [(ring[0], ring[k], ring[k + 1]) for k in range(1, len(ring) - 1)]
    return vertices, np.asarray(triangles, dtype=np.int32).reshape(-1, 3)


def export_scene_data(
    osim,
    model_path: Path,
    motion_path: Path,
    scene_dir: Path,
    geometry_dirs: list[Path],
) -> dict:
    """Replay ``motion_path`` on ``model_path`` and save the scene data.

    Writes ``scene_dir/twin_motion.npz`` (times, body names/parents, body
    origin ``(F, B, 3)`` and rotation ``(F, B, 3, 3)`` in ground, model marker
    positions ``(F, M, 3)``; OpenSim ground frame, metres) and
    ``scene_dir/bones.npz`` (every bone mesh in its body's coordinates, scaled).
    The .vtp files used are copied to ``<model folder>/Geometry/``.
    """
    scene_dir.mkdir(parents=True, exist_ok=True)
    model = osim.Model(str(model_path))
    state = model.initSystem()

    columns, table = read_sto_table(motion_path)
    if "time" not in columns or not len(table):
        raise RuntimeError(f"no samples in {motion_path}")
    times = table[:, columns.index("time")]
    in_degrees = _sto_in_degrees(motion_path)
    col = {name: i for i, name in enumerate(columns)}
    coordinates = []
    for coordinate in model.getCoordinateSet():
        name = coordinate.getName()
        if name in col:
            rotational = coordinate.getMotionType() == osim.Coordinate.Rotational
            coordinates.append((coordinate, col[name], rotational and in_degrees))

    bodies = list(model.getBodySet())
    body_names = [b.getName() for b in bodies]
    index = {name: i for i, name in enumerate(body_names)}
    parents = np.full(len(bodies), -1, dtype=np.int32)
    for joint in model.getJointSet():
        child = joint.getChildFrame().findBaseFrame().getName()
        parent = joint.getParentFrame().findBaseFrame().getName()
        if child in index:
            parents[index[child]] = index.get(parent, -1)
    markers = list(model.getMarkerSet())
    marker_names = [m.getName() for m in markers]

    n_frames = len(times)
    body_pos = np.zeros((n_frames, len(bodies), 3))
    body_rot = np.zeros((n_frames, len(bodies), 3, 3))
    model_markers = np.zeros((n_frames, len(markers), 3))
    for f in range(n_frames):
        for coordinate, column, to_radians in coordinates:
            value = float(table[f, column])
            coordinate.setValue(state, np.deg2rad(value) if to_radians else value, False)
        model.realizePosition(state)
        for b, body in enumerate(bodies):
            transform = body.getTransformInGround(state)
            body_pos[f, b] = transform.p().to_numpy()
            body_rot[f, b] = _rotation_matrix(transform.R())
        for m, marker in enumerate(markers):
            model_markers[f, m] = marker.getLocationInGround(state).to_numpy()

    # Bone meshes, in body coordinates: v_body = R_off @ (v * scale) + p_off.
    geometry_out = Path(model_path).parent / "Geometry"
    verts, faces, vert_start, face_start, mesh_body, mesh_names, skipped = (
        [], [], [], [], [], [], []
    )  # fmt: skip
    n_verts = n_faces = 0
    for component in model.getComponentsList():
        if component.getConcreteClassName() != "Mesh":
            continue
        mesh = osim.Mesh.safeDownCast(component)
        file_name = mesh.get_mesh_file()
        frame = mesh.getFrame()
        base = frame.findBaseFrame().getName()
        source = _find_geometry(file_name, geometry_dirs)
        if base not in index or source is None:
            skipped.append(file_name)
            continue
        try:
            vertices, triangles = _load_bone_mesh(osim, source)
        except Exception as exc:  # one unreadable mesh must not drop the scene
            _log(f"bone mesh {file_name} skipped: {type(exc).__name__}: {exc}")
            skipped.append(file_name)
            continue
        if not len(vertices) or not len(triangles):
            skipped.append(file_name)
            continue
        offset = frame.findTransformInBaseFrame()
        scale = mesh.get_scale_factors().to_numpy()
        vertices = (vertices * scale) @ _rotation_matrix(offset.R()).T + offset.p().to_numpy()
        verts.append(vertices)
        faces.append(triangles)
        vert_start.append(n_verts)
        face_start.append(n_faces)
        n_verts += len(vertices)
        n_faces += len(triangles)
        mesh_body.append(index[base])
        mesh_names.append(file_name)
        geometry_out.mkdir(exist_ok=True)
        if not (geometry_out / file_name).exists():
            shutil.copy2(source, geometry_out / file_name)

    np.savez_compressed(
        scene_dir / "twin_motion.npz",
        times=times,
        body_names=np.array(body_names),
        body_parent=parents,
        body_pos=body_pos,
        body_rot=body_rot,
        marker_names=np.array(marker_names),
        model_markers=model_markers,
        frame=np.array("opensim_ground"),
    )
    np.savez_compressed(
        scene_dir / "bones.npz",
        vertices=np.concatenate(verts) if verts else np.zeros((0, 3)),
        faces=np.concatenate(faces) if faces else np.zeros((0, 3), dtype=np.int32),
        vert_start=np.array(vert_start, dtype=np.int64),
        face_start=np.array(face_start, dtype=np.int64),
        mesh_body=np.array(mesh_body, dtype=np.int32),
        mesh_names=np.array(mesh_names),
    )
    if skipped:
        _log(
            f"{len(skipped)} bone meshes skipped (not found or unreadable): {sorted(set(skipped))}"
        )
    _log(
        f"scene data: {n_frames} frames, {len(bodies)} bodies, {len(markers)} model markers, "
        f"{len(mesh_names)} bone meshes -> {scene_dir}"
    )
    return {
        "scene_dir": str(scene_dir),
        "scene_frames": int(n_frames),
        "scene_bodies": len(bodies),
        "scene_bone_meshes": len(mesh_names),
        "scene_bone_meshes_skipped": sorted(set(skipped)),
        "geometry_dir": str(geometry_out) if mesh_names else None,
    }


def run_job(job_path: Path) -> int:
    job = json.loads(job_path.read_text(encoding="utf-8"))
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "opensim_result.json"
    started = time.time()
    result: dict = {"status": "error", "job": str(job_path)}
    try:
        import opensim as osim  # noqa: PLC0415 - optional, imported only here

        result["opensim_version"] = str(osim.GetVersion())
        with contextlib.suppress(Exception):
            osim.Logger.addFileSink(str(out_dir / "opensim_log.txt"))
        # "error": the OpenCap model references bone .vtp meshes that are not
        # needed for Scale/IK and would otherwise flood the terminal with warnings.
        osim.Logger.setLevelString(str(job.get("log_level", "error")))
        _log(f"OpenSim {result['opensim_version']}  python {sys.executable}")

        result.update(run_scale(osim, job, out_dir))
        if job.get("run_ik", True):
            result.update(run_ik(osim, job, out_dir, Path(result["scaled_model"])))
            if job.get("scene_dir"):
                # The scene is a viewer extra: its failure must not fail Scale + IK.
                try:
                    result.update(
                        export_scene_data(
                            osim,
                            Path(result["ik_model_no_patella"]),
                            Path(result["ik_motion"]),
                            Path(job["scene_dir"]),
                            [Path(d) for d in job.get("geometry_dirs", [])],
                        )
                    )
                except Exception as exc:
                    result["scene_error"] = f"{type(exc).__name__}: {exc}"
                    _log(f"scene data FAILED: {result['scene_error']}")
        result["status"] = "ok"
    except Exception as exc:  # report every failure in the result file
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        _log(f"ERROR {result['error']}")
    result["elapsed_s"] = round(time.time() - started, 2)
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    _log(f"result: {result_path}")
    return 0 if result["status"] == "ok" else 1


def run_scene_only(model: Path, motion: Path, scene_dir: Path, geometry_dirs: list[Path]) -> int:
    """Scene data for an existing twin run; writes ``scene_dir/scene_result.json``."""
    scene_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {"status": "error"}
    try:
        import opensim as osim  # noqa: PLC0415 - optional, imported only here

        osim.Logger.setLevelString("error")
        result.update(export_scene_data(osim, model, motion, scene_dir, geometry_dirs))
        result["status"] = "ok"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        _log(f"ERROR {result['error']}")
    (scene_dir / "scene_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0 if result["status"] == "ok" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OpenSim Scale + IK runner for sam4dcap_twin")
    parser.add_argument("--job", help="job.json written by sam4dcap_twin.py")
    parser.add_argument("--scene-model", help="scene only: scaled model used by the IK")
    parser.add_argument("--scene-motion", help="scene only: IK .mot")
    parser.add_argument("--scene-out", help="scene only: output folder")
    parser.add_argument("--geometry-dir", action="append", default=[], help="bone .vtp folder")
    args = parser.parse_args(argv)
    if args.scene_model and args.scene_motion and args.scene_out:
        return run_scene_only(
            Path(args.scene_model),
            Path(args.scene_motion),
            Path(args.scene_out),
            [Path(d) for d in args.geometry_dir],
        )
    if not args.job:
        parser.error("--job (or --scene-model/--scene-motion/--scene-out) is required")
    return run_job(Path(args.job))


if __name__ == "__main__":
    sys.exit(main())
