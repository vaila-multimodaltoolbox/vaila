"""
Project: vailá
Script: sam4dcap_twin.py
Authors: Paulo Santiago
Email: paulosantiago@usp.br
GitHub: https://github.com/vaila-multimodaltoolbox/vaila

Creation Date: 09 December 2026
Update Date: 17 December 2026
Version: 0.4.19

Description:
    Musculoskeletal digital twin (OpenSim .trc / scaled .osim / IK .mot) from
    markerless 3D runs that ALREADY exist on disk. No video inference is run.

    Inputs (auto-detected from one folder):
      A. "aligned" -- a ``monocular_dlt_align.py`` / ``monocular_planar_align.py``
         output (``<base>.csv`` + ``<base>_alignment.csv`` + optional
         ``meshes_obj/`` or ``meshes_ply/``), lab frame, metres, +Z up.
      B. "camera"  -- a ``sam3dinov3.py --save-mesh`` (or
         ``sam3dinov3_visualize.py``) folder (``meshes/frame_NNNNNN.npz`` +
         ``mesh_faces.npy`` + ``*_id_NN_mhr70_rec3d.csv``), OpenCV camera frame.

    Marker sets:
      opencap43     41 skin markers + 2 hip joint centres of the OpenCap
                    LaiUhlrich2022 model (Setup_IK.xml). Skin markers are SMPL
                    vertex ids chosen by SAM4Dcap, placed on the MHR mesh with
                    Meta's barycentric MHR->SMPL surface mapping (numpy only:
                    no SMPL model, no MHRtoSMPL environment, no GPU). Hip joint
                    centres from the MHR70 hip keypoints (default) or the
                    Harrington et al. (2007) regression on ASIS/PSIS.
      addb105       105 BSM markers for AddBiomechanics; TRC only (upload it to
                    https://app.addbiomechanics.org -- no local OpenSim run).
      mhr70_native  The 20 OpenCap OpenPose-named markers (Neck, shoulders,
                    hips, midHip, knees, ankles, heels, small + big toes,
                    elbows, wrists) straight from the 70 MHR keypoints (meshes
                    not required), plus all 70 keypoints as ``mhr_*`` markers.
                    Knees/elbows are fine; pelvis tilt, hip flexion and lumbar
                    extension are NOT identifiable (collinear hip markers) --
                    prefer opencap43 whenever meshes exist.

    Coordinates are converted to the OpenSim convention (+X anterior, +Y up,
    +Z right); the rotation and offset are written to the metadata JSON.
    Markers are gap-filled and low-pass filtered (zero-lag Butterworth) in both
    cases: the monocular aligners smooth only the 6-DOF PLACEMENT, never the
    articulation, so their joints still carry frame-to-frame jitter.

    OpenSim Scale + IK run in a separate process
    (``sam4dcap_opensim_runner.py``) with the OpenCap LaiUhlrich2022 model and
    setups, so any Python with ``opensim`` can be used (``--opensim-python``).
    After the IK the twin is replayed into a 3D scene (``sam4dcap_scene.py``):
    a Blender script (bones, segment axes, TRC vs model markers, skeleton, MHR
    surface) and a C3D + skeleton for mkvis3d, in the vailá lab frame (+Z up).

    Credits / third-party resources (fetched by ``bin/setup_sam4dcap.sh`` into
    the git-ignored ``.local/third_party/``; never copied into vailá):
        SAM4Dcap  (marker vertex ids, read at run time) arXiv:2602.13760,
                  https://github.com/wanglihx/SAM4Dcap-core
        MHR       mhr2smpl_mapping.npz, Apache-2.0,
                  https://github.com/facebookresearch/MHR
        OpenCap   LaiUhlrich2022 model + Scale/IK setups, Apache-2.0,
                  https://github.com/opencap-org/opencap-core
        OpenSim   4.6 Python wheel (PyPI), Apache-2.0
        opensim-models  bone geometry .vtp (/Geometry/ only), for the 3D scene
        Harrington ME et al. (2007) J Biomech 40:595-602 (hip joint centre).

Setup:
    bash bin/setup_sam4dcap.sh      # opensim wheel + the four sparse clones

Usage:
    # GUI (also: vaila.py -> Markerless 3D -> SAM4Dcap Twin -> OpenSim)
    uv run --no-sync python -u vaila/sam4dcap_twin.py

    # Lab-frame run placed by monocular_dlt_align (recommended input)
    uv run --no-sync python -u vaila/sam4dcap_twin.py \
        -i /path/vaila_mono_dlt_YYYYMMDD_HHMMSS --marker-set opencap43 \
        --mass-kg 70 --height-m 1.75

    # Raw sam3dinov3 camera-frame run, TRC only
    uv run --no-sync python -u vaila/sam4dcap_twin.py \
        -i /path/<video>_sam3dinov3_visualized_id_00 --marker-set mhr70_native --no-opensim

    # ... and open the 3D scene when done (--no-scene / --no-surface to trim it)
    uv run --no-sync python -u vaila/sam4dcap_twin.py -i RUN --mass-kg 70 --open blender

Output:
    <output>/processed_sam4dcap_YYYYMMDD_HHMMSS/
        <stem>_<set>.trc / .csv, sam4dcap_twin_metadata.json,
        README_sam4dcap_twin.txt, opensim/ (scaled .osim, IK .mot, marker
        errors .sto, setup XMLs, log, opensim_result.json, *_ik_angles.png)

License:
    This program is licensed under the GNU Affero General Public License v3.0.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import yaml

try:
    from .filter_utils import butter_filter
    from .mesh_alignment import read_obj_vertices
    from .monocular_dlt_align import load_wide_positional
    from .sam3dinov3 import MHR70_NAMES
    from .sam4dcap_opensim_runner import read_sto_table
except ImportError:  # standalone execution
    from filter_utils import butter_filter  # ty: ignore[unresolved-import]
    from mesh_alignment import read_obj_vertices  # ty: ignore[unresolved-import]
    from monocular_dlt_align import load_wide_positional  # ty: ignore[unresolved-import]
    from sam3dinov3 import MHR70_NAMES  # ty: ignore[unresolved-import]
    from sam4dcap_opensim_runner import read_sto_table  # ty: ignore[unresolved-import]

VAILA_VERSION = "0.4.19"
SCHEMA = "vaila_sam4dcap_twin_v1"
MODULE_LABEL = "vaila/sam4dcap_twin"
MARKER_SETS = ("opencap43", "addb105", "mhr70_native")
MESH_MARKER_SETS = ("opencap43", "addb105")
HJC_METHODS = ("mhr70", "harrington")
SCALING_SETUPS = ("any_pose", "upright")

REPO_ROOT = Path(__file__).resolve().parent.parent
THIRD_PARTY_DIR = REPO_ROOT / ".local" / "third_party"
DEFAULT_SAM4DCAP_DIR = THIRD_PARTY_DIR / "SAM4Dcap-core"
DEFAULT_OPENCAP_DIR = THIRD_PARTY_DIR / "opencap-core"
DEFAULT_MHR_MAPPING = (
    THIRD_PARTY_DIR / "MHR" / "tools" / "mhr_smpl_conversion" / "assets" / "mhr2smpl_mapping.npz"
)
OPENCAP43_YAML = Path("SAM4Dcap") / "align_43marks" / "markers_lai_43.yaml"
ADDB105_YAML = Path("SAM4Dcap") / "select" / "data" / "bsm_markers.yaml"
RUNNER_PATH = Path(__file__).resolve().with_name("sam4dcap_opensim_runner.py")
DEFAULT_GEOMETRY_DIR = THIRD_PARTY_DIR / "opensim-models" / "Geometry"
VIEWERS = ("blender", "mkvis3d")
SETUP_HINT = "run: bash bin/setup_sam4dcap.sh"

#: Lab frame (+X right, +Y forward, +Z up) -> OpenSim (+X anterior, +Y up, +Z right).
R_LAB_TO_OPENSIM = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
#: OpenCV camera (+x right, +y down, +z away) -> OpenSim; anterior = towards the camera.
R_CAMERA_TO_OPENSIM = np.array([[0.0, 0.0, -1.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 0.0]])

MHR70_INDEX = {name: i for i, name in enumerate(MHR70_NAMES)}

#: OpenCap OpenPose marker set (LaiUhlrich2022_markers_openpose.xml order) from MHR70.
#: OpenPose rather than mmpose because it has the big toes: heel + small toe + big
#: toe give each foot three non-collinear points. The pelvis still only gets
#: RHip/LHip/midHip (collinear), so pelvis tilt vs hip flexion vs lumbar
#: extension is NOT identifiable with this set -- see the README caveat.
OPENPOSE_FROM_MHR70: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Neck", ("neck",)),
    ("RShoulder", ("right-shoulder",)),
    ("LShoulder", ("left-shoulder",)),
    ("RHip", ("right-hip",)),
    ("LHip", ("left-hip",)),
    ("midHip", ("left-hip", "right-hip")),
    ("RKnee", ("right-knee",)),
    ("LKnee", ("left-knee",)),
    ("RAnkle", ("right-ankle",)),
    ("LAnkle", ("left-ankle",)),
    ("RHeel", ("right-heel",)),
    ("LHeel", ("left-heel",)),
    ("RSmallToe", ("right-small-toe-tip",)),
    ("LSmallToe", ("left-small-toe-tip",)),
    ("RBigToe", ("right-big-toe-tip",)),
    ("LBigToe", ("left-big-toe-tip",)),
    ("RElbow", ("right-elbow",)),
    ("LElbow", ("left-elbow",)),
    ("RWrist", ("right-wrist",)),
    ("LWrist", ("left-wrist",)),
)

#: SMPL joint index -> MHR70 hip keypoint used as hip joint centre (opencap43).
SMPL_HIP_JOINT_TO_MHR70 = {1: "left-hip", 2: "right-hip"}
#: Mapped skin marker vs MHR70 joint pairs used as a topology sanity check.
TOPOLOGY_QC_PAIRS = (
    ("r_knee_study", "right-knee"),
    ("L_knee_study", "left-knee"),
    ("r_ankle_study", "right-ankle"),
    ("L_ankle_study", "left-ankle"),
)
TOPOLOGY_QC_LIMIT_M = 0.15


def _log(message: str) -> None:
    # ``>>`` prefix, same as sam3dinov3: absl logging swallows bracketed prefixes.
    with contextlib.suppress(OSError, BrokenPipeError):
        print(f">> {MODULE_LABEL}: {message}", flush=True)


# --------------------------------------------------------------------------- #
# source detection
# --------------------------------------------------------------------------- #
@dataclass
class TwinSource:
    """One markerless run folder, as found on disk."""

    kind: str  # "aligned" | "camera"
    root: Path
    stem: str
    fps: float | None = None
    stride: int = 1
    person_ids: list[int] = field(default_factory=list)
    mesh_dir: Path | None = None
    mesh_format: str | None = None  # "npz" | "obj" | "ply"
    faces_path: Path | None = None
    mhr70_csv: Path | None = None
    mhr70_csv_by_person: dict[int, Path] = field(default_factory=dict)
    keypoints3d_long_csv: Path | None = None
    info: dict = field(default_factory=dict)

    @property
    def has_meshes(self) -> bool:
        if self.mesh_dir is None:
            return False
        if self.mesh_format == "npz":
            return self.faces_path is not None
        return True

    def describe(self) -> str:
        label = (
            "A: aligned lab frame (+Z up)" if self.kind == "aligned" else "B: camera frame (OpenCV)"
        )
        mesh = f"meshes {self.mesh_format}" if self.has_meshes else "no meshes"
        ids = f", person ids {self.person_ids}" if self.person_ids else ""
        fps = f", {self.fps:.3f} fps" if self.fps else ", fps unknown"
        return f"Case {label} -- {self.stem}: {mesh}{fps}{ids}"


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _read_point_rate(folder: Path) -> float | None:
    for readme in sorted(folder.glob("README_monocular_*align*.txt")):
        match = re.search(
            r"point rate\s*:\s*([0-9.]+)\s*Hz", readme.read_text(encoding="utf-8", errors="replace")
        )
        if match:
            return float(match.group(1))
    report = _read_json(folder / "calibration_report.json")
    rate = report.get("point_rate") if isinstance(report, dict) else None
    if isinstance(rate, int | float) and rate > 0:
        return float(rate)
    return None


def _detect_aligned(folder: Path) -> TwinSource | None:
    alignments = sorted(folder.glob("*_alignment.csv"))
    if len(alignments) > 1:
        _log(f"WARNING: {len(alignments)} *_alignment.csv in {folder}; using {alignments[0].name}")
    for align_csv in alignments:
        base = align_csv.name[: -len("_alignment.csv")]
        world_csv = folder / f"{base}.csv"
        if not world_csv.is_file():
            continue
        mesh_dir, mesh_format = None, None
        for fmt in ("obj", "ply"):
            candidate = folder / f"meshes_{fmt}"
            if candidate.is_dir() and any(candidate.glob(f"frame_*.{fmt}")):
                mesh_dir, mesh_format = candidate, fmt
                break
        return TwinSource(
            kind="aligned",
            root=folder,
            stem=base,
            fps=_read_point_rate(folder),
            mesh_dir=mesh_dir,
            mesh_format=mesh_format,
            mhr70_csv=world_csv,
            info={"alignment_csv": str(align_csv)},
        )
    return None


def _detect_camera(folder: Path) -> TwinSource | None:
    mesh_dir = folder / "meshes"
    has_npz = mesh_dir.is_dir() and any(mesh_dir.glob("frame_*.npz"))
    per_id: dict[int, Path] = {}
    for path in folder.glob("*_id_*_mhr70_rec3d.csv"):
        match = re.search(r"_id_(\d+)_mhr70_rec3d\.csv$", path.name)
        if match:
            per_id[int(match.group(1))] = path
    long_csv = next(iter(sorted(folder.glob("*_sam3dinov3_keypoints3d.csv"))), None)
    if not (has_npz or per_id or long_csv):
        return None

    summary = _read_json(folder / "sam3dinov3_summary.json") or _read_json(
        folder / "source_artifacts" / "sam3dinov3_summary.json"
    )
    manifest = _read_json(folder / "sam3dinov3_selected_id_manifest.json")
    fps = summary.get("fps") or manifest.get("fps")
    stride = int(summary.get("stride") or 1)

    person_ids: list[int] = []
    if manifest.get("selected_ids"):
        person_ids = [int(p) for p in manifest["selected_ids"]]
    elif summary.get("person_ids"):
        person_ids = [int(p) for p in summary["person_ids"]]
    elif per_id:
        person_ids = sorted(per_id)
    elif has_npz:
        first = next(iter(sorted(mesh_dir.glob("frame_*.npz"))))
        with np.load(first) as data:
            person_ids = sorted(int(p) for p in np.asarray(data["obj_ids"]).ravel())

    video = summary.get("video") or manifest.get("source_video")
    if video:
        stem = Path(str(video)).stem
    elif per_id:
        stem = next(iter(per_id.values())).name.split("_id_")[0]
    elif long_csv is not None:
        stem = long_csv.name[: -len("_sam3dinov3_keypoints3d.csv")]
    else:
        stem = folder.name

    faces = folder / "mesh_faces.npy"
    return TwinSource(
        kind="camera",
        root=folder,
        stem=stem,
        fps=float(fps) if fps else None,
        stride=stride,
        person_ids=person_ids,
        mesh_dir=mesh_dir if has_npz else None,
        mesh_format="npz" if has_npz else None,
        faces_path=faces if faces.is_file() else None,
        mhr70_csv_by_person=per_id,
        keypoints3d_long_csv=long_csv,
        info={"summary": bool(summary), "manifest": bool(manifest)},
    )


def _detect_here(folder: Path) -> TwinSource | None:
    return _detect_aligned(folder) or _detect_camera(folder)


def detect_source(input_path: str | Path) -> TwinSource:
    """Recognise an aligned (Case A) or camera-frame (Case B) run folder."""
    folder = Path(input_path).expanduser().resolve()
    if folder.is_file():
        folder = folder.parent
    if not folder.is_dir():
        raise FileNotFoundError(f"input folder not found: {folder}")
    found = _detect_here(folder)
    if found is not None:
        return found
    candidates = [
        sub for sub in sorted(folder.iterdir()) if sub.is_dir() and _detect_here(sub) is not None
    ]
    if len(candidates) == 1:
        _log(f"using the only run folder found inside: {candidates[0].name}")
        only = _detect_here(candidates[0])
        if only is not None:
            return only
    if candidates:
        listing = "\n  ".join(str(c) for c in candidates[:12])
        raise ValueError(f"{folder} holds several runs; pick one of:\n  {listing}")
    raise ValueError(
        f"{folder} is neither a monocular_*_align output (<base>.csv + <base>_alignment.csv) "
        "nor a sam3dinov3 run (meshes/ + mesh_faces.npy or *_mhr70_rec3d.csv)"
    )


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def _frame_from_name(path: Path) -> int:
    match = re.search(r"(\d+)$", path.stem)
    if not match:
        raise ValueError(f"cannot read a frame number from {path.name}")
    return int(match.group(1))


def load_mhr70(source: TwinSource, person_id: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Return (frames (N,), keypoints (N, 70, 3)) in the source frame, NaN when missing."""
    if source.kind == "aligned":
        if source.mhr70_csv is None:
            raise FileNotFoundError("aligned run without <base>.csv")
        frames, values = load_wide_positional(source.mhr70_csv, 3)
    elif person_id is not None and person_id in source.mhr70_csv_by_person:
        frames, values = load_wide_positional(source.mhr70_csv_by_person[person_id], 3)
    elif person_id is None and len(source.mhr70_csv_by_person) == 1:
        frames, values = load_wide_positional(next(iter(source.mhr70_csv_by_person.values())), 3)
    elif source.keypoints3d_long_csv is not None:
        df = pd.read_csv(source.keypoints3d_long_csv)
        if person_id is not None:
            df = df[df["person_id"] == person_id]
        df = df[df["kpt_idx"] < len(MHR70_NAMES)]
        frames = np.sort(df["frame"].unique()).astype(np.float64)
        values = np.full((len(frames), len(MHR70_NAMES), 3), np.nan)
        rows = np.searchsorted(frames, df["frame"].to_numpy(dtype=np.float64))
        cols = df["kpt_idx"].to_numpy(dtype=int)
        values[rows, cols] = df[["xcam_m", "ycam_m", "zcam_m"]].to_numpy(dtype=np.float64)
    else:
        raise FileNotFoundError(f"no MHR70 keypoint CSV found in {source.root}")
    if values.shape[1] < len(MHR70_NAMES):
        raise ValueError(f"expected >= 70 keypoints, found {values.shape[1]}")
    if not np.isfinite(np.asarray(frames, dtype=float)).all():
        raise ValueError(f"non-numeric frame numbers in the keypoint CSV of {source.root}")
    return frames.astype(int), values[:, : len(MHR70_NAMES), :].astype(np.float64)


def _read_ply_ascii(path: Path, want_faces: bool = False) -> np.ndarray:
    """Vertices (or triangle faces) of an ASCII PLY written by mesh_alignment.write_ply_mesh."""
    with open(path, encoding="utf-8") as fh:
        n_vertices = n_faces = 0
        for line in fh:
            if line.startswith("element vertex"):
                n_vertices = int(line.split()[-1])
            elif line.startswith("element face"):
                n_faces = int(line.split()[-1])
            elif line.strip() == "end_header":
                break
        vertices = np.loadtxt(fh, max_rows=n_vertices, dtype=np.float64, ndmin=2)
        if not want_faces:
            return vertices
        faces = np.loadtxt(fh, max_rows=n_faces, dtype=np.int64, ndmin=2)
    return faces[:, 1:4]


def _read_obj_faces(path: Path) -> np.ndarray:
    faces = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("f "):
                faces.append([int(tok.split("/")[0]) - 1 for tok in line.split()[1:4]])
    return np.asarray(faces, dtype=np.int64)


def _mesh_files(source: TwinSource) -> list[Path]:
    if source.mesh_dir is None or source.mesh_format is None:
        return []
    return sorted(source.mesh_dir.glob(f"frame_*.{source.mesh_format}"))


def load_mesh_faces(source: TwinSource) -> np.ndarray:
    if source.mesh_format == "npz":
        if source.faces_path is None:
            raise FileNotFoundError(f"mesh_faces.npy missing in {source.root}")
        return np.asarray(np.load(source.faces_path), dtype=np.int64)
    files = _mesh_files(source)
    if not files:
        raise FileNotFoundError(f"no mesh frames in {source.mesh_dir}")
    if source.mesh_format == "obj":
        return _read_obj_faces(files[0])
    return _read_ply_ascii(files[0], want_faces=True)


def iter_mesh_frames(source: TwinSource, person_id: int | None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame, vertices (V, 3)) in the source frame (camera = root-relative + cam_t)."""
    for path in _mesh_files(source):
        frame = _frame_from_name(path)
        if source.mesh_format == "obj":
            yield frame, read_obj_vertices(path)
        elif source.mesh_format == "ply":
            yield frame, _read_ply_ascii(path)
        else:
            with np.load(path) as data:
                obj_ids = np.asarray(data["obj_ids"]).ravel()
                if obj_ids.size == 0:
                    continue
                if person_id is None:
                    if obj_ids.size > 1:
                        raise ValueError(
                            f"{path.name} holds ids {obj_ids.tolist()}; choose one with --person-id"
                        )
                    k = 0
                else:
                    hits = np.flatnonzero(obj_ids == person_id)
                    if hits.size == 0:
                        continue
                    k = int(hits[0])
                vertices = np.asarray(data["vertices"][k], dtype=np.float64)
                cam_t = np.asarray(data["cam_t"][k], dtype=np.float64)
            yield frame, vertices + cam_t


# --------------------------------------------------------------------------- #
# markers
# --------------------------------------------------------------------------- #
def load_marker_yaml(path: str | Path) -> list[tuple[str, str, int]]:
    """Read a SAM4Dcap marker YAML -> [(name, "vertex"|"joint", index)].

    Accepts both layouts SAM4Dcap ships: ``name: {type: vertex, index: N}``
    (markers_lai_43.yaml) and ``name: N`` (bsm_markers.yaml).
    """
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise ValueError(f"{path}: not a marker mapping")
    entries: list[tuple[str, str, int]] = []
    for name, cfg in data.items():
        if isinstance(cfg, dict):
            entries.append((str(name), str(cfg.get("type", "vertex")), int(cfg["index"])))
        else:
            entries.append((str(name), "vertex", int(cfg)))
    return entries


class BarycentricSampler:
    """Surface points of the MHR mesh at chosen SMPL vertices (Meta's mhr2smpl mapping).

    For SMPL vertex ``i`` the mapping stores the MHR triangle ``triangle_ids[i]``
    and barycentric weights ``baryc_coords[i]``; the point is the weighted sum
    of that triangle's three MHR vertices -- a linear, unit-free operation.
    """

    def __init__(self, mapping_npz: str | Path, faces: np.ndarray, smpl_vertex_ids: list[int]):
        with np.load(mapping_npz) as mapping:
            triangle_ids = np.asarray(mapping["triangle_ids"], dtype=np.int64)
            baryc = np.asarray(mapping["baryc_coords"], dtype=np.float64)
        ids = np.asarray(smpl_vertex_ids, dtype=np.int64)
        if ids.size and (ids.min() < 0 or ids.max() >= len(triangle_ids)):
            raise ValueError(f"SMPL vertex id out of range 0..{len(triangle_ids) - 1}")
        tri = triangle_ids[ids]
        if tri.size and tri.max() >= len(faces):
            raise ValueError(
                f"mapping refers to triangle {int(tri.max())} but the mesh has {len(faces)} faces "
                "(not the MHR LOD1 topology)"
            )
        self.vertex_index = np.asarray(faces, dtype=np.int64)[tri]  # (K, 3)
        self.weights = baryc[ids]  # (K, 3)

    def sample(self, vertices: np.ndarray) -> np.ndarray:
        if vertices.shape[0] <= int(self.vertex_index.max(initial=0)):
            raise ValueError(f"mesh has {vertices.shape[0]} vertices; MHR LOD1 has 18439")
        return np.einsum("kj,kjc->kc", self.weights, vertices[self.vertex_index])


def harrington_hjc(
    r_asis: np.ndarray, l_asis: np.ndarray, r_psis: np.ndarray, l_psis: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Right/left hip joint centres, Harrington et al. (2007), metres, any right-handed frame.

    Pelvis frame: origin mid-ASIS, Z from LASIS to RASIS, X anterior (mid-PSIS
    to mid-ASIS, orthogonalised to Z), Y = Z x X (superior).
    HJC = (-0.24 PD - 9.9, -0.30 PW - 10.9, +-(0.33 PW + 7.3)) mm,
    PW = inter-ASIS width, PD = mid-ASIS to mid-PSIS depth.
    """
    r_asis, l_asis = np.atleast_2d(r_asis), np.atleast_2d(l_asis)
    r_psis, l_psis = np.atleast_2d(r_psis), np.atleast_2d(l_psis)
    mid_asis = 0.5 * (r_asis + l_asis)
    mid_psis = 0.5 * (r_psis + l_psis)
    z_axis = r_asis - l_asis
    pw = np.linalg.norm(z_axis, axis=1, keepdims=True)
    z_axis = z_axis / pw
    depth = mid_asis - mid_psis
    pd_ = np.linalg.norm(depth, axis=1, keepdims=True)
    x_axis = depth - np.sum(depth * z_axis, axis=1, keepdims=True) * z_axis
    x_axis = x_axis / np.linalg.norm(x_axis, axis=1, keepdims=True)
    y_axis = np.cross(z_axis, x_axis)
    hx = -0.24 * pd_ - 0.0099
    hy = -0.30 * pw - 0.0109
    hz = 0.33 * pw + 0.0073
    base = mid_asis + hx * x_axis + hy * y_axis
    return base + hz * z_axis, base - hz * z_axis


def mhr70_to_openpose(keypoints: np.ndarray) -> tuple[list[str], np.ndarray]:
    """(N, 70, 3) MHR70 -> 20 OpenCap OpenPose-named markers + all 70 as ``mhr_*``."""
    names = [name for name, _ in OPENPOSE_FROM_MHR70]
    cols = [
        keypoints[:, [MHR70_INDEX[s] for s in sources], :].mean(axis=1)
        for _, sources in OPENPOSE_FROM_MHR70
    ]
    names += ["mhr_" + n.replace("-", "_") for n in MHR70_NAMES]
    return names, np.concatenate([np.stack(cols, axis=1), keypoints], axis=1)


@dataclass
class MarkerTrack:
    names: list[str]
    frames: np.ndarray  # (N,) source frame numbers
    data: np.ndarray  # (N, K, 3) source frame, metres
    vertical_extent: np.ndarray | None = None  # (N,) mesh height along "up", metres
    qc: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_mesh_markers(
    source: TwinSource,
    person_id: int | None,
    entries: list[tuple[str, str, int]],
    mapping_npz: Path,
    hjc: str,
    mhr70: tuple[np.ndarray, np.ndarray] | None,
) -> MarkerTrack:
    faces = load_mesh_faces(source)
    vertex_entries = [(n, i) for n, kind, i in entries if kind == "vertex"]
    joint_entries = [(n, i) for n, kind, i in entries if kind == "joint"]
    sampler = BarycentricSampler(mapping_npz, faces, [i for _, i in vertex_entries])
    up_axis, up_sign = (2, 1.0) if source.kind == "aligned" else (1, -1.0)

    frames: list[int] = []
    rows: list[np.ndarray] = []
    extent: list[float] = []
    for frame, vertices in iter_mesh_frames(source, person_id):
        frames.append(frame)
        rows.append(sampler.sample(vertices))
        up = up_sign * vertices[:, up_axis]
        extent.append(float(up.max() - up.min()))
    if not frames:
        raise ValueError(f"no mesh frames for person {person_id} in {source.mesh_dir}")
    frames_arr = np.asarray(frames, dtype=int)
    data = np.stack(rows, axis=0)
    names = [n for n, _ in vertex_entries]

    kp_by_frame: np.ndarray | None = None
    if mhr70 is not None:
        kp_frames, kp = mhr70
        lookup = {int(f): i for i, f in enumerate(kp_frames)}
        kp_by_frame = np.full((len(frames_arr), kp.shape[1], 3), np.nan)
        for i, f in enumerate(frames_arr):
            j = lookup.get(int(f))
            if j is not None:
                kp_by_frame[i] = kp[j]

    if joint_entries:
        extra = []
        if hjc == "harrington":
            need = ("r.ASIS_study", "L.ASIS_study", "r.PSIS_study", "L.PSIS_study")
            missing = [n for n in need if n not in names]
            if missing:
                raise ValueError(f"Harrington HJC needs markers {missing}")
            r_hjc, l_hjc = harrington_hjc(*(data[:, names.index(n), :] for n in need))
            by_joint = {1: l_hjc, 2: r_hjc}
        else:
            if kp_by_frame is None:
                raise ValueError("hip joint centres from MHR70 need the *_mhr70 CSV")
            by_joint = {
                j: kp_by_frame[:, MHR70_INDEX[name], :]
                for j, name in SMPL_HIP_JOINT_TO_MHR70.items()
            }
        for name, joint in joint_entries:
            if joint not in by_joint:
                raise ValueError(f"unsupported joint marker {name} (SMPL joint {joint})")
            names.append(name)
            extra.append(by_joint[joint])
        data = np.concatenate([data, np.stack(extra, axis=1)], axis=1)

    qc: dict = {}
    if kp_by_frame is not None:
        for marker, joint in TOPOLOGY_QC_PAIRS:
            if marker in names:
                d = np.linalg.norm(
                    data[:, names.index(marker), :] - kp_by_frame[:, MHR70_INDEX[joint], :], axis=1
                )
                if np.isfinite(d).any():
                    qc[f"{marker}_to_{joint}_median_m"] = float(np.nanmedian(d))
        worst = max(qc.values(), default=0.0)
        if worst > TOPOLOGY_QC_LIMIT_M:
            raise ValueError(
                f"mapped skin markers sit {worst:.3f} m from their MHR70 joints "
                f"(limit {TOPOLOGY_QC_LIMIT_M} m): the mesh vertex order does not match "
                "the MHR LOD1 topology of mhr2smpl_mapping.npz"
            )
    return MarkerTrack(
        names=names, frames=frames_arr, data=data, vertical_extent=np.asarray(extent), qc=qc
    )


# --------------------------------------------------------------------------- #
# cleaning
# --------------------------------------------------------------------------- #
def _runs(mask: npt.ArrayLike) -> list[tuple[int, int]]:
    """Half-open [start, end) runs where ``mask`` is True."""
    padded = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    return [(int(s), int(e)) for s, e in zip(edges[::2], edges[1::2], strict=True)]


def to_uniform_timeline(
    frames: np.ndarray, data: np.ndarray, extent: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int]:
    """Place samples on a uniform frame grid (step = smallest frame spacing), NaN elsewhere."""
    order = np.argsort(frames)
    frames, data = frames[order], data[order]
    unique_frames, first = np.unique(frames, return_index=True)
    frames, data = unique_frames, data[first]
    extent = extent[order][first] if extent is not None else None
    step = int(np.min(np.diff(frames))) if len(frames) > 1 else 1
    step = max(step, 1)
    grid = np.arange(frames[0], frames[-1] + 1, step)
    pos = (frames - frames[0]) // step
    full = np.full((len(grid),) + data.shape[1:], np.nan)
    full[pos] = data
    full_extent = None
    if extent is not None:
        full_extent = np.full(len(grid), np.nan)
        full_extent[pos] = extent
    return grid, full, full_extent, step


def fill_gaps(data: np.ndarray, max_gap: int) -> np.ndarray:
    """Linear interpolation of interior NaN runs of at most ``max_gap`` samples."""
    out = np.array(data, dtype=np.float64, copy=True)
    if max_gap <= 0:
        return out
    n = out.shape[0]
    flat = out.reshape(n, -1)
    for c in range(flat.shape[1]):
        col = flat[:, c]
        for start, end in _runs(np.isnan(col)):
            if start == 0 or end == n or end - start > max_gap:
                continue
            col[start:end] = np.interp(
                np.arange(start, end), [start - 1, end], [col[start - 1], col[end]]
            )
    return out


def lowpass_segments(
    data: np.ndarray, rate: float, cutoff_hz: float, order: int = 4, min_len: int = 16
) -> np.ndarray:
    """Zero-lag Butterworth low-pass on every contiguous valid run of each marker."""
    out = np.array(data, dtype=np.float64, copy=True)
    if cutoff_hz <= 0:
        return out
    if cutoff_hz >= 0.5 * rate:
        _log(f"cutoff {cutoff_hz} Hz >= Nyquist ({0.5 * rate:.2f} Hz): filter skipped")
        return out
    for k in range(out.shape[1]):
        valid = ~np.isnan(out[:, k, :]).any(axis=1)
        for start, end in _runs(valid):
            if end - start >= min_len:
                out[start:end, k, :] = butter_filter(
                    out[start:end, k, :], fs=rate, filter_type="low", cutoff=cutoff_hz, order=order
                )
    return out


# --------------------------------------------------------------------------- #
# coordinates
# --------------------------------------------------------------------------- #
def transform_points(
    data: np.ndarray, rotation: np.ndarray, translation: np.ndarray, scale: float = 1.0
) -> np.ndarray:
    """``p_out = scale * R @ p + t`` for every point of an (..., 3) array."""
    return scale * (data @ np.asarray(rotation).T) + np.asarray(translation)


def camera_floor_translation(rotated: np.ndarray) -> np.ndarray:
    """Offset that puts the subject near the origin and the lowest marker p5 on y = 0."""
    lowest = np.nanmin(rotated[..., 1], axis=1)
    centroid = np.nanmean(rotated, axis=1)
    if not np.isfinite(lowest).any():
        return np.zeros(3)
    return np.array(
        [
            -float(np.nanmedian(centroid[:, 0])),
            -float(np.nanpercentile(lowest, 5)),
            -float(np.nanmedian(centroid[:, 2])),
        ]
    )


# --------------------------------------------------------------------------- #
# timing helpers for OpenSim
# --------------------------------------------------------------------------- #
def quietest_window(
    data: np.ndarray, rate: float, duration_s: float = 1.0
) -> tuple[int, int, float]:
    """[start, end] (inclusive) of the most static window; markers relative to their centroid."""
    n = data.shape[0]
    width = max(3, int(round(duration_s * rate)) + 1)
    width = min(width, n)
    rel = data - np.nanmean(data, axis=1, keepdims=True)
    flat = rel.reshape(n, -1)
    bad = np.isnan(flat).any(axis=1)
    flat = np.where(np.isnan(flat), 0.0, flat)
    windows = np.lib.stride_tricks.sliding_window_view(flat, width, axis=0)  # (n-w+1, C, w)
    scores = np.empty(windows.shape[0])
    for s in range(0, len(scores), 256):
        block = windows[s : s + 256]
        scores[s : s + 256] = (block.max(axis=2) - block.min(axis=2)).max(axis=1)
    bad_count = np.convolve(bad.astype(int), np.ones(width, dtype=int), mode="valid")
    scores[bad_count > 0] = np.inf
    best = int(np.argmin(scores))
    if not np.isfinite(scores[best]):
        raise ValueError("no complete (gap-free) window to scale from")
    return best, best + width - 1, float(scores[best])


def longest_valid_run(data: np.ndarray) -> tuple[int, int]:
    """[start, end) of the longest run of frames where every marker is present."""
    runs = _runs(~np.isnan(data.reshape(data.shape[0], -1)).any(axis=1))
    if not runs:
        raise ValueError("no frame has every marker")
    return max(runs, key=lambda r: r[1] - r[0])


def parse_time_range(text: str | None) -> tuple[float, float] | None:
    if text is None or str(text).strip().lower() in ("", "auto", "none"):
        return None
    parts = re.split(r"[:,]", str(text))
    if len(parts) != 2:
        raise ValueError(f"time range must be T0:T1, got {text!r}")
    t0, t1 = float(parts[0]), float(parts[1])
    if t1 <= t0:
        raise ValueError(f"time range end must be after start: {text!r}")
    return t0, t1


# --------------------------------------------------------------------------- #
# writers
# --------------------------------------------------------------------------- #
def write_trc(
    path: Path, names: list[str], data: np.ndarray, times: np.ndarray, rate: float
) -> None:
    """OpenSim TRC (PathFileType 4, metres). Missing values are written as NaN."""
    n_frames, n_markers = data.shape[0], data.shape[1]
    lines = [
        f"PathFileType\t4\t(X/Y/Z)\t{path.name}",
        "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\t"
        "OrigDataStartFrame\tOrigNumFrames",
        f"{rate:.6f}\t{rate:.6f}\t{n_frames}\t{n_markers}\tm\t{rate:.6f}\t1\t{n_frames}",
        "\t".join(["Frame#", "Time"] + [f"{n}\t\t" for n in names]).rstrip("\t") + "\t\t",
        "\t\t" + "\t".join(f"X{i + 1}\tY{i + 1}\tZ{i + 1}" for i in range(n_markers)),
    ]
    flat = data.reshape(n_frames, -1)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
        for i in range(n_frames):
            values = ["NaN" if not np.isfinite(v) else f"{v:.6f}" for v in flat[i]]
            fh.write(f"{i + 1}\t{times[i]:.6f}\t" + "\t".join(values) + "\n")


def write_marker_csv(
    path: Path, names: list[str], data: np.ndarray, frames: np.ndarray, times: np.ndarray
) -> None:
    columns = {"frame": frames, "time_s": np.round(times, 6)}
    for k, name in enumerate(names):
        for a, axis in enumerate("xyz"):
            columns[f"{name}_{axis}"] = data[:, k, a]
    pd.DataFrame(columns).to_csv(path, index=False, float_format="%.6f")


# --------------------------------------------------------------------------- #
# OpenSim stage
# --------------------------------------------------------------------------- #
def opensim_resources(marker_set: str, opencap_dir: Path, scaling_setup: str) -> dict:
    base = opencap_dir / "opensimPipeline"
    if marker_set == "opencap43":
        scale_xml = (
            "Setup_scaling_LaiUhlrich2022_any_pose.xml"
            if scaling_setup == "any_pose"
            else "Setup_scaling_LaiUhlrich2022.xml"
        )
        files = {
            "marker_set_xml": base / "Models" / "LaiUhlrich2022_markers_augmenter.xml",
            "scale_setup_xml": base / "Scaling" / scale_xml,
            "ik_setup_xml": base / "IK" / "Setup_IK.xml",
        }
        disable = False  # the any_pose XML already has no coordinate tasks
    elif marker_set == "mhr70_native":
        files = {
            "marker_set_xml": base / "Models" / "LaiUhlrich2022_markers_openpose.xml",
            "scale_setup_xml": base / "Scaling" / "Setup_scaling_LaiUhlrich2022_openpose.xml",
            "ik_setup_xml": base / "IK" / "Setup_IK_openpose.xml",
        }
        disable = scaling_setup == "any_pose"
    else:
        raise ValueError(f"no local OpenSim pipeline for marker set {marker_set!r}")
    files["generic_model"] = base / "Models" / "LaiUhlrich2022.osim"
    missing = [str(p) for p in files.values() if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(
            "OpenCap model/setup files missing (" + SETUP_HINT + "):\n  " + "\n  ".join(missing)
        )
    out: dict[str, str | bool] = {k: str(v) for k, v in files.items()}
    out["disable_coordinate_tasks"] = disable
    return out


def resolve_opensim_python(explicit: str | None) -> str | None:
    if explicit:
        return explicit
    if importlib.util.find_spec("opensim") is not None:
        return sys.executable
    return None


def plot_ik_angles(mot_path: Path, png_path: Path, title: str) -> Path | None:
    columns, data = read_sto_table(mot_path)
    if not len(data) or "time" not in columns:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = (
        ("Hip flexion", "hip_flexion_r", "hip_flexion_l"),
        ("Knee angle", "knee_angle_r", "knee_angle_l"),
        ("Ankle angle", "ankle_angle_r", "ankle_angle_l"),
    )
    time = data[:, columns.index("time")]
    fig, axes = plt.subplots(len(groups), 1, figsize=(9, 7.5), sharex=True)
    for ax, (label, right, left) in zip(axes, groups, strict=True):
        for name, colour, side in ((right, "tab:orange", "right"), (left, "tab:green", "left")):
            if name in columns:
                ax.plot(time, data[:, columns.index(name)], color=colour, label=side, lw=1.4)
        ax.set_ylabel(f"{label} (deg)")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(png_path, dpi=120)
    plt.close(fig)
    return png_path


def run_opensim_stage(
    *,
    out_dir: Path,
    stem: str,
    trc_path: Path,
    marker_set: str,
    opencap_dir: Path,
    scaling_setup: str,
    mass_kg: float,
    height_m: float | None,
    scale_range: tuple[float, float],
    ik_range: tuple[float, float] | None,
    opensim_python: str,
    scene_dir: Path | None = None,
    geometry_dir: Path | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    job = opensim_resources(marker_set, opencap_dir, scaling_setup)
    job.update(
        {
            "stem": stem,
            "trc": str(trc_path),
            "mass_kg": float(mass_kg),
            "height_m": float(height_m) if height_m else 0.0,
            "scale_time_range": [float(scale_range[0]), float(scale_range[1])],
            "ik_time_range": [float(ik_range[0]), float(ik_range[1])] if ik_range else None,
            "out_dir": str(out_dir),
            "run_ik": True,
            "scene_dir": str(scene_dir) if scene_dir else None,
            "geometry_dirs": [str(geometry_dir or DEFAULT_GEOMETRY_DIR)],
        }
    )
    job_path = out_dir / "job.json"
    job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")
    cmd = [opensim_python, "-u", str(RUNNER_PATH), "--job", str(job_path)]
    _log("OpenSim: " + " ".join(cmd))
    completed = subprocess.run(cmd, check=False)
    result = _read_json(out_dir / "opensim_result.json")
    if not result:
        result = {
            "status": "error",
            "error": f"runner exited {completed.returncode} without a result",
        }
    result["returncode"] = completed.returncode
    return result


# --------------------------------------------------------------------------- #
# pipeline
# --------------------------------------------------------------------------- #
def _resolve_person(source: TwinSource, person_id: int | None) -> int | None:
    if source.kind == "aligned":
        return None
    if person_id is not None:
        if source.person_ids and person_id not in source.person_ids:
            raise ValueError(f"person id {person_id} not in {source.person_ids}")
        return person_id
    if len(source.person_ids) == 1:
        return source.person_ids[0]
    if len(source.person_ids) > 1:
        raise ValueError(f"several people {source.person_ids}: choose one with --person-id")
    return None


def _require_file(path: Path, what: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"{what} not found: {path} ({SETUP_HINT})")
    return path


def build_markers(
    source: TwinSource,
    person_id: int | None,
    marker_set: str,
    hjc: str,
    sam4dcap_dir: Path,
    mhr_mapping: Path,
) -> MarkerTrack:
    needs_mhr70 = marker_set == "mhr70_native" or (marker_set == "opencap43" and hjc == "mhr70")
    mhr70 = None
    if needs_mhr70 or marker_set == "opencap43":
        try:
            mhr70 = load_mhr70(source, person_id)
        except FileNotFoundError:
            if needs_mhr70:
                raise
    if marker_set == "mhr70_native":
        assert mhr70 is not None
        _log(
            "mhr70_native: knees/elbows/ankles are usable, but pelvis tilt, hip flexion and "
            "lumbar extension are NOT identifiable (RHip/LHip/midHip are collinear); "
            "prefer --marker-set opencap43 whenever meshes exist"
        )
        names, data = mhr70_to_openpose(mhr70[1])
        extent = None
        if source.has_meshes:
            extent_frames, extent_values = [], []
            up_axis, up_sign = (2, 1.0) if source.kind == "aligned" else (1, -1.0)
            for frame, vertices in iter_mesh_frames(source, person_id):
                up = up_sign * vertices[:, up_axis]
                extent_frames.append(frame)
                extent_values.append(float(up.max() - up.min()))
            lookup = dict(zip(extent_frames, extent_values, strict=True))
            extent = np.array([lookup.get(int(f), np.nan) for f in mhr70[0]])
        return MarkerTrack(
            names=names,
            frames=mhr70[0],
            data=data,
            vertical_extent=extent,
            sources={"mhr70": "MHR70 keypoints (sam3dinov3)"},
        )

    if not source.has_meshes:
        raise FileNotFoundError(
            f"marker set {marker_set} needs meshes (sam3dinov3 --save-mesh, or meshes_obj/ply "
            f"from monocular_*_align); {source.root} has none -- use --marker-set mhr70_native"
        )
    yaml_rel = OPENCAP43_YAML if marker_set == "opencap43" else ADDB105_YAML
    yaml_path = _require_file(sam4dcap_dir / yaml_rel, "SAM4Dcap marker YAML")
    _require_file(mhr_mapping, "MHR->SMPL mapping")
    entries = load_marker_yaml(yaml_path)
    track = build_mesh_markers(source, person_id, entries, mhr_mapping, hjc, mhr70)
    track.sources = {
        "marker_yaml": str(yaml_path),
        "marker_yaml_sha256": _sha256(yaml_path),
        "mhr2smpl_mapping": str(mhr_mapping),
        "mhr2smpl_mapping_sha256": _sha256(mhr_mapping),
    }
    return track


def run_twin(
    input_dir: str | Path,
    output_dir: str | Path | None = None,
    *,
    marker_set: str = "opencap43",
    person_id: int | None = None,
    hjc: str = "mhr70",
    fps: float | None = None,
    cutoff_hz: float = 6.0,
    max_gap: int = 10,
    rescale_to_height: bool = False,
    height_m: float | None = None,
    mass_kg: float | None = None,
    run_opensim: bool = True,
    scaling_setup: str = "any_pose",
    scale_window: str | None = "auto",
    ik_range: str | None = None,
    opensim_python: str | None = None,
    sam4dcap_dir: str | Path | None = None,
    opencap_dir: str | Path | None = None,
    mhr_mapping: str | Path | None = None,
    scene: bool = True,
    surface: bool = True,
    open_viewer: str | None = None,
    geometry_dir: str | Path | None = None,
) -> dict:
    """Run the whole twin pipeline; returns the metadata dict written to disk."""
    if marker_set not in MARKER_SETS:
        raise ValueError(f"marker set must be one of {MARKER_SETS}")
    if hjc not in HJC_METHODS:
        raise ValueError(f"hjc must be one of {HJC_METHODS}")
    if scaling_setup not in SCALING_SETUPS:
        raise ValueError(f"scaling setup must be one of {SCALING_SETUPS}")
    sam4dcap_path = Path(sam4dcap_dir) if sam4dcap_dir else DEFAULT_SAM4DCAP_DIR
    opencap_path = Path(opencap_dir) if opencap_dir else DEFAULT_OPENCAP_DIR
    mapping_path = Path(mhr_mapping) if mhr_mapping else DEFAULT_MHR_MAPPING

    do_opensim = run_opensim and marker_set != "addb105"
    if run_opensim and marker_set == "addb105":
        _log("addb105: TRC only -- upload it to https://app.addbiomechanics.org (no local IK)")
    osim_python = None
    if do_opensim:
        if not mass_kg or mass_kg <= 0:
            raise ValueError(
                "OpenSim scaling needs the body mass: pass --mass-kg (or --no-opensim)"
            )
        osim_python = resolve_opensim_python(opensim_python)
        if osim_python is None:
            raise RuntimeError(
                "opensim is not importable here; " + SETUP_HINT + " or pass --opensim-python"
            )
        opensim_resources(marker_set, opencap_path, scaling_setup)  # fail early if missing

    source = detect_source(input_dir)
    _log(source.describe())
    pid = _resolve_person(source, person_id)
    rate_fps = float(fps) if fps else source.fps
    if not rate_fps:
        raise ValueError("frame rate unknown for this folder: pass --fps")

    track = build_markers(source, pid, marker_set, hjc, sam4dcap_path, mapping_path)
    for key, value in track.qc.items():
        _log(f"QC {key} = {value:.3f}")

    frames, data, extent, step = to_uniform_timeline(
        track.frames, track.data, track.vertical_extent
    )
    rate = rate_fps / step
    n_missing_raw = int(np.isnan(data).any(axis=2).sum())
    data = fill_gaps(data, max_gap)
    data = lowpass_segments(data, rate, cutoff_hz)
    times = frames / rate_fps

    # ---- coordinates -> OpenSim ------------------------------------------
    scale = 1.0
    stature = None
    if source.kind == "aligned":
        rotation = R_LAB_TO_OPENSIM
        translation = np.zeros(3)
        frame_note = (
            "lab/DLT world (+X right, +Y forward, +Z up) -> OpenSim; origin kept "
            "(assumes lab +Y = anterior; check the heading of the .ref3d/.ref2d axes)"
        )
        if rescale_to_height:
            _log(
                "--rescale-to-height ignored for aligned input (the lab placement fixes the scale)"
            )
    else:
        rotation = R_CAMERA_TO_OPENSIM
        frame_note = (
            "OpenCV camera (+x right, +y down, +z away) -> OpenSim (anterior = towards camera, "
            "up = -y_cam); centred horizontally, lowest-marker p5 on y = 0"
        )
        if rescale_to_height:
            if not height_m:
                raise ValueError("--rescale-to-height needs --height-m")
            if extent is None or not np.isfinite(extent).any():
                raise ValueError("--rescale-to-height needs meshes to measure the body height")
            stature = float(np.nanpercentile(extent, 95))
            scale = float(height_m) / stature
            _log(f"rescale to {height_m} m: mesh stature p95 {stature:.3f} m -> x{scale:.4f}")
        rotated = transform_points(data, rotation, np.zeros(3), scale)
        translation = camera_floor_translation(rotated)
    data_os = transform_points(data, rotation, translation, scale)

    # ---- outputs ---------------------------------------------------------
    out_root = Path(output_dir).expanduser() if output_dir else source.root
    run_dir = out_root / f"processed_sam4dcap_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    stem = source.stem + (f"_id_{pid:02d}" if pid is not None else "")
    trc_path = run_dir / f"{stem}_{marker_set}.trc"
    csv_path = run_dir / f"{stem}_{marker_set}.csv"
    write_trc(trc_path, track.names, data_os, times, rate)
    write_marker_csv(csv_path, track.names, data_os, frames, times)
    _log(f"TRC {trc_path.name}: {len(frames)} frames x {len(track.names)} markers @ {rate:.3f} Hz")

    meta: dict = {
        "schema": SCHEMA,
        "vaila_version": VAILA_VERSION,
        "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "input": {
            "kind": source.kind,
            "folder": str(source.root),
            "stem": source.stem,
            "mesh_format": source.mesh_format,
            "person_id": pid,
            **{k: v for k, v in source.info.items() if isinstance(v, str | int | float | bool)},
        },
        "marker_set": marker_set,
        "marker_names": track.names,
        "hjc_method": hjc if marker_set == "opencap43" else None,
        "sources": track.sources,
        "qc": track.qc,
        "timing": {
            "video_fps": rate_fps,
            "frame_step": step,
            "data_rate_hz": rate,
            "first_frame": int(frames[0]),
            "last_frame": int(frames[-1]),
            "n_frames": int(len(frames)),
        },
        "cleaning": {
            "max_gap_frames": int(max_gap),
            "butterworth_cutoff_hz": float(cutoff_hz),
            "butterworth_order": 4,
            "zero_lag": True,
            "missing_marker_frames_before_fill": n_missing_raw,
            "missing_marker_frames_after_fill": int(np.isnan(data_os).any(axis=2).sum()),
        },
        "coordinates": {
            "formula": "p_opensim = scale * R @ p_source + t",
            "R": rotation.tolist(),
            "t": [float(v) for v in translation],
            "scale": scale,
            "mesh_stature_p95_m": stature,
            "note": frame_note,
            "opensim_axes": "+X anterior, +Y up, +Z right, metres",
        },
        "outputs": {"trc": str(trc_path), "csv": str(csv_path)},
        "opensim": None,
    }

    # ---- OpenSim ---------------------------------------------------------
    if do_opensim and osim_python is not None and mass_kg:
        valid_start, valid_end = longest_valid_run(data_os)
        manual_scale = parse_time_range(scale_window)
        if manual_scale is not None:
            scale_range = manual_scale
            scale_note = "user window"
        else:
            seg = data_os[valid_start:valid_end]
            w0, w1, spread = quietest_window(seg, rate)
            scale_range = (float(times[valid_start + w0]), float(times[valid_start + w1]))
            scale_note = f"quietest 1 s window, max marker range {spread:.3f} m"
        ik_window = parse_time_range(ik_range) or (
            float(times[valid_start]),
            float(times[valid_end - 1]),
        )
        _log(f"scale window {scale_range[0]:.3f}-{scale_range[1]:.3f} s ({scale_note})")
        result = run_opensim_stage(
            out_dir=run_dir / "opensim",
            stem=stem,
            trc_path=trc_path,
            marker_set=marker_set,
            opencap_dir=opencap_path,
            scaling_setup=scaling_setup,
            mass_kg=float(mass_kg),
            height_m=height_m,
            scale_range=scale_range,
            ik_range=ik_window,
            opensim_python=osim_python,
            scene_dir=run_dir / "scene" if scene else None,
            geometry_dir=Path(geometry_dir) if geometry_dir else None,
        )
        if result.get("status") == "ok":
            result.pop("traceback", None)
        result.update(
            {
                "python": osim_python,
                "scaling_setup": scaling_setup,
                "scale_window_s": list(scale_range),
                "scale_window_note": scale_note,
                "ik_window_s": list(ik_window),
                "mass_kg": float(mass_kg),
                "height_m": height_m,
            }
        )
        if result.get("status") == "ok" and result.get("ik_motion"):
            png = plot_ik_angles(
                Path(result["ik_motion"]),
                run_dir / "opensim" / f"{stem}_ik_angles.png",
                f"{stem} -- {marker_set} -- OpenSim IK (LaiUhlrich2022)",
            )
            result["ik_angles_png"] = str(png) if png else None
            _log(
                "IK marker RMS mean {:.4f} m, max {:.4f} m over {} frames; scale factors {:.2f}-{:.2f}".format(
                    result.get("ik_rms_mean_m", float("nan")),
                    result.get("ik_rms_max_m", float("nan")),
                    result.get("n_ik_frames", 0),
                    result.get("scale_factor_min", float("nan")),
                    result.get("scale_factor_max", float("nan")),
                )
            )
        else:
            _log(f"OpenSim FAILED: {result.get('error')}")
        meta["opensim"] = result

    (run_dir / "sam4dcap_twin_metadata.json").write_text(
        json.dumps(meta, indent=2, default=str), encoding="utf-8"
    )

    # ---- 3D scene for Blender / mkvis3d -----------------------------------
    osim_ok = (meta.get("opensim") or {}).get("status") == "ok"
    if scene and osim_ok:
        try:
            try:
                from .sam4dcap_scene import build_scene
            except ImportError:
                from sam4dcap_scene import build_scene  # ty: ignore[unresolved-import]
            meta["scene"] = build_scene(
                run_dir,
                surface=surface,
                geometry_dir=geometry_dir,
                opensim_python=osim_python,
            )
        except Exception as exc:  # the viewers are extras: keep the twin
            meta["scene"] = {"error": f"{type(exc).__name__}: {exc}"}
            _log(f"3D scene FAILED: {meta['scene']['error']}")
            (run_dir / "sam4dcap_twin_metadata.json").write_text(
                json.dumps(meta, indent=2, default=str), encoding="utf-8"
            )
    elif scene and marker_set == "addb105":
        _log("3D scene skipped: addb105 has no local OpenSim IK")
    write_readme(run_dir / "README_sam4dcap_twin.txt", meta)
    meta["run_dir"] = str(run_dir)
    _log(f"done: {run_dir}")
    if open_viewer and (meta.get("scene") or {}).get("c3d"):
        open_scene(run_dir, open_viewer)
    return meta


def open_scene(run_dir: str | Path, viewer: str) -> None:
    """Open a twin's 3D scene in Blender or mkvis3d (scene built on demand)."""
    try:
        from .sam4dcap_scene import open_in_blender, open_in_mkvis3d
    except ImportError:
        from sam4dcap_scene import (  # ty: ignore[unresolved-import]
            open_in_blender,
            open_in_mkvis3d,
        )
    if viewer == "blender":
        open_in_blender(run_dir)
    elif viewer == "mkvis3d":
        open_in_mkvis3d(run_dir)
    else:
        raise ValueError(f"viewer must be one of {VIEWERS}")


def _fmt_window(window) -> str:
    try:
        return f"{float(window[0]):.3f}-{float(window[1]):.3f} s"
    except (TypeError, ValueError, IndexError):
        return "n/a"


def write_readme(path: Path, meta: dict) -> None:
    osim = meta.get("opensim") or {}
    timing = meta["timing"]
    coords = meta["coordinates"]
    lines = [
        "vailá SAM4Dcap Twin -- OpenSim digital twin from an existing markerless run",
        "=" * 74,
        "",
        f"input folder      : {meta['input']['folder']}",
        f"input case        : {meta['input']['kind']}  (person id {meta['input']['person_id']})",
        f"marker set        : {meta['marker_set']} ({len(meta['marker_names'])} markers)",
        f"hip joint centres : {meta['hjc_method'] or 'n/a'}",
        f"frames            : {timing['first_frame']}..{timing['last_frame']} "
        f"({timing['n_frames']} samples, {timing['data_rate_hz']:.3f} Hz)",
        f"cleaning          : gaps <= {meta['cleaning']['max_gap_frames']} frames interpolated; "
        f"{meta['cleaning']['butterworth_cutoff_hz']} Hz zero-lag Butterworth (order 4)",
        f"coordinates       : {coords['note']}",
        f"                    {coords['formula']}  (R, t, scale in sam4dcap_twin_metadata.json)",
        "",
    ]
    if meta["qc"]:
        lines.append("QC: mapped skin marker -> MHR70 joint centre (median, metres)")
        lines += [f"  {k:42s} {v:.3f}" for k, v in meta["qc"].items()]
        lines.append("  (lateral epicondyle ~4-6 cm and malleolus ~3-4 cm from the joint centre)")
        lines.append("")
    if osim:
        lines += [
            f"OpenSim           : {osim.get('status')}  ({osim.get('opensim_version', '?')})",
            f"scaling           : {osim.get('scaling_setup')} over "
            f"{_fmt_window(osim.get('scale_window_s'))} -- {osim.get('scale_window_note')}",
            f"scale factors     : {osim.get('scale_factor_min', float('nan')):.3f} .. "
            f"{osim.get('scale_factor_max', float('nan')):.3f}",
            f"IK marker RMS     : mean {osim.get('ik_rms_mean_m', float('nan')):.4f} m, "
            f"max {osim.get('ik_rms_max_m', float('nan')):.4f} m",
        ]
        if osim.get("error"):
            lines.append(f"error             : {osim['error']}")
        lines.append("")
    scene = meta.get("scene") or {}
    if scene.get("c3d"):
        err = scene.get("ik_error_mean_m")
        lines += [
            f"3D scene          : {scene['n_frames']} frames, {scene['n_labels']} C3D labels "
            f"(mkvis3d template {scene['mkvis3d_template']}), MHR surface "
            f"{scene['surface_frames'] or 'off'}"
            + (f"; TRC -> model marker mean {err:.4f} m" if err is not None else ""),
            "",
        ]
    elif scene.get("error"):
        lines += [f"3D scene          : FAILED -- {scene['error']}", ""]
    lines += [
        "Caveats",
        "-------",
        "* Monocular estimate: body shape comes from the network (SAM 3D Body / MHR).",
        "  Camera-frame input (case B) also carries monocular depth noise and assumes a",
        "  level camera for 'up'; prefer a monocular_dlt_align / planar output (case A).",
        "* Skin markers are SAM4Dcap's SMPL vertex picks moved onto the MHR surface with",
        "  Meta's barycentric MHR->SMPL mapping; hip joint centres differ from SAM4Dcap",
        "  (SMPL joint regressor there, MHR70 keypoints or Harrington here).",
        "* Without a static trial the model is scaled in the quietest window of the",
        "  motion ('any_pose' setup): an approximation, check the scale factors.",
    ]
    if meta["marker_set"] == "mhr70_native":
        lines += [
            "* mhr70_native: the pelvis only gets RHip/LHip/midHip, three COLLINEAR points,",
            "  so pelvis tilt, hip flexion and lumbar extension are not identifiable (IK",
            "  trades one for the other). Knee, elbow and ankle angles are usable; use",
            "  opencap43 (needs meshes) for hip/pelvis/trunk.",
        ]
    lines += [
        "",
        "Files",
        "-----",
        "<stem>_<set>.trc            OpenSim markers (m, +X anterior, +Y up, +Z right)",
        "<stem>_<set>.csv            same markers, wide CSV with source frame numbers",
        "sam4dcap_twin_metadata.json full provenance (sources + sha256, R/t, filter, RMS)",
        "opensim/                    scaled .osim, IK .mot, marker errors .sto, setups,",
        "                            opensim_log.txt, opensim_result.json, *_ik_angles.png,",
        "                            Geometry/ (bone .vtp, so the .osim opens anywhere)",
        "scene/                      3D scene in the vaila lab frame (metres, +Z up):",
        "  opensim_twin_blender.py   blender --python scene/opensim_twin_blender.py",
        "                            bones, segment axes (LCS), TRC/model markers, skeleton,",
        "                            MHR surface (semi-transparent shape keys)",
        "  <stem>_<set>_twin.c3d     mkvis3d: segment origins, LCS tips, TRC + model markers",
        "  <stem>_<set>_twin_skeleton.json  mkvis3d skeleton (Load Skeleton if not automatic)",
        "  twin_motion.npz, bones.npz, blender_scene.npz  data behind the scene",
        "",
        "View: uv run --no-sync python -u vaila/sam4dcap_scene.py -i <this folder> "
        "--open blender|mkvis3d",
        "The OpenSim GUI / OpenSim Creator also open opensim/<stem>_scaled.osim + _ik.mot.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sam4dcap_twin.py",
        description="OpenSim digital twin (.trc/.osim/.mot) from existing sam3dinov3 / "
        "monocular_*_align runs (no video inference).",
    )
    p.add_argument("-i", "--input-dir", help="sam3dinov3 run or monocular_*_align output folder")
    p.add_argument(
        "-o", "--output-dir", help="where processed_sam4dcap_<ts>/ goes (default: input)"
    )
    p.add_argument("--marker-set", choices=MARKER_SETS, default="opencap43")
    p.add_argument("--person-id", type=int, default=None, help="SAM obj_id (camera-frame runs)")
    p.add_argument("--hjc", choices=HJC_METHODS, default="mhr70", help="hip joint centre method")
    p.add_argument("--fps", type=float, default=None, help="override the detected frame rate")
    p.add_argument("--cutoff-hz", type=float, default=6.0, help="Butterworth cutoff; 0 = off")
    p.add_argument("--max-gap", type=int, default=10, help="interpolate gaps up to N frames")
    p.add_argument("--rescale-to-height", action="store_true", help="camera-frame only")
    p.add_argument("--height-m", type=float, default=None, help="subject height (m)")
    p.add_argument("--mass-kg", type=float, default=None, help="subject mass (kg), for scaling")
    p.add_argument("--no-opensim", action="store_true", help="write the TRC only")
    p.add_argument("--scaling-setup", choices=SCALING_SETUPS, default="any_pose")
    p.add_argument("--scale-window", default="auto", help="'auto' or T0:T1 seconds")
    p.add_argument("--ik-range", default=None, help="T0:T1 seconds (default: longest valid run)")
    p.add_argument("--opensim-python", default=None, help="Python with opensim (default: this)")
    p.add_argument("--sam4dcap-dir", default=None, help=f"default {DEFAULT_SAM4DCAP_DIR}")
    p.add_argument("--opencap-dir", default=None, help=f"default {DEFAULT_OPENCAP_DIR}")
    p.add_argument("--mhr-mapping", default=None, help=f"default {DEFAULT_MHR_MAPPING}")
    p.add_argument("--no-scene", action="store_true", help="skip the Blender / mkvis3d scene")
    p.add_argument("--no-surface", action="store_true", help="scene without the MHR surface")
    p.add_argument("--open", choices=VIEWERS, default=None, help="open the scene when done")
    p.add_argument(
        "--geometry-dir", default=None, help=f"bone .vtp; default {DEFAULT_GEOMETRY_DIR}"
    )
    p.add_argument("--gui", action="store_true", help="open the GUI form")
    return p


def run_from_args(args: argparse.Namespace) -> dict:
    return run_twin(
        args.input_dir,
        args.output_dir,
        marker_set=args.marker_set,
        person_id=args.person_id,
        hjc=args.hjc,
        fps=args.fps,
        cutoff_hz=args.cutoff_hz,
        max_gap=args.max_gap,
        rescale_to_height=args.rescale_to_height,
        height_m=args.height_m,
        mass_kg=args.mass_kg,
        run_opensim=not args.no_opensim,
        scaling_setup=args.scaling_setup,
        scale_window=args.scale_window,
        ik_range=args.ik_range,
        opensim_python=args.opensim_python,
        sam4dcap_dir=args.sam4dcap_dir,
        opencap_dir=args.opencap_dir,
        mhr_mapping=args.mhr_mapping,
        scene=not args.no_scene,
        surface=not args.no_surface,
        open_viewer=args.open,
        geometry_dir=args.geometry_dir,
    )


# --------------------------------------------------------------------------- #
# GUI
# --------------------------------------------------------------------------- #
def run_sam4dcap_twin_gui() -> None:
    """Tkinter form; prints the equivalent CLI and runs the pipeline in a worker thread."""
    import threading
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    try:
        from .cli_highlight import print_gui_cli_mirror
        from .dialogsuser import ask_output_directory, link_output_to_input
    except ImportError:
        from cli_highlight import print_gui_cli_mirror  # ty: ignore[unresolved-import]
        from dialogsuser import (  # ty: ignore[unresolved-import]
            ask_output_directory,
            link_output_to_input,
        )

    root = tk.Tk()
    root.title(f"vailá — SAM4Dcap Twin → OpenSim (v{VAILA_VERSION})")
    root.columnconfigure(1, weight=1)

    v = {
        "input": tk.StringVar(),
        "output": tk.StringVar(),
        "case": tk.StringVar(value="(choose a run folder)"),
        "person": tk.StringVar(),
        "marker_set": tk.StringVar(value="opencap43"),
        "hjc": tk.StringVar(value="mhr70"),
        "fps": tk.StringVar(),
        "cutoff": tk.StringVar(value="6.0"),
        "max_gap": tk.StringVar(value="10"),
        "mass": tk.StringVar(),
        "height": tk.StringVar(),
        "scaling": tk.StringVar(value="any_pose"),
        "scale_window": tk.StringVar(value="auto"),
        "osim_python": tk.StringVar(value=resolve_opensim_python(None) or ""),
        "sam4dcap": tk.StringVar(value=str(DEFAULT_SAM4DCAP_DIR)),
        "opencap": tk.StringVar(value=str(DEFAULT_OPENCAP_DIR)),
        "mapping": tk.StringVar(value=str(DEFAULT_MHR_MAPPING)),
        "status": tk.StringVar(value="Ready."),
    }
    bv = {
        "rescale": tk.BooleanVar(value=False),
        "opensim": tk.BooleanVar(value=True),
        "scene": tk.BooleanVar(value=True),
        "surface": tk.BooleanVar(value=True),
    }
    link_output_to_input(v["input"], v["output"])
    state: dict = {"source": None, "twin_dir": None}
    viewer_buttons: list[ttk.Button] = []

    def set_twin_dir(folder: str | Path | None) -> None:
        state["twin_dir"] = str(folder) if folder else None
        for b in viewer_buttons:
            b.configure(state="normal" if folder else "disabled")

    row = 0

    def add_row(label: str, widget: tk.Widget, button: tk.Widget | None = None) -> None:
        nonlocal row
        ttk.Label(root, text=label).grid(row=row, column=0, sticky="w", padx=8, pady=3)
        widget.grid(row=row, column=1, sticky="ew", padx=4, pady=3)
        if button is not None:
            button.grid(row=row, column=2, sticky="w", padx=6)
        row += 1

    mesh_radios: list[ttk.Radiobutton] = []
    person_box = ttk.Combobox(root, textvariable=v["person"], state="readonly", width=10)

    def on_input_change(*_):
        folder = v["input"].get().strip()
        if not folder:
            return
        if (Path(folder) / "sam4dcap_twin_metadata.json").is_file():
            state["source"] = None
            set_twin_dir(folder)
            v["case"].set("SAM4Dcap Twin output: open its 3D scene with the buttons below.")
            return
        set_twin_dir(None)
        try:
            src = detect_source(folder)
        except (OSError, ValueError) as exc:
            state["source"] = None
            v["case"].set(f"not recognised: {exc}")
            return
        state["source"] = src
        v["case"].set(src.describe())
        if src.fps:
            v["fps"].set(f"{src.fps:.6g}")
        person_box["values"] = [str(p) for p in src.person_ids]
        v["person"].set(str(src.person_ids[0]) if src.person_ids else "")
        for rb in mesh_radios:
            rb.configure(state="normal" if src.has_meshes else "disabled")
        if not src.has_meshes:
            v["marker_set"].set("mhr70_native")

    v["input"].trace_add("write", on_input_change)

    def browse_input():
        folder = filedialog.askdirectory(title="sam3dinov3 run or monocular_*_align output folder")
        if folder:
            v["input"].set(folder)

    def browse_output():
        folder = ask_output_directory(v["input"].get() or None, parent=root)
        if folder:
            v["output"].set(folder)

    add_row(
        "Input run folder",
        ttk.Entry(root, textvariable=v["input"], width=60),
        ttk.Button(root, text="Browse...", command=browse_input),
    )
    ttk.Label(root, textvariable=v["case"], foreground="#1f5fa8", wraplength=620).grid(
        row=row, column=0, columnspan=3, sticky="w", padx=8
    )
    row += 1
    add_row("Person id (camera runs)", person_box)

    ms_frame = ttk.Frame(root)
    for text, value in (
        ("OpenCap 43 (mesh)", "opencap43"),
        ("AddBiomechanics 105 (mesh, TRC only)", "addb105"),
        ("MHR70 native (keypoints)", "mhr70_native"),
    ):
        rb = ttk.Radiobutton(ms_frame, text=text, value=value, variable=v["marker_set"])
        rb.pack(side="left", padx=4)
        if value in MESH_MARKER_SETS:
            mesh_radios.append(rb)
    add_row("Marker set", ms_frame)

    hjc_frame = ttk.Frame(root)
    ttk.Radiobutton(hjc_frame, text="MHR70 hips", value="mhr70", variable=v["hjc"]).pack(
        side="left", padx=4
    )
    ttk.Radiobutton(
        hjc_frame, text="Harrington (ASIS/PSIS)", value="harrington", variable=v["hjc"]
    ).pack(side="left", padx=4)
    add_row("Hip joint centre (OpenCap 43)", hjc_frame)

    num_frame = ttk.Frame(root)
    for label, key, width in (
        ("fps", "fps", 8),
        ("cutoff Hz", "cutoff", 6),
        ("max gap", "max_gap", 5),
    ):
        ttk.Label(num_frame, text=label).pack(side="left", padx=(6, 2))
        ttk.Entry(num_frame, textvariable=v[key], width=width).pack(side="left")
    add_row("Timing / filter", num_frame)

    subj_frame = ttk.Frame(root)
    ttk.Label(subj_frame, text="mass kg").pack(side="left", padx=(6, 2))
    ttk.Entry(subj_frame, textvariable=v["mass"], width=7).pack(side="left")
    ttk.Label(subj_frame, text="height m").pack(side="left", padx=(10, 2))
    ttk.Entry(subj_frame, textvariable=v["height"], width=7).pack(side="left")
    ttk.Checkbutton(subj_frame, text="rescale camera run to height", variable=bv["rescale"]).pack(
        side="left", padx=10
    )
    add_row("Subject", subj_frame)

    osim_frame = ttk.Frame(root)
    ttk.Checkbutton(osim_frame, text="run OpenSim Scale + IK", variable=bv["opensim"]).pack(
        side="left", padx=4
    )
    ttk.Label(osim_frame, text="scaling").pack(side="left", padx=(10, 2))
    ttk.Combobox(
        osim_frame, textvariable=v["scaling"], values=SCALING_SETUPS, state="readonly", width=9
    ).pack(side="left")
    ttk.Label(osim_frame, text="window").pack(side="left", padx=(10, 2))
    ttk.Entry(osim_frame, textvariable=v["scale_window"], width=12).pack(side="left")
    add_row("OpenSim", osim_frame)

    def open_viewer(viewer: str) -> None:
        folder = state["twin_dir"]
        if not folder:
            return
        cli = ["uv", "run", "--no-sync", "python", "-u", "vaila/sam4dcap_scene.py"]
        cli += ["-i", folder, "--open", viewer]
        if not bv["surface"].get():
            cli.append("--no-surface")
        print_gui_cli_mirror(MODULE_LABEL, cli)
        v["status"].set(f"Opening {viewer}... (building the scene the first time)")

        def worker():
            try:
                try:
                    from .sam4dcap_scene import build_scene
                except ImportError:
                    from sam4dcap_scene import build_scene  # ty: ignore[unresolved-import]
                manifest = Path(folder) / "scene" / "scene_manifest.json"
                if not manifest.is_file():
                    build_scene(folder, surface=bool(bv["surface"].get()))
                open_scene(folder, viewer)
                root.after(0, lambda: v["status"].set(f"{viewer} started."))
            except Exception as exc:
                _log(f"ERROR {type(exc).__name__}: {exc}")
                message = f"{type(exc).__name__}: {exc}"
                root.after(0, lambda: messagebox.showerror("SAM4Dcap Twin", message, parent=root))

        threading.Thread(target=worker, daemon=True).start()

    scene_frame = ttk.Frame(root)
    ttk.Checkbutton(scene_frame, text="build scene", variable=bv["scene"]).pack(side="left", padx=4)
    ttk.Checkbutton(scene_frame, text="MHR body surface", variable=bv["surface"]).pack(
        side="left", padx=4
    )
    for text, viewer in (("Open in Blender", "blender"), ("Open in mkvis3d", "mkvis3d")):
        btn = ttk.Button(
            scene_frame, text=text, state="disabled", command=lambda w=viewer: open_viewer(w)
        )
        btn.pack(side="left", padx=6)
        viewer_buttons.append(btn)
    add_row("3D scene", scene_frame)

    adv = ttk.LabelFrame(root, text="Advanced (defaults from bin/setup_sam4dcap.sh)")
    adv.grid(row=row, column=0, columnspan=3, sticky="ew", padx=8, pady=6)
    adv.columnconfigure(1, weight=1)
    row += 1
    for r, (label, key, is_file) in enumerate(
        (
            ("OpenSim Python", "osim_python", True),
            ("SAM4Dcap-core dir", "sam4dcap", False),
            ("opencap-core dir", "opencap", False),
            ("mhr2smpl_mapping.npz", "mapping", True),
        )
    ):
        ttk.Label(adv, text=label).grid(row=r, column=0, sticky="w", padx=6, pady=2)
        ttk.Entry(adv, textvariable=v[key], width=58).grid(row=r, column=1, sticky="ew", padx=4)

        def _pick(k=key, f=is_file):
            chosen = filedialog.askopenfilename() if f else filedialog.askdirectory()
            if chosen:
                v[k].set(chosen)

        ttk.Button(adv, text="...", width=3, command=_pick).grid(row=r, column=2, padx=4)

    add_row(
        "Output folder",
        ttk.Entry(root, textvariable=v["output"], width=60),
        ttk.Button(root, text="Browse...", command=browse_output),
    )

    def _float(key: str) -> float | None:
        text = v[key].get().strip()
        return float(text) if text else None

    # The Run button must be a child of its frame: a sibling packed with in_= into a
    # frame created later sits below that frame in the stacking order and is hidden.
    buttons = ttk.Frame(root)
    run_button = ttk.Button(buttons, text="Run")

    def on_run():
        try:
            if state["source"] is None:
                raise ValueError("choose a recognised input folder first")
            args = build_parser().parse_args(["-i", v["input"].get().strip()])
            args.output_dir = v["output"].get().strip() or None
            args.marker_set = v["marker_set"].get()
            args.person_id = int(v["person"].get()) if v["person"].get().strip() else None
            args.hjc = v["hjc"].get()
            args.fps = _float("fps")
            args.cutoff_hz = _float("cutoff") or 0.0
            args.max_gap = int(v["max_gap"].get() or 0)
            args.mass_kg = _float("mass")
            args.height_m = _float("height")
            args.rescale_to_height = bool(bv["rescale"].get())
            args.no_opensim = not bv["opensim"].get()
            args.scaling_setup = v["scaling"].get()
            args.scale_window = v["scale_window"].get().strip() or "auto"
            args.opensim_python = v["osim_python"].get().strip() or None
            args.sam4dcap_dir = v["sam4dcap"].get().strip() or None
            args.opencap_dir = v["opencap"].get().strip() or None
            args.mhr_mapping = v["mapping"].get().strip() or None
            args.no_scene = not bv["scene"].get()
            args.no_surface = not bv["surface"].get()
        except ValueError as exc:
            messagebox.showerror("SAM4Dcap Twin", str(exc), parent=root)
            return

        cli: list[str] = ["uv", "run", "--no-sync", "python", "-u", "vaila/sam4dcap_twin.py"]
        cli += ["-i", str(args.input_dir), "--marker-set", str(args.marker_set)]
        if args.output_dir:
            cli += ["-o", str(args.output_dir)]
        if args.person_id is not None:
            cli += ["--person-id", str(args.person_id)]
        if args.marker_set == "opencap43":
            cli += ["--hjc", str(args.hjc)]
        if args.fps:
            cli += ["--fps", f"{args.fps:g}"]
        cli += ["--cutoff-hz", f"{args.cutoff_hz:g}", "--max-gap", str(args.max_gap)]
        if args.mass_kg:
            cli += ["--mass-kg", f"{args.mass_kg:g}"]
        if args.height_m:
            cli += ["--height-m", f"{args.height_m:g}"]
        if args.rescale_to_height:
            cli.append("--rescale-to-height")
        if args.no_opensim:
            cli.append("--no-opensim")
        else:
            cli += ["--scaling-setup", args.scaling_setup, "--scale-window", args.scale_window]
        if args.no_scene:
            cli.append("--no-scene")
        elif args.no_surface:
            cli.append("--no-surface")
        for flag, value, default in (
            ("--opensim-python", args.opensim_python, resolve_opensim_python(None)),
            ("--sam4dcap-dir", args.sam4dcap_dir, str(DEFAULT_SAM4DCAP_DIR)),
            ("--opencap-dir", args.opencap_dir, str(DEFAULT_OPENCAP_DIR)),
            ("--mhr-mapping", args.mhr_mapping, str(DEFAULT_MHR_MAPPING)),
        ):
            if value and value != default:
                cli += [flag, value]
        print_gui_cli_mirror(MODULE_LABEL, cli)

        run_button.configure(state="disabled")
        v["status"].set("Running... (progress in the terminal)")

        def worker():
            try:
                meta = run_from_args(args)
                osim = meta.get("opensim") or {}
                text = f"Done.\n\n{meta['run_dir']}"
                if osim:
                    text += (
                        f"\n\nOpenSim: {osim.get('status')}"
                        + (
                            f"\nIK marker RMS mean {osim['ik_rms_mean_m'] * 100:.1f} cm"
                            if "ik_rms_mean_m" in osim
                            else ""
                        )
                        + (f"\n{osim['error']}" if osim.get("error") else "")
                    )
                scene = meta.get("scene") or {}
                if scene.get("c3d"):
                    text += "\n\n3D scene ready: use Open in Blender / Open in mkvis3d."
                    root.after(0, lambda: set_twin_dir(meta["run_dir"]))
                elif scene.get("error"):
                    text += f"\n\n3D scene failed: {scene['error']}"
                root.after(0, lambda: finish(True, text))
            except Exception as exc:  # shown to the user, details in the terminal
                _log(f"ERROR {type(exc).__name__}: {exc}")
                message = f"{type(exc).__name__}: {exc}"
                root.after(0, lambda: finish(False, message))

        threading.Thread(target=worker, daemon=True).start()

    def finish(ok: bool, text: str):
        run_button.configure(state="normal")
        v["status"].set("Done." if ok else "Failed.")
        (messagebox.showinfo if ok else messagebox.showerror)("SAM4Dcap Twin", text, parent=root)

    run_button.configure(command=on_run)
    buttons.grid(row=row, column=0, columnspan=3, pady=10)
    run_button.pack(side="left", padx=6)
    ttk.Button(buttons, text="Close", command=root.destroy).pack(side="left", padx=6)
    row += 1
    ttk.Label(root, textvariable=v["status"]).grid(
        row=row, column=0, columnspan=3, sticky="w", padx=8
    )
    root.mainloop()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.gui or not args.input_dir:
        run_sam4dcap_twin_gui()
        return 0
    try:
        run_from_args(args)
    except (OSError, ValueError, RuntimeError) as exc:
        _log(f"ERROR {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
