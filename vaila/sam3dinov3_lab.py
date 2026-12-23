"""
Project: vailá
Script: sam3dinov3_lab.py
Authors: Paulo Santiago
Email: paulosantiago@usp.br
GitHub: https://github.com/vaila-multimodaltoolbox/vaila

Creation Date: 23 December 2026
Update Date: 23 December 2026
Version: 0.4.19

Description:
    Laboratory-frame copy of the monocular 3D of ``sam3dinov3.py``.

    ``<stem>_id_NN_mhr70_rec3d.csv`` is in the CAMERA frame (metres; +x right,
    +y down, +z away from the camera). This module writes next to it, without
    changing it, ``..._rec3d_lab.csv`` / ``.3d`` / ``_lab_m.c3d`` in metres with
    Z up, plus ``<stem>_lab_info.json``.

    calibrated   a floor calibration (``.dlt2d`` + ``.ref2d``, or a ``calib/``
                 folder) places the body in the floor frame of the ``.ref2d`` and
                 corrects the camera tilt (``monocular_planar_align``).
    approximate  no calibration: axes are only rotated to X right, Y forward,
                 Z up (det +1), XY centred and the floor set to Z = 0. Camera
                 tilt and the depth error of the default focal remain.

Usage:
    python vaila/sam3dinov3_lab.py --run-dir processed_sam3dinov3_.../video
    python vaila/sam3dinov3_lab.py --run-dir OUT --dlt2d floor.dlt2d --ref2d floor.ref2d

License:
    This program is licensed under the GNU Affero General Public License v3.0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

INFO_SUFFIX = "_lab_info.json"
FLOOR_PERCENTILE = 2.0
# lab = R @ camera: X = x (right), Y = z (forward), Z = -y (up); det = +1.
CAMERA_TO_LAB = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
_REC3D_RE = re.compile(r"^(?P<stem>.+)_id_(?P<id>\d+)_mhr70_rec3d\.csv$")


def _log(message: str) -> None:
    print(f">> vaila/sam3dinov3_lab: {message}", flush=True)


def camera_to_lab(points: np.ndarray) -> np.ndarray:
    """(..., 3) camera coordinates -> Z-up axes (rotation only)."""
    return np.asarray(points, dtype=np.float64) @ CAMERA_TO_LAB.T


def _rec3d_files(run_dir: Path) -> list[tuple[str, int, Path]]:
    found = []
    for path in sorted(Path(run_dir).glob("*_mhr70_rec3d.csv")):
        match = _REC3D_RE.match(path.name)
        if match:
            found.append((match["stem"], int(match["id"]), path))
    return found


def find_run_dirs(root: Path) -> list[Path]:
    """Every per-video run folder at or below ``root`` that has 3D to convert."""
    root = Path(root)
    if _rec3d_files(root):
        return [root]
    return sorted({p.parent for p in root.rglob("*_mhr70_rec3d.csv") if _REC3D_RE.match(p.name)})


def request_signature(options: dict[str, Any]) -> dict[str, Any]:
    """What the user asked for; a different request regenerates the ``_lab`` files."""
    signature: dict[str, Any] = {}
    for key in ("calib_dir", "dlt2d", "ref2d", "calib_pixels"):
        value = options.get(key)
        if not value:
            continue
        path = Path(value).expanduser().resolve()
        files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
        digest = hashlib.sha1(usedforsecurity=False)
        for item in files:
            if item.is_file():
                digest.update(item.name.encode())
                digest.update(item.read_bytes())
        signature[key] = digest.hexdigest()[:12]
    if options.get("subject_height_m"):
        signature["subject_height_m"] = float(options["subject_height_m"])
    return signature


def wants_calibration(options: dict[str, Any]) -> bool:
    return bool(options.get("calib_dir") or options.get("dlt2d") or options.get("ref2d"))


def _info_path(run_dir: Path, stem: str) -> Path:
    return Path(run_dir) / f"{stem}{INFO_SUFFIX}"


def is_up_to_date(run_dir: Path, options: dict[str, Any]) -> bool:
    """True when the ``_lab`` files exist and nothing new was asked for.

    A run without calibration never replaces files that are already there, so
    reprocessing without ``--dlt2d`` does not downgrade a calibrated result.
    """
    files = _rec3d_files(run_dir)
    if not files:
        return True
    try:
        info = json.loads(_info_path(run_dir, files[0][0]).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if any(not _lab_csv(path).is_file() for _stem, _pid, path in files):
        return False
    return not wants_calibration(options) or info.get("request") == request_signature(options)


def current_mode(run_dir: Path) -> str | None:
    """``calibrated`` / ``approximate`` of the ``_lab`` files already in a run folder."""
    files = _rec3d_files(run_dir)
    if not files:
        return None
    try:
        return json.loads(_info_path(run_dir, files[0][0]).read_text(encoding="utf-8"))["mode"]
    except (OSError, json.JSONDecodeError, KeyError):
        return None


def _lab_csv(rec3d: Path) -> Path:
    return rec3d.with_name(rec3d.stem + "_lab.csv")


def _read_xyz(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = pd.read_csv(path)
    values = data.to_numpy(dtype=np.float64)
    return values[:, 0].astype(int), values[:, 1:].reshape(len(values), -1, 3)


def _write_lab(rec3d: Path, frames: np.ndarray, xyz: np.ndarray, fps: float) -> list[Path]:
    """``_lab.csv``, ``_lab.3d`` and ``_lab_m.c3d`` (metres, empty stays missing)."""
    try:
        from .readcsv_export import auto_create_c3d_from_csv
    except ImportError:
        from readcsv_export import auto_create_c3d_from_csv  # ty: ignore[unresolved-import]

    columns = [f"p{i}_{axis}" for i in range(xyz.shape[1]) for axis in "xyz"]
    table = pd.DataFrame(xyz.reshape(len(xyz), -1), columns=columns)  # ty: ignore[invalid-argument-type]
    table.insert(0, "frame", frames)
    csv_path = _lab_csv(rec3d)
    table.to_csv(csv_path, index=False, float_format="%.6f")
    d3_path = csv_path.with_suffix(".3d")
    table.to_csv(d3_path, index=False, float_format="%.6f")
    c3d_path = csv_path.with_name(csv_path.stem + "_m.c3d")
    upper = table.rename(columns={c: c[:-1] + c[-1].upper() for c in columns})
    auto_create_c3d_from_csv(upper, str(c3d_path), point_rate=fps, conversion_factor=1)
    return [csv_path, d3_path, c3d_path]


def _approximate(
    files: Sequence[tuple[str, int, Path]], fps: float
) -> tuple[dict[str, Any], list[Path]]:
    """One rotation and one translation for every person, so distances between them stay."""
    loaded = [(path, *_read_xyz(path)) for _stem, _pid, path in files]
    rotated = [(path, frames, camera_to_lab(xyz)) for path, frames, xyz in loaded]
    points = np.concatenate([xyz.reshape(-1, 3) for _p, _f, xyz in rotated])
    valid = points[np.isfinite(points).all(axis=1)]
    if not len(valid):
        raise ValueError("no finite 3D points to convert")
    lowest = []
    for _path, _frames, xyz in rotated:
        rows = xyz[np.isfinite(xyz[..., 2]).any(axis=1), :, 2]
        if len(rows):
            lowest.extend(np.nanmin(rows, axis=1))
    origin = np.array(
        [valid[:, 0].mean(), valid[:, 1].mean(), np.percentile(lowest, FLOOR_PERCENTILE)]
    )
    written = []
    for path, frames, xyz in rotated:
        written += _write_lab(path, frames, xyz - origin, fps)
    info = {
        "mode": "approximate",
        "axes": "right-handed: X right, Y forward (away from the camera), Z up; metres",
        "matrix_camera_to_lab": CAMERA_TO_LAB.tolist(),
        "origin_in_rotated_camera_m": origin.tolist(),
        "floor": f"percentile {FLOOR_PERCENTILE:g} of the lowest point of each frame",
        "warnings": [
            "No floor calibration: camera tilt is NOT corrected and depth depends on the "
            "assumed focal length. Do not use absolute positions or distances."
        ],
    }
    return info, written


def _head_above_feet(run_dir: Path, stem: str, person_id: int, xyz: np.ndarray) -> bool:
    named = run_dir / f"{stem}_id_{person_id:02d}_mhr70_3d.csv"
    head, feet = [0], list(range(15, 21))  # MHR70 nose, toes and heels
    if named.is_file():
        columns = list(pd.read_csv(named, nrows=0).columns)[1::3]
        names = [c.rsplit("_", 1)[0] for c in columns]
        head = [i for i, n in enumerate(names) if n == "nose"] or head
        feet = [i for i, n in enumerate(names) if "ankle" in n or "heel" in n] or feet
    return bool(np.nanmedian(xyz[:, head, 2]) > np.nanmedian(xyz[:, feet, 2]))


def _calibrated(
    run_dir: Path,
    files: Sequence[tuple[str, int, Path]],
    fps: float,
    image_size: tuple[int, int] | None,
    options: dict[str, Any],
) -> tuple[dict[str, Any], list[Path]]:
    try:
        from . import sam3dinov3_calib as calib_module
    except ImportError:
        import sam3dinov3_calib as calib_module  # ty: ignore[unresolved-import]

    calib = calib_module.find_calib_inputs(
        run_dir,
        run_dir.parent,
        options.get("calib_dir"),
        dlt2d=options.get("dlt2d"),
        ref2d=options.get("ref2d"),
        pixels=options.get("calib_pixels"),
    )
    if options.get("dlt2d") or options.get("ref2d"):
        # An explicit floor calibration wins over any 3D file found by discovery.
        calib.dlt3d = calib.ref3d = None
    if not calib.usable:
        raise ValueError(f"no usable calibration ({'; '.join(calib.notes) or 'nothing found'})")

    written: list[Path] = []
    details: dict[str, Any] = {}
    placed: list[tuple[Path, np.ndarray, np.ndarray]] = []
    with tempfile.TemporaryDirectory(prefix="vaila_lab_") as scratch:
        for stem, person_id, path in files:
            summary = calib_module.calibrate_selected_id(
                run_dir,
                person_id,
                calib,
                stem=stem,
                fps=fps,
                export_mesh="none",
                output_dir=Path(scratch) / f"id_{person_id:02d}",
                gui=False,
                make_blend=False,
                subject_height_m=options.get("subject_height_m"),
                image_size=image_size,
            )
            if not summary:
                raise ValueError(f"calibration produced nothing for ID {person_id}")
            world = Path(summary["calibrated_dir"]) / f"{summary['file_base']}.csv"
            frames, xyz = _read_xyz(world)
            if not _head_above_feet(run_dir, stem, person_id, xyz):
                raise ValueError(
                    "the calibrated body is upside down: check the .ref2d axes (they must be "
                    "right-handed seen from above, X then Y counter-clockwise)"
                )
            placed.append((path, frames, xyz))
            details[str(person_id)] = {
                key: summary.get(key) for key in ("mode", "ref", "stats", "mono_scale")
            }
            # The coefficients may have been built in the scratch folder: keep the numbers.
            coefficients = Path(str(summary.get("calibration_file")))
            if coefficients.suffix.lower() in (".dlt2d", ".dlt3d") and coefficients.is_file():
                rows = pd.read_csv(coefficients)
                details[str(person_id)]["coefficients_first_row"] = rows.iloc[0].tolist()
        for path, frames, xyz in placed:  # only once every person passed
            written += _write_lab(path, frames, xyz, fps)
    info = {
        "mode": "calibrated",
        "axes": f"axes and origin of the calibration control points ({calib.kind}), Z up; metres",
        "people": details,
        "warnings": []
        if options.get("subject_height_m")
        else ["Body size comes from the network; give --subject-height-m to fix it."],
    }
    return info, written


def write_lab_outputs(run_dir: Path, **options: Any) -> dict[str, Any] | None:
    """Write the ``_lab`` files of one run folder. Returns the info dict, or None if no 3D.

    Options: ``calib_dir``, ``dlt2d``, ``ref2d``, ``calib_pixels``, ``subject_height_m``.
    A calibration that fails falls back to the approximate frame and says why.
    """
    run_dir = Path(run_dir).expanduser().resolve()
    files = _rec3d_files(run_dir)
    if not files:
        return None
    fps, image_size = 30.0, None
    try:
        summary = json.loads((run_dir / "sam3dinov3_summary.json").read_text(encoding="utf-8"))
        fps = float(summary.get("fps") or fps)
        image_size = (int(summary["width"]), int(summary["height"]))
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        _log(f"WARNING: no summary in {run_dir}; assuming {fps:g} fps")

    failure = None
    info: dict[str, Any] | None = None
    written: list[Path] = []
    if wants_calibration(options):
        try:
            info, written = _calibrated(run_dir, files, fps, image_size, options)
        except Exception as exc:  # the run itself must not be lost
            failure = f"calibration failed: {exc}"
            _log(f"WARNING: {failure}")
    if info is None:
        info, written = _approximate(files, fps)
        if failure:
            info["warnings"].insert(0, failure)
    stem = files[0][0]
    info.update(
        {
            "fps": fps,
            "files": [p.name for p in written],
            # A failed calibration is retried next time.
            "request": None if failure else request_signature(options),
        }
    )
    _info_path(run_dir, stem).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    _log(f"{info['mode']} lab-frame 3D -> {run_dir}")
    for warning in info["warnings"]:
        _log(f"note: {warning}")
    return info


def add_lab_arguments(parser: argparse.ArgumentParser) -> None:
    """Calibration options shared with ``sam3dinov3.py``."""
    parser.add_argument("--calib-dir", type=Path, help="Folder with the floor calibration")
    parser.add_argument("--dlt2d", type=Path, help="Floor DLT2D coefficients")
    parser.add_argument("--ref2d", type=Path, help="Floor control points in metres")
    parser.add_argument("--calib-pixels", type=Path, help="Clicked pixels of the .ref2d points")
    parser.add_argument("--subject-height-m", type=float, help="Athlete height, fixes the scale")


def lab_options(args: argparse.Namespace) -> dict[str, Any]:
    names = ("calib_dir", "dlt2d", "ref2d", "calib_pixels", "subject_height_m")
    return {name: getattr(args, name, None) for name in names}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Metric, Z-up copy of the SAM3+DINOv3 3D of finished runs"
    )
    parser.add_argument(
        "--run-dir", type=Path, required=True, help="One video's run folder, or a parent of them"
    )
    add_lab_arguments(parser)
    args = parser.parse_args(argv)
    runs = find_run_dirs(args.run_dir.expanduser())
    if not runs:
        parser.error(f"no *_id_NN_mhr70_rec3d.csv under {args.run_dir}")
    for run in runs:
        write_lab_outputs(run, **lab_options(args))


if __name__ == "__main__":
    main()
