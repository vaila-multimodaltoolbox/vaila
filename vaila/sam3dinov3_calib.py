"""
Project: vailá
Script: sam3dinov3_calib.py
Authors: Paulo Santiago, Sergio Barroso, Felipe Dias, Lennin Abrão
Email: paulosantiago@usp.br
GitHub: https://github.com/vaila-multimodaltoolbox/vaila
Creation Date: 17 December 2026
Update Date: 23 December 2026
Version: 0.4.19

Description:
    Calibration helper for ``sam3dinov3_visualize.py``. Finds a ``calib/`` folder
    (or takes one from the user), builds a ``.dlt3d`` from a ``.ref3d`` plus the
    clicked pixel measures (1 row = fixed camera; N rows = moving camera, one DLT
    per frame), or accepts a ready ``.dlt3d`` (1 or N rows, e.g. freekiki /
    fifa_to_dlt), and runs ``monocular_dlt_align.align_monocular_to_world`` so the
    selected ID's monocular reconstruction is saved already placed in the metric
    lab frame (CSV/.3d/C3D/BVH/OBJ/Blender).

    Nothing here re-implements the DLT maths: it reuses ``dlt3d.process_files`` and
    ``monocular_dlt_align``.
"""

from __future__ import annotations

import contextlib
import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from . import dlt2d as _dlt2d
    from . import dlt3d as _dlt3d
    from . import monocular_dlt_align as _mda
except ImportError:
    import dlt2d as _dlt2d  # ty: ignore[unresolved-import]
    import dlt3d as _dlt3d  # ty: ignore[unresolved-import]
    import monocular_dlt_align as _mda  # ty: ignore[unresolved-import]

CALIB_DIR_NAME = "calib"
_BODY_MARKERS_RE = re.compile(r"_id_\d+_.*markers|mhr70|keypoints|targets_pixel", re.IGNORECASE)


@dataclass
class CalibInputs:
    """What was found.

    DLT3D family (``kind == "dlt3d"``): a ready ``.dlt3d``, or ``ref3d`` + ``pixels``.
    Planar family (``kind == "planar"``): a ready ``.dlt2d``, ``ref2d`` + ``pixels``
    (floor-plane measures), or a Planar Geo ``homographies.npz``.
    """

    dlt3d: Path | None = None
    ref3d: Path | None = None
    dlt2d: Path | None = None
    ref2d: Path | None = None
    homographies: Path | None = None
    pixels: Path | None = None
    source_dir: Path | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def kind(self) -> str | None:
        if self.dlt3d is not None or (self.ref3d is not None and self.pixels is not None):
            return "dlt3d"
        if (
            self.dlt2d is not None
            or self.homographies is not None
            or (self.ref2d is not None and self.pixels is not None)
        ):
            return "planar"
        return None

    @property
    def usable(self) -> bool:
        return self.kind is not None


def _point_set(columns) -> set[int]:
    return {int(m.group(1)) for c in columns if (m := re.fullmatch(r"p(\d+)_x", str(c)))}


def _ref_points(path: Path) -> set[int]:
    """Point numbers of a .ref3d (via dlt3d's normaliser) or .ref2d (plain columns)."""
    if path.suffix.lower() == ".ref2d":
        try:
            return _point_set(pd.read_csv(path, nrows=0).columns)
        except (OSError, ValueError, pd.errors.ParserError):
            return set()
    df = _dlt3d.read_ref3d_file(str(path))
    return _point_set(df.columns) if df is not None else set()


def _is_calibration_pixels(path: Path, ref_points: set[int], min_points: int = 6) -> bool:
    """A pixel file matches a ref file if it clicks (a subset of) the ref points only.

    The body-marker CSV (70 MHR points) shares point names with the ref file, so name
    patterns and the 'no extra points' rule both guard against picking it.
    """
    if _BODY_MARKERS_RE.search(path.name):
        return False
    try:
        cols = list(pd.read_csv(path, nrows=0).columns)
    except (OSError, ValueError, pd.errors.ParserError):
        return False
    pts = _point_set(cols)
    return len(pts & ref_points) >= min_points and pts <= ref_points


def _pick_one(found: list[Path], label: str, d: Path, notes: list[str]) -> Path | None:
    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        notes.append(f"{len(found)} {label} files in {d}; pass the path explicitly")
    return None


def _find_pixels(ref: Path, dirs: list[Path], min_points: int, notes: list[str]) -> Path | None:
    ref_points = _ref_points(ref)
    for d in dirs:
        matches = [
            p
            for p in sorted(Path(d).glob("*.csv"))
            if _is_calibration_pixels(p, ref_points, min_points)
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            notes.append(f"{len(matches)} pixel CSVs match {ref.name} in {d}; use --calib-pixels")
    return None


def find_calib_inputs(
    id_dir: Path | None,
    run_dir: Path | None = None,
    calib_dir: Path | str | None = None,
    *,
    dlt3d: Path | str | None = None,
    ref3d: Path | str | None = None,
    pixels: Path | str | None = None,
    dlt2d: Path | str | None = None,
    ref2d: Path | str | None = None,
    homographies: Path | str | None = None,
) -> CalibInputs:
    """Locate calibration inputs. Explicit paths win over discovery in ``calib/``.

    Priority: ``.dlt3d`` > ``.ref3d`` (+pixels) > ``.dlt2d`` > ``.ref2d`` (+pixels) >
    ``homographies.npz``. The lower-priority files are still used when the higher ones
    cannot be completed (e.g. a ``.ref3d`` without matching pixel measures).
    """
    out = CalibInputs()
    for attr, value in (
        ("dlt3d", dlt3d),
        ("ref3d", ref3d),
        ("pixels", pixels),
        ("dlt2d", dlt2d),
        ("ref2d", ref2d),
        ("homographies", homographies),
    ):
        if value:
            setattr(out, attr, Path(value).expanduser().resolve())

    dirs: list[Path] = []
    if calib_dir:
        base = Path(calib_dir).expanduser().resolve()
        dirs.append(base)
        dirs.append(base / CALIB_DIR_NAME)
    else:
        roots = [d for d in (id_dir, run_dir) if d]
        roots += [d.parent for d in list(roots)]
        for root in roots:
            cand = Path(root) / CALIB_DIR_NAME
            if cand.is_dir():
                dirs.append(cand)
        # The ID folder itself may hold *_markers_1_line.csv next to calib/.
        if id_dir:
            dirs.append(Path(id_dir))
    seen: list[Path] = []
    for d in dirs:
        d = d.resolve()
        if d in seen or not d.is_dir():
            continue
        seen.append(d)
        for attr, pattern in (
            ("dlt3d", "*.dlt3d"),
            ("ref3d", "*.ref3d"),
            ("dlt2d", "*.dlt2d"),
            ("ref2d", "*.ref2d"),
            ("homographies", "*homographies*.npz"),
        ):
            if getattr(out, attr) is None:
                picked = _pick_one(sorted(d.glob(pattern)), pattern, d, out.notes)
                if picked is not None:
                    setattr(out, attr, picked)
                    if out.source_dir is None:
                        out.source_dir = d
    pixel_dirs = [*seen, *(Path(x) for x in (id_dir, run_dir) if x)]
    if out.dlt3d is None and out.pixels is None:
        for ref, minimum in ((out.ref3d, 6), (out.ref2d, 4)):
            if ref is not None:
                found = _find_pixels(ref, pixel_dirs, minimum, out.notes)
                if found is not None:
                    out.pixels = found
                    break
    if out.dlt3d is None and out.ref3d is not None and out.pixels is None:
        out.notes.append("ref3d found but no pixel measures of its points (e.g. *_1_line.csv)")
    if out.ref2d is not None and out.pixels is None and out.dlt2d is None:
        out.notes.append("ref2d found but no pixel measures of its points (e.g. *_1_line.csv)")
    return out


def build_dlt3d(ref3d: Path, pixels: Path, out_path: Path) -> tuple[Path, int]:
    """Solve the DLT3D(s) from ref3d + pixels and write them. Returns (path, n_rows)."""
    params = _dlt3d.process_files(str(pixels), str(ref3d))
    if not params:
        raise ValueError(
            f"Could not build a DLT3D from {Path(pixels).name} and {Path(ref3d).name} "
            "(need >= 6 non-coplanar common points)."
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _dlt3d.save_dlt_parameters(str(out_path), params, show_gui=False)
    return out_path, len(params)


def build_dlt2d(ref2d: Path, pixels: Path, out_path: Path) -> tuple[Path, int]:
    """Solve the floor DLT2D(s) from ref2d + pixels and write them. Returns (path, n_rows)."""
    params = [
        (f, p)
        for f, p in _dlt2d.process_files(str(pixels), str(ref2d))
        if all(pd.notna(v) for v in p)
    ]
    if not params:
        raise ValueError(
            f"Could not build a DLT2D from {Path(pixels).name} and {Path(ref2d).name} "
            "(need >= 4 common floor points)."
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _dlt2d.save_dlt_parameters(str(out_path), params, show_gui=False)
    return out_path, len(params)


def describe(calib: CalibInputs) -> str:
    def rows_of(path: Path) -> int:
        return len(pd.read_csv(path))

    try:
        if calib.dlt3d is not None:
            rows = rows_of(calib.dlt3d)
            return (
                f"DLT3D: ready .dlt3d ({rows} row(s), {'moving' if rows > 1 else 'fixed'} camera)"
            )
        if calib.ref3d is not None and calib.pixels is not None:
            rows = rows_of(calib.pixels)
            return (
                f"DLT3D: ref3d + pixels ({rows} pixel row(s), "
                f"{'moving' if rows > 1 else 'fixed'} camera)"
            )
        if calib.dlt2d is not None:
            return f"planar: ready .dlt2d ({rows_of(calib.dlt2d)} row(s))"
        if calib.ref2d is not None and calib.pixels is not None:
            return f"planar: ref2d + floor pixels ({rows_of(calib.pixels)} pixel row(s))"
        if calib.homographies is not None:
            return f"planar: {calib.homographies.name}"
    except (OSError, ValueError, pd.errors.ParserError):
        return f"{calib.kind or 'unreadable'} calibration (could not read the files)"
    return "no calibration found" + (f" ({'; '.join(calib.notes)})" if calib.notes else "")


def export_blend(calibrated_dir: Path, file_base: str, *, timeout: int = 900) -> Path | None:
    """Run the Blender companion script headless and save ``<file_base>.blend``.

    Saved twice so Blender keeps the previous save as ``<file_base>.blend1`` (the pair
    the user expects next to the reconstruction). Returns None when Blender or the
    script is missing, or Blender fails -- the other outputs are unaffected.
    """
    calibrated_dir = Path(calibrated_dir)
    script = calibrated_dir / f"{file_base}_blender_skeleton_viz.py"
    if not script.is_file():
        return None
    try:
        from .blender_viz import find_blender_executable
    except ImportError:
        from blender_viz import find_blender_executable  # ty: ignore[unresolved-import]
    exe = find_blender_executable(gui=False)
    if not exe:
        print("Blender not found (set VAILA_BLENDER); .blend not created.")
        return None
    blend = calibrated_dir / f"{file_base}.blend"
    clear = (
        "import bpy; [bpy.data.objects.remove(o, do_unlink=True) for o in list(bpy.data.objects)]"
    )
    save = f"import bpy; bpy.ops.wm.save_as_mainfile(filepath={str(blend)!r})"
    cmd = [str(exe), "-b", "--factory-startup", "--python-expr", clear, "--python", str(script)]
    try:
        for _ in range(2):  # the 2nd save leaves the 1st as <name>.blend1
            if _ == 0:
                subprocess.run([*cmd, "--python-expr", save], check=True, timeout=timeout)
            else:
                subprocess.run(
                    [str(exe), "-b", str(blend), "--python-expr", save],
                    check=True,
                    timeout=timeout,
                )
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"Blender .blend export failed: {exc}")
        return None
    return blend if blend.is_file() else None


def focal_mismatch_note(camera_csv: Path, dlt_path: Path, person_id: int) -> str | None:
    """Warn when SAM 3D Body ran with a focal very different from the calibrated camera.

    The DLT placement hides most of it, but the network's body size and depth were
    inferred under the wrong field of view (Andreas set: DLT focal ~870 px vs the 2203 px
    default). Returns the message (with the ``--focal-px`` to re-run with) or None.
    """
    try:
        df = pd.read_csv(camera_csv)
        used = float(df.loc[df["person_id"] == person_id, "focal_length_px"].median())
        _, coeffs = _mda.load_dlt3d_file(dlt_path)
        dlt_focal = _mda.decompose_dlt3d(coeffs[0]).focal_px
    except (OSError, ValueError, KeyError, np.linalg.LinAlgError):
        return None
    if not (np.isfinite(used) and used > 0 and np.isfinite(dlt_focal) and dlt_focal > 0):
        return None
    ratio = used / dlt_focal
    if 0.75 <= ratio <= 1.33:
        return None
    return (
        f"SAM 3D Body used focal {used:.0f} px but the calibrated camera is ~{dlt_focal:.0f} px "
        f"(x{ratio:.2f}). Its depth/body size were inferred under the wrong field of view; "
        f"re-run sam3dinov3 with --focal-from-dlt3d {Path(dlt_path).name} "
        f"(or --focal-px {dlt_focal:.0f}) for a better monocular."
    )


def calibrate_selected_id(
    id_dir: Path,
    person_id: int,
    calib: CalibInputs,
    *,
    stem: str,
    fps: float = 30.0,
    smooth_hz: float = _mda.DEFAULT_SMOOTH_HZ,
    export_mesh: str = "obj",
    output_dir: Path | None = None,
    gui: bool = False,
    make_blend: bool = True,
    subject_height_m: float | None = None,
    image_size: tuple[int, int] | None = None,
    mono_scale: float | None = None,
) -> dict[str, Any] | None:
    """Place one ID's monocular 3D in the calibrated lab/floor frame.

    DLT3D family -> ``monocular_dlt_align``; planar family (ref2d/dlt2d/homographies)
    -> ``monocular_planar_align`` (``subject_height_m`` sets its scale; None keeps the
    network's native scale). In DLT3D mode ``mono_scale`` (or, if absent,
    ``subject_height_m``) sets the body-size factor of the monocular shape. Returns a summary dict or None.
    """
    id_dir = Path(id_dir)
    tag = f"{person_id:02d}"
    mono3d = id_dir / f"{stem}_id_{tag}_mhr70_rec3d.csv"
    if not mono3d.is_file():
        mono3d = id_dir / f"{stem}_id_{tag}_mhr70_3d.csv"
    pixels_body = id_dir / f"{stem}_id_{tag}_markers.csv"
    if not pixels_body.is_file() and calib.source_dir is not None:
        alt = Path(calib.source_dir) / pixels_body.name
        if alt.is_file():
            pixels_body = alt
    if not mono3d.is_file():
        print(f"Calibration skipped: no *_id_{tag}_mhr70_rec3d.csv in {id_dir}")
        return None
    if not pixels_body.is_file():
        print(f"Calibration skipped: no {pixels_body.name} (2D pixels of the body markers)")
        return None
    out_root = Path(output_dir) if output_dir else id_dir / "calibrated"
    out_root.mkdir(parents=True, exist_ok=True)

    kind = calib.kind
    built = False
    ref2d_for_check = calib.ref2d
    if kind == "dlt3d":
        if calib.dlt3d is not None:
            calib_path = calib.dlt3d
        else:
            assert calib.ref3d is not None and calib.pixels is not None
            calib_path, _ = build_dlt3d(calib.ref3d, calib.pixels, out_root / f"{stem}.dlt3d")
            built = True
        note = focal_mismatch_note(id_dir / f"{stem}_sam3dinov3_camera.csv", calib_path, person_id)
        if note:
            print(f"[yellow]Calibration warning: {note}[/yellow]")
        result = _mda.align_monocular_to_world(
            mono3d,
            calib_path,
            out_root,
            pixels_path=pixels_body,
            ref3d_path=calib.ref3d,
            point_rate=fps,
            smooth_hz=smooth_hz,
            mesh_source_dir=id_dir,
            export_mesh=export_mesh,
            gui=gui,
            mono_scale=mono_scale,
            subject_height_m=subject_height_m,
        )
    elif kind == "planar":
        try:
            from . import monocular_planar_align as _mpa
        except ImportError:
            import monocular_planar_align as _mpa  # ty: ignore[unresolved-import]
        if calib.dlt2d is not None:
            calib_path = calib.dlt2d
        elif calib.ref2d is not None and calib.pixels is not None:
            calib_path, _ = build_dlt2d(calib.ref2d, calib.pixels, out_root / f"{stem}.dlt2d")
            built = True
            # planar_align cross-checks <ref2d stem>.csv (the clicked pixels) against H.
            ref2d_local = out_root / f"{stem}.ref2d"
            ref2d_local.write_bytes(calib.ref2d.read_bytes())
            (out_root / f"{stem}.csv").write_bytes(calib.pixels.read_bytes())
            ref2d_for_check = ref2d_local
        else:
            assert calib.homographies is not None
            calib_path = calib.homographies
        camera_csv = id_dir / f"{stem}_sam3dinov3_camera.csv"
        extra: dict[str, Any] = {}
        if subject_height_m:
            extra["expected_height_m"] = float(subject_height_m)
        elif calib_path.suffix.lower() == ".dlt2d":
            extra["expected_height_m"] = None  # native mono scale (s = 1.0)
        result = _mpa.align_monocular_to_planar_world(
            mono3d,
            calib_path,
            out_root,
            pixels_path=pixels_body,
            point_rate=fps,
            smooth_hz=smooth_hz,
            mesh_source_dir=id_dir,
            export_mesh=export_mesh,
            gui=gui,
            ground_options={
                "ref2d_path": ref2d_for_check,
                "camera_csv": camera_csv if camera_csv.is_file() else None,
                "image_size": image_size,
            },
            **extra,
        )
    else:
        print(f"Calibration skipped: {describe(calib)}")
        return None

    if not result:
        return None
    new_dir, file_base = Path(result[0]), result[1]
    if built:
        with contextlib.suppress(OSError):
            (new_dir / calib_path.name).write_bytes(calib_path.read_bytes())
    blend = export_blend(new_dir, file_base) if make_blend else None
    summary: dict[str, Any] = {
        "mode": kind,
        "blend": str(blend) if blend else None,
        "calibrated_dir": str(new_dir),
        "file_base": file_base,
        "calibration_file": str(calib_path),
        "calibration_built_here": built,
        "ref": str(calib.ref3d or calib.ref2d or "") or None,
        "pixels": str(calib.pixels) if calib.pixels else None,
    }
    report = new_dir / "calibration_report.json"
    if report.is_file():
        try:
            data = json.loads(report.read_text(encoding="utf-8"))
            summary["stats"] = data.get("stats", {})
            summary["camera_mode"] = data.get("validation", {}).get("camera_mode")
            summary["mono_scale"] = data.get("validation", {}).get("mono_scale")
        except (OSError, ValueError):
            pass
    return summary
