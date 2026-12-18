"""
Project: vailá Multimodal Toolbox
Script: mono_vs_rec3d_benchmark.py

Author: Paulo Roberto Pereira Santiago
Update Date: 17 December 2026
Version: 0.4.19

Description:
    Benchmark the monocular (SAM 3D Body -> DLT world) reconstruction of each camera
    against a traditional multi-camera REC3D of the SAME 2D keypoints, for a movement
    recorded by several calibrated cameras.

    * Reference: every marker is triangulated from all cameras that see it
      (``rec3d.rec3d_available_views``); the per-camera reprojection RMS and the number
      of views tell how trustworthy the reference is.
    * Monocular: each camera's own *_mhr70_rec3d.csv is aligned to the lab frame with
      ``monocular_dlt_align.align_monocular_to_world`` (its own .dlt3d).
    * Metrics: the monocular-minus-reference error is split along the camera's optical
      axis (horizontal), laterally (horizontal, perpendicular) and vertically (Z), as a
      bias (mean), a total RMS and a high-frequency RMS (error minus its 3 Hz low-pass,
      i.e. the flicker), for near/far thirds of the bbox height, and the acceleration
      RMS of both reconstructions.

Usage (CLI):
    uv run --no-sync python -m vaila.mono_vs_rec3d_benchmark \
        --camera c1.dlt3d c1_dir c1_stem 3 \
        --camera c2.dlt3d c2_dir c2_stem 8 \
        --camera c3.dlt3d c3_dir c3_stem 2 -o out_dir [--fps 29.97]

    ``--camera DLT3D RUN_DIR STEM PERSON_ID``: RUN_DIR holds ``<STEM>_id_NN_markers.csv``,
    ``<STEM>_id_NN_mhr70_rec3d.csv`` and ``<STEM>_sam3dinov3_camera.csv``.

License: AGPLv3
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

try:
    from . import monocular_dlt_align as _mda
    from .rec3d import rec3d_available_views
except ImportError:
    import monocular_dlt_align as _mda  # ty: ignore[unresolved-import]
    from rec3d import rec3d_available_views  # ty: ignore[unresolved-import]

LOWPASS_HZ = 3.0


@dataclass
class CameraRun:
    """One camera of the multi-camera set."""

    name: str
    dlt3d: Path
    run_dir: Path
    stem: str
    person_id: int
    # Filled by :func:`load_camera`.
    frames: np.ndarray | None = None
    uv: np.ndarray | None = None  # (F, N, 2)
    L: np.ndarray | None = None  # (11,)
    bbox_h: np.ndarray | None = None  # (F,) pixels
    depth: np.ndarray | None = None  # (F,) metres


def load_camera(cam: CameraRun) -> CameraRun:
    tag = f"{cam.person_id:02d}"
    frames, uv = _mda.load_wide_positional(cam.run_dir / f"{cam.stem}_id_{tag}_markers.csv", 2)
    cam.frames, cam.uv = frames.astype(int), uv
    _, coeffs = _mda.load_dlt3d_file(cam.dlt3d)
    cam.L = np.asarray(coeffs[0], dtype=float)
    cam_csv = cam.run_dir / f"{cam.stem}_sam3dinov3_camera.csv"
    if cam_csv.is_file():
        df = pd.read_csv(cam_csv)
        df = df[df["person_id"] == cam.person_id].set_index("frame")
        h = (df["bbox_y2_px"] - df["bbox_y1_px"]).reindex(cam.frames)
        cam.bbox_h = h.to_numpy(dtype=float)
        cam.depth = df["cam_t_z_m"].reindex(cam.frames).to_numpy(dtype=float)
    return cam


def triangulate_reference(cams: list[CameraRun]) -> dict:
    """Multi-camera REC3D of every marker; frames present in every camera's pixel file."""
    common = sorted(set.intersection(*[set(map(int, c.frames)) for c in cams]))  # type: ignore[arg-type]
    idx = [{int(f): i for i, f in enumerate(c.frames)} for c in cams]  # type: ignore[arg-type]
    n_markers = min(c.uv.shape[1] for c in cams)  # type: ignore[union-attr]
    ref = np.full((len(common), n_markers, 3), np.nan)
    nviews = np.zeros((len(common), n_markers), dtype=int)
    for r, f in enumerate(common):
        for m in range(n_markers):
            xyz, n = rec3d_available_views(
                [c.L for c in cams],
                [c.uv[idx[k][f], m] for k, c in enumerate(cams)],  # type: ignore[index]
            )
            ref[r, m] = xyz
            nviews[r, m] = n
    # reprojection RMS per camera (px) of the triangulated points
    reproj = {}
    for k, c in enumerate(cams):
        P = _mda.dlt_projection_matrix(c.L)  # type: ignore[arg-type]
        rows = [idx[k][f] for f in common]
        obs = c.uv[rows, :n_markers]  # type: ignore[index]
        h = np.concatenate([ref, np.ones((*ref.shape[:2], 1))], axis=-1)
        proj = h @ P.T
        uv = proj[..., :2] / proj[..., 2:3]
        err = np.linalg.norm(uv - obs, axis=-1)
        reproj[c.name] = {
            "rms_px": float(np.sqrt(np.nanmean(err**2))),
            "median_px": float(np.nanmedian(err)),
            "p95_px": float(np.nanpercentile(err, 95)),
        }
    return {"frames": np.asarray(common), "xyz": ref, "n_views": nviews, "reproj": reproj}


def align_camera(
    cam: CameraRun, out_dir: Path, fps: float, smooth_hz: float, shape_scale: float = 1.0, **extra
):
    """Run the production monocular DLT alignment for one camera; return (frames, xyz)."""
    tag = f"{cam.person_id:02d}"
    mono = cam.run_dir / f"{cam.stem}_id_{tag}_mhr70_rec3d.csv"
    if not mono.is_file():
        mono = cam.run_dir / f"{cam.stem}_id_{tag}_mhr70_3d.csv"
    pixels = cam.run_dir / f"{cam.stem}_id_{tag}_markers.csv"
    if shape_scale != 1.0:
        extra = {**extra, "mono_scale": float(shape_scale)}
    with contextlib.redirect_stdout(io.StringIO()):
        res = _mda.align_monocular_to_world(
            mono,
            cam.dlt3d,
            out_dir / cam.name,
            pixels_path=pixels,
            point_rate=fps,
            smooth_hz=smooth_hz,
            export_mesh="none",
            gui=False,
            **extra,
        )
    if res is None:
        raise RuntimeError(f"alignment failed for {cam.name}")
    out, base = res
    return _mda.load_wide_positional(Path(out) / f"{base}.csv", 3)


def _lowpass(x: np.ndarray, fs: float, fc: float = LOWPASS_HZ) -> np.ndarray:
    if x.shape[0] < 15:
        return x
    b, a = butter(2, fc / (fs / 2.0), btype="low")
    return filtfilt(b, a, x, axis=0)


def _rms(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x**2))) if x.size else float("nan")


def axis_frame(cam: CameraRun, ref_xyz: np.ndarray) -> np.ndarray:
    """Unit vectors (optical-horizontal, lateral, vertical) for this camera, shape (3, 3)."""
    C = _mda.decompose_dlt3d(cam.L).C  # type: ignore[arg-type]
    centre = np.nanmean(ref_xyz.reshape(-1, 3), axis=0)
    u = centre - C
    u[2] = 0.0
    u /= np.linalg.norm(u)
    lat = np.array([-u[1], u[0], 0.0])
    return np.stack([u, lat, np.array([0.0, 0.0, 1.0])])


def compare(cam: CameraRun, frames, xyz, ref: dict, fps: float) -> dict:
    """Error / flicker statistics of one aligned monocular vs the reference."""
    common = [f for f in ref["frames"] if f in set(map(int, frames))]
    ri = {int(f): i for i, f in enumerate(ref["frames"])}
    mi = {int(f): i for i, f in enumerate(frames)}
    n = min(ref["xyz"].shape[1], xyz.shape[1])
    R = ref["xyz"][[ri[f] for f in common], :n]
    M = xyz[[mi[f] for f in common], :n]
    good = ref["n_views"][[ri[f] for f in common], :n] >= 3
    R = np.where(good[..., None], R, np.nan)
    E = M - R  # (F, N, 3), metres
    axes = axis_frame(cam, R)
    Ea = E @ axes.T  # (F, N, 3): optical, lateral, vertical
    # high-frequency part: error minus its own low-pass, per marker
    Ef = np.where(np.isfinite(Ea), Ea, 0.0)
    hf = Ef - np.stack([_lowpass(Ef[:, m], fps) for m in range(n)], axis=1)
    hf = np.where(np.isfinite(Ea), hf, np.nan)

    def acc(a):
        d2 = np.diff(a, 2, axis=0) * fps * fps
        return d2

    names = ("optical", "lateral", "vertical")
    out = {
        "n_frames": len(common),
        "bias_m": {k: float(np.nanmean(Ea[..., i])) for i, k in enumerate(names)},
        "rms_m": {k: _rms(Ea[..., i] - np.nanmean(Ea[..., i])) for i, k in enumerate(names)},
        "flicker_rms_m": {k: _rms(hf[..., i]) for i, k in enumerate(names)},
        "accel_rms_mono_m_s2": {k: _rms(acc(M @ axes.T)[..., i]) for i, k in enumerate(names)},
        "accel_rms_ref_m_s2": {
            k: _rms(acc(np.where(np.isfinite(R), R, 0.0) @ axes.T)[..., i])
            for i, k in enumerate(names)
        },
        "rms_3d_m": _rms(np.linalg.norm(E - np.nanmean(E.reshape(-1, 3), axis=0), axis=-1)),
    }
    if cam.bbox_h is not None:
        h = pd.Series(cam.bbox_h, index=cam.frames).reindex(common).to_numpy()
        cut = np.nanpercentile(h, [33, 66])
        out["by_bbox_height"] = {}
        for label, sel in (
            ("far (small bbox)", h <= cut[0]),
            ("mid", (h > cut[0]) & (h <= cut[1])),
            ("near (large bbox)", h > cut[1]),
        ):
            out["by_bbox_height"][label] = {
                "bbox_h_px": [float(np.nanmin(h[sel])), float(np.nanmax(h[sel]))],
                "flicker_rms_m": {k: _rms(hf[sel][..., i]) for i, k in enumerate(names)},
                "rms_m": {
                    k: _rms(Ea[sel][..., i] - np.nanmean(Ea[..., i])) for i, k in enumerate(names)
                },
            }
    return out


def load_reference_csv(path: Path, nviews_path: Path | None = None) -> dict:
    """Use an existing REC3D result (``rec3d_*.csv`` + optional ``*_nviews.csv``) as reference."""
    frames, xyz = _mda.load_wide_positional(path, 3)
    if nviews_path is not None and Path(nviews_path).is_file():
        nv = pd.read_csv(nviews_path).to_numpy(dtype=float)[:, 1:]
        n_views = np.nan_to_num(nv, nan=0).astype(int)[: len(frames), : xyz.shape[1]]
    else:
        n_views = np.where(np.isfinite(xyz[..., 0]), 3, 0)
    return {"frames": frames.astype(int), "xyz": xyz, "n_views": n_views, "reproj": {}}


def run_benchmark(
    cams: list[CameraRun],
    out_dir: Path,
    fps: float,
    smooth_hz: float = _mda.DEFAULT_SMOOTH_HZ,
    shape_scale: float = 1.0,
    reference_csv: Path | None = None,
    **align_extra,
) -> dict:
    cams = [load_camera(c) for c in cams]
    if reference_csv is not None:
        reference_csv = Path(reference_csv)
        ref = load_reference_csv(
            reference_csv, next(reference_csv.parent.glob("*_nviews.csv"), None)
        )
    else:
        ref = triangulate_reference(cams)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "fps": fps,
        "smooth_hz": smooth_hz,
        "reference": {
            "n_frames": int(len(ref["frames"])),
            "mean_views": float(ref["n_views"].mean()),
            "reproj": ref["reproj"],
        },
        "cameras": {},
    }
    for c in cams:
        fr, xyz = align_camera(c, out_dir, fps, smooth_hz, shape_scale, **align_extra)
        report["cameras"][c.name] = compare(c, fr, xyz, ref, fps)
        if c.depth is not None:
            report["cameras"][c.name]["depth_m"] = [
                float(np.nanmin(c.depth)),
                float(np.nanmedian(c.depth)),
                float(np.nanmax(c.depth)),
            ]
    (out_dir / "benchmark_report.json").write_text(json.dumps(report, indent=2))
    np.save(out_dir / "reference_rec3d_xyz.npy", ref["xyz"])
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Monocular vs multi-camera REC3D benchmark")
    p.add_argument(
        "--camera",
        nargs=4,
        action="append",
        metavar=("DLT3D", "RUN_DIR", "STEM", "PERSON_ID"),
        required=True,
    )
    p.add_argument("-o", "--output", type=Path, required=True)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--smooth-hz", type=float, default=_mda.DEFAULT_SMOOTH_HZ)
    p.add_argument(
        "--reference", type=Path, default=None, help="existing rec3d_*.csv to use as reference"
    )
    p.add_argument(
        "--subject-height-m", type=float, default=None, help="derive the body-size factor"
    )
    p.add_argument("--shape-scale", type=float, default=1.0, help="experiment: body-size factor")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cams = [
        CameraRun(f"c{i + 1}", Path(d), Path(r), s, int(pid))
        for i, (d, r, s, pid) in enumerate(args.camera)
    ]
    out = args.output / f"processed_mono_vs_rec3d_{datetime.now():%Y%m%d_%H%M%S}"
    report = run_benchmark(
        cams,
        out,
        args.fps,
        args.smooth_hz,
        args.shape_scale,
        args.reference,
        subject_height_m=args.subject_height_m,
    )
    print(json.dumps(report, indent=2))
    print(f"Report: {out / 'benchmark_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
