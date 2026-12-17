"""
===============================================================================
sync_multirate.py
===============================================================================
Author: Anna Carolina (USP-RP) & vailá team
GitHub: https://github.com/vaila-multimodaltoolbox/vaila
Creation Date: 17 December 2026
Update Date: 17 December 2026
Version: 0.4.19

Description:
Generic synchronization of TWO arbitrary C3D files captured at different sampling
rates (e.g. a markerless monocular reconstruction vs. a Vicon/marker-based
capture). Nothing is hard-coded: labels, rates, units and frame counts are read
from the selected files, and the sync marker of each file is chosen by label or
by numeric index.

Pipeline:
  1. Read both C3D files (labels, X/Y/Z, rate in Hz, frames, duration, units).
  2. Optional zero-phase Butterworth low-pass (default 4th order, 6 Hz, filtfilt),
     NaN-aware (filters each contiguous valid segment).
  3. Temporal model  t_A = offset_s + (1 + drift) * t_B
       - from >= 1 event pair (frame in A, frame in B): offset only with 1 pair,
         offset + linear clock drift (least squares) with >= 2 pairs;
       - or suggested automatically by cross-correlation (scipy.signal.correlate)
         of one marker/axis per file (median/mean removed, both resampled to the
         highest rate, sub-sample parabolic refinement).
  4. Trim (start: A, B, intersection, event 1; end: intersection or frame of A/B)
     and optional resampling of both files to a common rate (cubic spline or
     linear, segment-wise so NaN gaps are never bridged or propagated).
     Both outputs have exactly the same number of frames.
  5. Export <A>_sync.c3d / <B>_sync.c3d, <A>_sync.csv / <B>_sync.csv,
     sync_report.csv and sync_plot.png.

Sign convention:
  offset_s > 0  ->  frame 0 of B happens offset_s seconds AFTER frame 0 of A
  (B's clock mapped onto A's clock). drift is dimensionless (also given in ppm).

Frame numbers typed by the user are 0-based by default (ezc3d / vailá);
use frame_base=1 (GUI: "1-based") for Vicon Nexus-style numbering.
Marker indices are 0-based by default (index 15 -> 16th point, e.g. "p15").

Limitations:
  Only 3D point data is synchronized. Analog channels (force plates, EMG) are not
  copied to the synced C3D; their presence is listed in sync_report.csv.

Usage:
    GUI (also via vailá -> Frame C -> Data Files -> Sync Multi-Rate):
        uv run vaila/sync_multirate.py
    File summary:
        uv run vaila/sync_multirate.py --a A.c3d --b B.c3d --info
    Cross-correlation suggestion only:
        uv run vaila/sync_multirate.py --a A.c3d --b B.c3d --marker-a 15 --marker-b LTOE --suggest
    Full sync from event pairs (frame_A:frame_B):
        uv run vaila/sync_multirate.py --a A.c3d --b B.c3d --event 812:280 --event 5120:3870 \\
            --marker-a 15 --marker-b LTOE --rate B --method cubic --output-dir out/

License: AGPL-3.0 (vailá)
===============================================================================
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import os
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal
from scipy.interpolate import CubicSpline

try:
    import ezc3d
except ImportError:  # pragma: no cover - ezc3d is a core vailá dependency
    ezc3d = None

try:
    from .c3d_metadata import get_all_point_labels, sanitize_str
except ImportError:
    from c3d_metadata import get_all_point_labels, sanitize_str  # ty: ignore[unresolved-import]

try:
    from .cli_highlight import print_gui_cli_mirror
except ImportError:
    try:
        from cli_highlight import print_gui_cli_mirror  # ty: ignore[unresolved-import]
    except ImportError:

        def print_gui_cli_mirror(module_label: str, cli: list[str] | str, **_: Any) -> None:
            cmd = cli if isinstance(cli, str) else " ".join(cli)
            print(f">> {module_label}: Equivalent CLI:\n>>   {cmd}")


VERSION = "0.4.19"
AXES = {"X": 0, "Y": 1, "Z": 2}
TRIM_START_OPTIONS = ("A", "B", "intersection", "event1")
TRIM_END_OPTIONS = ("intersection", "frame")
INTERP_METHODS = ("cubic", "linear")
CENTER_METHODS = ("median", "mean")
UNIT_TO_MM = {"mm": 1.0, "m": 1000.0, "cm": 10.0, "dm": 100.0, "um": 1e-3, "µm": 1e-3}

# POINT parameters copied verbatim to the synced C3D (only when present).
_POINT_PARAMS_TO_KEEP = (
    "X_SCREEN",
    "Y_SCREEN",
    "ANGLE_UNITS",
    "FORCE_UNITS",
    "MOMENT_UNITS",
    "POWER_UNITS",
    "SCALAR_UNITS",
    "MODELED_MARKER_UNITS",
    "ANGLES",
    "FORCES",
    "MOMENTS",
    "POWERS",
    "SCALARS",
    "MODELED_MARKERS",
    "REACTIONS",
    "TYPE_GROUPS",
)


class SyncMultiRateError(ValueError):
    """User-facing error: the message says what to correct."""


# =============================================================================
# Reading
# =============================================================================
@dataclass
class C3DTrial:
    """Point data of one C3D file, frames x markers x 3 (NaN = missing)."""

    path: Path
    labels: list[str]
    points: np.ndarray
    rate: float
    units: str
    first_frame: int = 0
    point_params: dict[str, Any] = field(default_factory=dict)
    descriptions: list[str] = field(default_factory=list)
    manufacturer: dict[str, str] = field(default_factory=dict)
    subjects: dict[str, Any] = field(default_factory=dict)
    trial_params: dict[str, Any] = field(default_factory=dict)
    analog_rate: float = 0.0
    analog_channels: int = 0

    @property
    def name(self) -> str:
        return self.path.stem

    @property
    def n_frames(self) -> int:
        return int(self.points.shape[0])

    @property
    def n_markers(self) -> int:
        return int(self.points.shape[1])

    @property
    def duration(self) -> float:
        """Duration in seconds (n_frames / rate)."""
        return self.n_frames / self.rate

    @property
    def last_time(self) -> float:
        """Time of the last sample, frame 0 = 0 s."""
        return (self.n_frames - 1) / self.rate

    def marker_choices(self) -> list[str]:
        """Entries for a combobox: '[index] label' (0-based index)."""
        return [f"[{i}] {lab}" for i, lab in enumerate(self.labels)]

    def summary(self) -> str:
        return (
            f"{self.rate:.3f} Hz | {self.n_frames} frames | {self.duration:.3f} s | "
            f"units {self.units} | {self.n_markers} points"
        )


def _param_value(group: dict[str, Any], name: str, default: Any = None) -> Any:
    entry = group.get(name)
    if isinstance(entry, dict) and "value" in entry:
        return entry["value"]
    return default


def _clean_value(val: Any) -> Any:
    """Return a parameter value that ezc3d.add_parameter can write back."""
    if isinstance(val, np.ndarray):
        return val.tolist() if val.size else None
    if isinstance(val, list | tuple):
        if not val:
            return None
        if all(isinstance(v, str) for v in val):
            return [sanitize_str(v) for v in val]
        return list(val)
    if isinstance(val, str):
        return sanitize_str(val)
    return val


def read_c3d_trial(path: str | Path, *, zeros_as_missing: bool = True) -> C3DTrial:
    """Read the 3D points and essential metadata of any C3D file.

    Samples flagged invalid by the C3D residual are NaN (ezc3d). Samples whose
    X, Y and Z are all exactly 0 are also treated as missing when
    ``zeros_as_missing`` is True (several systems write occlusions as 0,0,0).
    """
    if ezc3d is None:
        raise SyncMultiRateError("ezc3d is not installed in this environment (uv sync).")
    p = Path(path).expanduser()
    if not p.is_file():
        raise SyncMultiRateError(f"File not found: {p}")
    if p.suffix.lower() != ".c3d":
        raise SyncMultiRateError(f"Not a .c3d file: {p.name}")
    try:
        c = ezc3d.c3d(str(p))
    except Exception as exc:
        raise SyncMultiRateError(f"Invalid or unreadable C3D file '{p.name}': {exc}") from exc

    params = c["parameters"]
    point = params.get("POINT", {})
    raw = np.asarray(c["data"]["points"], dtype=float)
    if raw.ndim != 3 or raw.shape[1] == 0 or raw.shape[2] == 0:
        raise SyncMultiRateError(f"'{p.name}' has no 3D point data (markers x frames).")
    pts = np.transpose(raw[:3], (2, 1, 0)).copy()  # frames, markers, xyz
    if zeros_as_missing:
        pts[np.all(pts == 0.0, axis=2)] = np.nan

    n_m = pts.shape[1]
    labels = get_all_point_labels(point)[:n_m]
    labels += [f"p{i}" for i in range(len(labels), n_m)]

    rate_val = _param_value(point, "RATE", None)
    rate = float(rate_val[0]) if rate_val is not None and len(rate_val) else 0.0
    if rate <= 0:
        rate = float(c["header"]["points"].get("frame_rate", 0.0))
    if rate <= 0:
        raise SyncMultiRateError(f"'{p.name}' has no valid POINT:RATE (sampling rate).")

    units_val = _param_value(point, "UNITS", None)
    units = sanitize_str(units_val[0]).strip() if units_val else "mm"

    keep: dict[str, Any] = {}
    for name in _POINT_PARAMS_TO_KEEP:
        if name in point:
            val = _clean_value(_param_value(point, name))
            if val is not None:
                keep[name] = val
    desc = _param_value(point, "DESCRIPTIONS", []) or []
    descriptions = [sanitize_str(d) for d in desc] if len(desc) >= n_m else []

    manufacturer: dict[str, str] = {}
    if "MANUFACTURER" in params:
        for name in ("COMPANY", "SOFTWARE", "VERSION_LABEL"):
            val = _param_value(params["MANUFACTURER"], name)
            if val:
                manufacturer[name] = sanitize_str(val[0])
    subjects: dict[str, Any] = {}
    if "SUBJECTS" in params:
        for name in ("NAMES", "MARKER_SETS"):
            val = _clean_value(_param_value(params["SUBJECTS"], name))
            if val is not None:
                subjects[name] = val

    trial_params: dict[str, Any] = {}
    if "TRIAL" in params:
        for name in ("X_DIRECTION", "Y_DIRECTION", "Z_DIRECTION"):
            val = _clean_value(_param_value(params["TRIAL"], name))
            if val is not None:
                trial_params[name] = val

    analog_rate = 0.0
    analog_channels = 0
    try:
        analogs = np.asarray(c["data"]["analogs"])
        analog_channels = int(analogs.shape[1]) if analogs.ndim == 3 else 0
        ar = _param_value(params["ANALOG"], "RATE", [0.0]) if "ANALOG" in params else [0.0]
        analog_rate = float(ar[0]) if len(ar) else 0.0
    except Exception:
        pass

    return C3DTrial(
        path=p,
        labels=labels,
        points=pts,
        rate=rate,
        units=units,
        first_frame=int(c["header"]["points"].get("first_frame", 0)),
        point_params=keep,
        descriptions=descriptions[:n_m],
        manufacturer=manufacturer,
        subjects=subjects,
        trial_params=trial_params,
        analog_rate=analog_rate,
        analog_channels=analog_channels,
    )


def resolve_marker(trial: C3DTrial, token: str | int, *, index_base: int = 0) -> int:
    """Return the 0-based column of a marker given by label or numeric index.

    Accepted: exact label ('LTOE'), case-insensitive label ('ltoe'), combobox entry
    ('[15] p15', always 0-based), or index ('15' / '#15', in ``index_base``).
    A label that is itself numeric wins over the index interpretation.
    """
    tok = str(token).strip()
    if not tok:
        raise SyncMultiRateError(f"No marker given for {trial.name}.")
    m = re.match(r"^\[(\d+)\]", tok)
    if m:
        idx = int(m.group(1))
        if 0 <= idx < trial.n_markers:
            return idx
        raise SyncMultiRateError(
            f"Marker index {idx} out of range for {trial.name} (0..{trial.n_markers - 1})."
        )
    if tok in trial.labels:
        return trial.labels.index(tok)
    lowered = [lab.lower() for lab in trial.labels]
    if tok.lower() in lowered:
        return lowered.index(tok.lower())
    bare = tok.lstrip("#").strip()
    if bare.lstrip("-").isdigit():
        idx = int(bare) - index_base
        if 0 <= idx < trial.n_markers:
            return idx
        raise SyncMultiRateError(
            f"Marker index {bare} out of range for {trial.name}: valid "
            f"{index_base}..{trial.n_markers - 1 + index_base}."
        )
    preview = ", ".join(trial.labels[:12]) + (" ..." if trial.n_markers > 12 else "")
    raise SyncMultiRateError(
        f"Marker '{tok}' not found in {trial.name}. Available labels: {preview}"
    )


def _axis_index(axis: str | int) -> int:
    if isinstance(axis, int) and axis in (0, 1, 2):
        return axis
    key = str(axis).strip().upper()
    if key not in AXES:
        raise SyncMultiRateError(f"Axis must be X, Y or Z (got '{axis}').")
    return AXES[key]


# =============================================================================
# NaN-aware signal helpers
# =============================================================================
def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (start, end) of each run of True values."""
    if not mask.any():
        return []
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1) - 1
    return [(int(s), int(e)) for s, e in zip(starts, ends, strict=True)]


def butterworth_lowpass(
    data: np.ndarray, fs: float, cutoff: float = 6.0, order: int = 4
) -> tuple[np.ndarray, int]:
    """Zero-phase Butterworth low-pass (scipy.signal.filtfilt) along axis 0.

    Each contiguous run of finite samples is filtered separately, so NaN gaps are
    kept as NaN and never spread. Runs too short for filtfilt's padding are kept
    unfiltered; their count is returned.
    """
    if order < 1:
        raise SyncMultiRateError("Filter order must be >= 1.")
    if not 0 < cutoff < fs / 2.0:
        raise SyncMultiRateError(
            f"Cutoff {cutoff} Hz must be between 0 and Nyquist ({fs / 2.0:.3f} Hz)."
        )
    b, a = signal.butter(int(order), cutoff / (fs / 2.0), btype="low")
    padlen = 3 * max(len(a), len(b))
    arr = np.asarray(data, dtype=float)
    flat = arr.reshape(arr.shape[0], -1)
    out = flat.copy()
    short = 0
    for col in range(flat.shape[1]):
        x = flat[:, col]
        for s, e in _runs(np.isfinite(x)):
            if e - s + 1 > padlen:
                out[s : e + 1, col] = signal.filtfilt(b, a, x[s : e + 1])
            else:
                short += 1
    return out.reshape(arr.shape), short


def resample_points(
    points: np.ndarray, fs_src: float, query_times: np.ndarray, method: str = "cubic"
) -> np.ndarray:
    """Evaluate a (frames, markers, 3) array at arbitrary times (source clock, s).

    Works for up- and down-sampling. Interpolation runs inside each contiguous
    valid segment of each marker: queries in a gap or outside the data are NaN,
    so a missing sample never contaminates its neighbours. ``cubic`` uses
    scipy CubicSpline (needs >= 4 samples in a segment, otherwise linear).
    """
    if method not in INTERP_METHODS:
        raise SyncMultiRateError(f"Interpolation method must be one of {INTERP_METHODS}.")
    pts = np.asarray(points, dtype=float)
    n_q = len(query_times)
    out = np.full((n_q, pts.shape[1], pts.shape[2]), np.nan)
    u = np.asarray(query_times, dtype=float) * fs_src  # fractional source index
    tol = 1e-6
    for m in range(pts.shape[1]):
        seg = pts[:, m, :]
        for s, e in _runs(np.all(np.isfinite(seg), axis=1)):
            sel = (u >= s - tol) & (u <= e + tol)
            if not sel.any():
                continue
            uu = np.clip(u[sel], s, e)
            y = seg[s : e + 1]
            if e == s:
                out[sel, m, :] = y[0]
            elif method == "cubic" and e - s + 1 >= 4:
                out[sel, m, :] = CubicSpline(np.arange(s, e + 1), y, axis=0)(uu)
            else:
                x = np.arange(s, e + 1)
                for k in range(pts.shape[2]):
                    out[sel, m, k] = np.interp(uu, x, y[:, k])
    return out


# =============================================================================
# Temporal model
# =============================================================================
@dataclass
class SyncModel:
    """t_A = offset_s + (1 + drift) * t_B  (seconds; frame 0 = 0 s in each file)."""

    offset_s: float
    drift: float = 0.0
    source: str = "events"

    @property
    def scale(self) -> float:
        return 1.0 + self.drift

    def b_to_a(self, t_b: Any) -> Any:
        return self.offset_s + self.scale * np.asarray(t_b, dtype=float)

    def a_to_b(self, t_a: Any) -> Any:
        return (np.asarray(t_a, dtype=float) - self.offset_s) / self.scale


def parse_event_pairs(
    rows: Sequence[tuple[Any, Any]],
    trial_a: C3DTrial,
    trial_b: C3DTrial,
    *,
    frame_base: int = 0,
) -> list[tuple[float, float]]:
    """Validate event rows -> 0-based (frame_A, frame_B). Blank rows are skipped."""
    pairs: list[tuple[float, float]] = []
    for k, (fa, fb) in enumerate(rows, start=1):
        sa = "" if fa is None else str(fa).strip()
        sb = "" if fb is None else str(fb).strip()
        if not sa and not sb:
            continue
        if not sa or not sb:
            raise SyncMultiRateError(f"Event {k}: fill both 'Frame A' and 'Frame B'.")
        try:
            va = float(sa) - frame_base
            vb = float(sb) - frame_base
        except ValueError as exc:
            raise SyncMultiRateError(
                f"Event {k}: frames must be numbers ({sa!r}, {sb!r})."
            ) from exc
        for v, tr, tag, raw in ((va, trial_a, "A", sa), (vb, trial_b, "B", sb)):
            if not 0 <= v <= tr.n_frames - 1:
                raise SyncMultiRateError(
                    f"Event {k}: frame {raw} out of range for file {tag} ({tr.name}): "
                    f"valid {frame_base}..{tr.n_frames - 1 + frame_base}."
                )
        pairs.append((va, vb))
    return pairs


def fit_event_model(
    pairs: Sequence[tuple[float, float]], fs_a: float, fs_b: float, *, fit_drift: bool = True
) -> SyncModel:
    """Offset (1 pair) or offset + linear drift (>= 2 pairs, least squares)."""
    if len(pairs) < 1:
        raise SyncMultiRateError("At least 1 valid event pair (Frame A, Frame B) is required.")
    arr = np.asarray(pairs, dtype=float)
    t_a = arr[:, 0] / fs_a
    t_b = arr[:, 1] / fs_b
    if len(pairs) == 1 or not fit_drift:
        return SyncModel(float(np.mean(t_a - t_b)), 0.0, "events")
    if np.ptp(t_b) == 0:
        raise SyncMultiRateError("Event pairs need different B frames to estimate drift.")
    slope, intercept = np.polyfit(t_b, t_a, 1)
    if slope <= 0:
        raise SyncMultiRateError("Event pairs are not in the same temporal order in A and B.")
    return SyncModel(float(intercept), float(slope - 1.0), "events")


def event_residuals(
    pairs: Sequence[tuple[float, float]],
    model: SyncModel,
    fs_a: float,
    fs_b: float,
    *,
    frame_base: int = 0,
) -> list[dict[str, float]]:
    """Per event: observed vs. model-predicted time of A (seconds and frames)."""
    rows = []
    for k, (fa, fb) in enumerate(pairs, start=1):
        t_a = fa / fs_a
        t_b = fb / fs_b
        pred = float(model.b_to_a(t_b))
        res = t_a - pred
        rows.append(
            {
                "event": k,
                "frame_A": fa + frame_base,
                "frame_B": fb + frame_base,
                "t_A_s": t_a,
                "t_B_s": t_b,
                "t_B_in_A_s": pred,
                "residual_s": res,
                "residual_frames_A": res * fs_a,
                "residual_frames_B": res * fs_b / model.scale,
            }
        )
    return rows


@dataclass
class XCorrResult:
    offset_s: float  # sub-sample (parabolic) estimate
    lag_samples: float
    lag_samples_int: int
    overlap_samples: int
    fs_used: float
    peak_corr: float  # Pearson r of the overlapping part at the integer lag
    inverted: bool
    marker_a: str
    marker_b: str
    axis: str

    @property
    def offset_s_int(self) -> float:
        """Offset at the integer correlation peak (no sub-sample refinement)."""
        return self.lag_samples_int / self.fs_used

    def text(self) -> str:
        pol = " (inverted polarity)" if self.inverted else ""
        return (
            f"X-corr {self.marker_a} vs {self.marker_b} [{self.axis}]: offset = "
            f"{self.offset_s:+.4f} s ({self.lag_samples:+.2f} samples @ {self.fs_used:g} Hz; "
            f"integer peak {self.lag_samples_int:+d} -> {self.offset_s_int:+.4f} s), "
            f"r = {self.peak_corr:.3f}{pol}"
        )


def _prep_xcorr_signal(
    trial: C3DTrial,
    idx: int,
    axis: int,
    fs_hi: float,
    *,
    apply_filter: bool,
    order: int,
    cutoff: float,
    center: str,
) -> np.ndarray:
    x = trial.points[:, idx, axis].astype(float)
    if apply_filter:
        x, _ = butterworth_lowpass(x, trial.rate, cutoff, order)
    valid = np.isfinite(x)
    if valid.sum() < 10:
        raise SyncMultiRateError(
            f"Marker '{trial.labels[idx]}' of {trial.name} has too few valid samples."
        )
    n = len(x)
    if not valid.all():  # temporary gap fill, only for the correlation
        x = np.interp(np.arange(n), np.flatnonzero(valid), x[valid])
    if center not in CENTER_METHODS:
        raise SyncMultiRateError(f"Offset removal must be one of {CENTER_METHODS}.")
    x = x - (np.median(x) if center == "median" else np.mean(x))
    t_src = np.arange(n) / trial.rate
    t_hi = np.arange(int(np.floor(t_src[-1] * fs_hi + 1e-9)) + 1) / fs_hi
    y = np.interp(t_hi, t_src, x)
    sd = float(np.std(y))
    if sd == 0:
        raise SyncMultiRateError(
            f"Marker '{trial.labels[idx]}' of {trial.name} is constant on this axis."
        )
    return y / sd


def xcorr_offset(
    trial_a: C3DTrial,
    marker_a: str | int,
    trial_b: C3DTrial,
    marker_b: str | int,
    *,
    axis: str = "X",
    index_base: int = 0,
    apply_filter: bool = True,
    order: int = 4,
    cutoff: float = 6.0,
    center: str = "median",
    max_lag_s: float | None = None,
    allow_inverted: bool = False,
) -> XCorrResult:
    """Suggest offset_s (t_A = t_B + offset_s) by cross-correlation of one marker axis."""
    ia = resolve_marker(trial_a, marker_a, index_base=index_base)
    ib = resolve_marker(trial_b, marker_b, index_base=index_base)
    ax = _axis_index(axis)
    fs_hi = max(trial_a.rate, trial_b.rate)
    kw = {"apply_filter": apply_filter, "order": order, "cutoff": cutoff, "center": center}
    a = _prep_xcorr_signal(trial_a, ia, ax, fs_hi, **kw)
    b = _prep_xcorr_signal(trial_b, ib, ax, fs_hi, **kw)
    xc = signal.correlate(a, b, mode="full", method="fft")
    lags = signal.correlation_lags(len(a), len(b), mode="full")
    # xc[l] = sum_n a[n + l] * b[n]; overlap length turns the peak into ~Pearson r
    overlap = np.minimum(len(b), len(a) - lags) - np.maximum(0, -lags)
    score = np.abs(xc) if allow_inverted else xc.copy()
    if max_lag_s is not None and max_lag_s > 0:
        score[np.abs(lags) > max_lag_s * fs_hi] = -np.inf
    k = int(np.argmax(score))
    if not np.isfinite(score[k]):
        raise SyncMultiRateError("No correlation peak inside the maximum lag.")
    delta = 0.0
    if 0 < k < len(xc) - 1:
        y0, y1, y2 = score[k - 1], score[k], score[k + 1]
        den = y0 - 2 * y1 + y2
        if np.isfinite(den) and den != 0:
            delta = float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
    lag_int = int(lags[k])
    lag = float(lag_int) + delta
    # Pearson r on the overlapping part at the integer peak lag (a[n + L] ~ b[n])
    n0, n1 = max(0, -lag_int), min(len(b), len(a) - lag_int)
    r_peak = float("nan")
    if n1 - n0 >= 3:
        r_peak = float(np.corrcoef(a[n0 + lag_int : n1 + lag_int], b[n0:n1])[0, 1])
    return XCorrResult(
        offset_s=lag / fs_hi,
        lag_samples=lag,
        lag_samples_int=lag_int,
        overlap_samples=int(overlap[k]),
        fs_used=fs_hi,
        peak_corr=r_peak,
        inverted=bool(xc[k] < 0),
        marker_a=trial_a.labels[ia],
        marker_b=trial_b.labels[ib],
        axis=str(axis).upper(),
    )


# =============================================================================
# Window, resampling and full plan
# =============================================================================
@dataclass
class SyncConfig:
    file_a: str
    file_b: str
    events: list[tuple[Any, Any]] = field(default_factory=list)
    frame_base: int = 0
    offset_source: str = "events"  # "events" | "xcorr"
    fit_drift: bool = True
    marker_a: str | None = None
    marker_b: str | None = None
    axis: str = "X"
    index_base: int = 0
    xcorr_filter: bool = True
    filter_order: int = 4
    filter_cutoff: float = 6.0
    center: str = "median"
    max_lag_s: float | None = None
    allow_inverted: bool = False
    filter_export: bool = False
    trim_start: str = "intersection"
    trim_end: str = "intersection"
    trim_end_frame: float | None = None
    trim_end_ref: str = "A"
    resample: bool = True
    target_rate: str | float = "B"  # "A" | "B" | number (Hz)
    method: str = "cubic"
    export_c3d: bool = True
    export_csv: bool = True
    output_dir: str | None = None
    zeros_as_missing: bool = True


@dataclass
class SyncPlan:
    """Everything computed before writing (used by Preview and Export)."""

    config: SyncConfig
    trial_a: C3DTrial
    trial_b: C3DTrial
    model: SyncModel
    pairs: list[tuple[float, float]]
    residuals: list[dict[str, float]]
    xcorr: XCorrResult | None
    t_start: float
    t_end: float
    points_a: np.ndarray
    points_b: np.ndarray
    times_a: np.ndarray
    times_b: np.ndarray
    rate_out_a: float
    rate_out_b: float
    warnings: list[str] = field(default_factory=list)

    @property
    def n_frames_a(self) -> int:
        return int(self.points_a.shape[0])

    @property
    def n_frames_b(self) -> int:
        return int(self.points_b.shape[0])


def resolve_target_rate(target: str | float, fs_a: float, fs_b: float) -> float:
    if isinstance(target, str):
        key = target.strip().upper()
        if key == "A":
            return fs_a
        if key == "B":
            return fs_b
        try:
            target = float(target)
        except ValueError as exc:
            raise SyncMultiRateError(
                f"Target rate must be A, B or a number (got {target!r})."
            ) from exc
    rate = float(target)
    if rate <= 0:
        raise SyncMultiRateError("Target rate must be > 0 Hz.")
    return rate


def compute_window(
    trial_a: C3DTrial,
    trial_b: C3DTrial,
    model: SyncModel,
    *,
    trim_start: str = "intersection",
    trim_end: str = "intersection",
    trim_end_frame: float | None = None,
    trim_end_ref: str = "A",
    pairs: Sequence[tuple[float, float]] = (),
    frame_base: int = 0,
) -> tuple[float, float, list[str]]:
    """Return (t_start, t_end) in A's clock and warnings."""
    a0, a1 = 0.0, trial_a.last_time
    b0, b1 = float(model.b_to_a(0.0)), float(model.b_to_a(trial_b.last_time))
    i0, i1 = max(a0, b0), min(a1, b1)
    if i1 <= i0:
        raise SyncMultiRateError(
            "No temporal intersection between the files with this offset: "
            f"A covers [{a0:.3f}, {a1:.3f}] s, B (in A's clock) covers [{b0:.3f}, {b1:.3f}] s."
        )
    if trim_start == "A":
        ts = a0
    elif trim_start == "B":
        ts = b0
    elif trim_start == "intersection":
        ts = i0
    elif trim_start == "event1":
        if not pairs:
            raise SyncMultiRateError("Trim start 'Event 1' needs at least one event pair.")
        ts = pairs[0][0] / trial_a.rate
    else:
        raise SyncMultiRateError(f"Trim start must be one of {TRIM_START_OPTIONS}.")

    if trim_end == "intersection":
        te = i1
    elif trim_end == "frame":
        if trim_end_frame is None:
            raise SyncMultiRateError("Type the Trim End frame (or choose 'end of intersection').")
        ref = str(trim_end_ref).upper()
        tr = trial_a if ref == "A" else trial_b
        f = float(trim_end_frame) - frame_base
        if not 0 <= f <= tr.n_frames - 1:
            raise SyncMultiRateError(
                f"Trim End frame {trim_end_frame} out of range for file {ref} "
                f"({frame_base}..{tr.n_frames - 1 + frame_base})."
            )
        te = f / trial_a.rate if ref == "A" else float(model.b_to_a(f / trial_b.rate))
    else:
        raise SyncMultiRateError(f"Trim end must be one of {TRIM_END_OPTIONS}.")

    if te <= ts:
        raise SyncMultiRateError(
            f"Trim end ({te:.3f} s) must be after trim start ({ts:.3f} s) in A's clock."
        )
    warns = []
    if ts < i0 - 1e-9 or te > i1 + 1e-9:
        warns.append(
            "The trimmed window goes beyond the common interval "
            f"[{i0:.3f}, {i1:.3f}] s: frames without data in one file are NaN (empty)."
        )
    return ts, te, warns


def _native_window(
    n: int, fs: float, to_a: Any, ts: float, te: float
) -> tuple[np.ndarray, np.ndarray]:
    t = to_a(np.arange(n) / fs)
    eps = 1e-9
    idx = np.flatnonzero((t >= ts - eps) & (t <= te + eps))
    return idx, t[idx] - ts


def build_plan(config: SyncConfig) -> SyncPlan:
    """Read, model, trim and resample both files (nothing is written)."""
    cfg = config
    trial_a = read_c3d_trial(cfg.file_a, zeros_as_missing=cfg.zeros_as_missing)
    trial_b = read_c3d_trial(cfg.file_b, zeros_as_missing=cfg.zeros_as_missing)
    warns: list[str] = []
    if trial_a.units != trial_b.units:
        warns.append(
            f"Units differ (A: {trial_a.units}, B: {trial_b.units}); each output keeps its own."
        )

    pairs = parse_event_pairs(cfg.events, trial_a, trial_b, frame_base=cfg.frame_base)
    xres: XCorrResult | None = None
    have_markers = bool(cfg.marker_a and cfg.marker_b)
    if cfg.offset_source == "xcorr" or (have_markers and cfg.offset_source == "events"):
        if cfg.offset_source == "xcorr" and not have_markers:
            raise SyncMultiRateError("X-Corr needs one marker in each file (A and B).")
        if have_markers:
            xres = xcorr_offset(
                trial_a,
                str(cfg.marker_a),
                trial_b,
                str(cfg.marker_b),
                axis=cfg.axis,
                index_base=cfg.index_base,
                apply_filter=cfg.xcorr_filter,
                order=cfg.filter_order,
                cutoff=cfg.filter_cutoff,
                center=cfg.center,
                max_lag_s=cfg.max_lag_s,
                allow_inverted=cfg.allow_inverted,
            )
    if cfg.offset_source == "xcorr":
        assert xres is not None
        model = SyncModel(xres.offset_s, 0.0, "xcorr")
    elif cfg.offset_source == "events":
        model = fit_event_model(pairs, trial_a.rate, trial_b.rate, fit_drift=cfg.fit_drift)
    else:
        raise SyncMultiRateError("Offset source must be 'events' or 'xcorr'.")
    residuals = event_residuals(pairs, model, trial_a.rate, trial_b.rate, frame_base=cfg.frame_base)

    ts, te, w = compute_window(
        trial_a,
        trial_b,
        model,
        trim_start=cfg.trim_start,
        trim_end=cfg.trim_end,
        trim_end_frame=cfg.trim_end_frame,
        trim_end_ref=cfg.trim_end_ref,
        pairs=pairs,
        frame_base=cfg.frame_base,
    )
    warns += w

    src_a, src_b = trial_a.points, trial_b.points
    if cfg.filter_export:
        src_a, sa = butterworth_lowpass(src_a, trial_a.rate, cfg.filter_cutoff, cfg.filter_order)
        src_b, sb = butterworth_lowpass(src_b, trial_b.rate, cfg.filter_cutoff, cfg.filter_order)
        if sa or sb:
            warns.append(f"{sa + sb} short valid segment(s) left unfiltered (too short).")

    if cfg.resample:
        fs_out = resolve_target_rate(cfg.target_rate, trial_a.rate, trial_b.rate)
        n_out = int(np.floor((te - ts) * fs_out + 1e-9)) + 1
        t_out = ts + np.arange(n_out) / fs_out
        pa = resample_points(src_a, trial_a.rate, t_out, cfg.method)
        pb = resample_points(src_b, trial_b.rate, model.a_to_b(t_out), cfg.method)
        times_a = times_b = t_out - ts
        rate_a = rate_b = fs_out
    else:
        ia, times_a = _native_window(trial_a.n_frames, trial_a.rate, lambda t: t, ts, te)
        ib, times_b = _native_window(trial_b.n_frames, trial_b.rate, model.b_to_a, ts, te)
        pa, pb = src_a[ia], src_b[ib]
        rate_a, rate_b = trial_a.rate, trial_b.rate
        if np.isclose(trial_a.rate, trial_b.rate) and model.drift == 0:
            n = min(len(ia), len(ib))
            pa, pb, times_a, times_b = pa[:n], pb[:n], times_a[:n], times_b[:n]
        else:
            warns.append(
                "Resampling disabled: each file keeps its native rate, so frame counts "
                f"differ (A {len(ia)}, B {len(ib)})."
            )
    for tag, pts in (("A", pa), ("B", pb)):
        if pts.shape[0] == 0:
            raise SyncMultiRateError(f"The trimmed window holds no frame of file {tag}.")
        empty = int(np.all(~np.isfinite(pts), axis=(1, 2)).sum())
        if empty:
            warns.append(f"File {tag}: {empty} output frame(s) have no valid point (all NaN).")

    return SyncPlan(
        config=cfg,
        trial_a=trial_a,
        trial_b=trial_b,
        model=model,
        pairs=pairs,
        residuals=residuals,
        xcorr=xres,
        t_start=ts,
        t_end=te,
        points_a=pa,
        points_b=pb,
        times_a=np.asarray(times_a, dtype=float),
        times_b=np.asarray(times_b, dtype=float),
        rate_out_a=rate_a,
        rate_out_b=rate_b,
        warnings=warns,
    )


# =============================================================================
# Export
# =============================================================================
def _set_param(c: Any, group: str, name: str, value: Any) -> None:
    try:
        c.add_parameter(group, name, value)
    except Exception:
        c["parameters"][group][name]["value"] = value if isinstance(value, list) else [value]


def write_sync_c3d(
    trial: C3DTrial,
    points: np.ndarray,
    rate: float,
    path: str | Path,
    sync_meta: dict[str, Any] | None = None,
) -> Path:
    """Write points to a new C3D keeping labels, units and essential metadata."""
    if ezc3d is None:
        raise SyncMultiRateError("ezc3d is not installed in this environment.")
    n, m, _ = points.shape
    c = ezc3d.c3d()
    c["parameters"]["POINT"]["RATE"]["value"] = [float(rate)]
    c["parameters"]["POINT"]["LABELS"]["value"] = [sanitize_str(x) for x in trial.labels]
    c["parameters"]["POINT"]["UNITS"]["value"] = [trial.units]
    data = np.zeros((4, m, n))
    data[:3] = np.transpose(np.nan_to_num(points, nan=0.0), (2, 1, 0))
    data[3] = 1.0
    c["data"]["points"] = data
    invalid = ~np.all(np.isfinite(points), axis=2)  # frames, markers
    if invalid.any():
        res = np.zeros((1, m, n))
        res[0][invalid.T] = -1.0
        c["data"]["meta_points"]["residuals"] = res
    if len(trial.descriptions) == m:
        _set_param(c, "POINT", "DESCRIPTIONS", trial.descriptions)
    for name, val in trial.point_params.items():
        try:
            _set_param(c, "POINT", name, val)
        except Exception as exc:  # metadata is best effort
            print(f"Warning: POINT:{name} not copied ({exc})")
    # TRIAL describes the NEW frame range (ezc3d requires it when the original
    # MANUFACTURER is Vicon); C3D stores the end frame as two 16-bit words.
    _set_param(c, "TRIAL", "ACTUAL_START_FIELD", [1, 0])
    _set_param(c, "TRIAL", "ACTUAL_END_FIELD", [n & 0xFFFF, n >> 16])
    _set_param(c, "TRIAL", "CAMERA_RATE", [float(rate)])
    for name, val in trial.trial_params.items():
        _set_param(c, "TRIAL", name, val)
    for name, val in trial.manufacturer.items():
        _set_param(c, "MANUFACTURER", name, [val])
    for name, val in trial.subjects.items():
        try:
            _set_param(c, "SUBJECTS", name, val)
        except Exception as exc:
            print(f"Warning: SUBJECTS:{name} not copied ({exc})")
    for name, val in (sync_meta or {}).items():
        _set_param(c, "VAILA_SYNC", name, [val] if not isinstance(val, list) else val)
    out = Path(path)
    c.write(str(out))
    return out


def write_sync_csv(
    labels: Sequence[str],
    points: np.ndarray,
    times: np.ndarray,
    path: str | Path,
    *,
    frame_base: int = 0,
) -> Path:
    """CSV: frame, time_s, then <label>_X, <label>_Y, <label>_Z (NaN -> empty)."""
    n, m, _ = points.shape
    header = ["frame", "time_s"] + [f"{lab}_{ax}" for lab in labels for ax in "XYZ"]
    out = Path(path)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        flat = points.reshape(n, m * 3)
        for i in range(n):
            row = [str(i + frame_base), f"{times[i]:.6f}"]
            row += ["" if not np.isfinite(v) else f"{v:.6f}" for v in flat[i]]
            w.writerow(row)
    return out


def default_base_name(file_a: str | Path, file_b: str | Path) -> str:
    """Common prefix of both stems (e.g. 'd01_L_ah'), else the stem of A."""
    sa, sb = Path(file_a).stem, Path(file_b).stem
    common = os.path.commonprefix([sa, sb]).rstrip("_-. ")
    return common if len(common) >= 3 else sa


def default_output_dir(file_a: str | Path, file_b: str | Path) -> Path:
    return Path(file_a).expanduser().parent / f"synced_{default_base_name(file_a, file_b)}"


def report_rows(plan: SyncPlan) -> list[tuple[str, Any]]:
    cfg, m = plan.config, plan.model
    rows: list[tuple[str, Any]] = [
        ("vaila_version", VERSION),
        ("created", _dt.datetime.now().isoformat(timespec="seconds")),
        ("file_A", str(plan.trial_a.path)),
        ("file_B", str(plan.trial_b.path)),
        ("fs_A", plan.trial_a.rate),
        ("fs_B", plan.trial_b.rate),
        ("frames_A_original", plan.trial_a.n_frames),
        ("frames_B_original", plan.trial_b.n_frames),
        ("units_A", plan.trial_a.units),
        ("units_B", plan.trial_b.units),
        ("analog_channels_A_not_exported", plan.trial_a.analog_channels),
        ("analog_channels_B_not_exported", plan.trial_b.analog_channels),
        ("fs_output_A", plan.rate_out_a),
        ("fs_output_B", plan.rate_out_b),
        ("resampled", cfg.resample),
        ("interpolation_method", cfg.method if cfg.resample else "none"),
        ("offset_source", m.source),
        ("offset_s", m.offset_s),
        ("drift", m.drift),
        ("drift_ppm", m.drift * 1e6),
        ("model", "t_A = offset_s + (1 + drift) * t_B"),
        ("n_event_pairs", len(plan.pairs)),
        ("frame_base", cfg.frame_base),
        ("trim_start_option", cfg.trim_start),
        ("trim_end_option", cfg.trim_end),
        ("trim_start_s_A_clock", plan.t_start),
        ("trim_end_s_A_clock", plan.t_end),
        ("trim_start_frame_A", plan.t_start * plan.trial_a.rate + cfg.frame_base),
        ("trim_start_frame_B", float(m.a_to_b(plan.t_start)) * plan.trial_b.rate + cfg.frame_base),
        ("trim_end_frame_A", plan.t_end * plan.trial_a.rate + cfg.frame_base),
        ("trim_end_frame_B", float(m.a_to_b(plan.t_end)) * plan.trial_b.rate + cfg.frame_base),
        ("frames_A_output", plan.n_frames_a),
        ("frames_B_output", plan.n_frames_b),
        ("filter_applied_to_export", cfg.filter_export),
        (
            "filter",
            f"Butterworth low-pass order {cfg.filter_order}, {cfg.filter_cutoff} Hz, filtfilt",
        ),
    ]
    if plan.xcorr is not None:
        x = plan.xcorr
        rows += [
            ("xcorr_marker_A", x.marker_a),
            ("xcorr_marker_B", x.marker_b),
            ("xcorr_axis", x.axis),
            ("xcorr_filtered", cfg.xcorr_filter),
            ("xcorr_center", cfg.center),
            ("xcorr_offset_s", x.offset_s),
            ("xcorr_offset_s_integer_lag", x.offset_s_int),
            ("xcorr_lag_samples", x.lag_samples),
            ("xcorr_overlap_samples", x.overlap_samples),
            ("xcorr_fs_used", x.fs_used),
            ("xcorr_peak_r", x.peak_corr),
            ("xcorr_inverted", x.inverted),
        ]
    for i, w in enumerate(plan.warnings, start=1):
        rows.append((f"warning_{i}", w))
    return rows


def write_sync_report(plan: SyncPlan, path: str | Path) -> Path:
    out = Path(path)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["parameter", "value"])
        w.writerows(report_rows(plan))
        w.writerow([])
        cols = [
            "event",
            "frame_A",
            "frame_B",
            "t_A_s",
            "t_B_s",
            "t_B_in_A_s",
            "residual_s",
            "residual_frames_A",
            "residual_frames_B",
        ]
        w.writerow(cols)
        for r in plan.residuals:
            w.writerow([r["event"]] + [f"{r[c]:.6f}" for c in cols[1:]])
    return out


def make_sync_figure(plan: SyncPlan, marker_a: str | None = None, marker_b: str | None = None):
    """Matplotlib Figure: X and Z of the sync markers, median removed, events 1..N."""
    from matplotlib.figure import Figure

    cfg = plan.config
    ma = marker_a or cfg.marker_a
    mb = marker_b or cfg.marker_b
    ia = resolve_marker(plan.trial_a, ma, index_base=cfg.index_base) if ma else 0
    ib = resolve_marker(plan.trial_b, mb, index_base=cfg.index_base) if mb else 0
    fa = UNIT_TO_MM.get(plan.trial_a.units.lower(), 1.0)
    fb = UNIT_TO_MM.get(plan.trial_b.units.lower(), 1.0)

    fig = Figure(figsize=(12, 7.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[3.2, 1.0])
    for row, (axname, ax_i) in enumerate((("X", 0), ("Z", 2))):
        ax = fig.add_subplot(gs[row, 0])
        ya = plan.points_a[:, ia, ax_i] * fa
        yb = plan.points_b[:, ib, ax_i] * fb
        if np.isfinite(ya).any():
            ax.plot(
                plan.times_a,
                ya - np.nanmedian(ya),
                color="#1f77b4",
                lw=1.2,
                label=f"A: {plan.trial_a.labels[ia]} ({plan.trial_a.name})",
            )
        if np.isfinite(yb).any():
            ax.plot(
                plan.times_b,
                yb - np.nanmedian(yb),
                color="#d62728",
                lw=1.0,
                alpha=0.85,
                label=f"B: {plan.trial_b.labels[ib]} ({plan.trial_b.name})",
            )
        for r in plan.residuals:
            t_ev = r["t_A_s"] - plan.t_start
            if plan.times_a[0] - 1e-9 <= t_ev <= plan.times_a[-1] + 1e-9:
                ax.axvline(t_ev, color="0.3", ls="--", lw=0.8)
                ax.text(
                    t_ev,
                    1.0,
                    str(int(r["event"])),
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color="0.2",
                )
                ax.plot(r["t_B_in_A_s"] - plan.t_start, 0, marker="v", color="#d62728", ms=6)
        ax.set_ylabel(f"{axname} - median (mm)")
        ax.grid(alpha=0.3)
        if row == 0:
            ax.legend(loc="upper right", fontsize=8)
        else:
            ax.set_xlabel("time since trim start (s)")

    m = plan.model
    lines = [
        f"offset_s = {m.offset_s:+.4f} s",
        f"  (source: {m.source})",
        f"drift = {m.drift:+.3e}",
        f"      = {m.drift * 1e6:+.1f} ppm",
        f"fs A/B in  = {plan.trial_a.rate:g} / {plan.trial_b.rate:g} Hz",
        f"fs A/B out = {plan.rate_out_a:g} / {plan.rate_out_b:g} Hz",
        f"frames out = {plan.n_frames_a} / {plan.n_frames_b}",
        f"trim = [{plan.t_start:.3f}, {plan.t_end:.3f}] s (A)",
    ]
    if plan.xcorr is not None:
        lines += [
            "",
            "X-corr suggestion:",
            f"  {plan.xcorr.offset_s:+.4f} s, r={plan.xcorr.peak_corr:.3f}",
        ]
    if plan.residuals:
        lines += ["", "Residual per event:", " #   s         fr A    fr B"]
        for r in plan.residuals:
            lines.append(
                f"{int(r['event']):>2} {r['residual_s']:+.4f} "
                f"{r['residual_frames_A']:+6.2f} {r['residual_frames_B']:+6.2f}"
            )
    info = fig.add_subplot(gs[:, 1])
    info.axis("off")
    info.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=9)
    fig.suptitle("vailá Sync Multi-Rate: synchronized curves (offset removed for display)")
    return fig


def export_plan(plan: SyncPlan, output_dir: str | Path | None = None) -> dict[str, Path]:
    """Write c3d/csv (as configured), sync_report.csv and sync_plot.png."""
    cfg = plan.config
    out = Path(output_dir or cfg.output_dir or default_output_dir(cfg.file_a, cfg.file_b))
    if (out / "sync_report.csv").exists():  # never overwrite a previous run silently
        out = out.with_name(f"{out.name}_{_dt.datetime.now():%Y%m%d_%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}
    meta_common = {
        "OFFSET_S": float(plan.model.offset_s),
        "DRIFT": float(plan.model.drift),
        "TRIM_START_S": float(plan.t_start),
        "INTERPOLATION": cfg.method if cfg.resample else "none",
        "VAILA_VERSION": VERSION,
    }
    for tag, trial, pts, times, rate in (
        ("A", plan.trial_a, plan.points_a, plan.times_a, plan.rate_out_a),
        ("B", plan.trial_b, plan.points_b, plan.times_b, plan.rate_out_b),
    ):
        stem = f"{trial.name}_sync"
        if cfg.export_c3d:
            meta = dict(
                meta_common, ROLE=tag, SOURCE_FILE=trial.path.name, ORIGINAL_RATE=float(trial.rate)
            )
            files[f"c3d_{tag}"] = write_sync_c3d(trial, pts, rate, out / f"{stem}.c3d", meta)
        if cfg.export_csv:
            files[f"csv_{tag}"] = write_sync_csv(
                trial.labels, pts, times, out / f"{stem}.csv", frame_base=cfg.frame_base
            )
    files["report"] = write_sync_report(plan, out / "sync_report.csv")
    fig = make_sync_figure(plan)
    files["plot"] = out / "sync_plot.png"
    fig.savefig(files["plot"], dpi=150)
    return files


def cli_args_from_config(cfg: SyncConfig) -> list[str]:
    """argv reproducing a GUI run (printed as the GUI -> CLI mirror)."""
    args = ["uv", "run", "vaila/sync_multirate.py", "--a", cfg.file_a, "--b", cfg.file_b]
    for fa, fb in cfg.events:
        if str(fa).strip() and str(fb).strip():
            args += ["--event", f"{str(fa).strip()}:{str(fb).strip()}"]
    args += ["--frame-base", str(cfg.frame_base), "--offset-source", cfg.offset_source]
    if cfg.marker_a and cfg.marker_b:
        args += ["--marker-a", str(cfg.marker_a), "--marker-b", str(cfg.marker_b)]
    args += [
        "--axis",
        cfg.axis,
        "--order",
        str(cfg.filter_order),
        "--cutoff",
        str(cfg.filter_cutoff),
        "--center",
        cfg.center,
    ]
    if not cfg.xcorr_filter:
        args.append("--no-filter")
    if cfg.max_lag_s:
        args += ["--max-lag", str(cfg.max_lag_s)]
    if cfg.allow_inverted:
        args.append("--allow-inverted")
    if cfg.filter_export:
        args.append("--filter-export")
    if not cfg.fit_drift:
        args.append("--no-drift")
    args += ["--trim-start", cfg.trim_start]
    if cfg.trim_end == "frame" and cfg.trim_end_frame is not None:
        args += ["--trim-end-frame", str(cfg.trim_end_frame), "--trim-end-ref", cfg.trim_end_ref]
    if cfg.resample:
        args += ["--rate", str(cfg.target_rate), "--method", cfg.method]
    else:
        args.append("--no-resample")
    if not cfg.export_c3d:
        args.append("--no-c3d")
    if not cfg.export_csv:
        args.append("--no-csv")
    if cfg.output_dir:
        args += ["--output-dir", str(cfg.output_dir)]
    return args


# =============================================================================
# GUI (Tkinter)
# =============================================================================
def run_sync_multirate() -> None:
    """Open the Sync Multi-Rate window (entry point for the vailá button)."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title(f"vailá - Sync Multi-Rate (two C3D files, different rates) v{VERSION}")

    trials: dict[str, C3DTrial | None] = {"A": None, "B": None}
    state: dict[str, Any] = {"xcorr": None}
    v: dict[str, Any] = {
        "file_A": tk.StringVar(),
        "file_B": tk.StringVar(),
        "info_A": tk.StringVar(value="(no file)"),
        "info_B": tk.StringVar(value="(no file)"),
        "marker_A": tk.StringVar(),
        "marker_B": tk.StringVar(),
        "axis": tk.StringVar(value="X"),
        "xfilter": tk.BooleanVar(value=True),
        "order": tk.StringVar(value="4"),
        "cutoff": tk.StringVar(value="6.0"),
        "center": tk.StringVar(value="median"),
        "maxlag": tk.StringVar(value=""),
        "inverted": tk.BooleanVar(value=False),
        "xcorr_txt": tk.StringVar(value="X-corr: not computed"),
        "source": tk.StringVar(value="events"),
        "fit_drift": tk.BooleanVar(value=True),
        "frame_base": tk.StringVar(value="0-based (ezc3d / vailá)"),
        "trim_start": tk.StringVar(value="intersection"),
        "trim_end": tk.StringVar(value="intersection"),
        "trim_end_frame": tk.StringVar(),
        "trim_end_ref": tk.StringVar(value="A"),
        "resample": tk.BooleanVar(value=True),
        "rate_mode": tk.StringVar(value="B"),
        "rate_custom": tk.StringVar(value=""),
        "method": tk.StringVar(value="cubic"),
        "filter_export": tk.BooleanVar(value=False),
        "c3d": tk.BooleanVar(value=True),
        "csv": tk.BooleanVar(value=True),
        "outdir": tk.StringVar(),
    }

    main = ttk.Frame(root, padding=8)
    main.pack(fill="both", expand=True)
    main.columnconfigure(0, weight=1)
    main.columnconfigure(1, weight=1)

    # ---- files ------------------------------------------------------------
    files_fr = ttk.LabelFrame(main, text="1. Files (any .c3d)", padding=6)
    files_fr.grid(row=0, column=0, columnspan=2, sticky="ew")
    files_fr.columnconfigure(1, weight=1)
    marker_boxes: dict[str, ttk.Combobox] = {}

    def load(tag: str) -> None:
        path = v[f"file_{tag}"].get().strip()
        if not path:
            return
        try:
            tr = read_c3d_trial(path)
        except SyncMultiRateError as exc:
            trials[tag] = None
            v[f"info_{tag}"].set("(invalid file)")
            messagebox.showerror("Invalid C3D", str(exc), parent=root)
            return
        trials[tag] = tr
        v[f"info_{tag}"].set(
            tr.summary()
            + "  | labels: "
            + ", ".join(tr.labels[:8])
            + (" ..." if tr.n_markers > 8 else "")
        )
        marker_boxes[tag]["values"] = tr.marker_choices()
        if trials["A"] and trials["B"] and not v["outdir"].get():
            v["outdir"].set(str(default_output_dir(trials["A"].path, trials["B"].path)))
        state["xcorr"] = None
        v["xcorr_txt"].set("X-corr: not computed")
        log(f"Loaded {tag}: {tr.path.name} -> {tr.summary()}")

    def browse(tag: str) -> None:
        path = filedialog.askopenfilename(
            parent=root,
            title=f"Select C3D file {tag}",
            filetypes=[("C3D files", "*.c3d *.C3D"), ("All files", "*.*")],
        )
        if path:
            v[f"file_{tag}"].set(path)
            load(tag)

    for r, tag in enumerate(("A", "B")):
        ttk.Label(files_fr, text=f"File {tag}:").grid(row=2 * r, column=0, sticky="w")
        ent = ttk.Entry(files_fr, textvariable=v[f"file_{tag}"], width=80)
        ent.grid(row=2 * r, column=1, sticky="ew", padx=4)
        ent.bind("<Return>", lambda _e, t=tag: load(t))
        ttk.Button(files_fr, text="Browse...", command=lambda t=tag: browse(t)).grid(
            row=2 * r, column=2
        )
        ttk.Label(files_fr, textvariable=v[f"info_{tag}"], foreground="#205080").grid(
            row=2 * r + 1, column=1, columnspan=2, sticky="w", padx=4
        )

    # ---- events -----------------------------------------------------------
    ev_fr = ttk.LabelFrame(main, text="2. Sync events (blank rows ignored)", padding=6)
    ev_fr.grid(row=1, column=0, sticky="nsew", pady=4, padx=(0, 4))
    table = ttk.Frame(ev_fr)
    table.grid(row=0, column=0, columnspan=3, sticky="nw")
    for c, txt in enumerate(("Event #", "Frame File A", "Frame File B")):
        ttk.Label(table, text=txt, font=("TkDefaultFont", 9, "bold")).grid(row=0, column=c, padx=3)
    event_rows: list[tuple[tk.StringVar, tk.StringVar]] = []

    def add_row() -> None:
        k = len(event_rows) + 1
        va, vb = tk.StringVar(), tk.StringVar()
        ttk.Label(table, text=str(k)).grid(row=k, column=0)
        ttk.Entry(table, textvariable=va, width=12).grid(row=k, column=1, padx=3, pady=1)
        ttk.Entry(table, textvariable=vb, width=12).grid(row=k, column=2, padx=3, pady=1)
        event_rows.append((va, vb))

    for _ in range(10):
        add_row()
    ttk.Button(ev_fr, text="+ row", command=add_row).grid(row=1, column=0, sticky="w", pady=3)
    ttk.Button(
        ev_fr, text="Clear", command=lambda: [(a.set(""), b.set("")) for a, b in event_rows]
    ).grid(row=1, column=1, sticky="w")
    ttk.Label(ev_fr, text="Frame numbering:").grid(row=2, column=0, sticky="w")
    ttk.Combobox(
        ev_fr,
        textvariable=v["frame_base"],
        state="readonly",
        width=24,
        values=["0-based (ezc3d / vailá)", "1-based (Vicon Nexus)"],
    ).grid(row=2, column=1, columnspan=2, sticky="w")
    ttk.Checkbutton(ev_fr, text="Estimate linear drift (2+ pairs)", variable=v["fit_drift"]).grid(
        row=3, column=0, columnspan=3, sticky="w"
    )
    ttk.Label(ev_fr, text="Offset source:").grid(row=4, column=0, sticky="w")
    ttk.Radiobutton(ev_fr, text="Event pairs", value="events", variable=v["source"]).grid(
        row=4, column=1, sticky="w"
    )
    ttk.Radiobutton(ev_fr, text="X-Corr", value="xcorr", variable=v["source"]).grid(
        row=4, column=2, sticky="w"
    )

    # ---- right column -----------------------------------------------------
    right = ttk.Frame(main)
    right.grid(row=1, column=1, sticky="nsew", pady=4)
    right.columnconfigure(0, weight=1)

    xc_fr = ttk.LabelFrame(right, text="3. Auto-suggest offset (cross-correlation)", padding=6)
    xc_fr.grid(row=0, column=0, sticky="ew")
    for r, tag in enumerate(("A", "B")):
        ttk.Label(xc_fr, text=f"Marker {tag} (label or index, 0-based):").grid(
            row=r, column=0, sticky="w"
        )
        cb = ttk.Combobox(xc_fr, textvariable=v[f"marker_{tag}"], width=26)
        cb.grid(row=r, column=1, columnspan=3, sticky="w", padx=3)
        marker_boxes[tag] = cb
    ttk.Label(xc_fr, text="Axis:").grid(row=2, column=0, sticky="w")
    ttk.Combobox(xc_fr, textvariable=v["axis"], values=list(AXES), width=4, state="readonly").grid(
        row=2, column=1, sticky="w", padx=3
    )
    ttk.Label(xc_fr, text="Offset removal:").grid(row=2, column=2, sticky="e")
    ttk.Combobox(
        xc_fr, textvariable=v["center"], values=list(CENTER_METHODS), width=7, state="readonly"
    ).grid(row=2, column=3, sticky="w", padx=3)
    ttk.Checkbutton(xc_fr, text="Butterworth low-pass (filtfilt)", variable=v["xfilter"]).grid(
        row=3, column=0, sticky="w"
    )
    ttk.Label(xc_fr, text="Order:").grid(row=3, column=1, sticky="e")
    ttk.Spinbox(xc_fr, from_=1, to=10, textvariable=v["order"], width=4).grid(
        row=3, column=2, sticky="w"
    )
    ttk.Label(xc_fr, text="Cutoff (Hz):").grid(row=4, column=1, sticky="e")
    ttk.Entry(xc_fr, textvariable=v["cutoff"], width=6).grid(row=4, column=2, sticky="w")
    ttk.Label(xc_fr, text="Max lag (s, optional):").grid(row=4, column=0, sticky="w")
    ttk.Entry(xc_fr, textvariable=v["maxlag"], width=8).grid(row=5, column=0, sticky="w")
    ttk.Checkbutton(xc_fr, text="Allow inverted polarity", variable=v["inverted"]).grid(
        row=5, column=1, columnspan=3, sticky="w"
    )
    ttk.Checkbutton(
        xc_fr, text="Also apply this filter to the exported data", variable=v["filter_export"]
    ).grid(row=6, column=0, columnspan=4, sticky="w")
    ttk.Button(xc_fr, text="Auto-Suggest Offset (X-Corr)", command=lambda: do_xcorr()).grid(
        row=7, column=0, sticky="w", pady=3
    )
    ttk.Label(xc_fr, textvariable=v["xcorr_txt"], foreground="#7a3000", wraplength=460).grid(
        row=8, column=0, columnspan=4, sticky="w"
    )

    tr_fr = ttk.LabelFrame(right, text="4. Trim", padding=6)
    tr_fr.grid(row=1, column=0, sticky="ew", pady=4)
    ttk.Label(tr_fr, text="Trim Start:").grid(row=0, column=0, sticky="w")
    for c, (val, txt) in enumerate(
        (
            ("A", "Start of A"),
            ("B", "Start of B"),
            ("intersection", "Intersection"),
            ("event1", "From Event 1"),
        )
    ):
        ttk.Radiobutton(tr_fr, text=txt, value=val, variable=v["trim_start"]).grid(
            row=0, column=c + 1, sticky="w"
        )
    ttk.Label(tr_fr, text="Trim End:").grid(row=1, column=0, sticky="w")
    ttk.Radiobutton(
        tr_fr, text="End of intersection", value="intersection", variable=v["trim_end"]
    ).grid(row=1, column=1, columnspan=2, sticky="w")
    ttk.Radiobutton(tr_fr, text="Frame:", value="frame", variable=v["trim_end"]).grid(
        row=2, column=1, sticky="w"
    )
    ttk.Entry(tr_fr, textvariable=v["trim_end_frame"], width=9).grid(row=2, column=2, sticky="w")
    ttk.Label(tr_fr, text="of file").grid(row=2, column=3, sticky="e")
    ttk.Combobox(
        tr_fr, textvariable=v["trim_end_ref"], values=["A", "B"], width=3, state="readonly"
    ).grid(row=2, column=4, sticky="w")

    rs_fr = ttk.LabelFrame(right, text="5. Resampling and output", padding=6)
    rs_fr.grid(row=2, column=0, sticky="ew")
    ttk.Checkbutton(rs_fr, text="Resample to the same rate (Hz)", variable=v["resample"]).grid(
        row=0, column=0, columnspan=4, sticky="w"
    )
    ttk.Radiobutton(rs_fr, text="Rate of A", value="A", variable=v["rate_mode"]).grid(
        row=1, column=0, sticky="w"
    )
    ttk.Radiobutton(rs_fr, text="Rate of B", value="B", variable=v["rate_mode"]).grid(
        row=1, column=1, sticky="w"
    )
    ttk.Radiobutton(rs_fr, text="Custom:", value="custom", variable=v["rate_mode"]).grid(
        row=1, column=2, sticky="w"
    )
    ttk.Entry(rs_fr, textvariable=v["rate_custom"], width=7).grid(row=1, column=3, sticky="w")
    ttk.Label(rs_fr, text="Interpolation:").grid(row=2, column=0, sticky="w")
    ttk.Combobox(
        rs_fr, textvariable=v["method"], values=list(INTERP_METHODS), width=7, state="readonly"
    ).grid(row=2, column=1, sticky="w")
    ttk.Checkbutton(rs_fr, text="Export .c3d", variable=v["c3d"]).grid(row=3, column=0, sticky="w")
    ttk.Checkbutton(rs_fr, text="Export .csv", variable=v["csv"]).grid(row=3, column=1, sticky="w")
    ttk.Label(rs_fr, text="Output folder:").grid(row=4, column=0, sticky="w")
    ttk.Entry(rs_fr, textvariable=v["outdir"], width=44).grid(
        row=4, column=1, columnspan=3, sticky="ew"
    )

    def browse_out() -> None:
        d = filedialog.askdirectory(
            parent=root, title="Output folder (a synced_<name> subfolder is fine)"
        )
        if d:
            v["outdir"].set(d)

    ttk.Button(rs_fr, text="Browse...", command=browse_out).grid(row=4, column=4)

    # ---- actions + log ----------------------------------------------------
    act = ttk.Frame(main)
    act.grid(row=2, column=0, columnspan=2, sticky="ew", pady=4)
    logbox = tk.Text(main, height=9, wrap="word")
    logbox.grid(row=3, column=0, columnspan=2, sticky="nsew")
    main.rowconfigure(3, weight=1)

    def log(msg: str) -> None:
        logbox.insert("end", msg + "\n")
        logbox.see("end")

    def num(name: str, cast: type = float, optional: bool = False) -> Any:
        txt = v[name].get().strip()
        if not txt and optional:
            return None
        try:
            return cast(txt)
        except ValueError as exc:
            raise SyncMultiRateError(f"Invalid number for '{name}': {txt!r}") from exc

    def need(tag: str) -> C3DTrial:
        """Loaded trial of File A/B, re-read if the path field changed."""
        path = v[f"file_{tag}"].get().strip()
        if not path:
            raise SyncMultiRateError(f"Select a C3D file for File {tag}.")
        tr = trials[tag]
        if tr is None or str(tr.path) != str(Path(path).expanduser()):
            tr = read_c3d_trial(path)  # raises a clear SyncMultiRateError
            trials[tag] = tr
            v[f"info_{tag}"].set(tr.summary())
            marker_boxes[tag]["values"] = tr.marker_choices()
        return tr

    def gather() -> SyncConfig:
        need("A")
        need("B")
        rate: str | float = v["rate_mode"].get()
        if rate == "custom":
            rate = num("rate_custom")
        return SyncConfig(
            file_a=v["file_A"].get().strip(),
            file_b=v["file_B"].get().strip(),
            events=[(a.get(), b.get()) for a, b in event_rows],
            frame_base=1 if v["frame_base"].get().startswith("1") else 0,
            offset_source=v["source"].get(),
            fit_drift=v["fit_drift"].get(),
            marker_a=v["marker_A"].get().strip() or None,
            marker_b=v["marker_B"].get().strip() or None,
            axis=v["axis"].get(),
            xcorr_filter=v["xfilter"].get(),
            filter_order=num("order", int),
            filter_cutoff=num("cutoff"),
            center=v["center"].get(),
            max_lag_s=num("maxlag", optional=True),
            allow_inverted=v["inverted"].get(),
            filter_export=v["filter_export"].get(),
            trim_start=v["trim_start"].get(),
            trim_end=v["trim_end"].get(),
            trim_end_frame=num("trim_end_frame", optional=True),
            trim_end_ref=v["trim_end_ref"].get(),
            resample=v["resample"].get(),
            target_rate=rate,
            method=v["method"].get(),
            export_c3d=v["c3d"].get(),
            export_csv=v["csv"].get(),
            output_dir=v["outdir"].get().strip() or None,
        )

    def guarded(fn):
        def wrapper() -> None:
            root.config(cursor="watch")
            root.update_idletasks()
            try:
                fn()
            except SyncMultiRateError as exc:
                log(f"ERROR: {exc}")
                messagebox.showerror("Sync Multi-Rate", str(exc), parent=root)
            except Exception as exc:  # unexpected: show, keep the window alive
                log(f"UNEXPECTED ERROR: {exc!r}")
                messagebox.showerror("Sync Multi-Rate", f"Unexpected error: {exc!r}", parent=root)
            finally:
                root.config(cursor="")

        return wrapper

    @guarded
    def do_xcorr() -> None:
        cfg = gather()
        if not (cfg.marker_a and cfg.marker_b):
            raise SyncMultiRateError("Choose or type one marker for File A and one for File B.")
        res = xcorr_offset(
            need("A"),
            cfg.marker_a,
            need("B"),
            cfg.marker_b,
            axis=cfg.axis,
            apply_filter=cfg.xcorr_filter,
            order=cfg.filter_order,
            cutoff=cfg.filter_cutoff,
            center=cfg.center,
            max_lag_s=cfg.max_lag_s,
            allow_inverted=cfg.allow_inverted,
        )
        state["xcorr"] = res
        v["xcorr_txt"].set(res.text() + "   (B frame 0 occurs at this time of A)")
        log(res.text())
        if not parse_event_pairs(cfg.events, need("A"), need("B"), frame_base=cfg.frame_base):
            v["source"].set("xcorr")
            log("No event pair typed: offset source switched to X-Corr.")

    def plan_and_log() -> SyncPlan:
        plan = build_plan(gather())
        m = plan.model
        log(
            f"Model ({m.source}): offset_s={m.offset_s:+.5f} s, drift={m.drift:+.3e} "
            f"({m.drift * 1e6:+.1f} ppm), pairs={len(plan.pairs)}; window "
            f"[{plan.t_start:.4f}, {plan.t_end:.4f}] s; frames out A={plan.n_frames_a} B={plan.n_frames_b}"
        )
        for r in plan.residuals:
            log(
                f"  event {int(r['event'])}: residual {r['residual_s']:+.5f} s "
                f"({r['residual_frames_A']:+.2f} fr A, {r['residual_frames_B']:+.2f} fr B)"
            )
        for w in plan.warnings:
            log(f"  warning: {w}")
        return plan

    @guarded
    def do_preview() -> None:
        plan = plan_and_log()
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

        if not (plan.config.marker_a and plan.config.marker_b):
            log("Preview uses point 0 of each file; choose markers in section 3 for a better view.")
        fig = make_sync_figure(plan)
        top = tk.Toplevel(root)
        top.title("Sync Multi-Rate - Preview")
        canvas = FigureCanvasTkAgg(fig, master=top)
        NavigationToolbar2Tk(canvas, top).update()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw()

    @guarded
    def do_export() -> None:
        plan = plan_and_log()
        print_gui_cli_mirror("Sync Multi-Rate", cli_args_from_config(plan.config))
        files = export_plan(plan)
        log("Saved:\n  " + "\n  ".join(str(p) for p in files.values()))
        messagebox.showinfo(
            "Sync Multi-Rate",
            f"Exported {len(files)} files to:\n{files['report'].parent}",
            parent=root,
        )

    ttk.Button(act, text="Preview", command=do_preview).pack(side="left", padx=4)
    ttk.Button(act, text="Sync & Export", command=do_export).pack(side="left", padx=4)
    ttk.Button(act, text="Close", command=root.destroy).pack(side="right", padx=4)
    ttk.Label(
        act,
        text="Model: t_A = offset_s + (1+drift)·t_B   |   offset_s > 0: B starts after A",
        foreground="#595959",
    ).pack(side="left", padx=12)

    root.mainloop()


# =============================================================================
# CLI
# =============================================================================
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Synchronize two C3D files captured at different sampling rates "
        "(no arguments opens the GUI)."
    )
    p.add_argument("--a", required=True, help="C3D file A")
    p.add_argument("--b", required=True, help="C3D file B")
    p.add_argument("--info", action="store_true", help="print a summary of both files and exit")
    p.add_argument("--suggest", action="store_true", help="only print the X-corr offset suggestion")
    p.add_argument(
        "--event",
        action="append",
        default=[],
        metavar="FA:FB",
        help="event pair 'frame_A:frame_B' (repeatable)",
    )
    p.add_argument("--frame-base", type=int, choices=(0, 1), default=0)
    p.add_argument(
        "--offset-source",
        choices=("events", "xcorr"),
        default=None,
        help="default: events if --event given, else xcorr",
    )
    p.add_argument("--no-drift", action="store_true", help="offset only, even with 2+ pairs")
    p.add_argument("--marker-a", help="label or index (0-based) in A")
    p.add_argument("--marker-b", help="label or index (0-based) in B")
    p.add_argument("--index-base", type=int, choices=(0, 1), default=0)
    p.add_argument("--axis", choices=list(AXES), default="X")
    p.add_argument("--no-filter", action="store_true", help="no Butterworth before X-corr")
    p.add_argument("--order", type=int, default=4)
    p.add_argument("--cutoff", type=float, default=6.0)
    p.add_argument("--center", choices=CENTER_METHODS, default="median")
    p.add_argument("--max-lag", type=float, default=None, help="seconds")
    p.add_argument("--allow-inverted", action="store_true")
    p.add_argument("--filter-export", action="store_true", help="filter the exported data too")
    p.add_argument("--trim-start", choices=TRIM_START_OPTIONS, default="intersection")
    p.add_argument("--trim-end-frame", type=float, default=None)
    p.add_argument("--trim-end-ref", choices=("A", "B"), default="A")
    p.add_argument("--no-resample", action="store_true")
    p.add_argument("--rate", default="B", help="A, B or Hz (default B)")
    p.add_argument("--method", choices=INTERP_METHODS, default="cubic")
    p.add_argument("--no-c3d", action="store_true")
    p.add_argument("--no-csv", action="store_true")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--keep-zeros", action="store_true", help="do not treat (0,0,0) as missing")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        run_sync_multirate()
        return 0
    a = _build_parser().parse_args(argv)
    try:
        if a.info:
            for tag, f in (("A", a.a), ("B", a.b)):
                tr = read_c3d_trial(f, zeros_as_missing=not a.keep_zeros)
                print(f"{tag}: {tr.path}\n   {tr.summary()}\n   labels: {', '.join(tr.labels)}")
            return 0
        if a.suggest:
            if not (a.marker_a and a.marker_b):
                raise SyncMultiRateError("--suggest needs --marker-a and --marker-b.")
            ta = read_c3d_trial(a.a, zeros_as_missing=not a.keep_zeros)
            tb = read_c3d_trial(a.b, zeros_as_missing=not a.keep_zeros)
            res = xcorr_offset(
                ta,
                a.marker_a,
                tb,
                a.marker_b,
                axis=a.axis,
                index_base=a.index_base,
                apply_filter=not a.no_filter,
                order=a.order,
                cutoff=a.cutoff,
                center=a.center,
                max_lag_s=a.max_lag,
                allow_inverted=a.allow_inverted,
            )
            print(res.text())
            return 0
        events = []
        for e in a.event:
            if ":" not in e:
                raise SyncMultiRateError(f"--event must be 'frame_A:frame_B' (got {e!r}).")
            fa, fb = e.split(":", 1)
            events.append((fa, fb))
        cfg = SyncConfig(
            file_a=a.a,
            file_b=a.b,
            events=events,
            frame_base=a.frame_base,
            offset_source=a.offset_source or ("events" if events else "xcorr"),
            fit_drift=not a.no_drift,
            marker_a=a.marker_a,
            marker_b=a.marker_b,
            axis=a.axis,
            index_base=a.index_base,
            xcorr_filter=not a.no_filter,
            filter_order=a.order,
            filter_cutoff=a.cutoff,
            center=a.center,
            max_lag_s=a.max_lag,
            allow_inverted=a.allow_inverted,
            filter_export=a.filter_export,
            trim_start=a.trim_start,
            trim_end="frame" if a.trim_end_frame is not None else "intersection",
            trim_end_frame=a.trim_end_frame,
            trim_end_ref=a.trim_end_ref,
            resample=not a.no_resample,
            target_rate=a.rate,
            method=a.method,
            export_c3d=not a.no_c3d,
            export_csv=not a.no_csv,
            output_dir=a.output_dir,
            zeros_as_missing=not a.keep_zeros,
        )
        plan = build_plan(cfg)
        m = plan.model
        print(
            f"offset_s={m.offset_s:+.5f} s drift={m.drift:+.3e} ({m.source}); "
            f"frames out A={plan.n_frames_a} B={plan.n_frames_b}"
        )
        if plan.xcorr is not None:
            print(plan.xcorr.text())
        for r in plan.residuals:
            print(
                f"  event {int(r['event'])}: residual {r['residual_s']:+.5f} s "
                f"({r['residual_frames_A']:+.2f} fr A)"
            )
        for w in plan.warnings:
            print(f"  warning: {w}")
        files = export_plan(plan)
        print("Saved:\n  " + "\n  ".join(str(p) for p in files.values()))
        return 0
    except SyncMultiRateError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
