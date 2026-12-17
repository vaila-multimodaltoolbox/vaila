"""Tests for vaila.sync_multirate (generic two-C3D multi-rate synchronization).

Synthetic C3D files are generated from one continuous "true" signal sampled by two
clocks: A at 240 Hz (metres) and B at 100 Hz (millimetres), with a known offset
and drift, so every estimate can be checked against ground truth.

Update Date: 17 December 2026
Version: 0.4.19
"""

from __future__ import annotations

import csv
from pathlib import Path

import ezc3d
import numpy as np
import pytest

from vaila import sync_multirate as smr

RNG = np.random.default_rng(7)
_FREQS = RNG.uniform(0.1, 2.5, 25)
_PHASES = RNG.uniform(0, 2 * np.pi, 25)
_AMPS = RNG.uniform(0.2, 1.0, 25)


def true_signal(t: np.ndarray) -> np.ndarray:
    """Aperiodic smooth signal (metres), unique cross-correlation peak."""
    t = np.asarray(t, dtype=float)
    return 0.05 * np.sum(
        _AMPS[:, None] * np.sin(2 * np.pi * _FREQS[:, None] * t + _PHASES[:, None]), axis=0
    )


def write_c3d(path: Path, labels: list[str], xyz: np.ndarray, rate: float, units: str) -> Path:
    """xyz: frames x markers x 3."""
    c = ezc3d.c3d()
    c["parameters"]["POINT"]["RATE"]["value"] = [rate]
    c["parameters"]["POINT"]["LABELS"]["value"] = labels
    c["parameters"]["POINT"]["UNITS"]["value"] = [units]
    n, m, _ = xyz.shape
    data = np.zeros((4, m, n))
    data[:3] = np.transpose(np.nan_to_num(xyz), (2, 1, 0))
    data[3] = 1
    c["data"]["points"] = data
    invalid = ~np.all(np.isfinite(xyz), axis=2)
    if invalid.any():
        res = np.zeros((1, m, n))
        res[0][invalid.T] = -1
        c["data"]["meta_points"]["residuals"] = res
    c.write(str(path))
    return path


OFFSET = 1.858  # t_A = OFFSET + (1 + DRIFT) * t_B
DRIFT = 2e-4


def make_pair(tmp_path: Path, *, drift: float = DRIFT, gap_b: bool = False) -> tuple[Path, Path]:
    """A: 240 Hz, 30 s, m, labels p0..p3 (sync point = index 2).
    B: 100 Hz, 28 s, mm, labels LTOE/RTOE/LHEE (sync point = LTOE)."""
    fs_a, fs_b = 240.0, 100.0
    t_a = np.arange(int(30 * fs_a)) / fs_a  # A clock = true time
    t_b = np.arange(int(28 * fs_b)) / fs_b
    true_b = OFFSET + (1 + drift) * t_b  # B samples in true (A) time, B starts later
    xa = np.zeros((len(t_a), 4, 3))
    for k in range(4):
        xa[:, k, 0] = true_signal(t_a) + 0.1 * k
        xa[:, k, 1] = 0.3 * k
        xa[:, k, 2] = true_signal(t_a + 3.0)
    xb = np.zeros((len(t_b), 3, 3))
    for k in range(3):
        xb[:, k, 0] = 1000 * (true_signal(true_b) + 0.4)  # mm, different offset
        xb[:, k, 1] = 100.0 * k
        xb[:, k, 2] = 1000 * true_signal(true_b + 3.0)
    if gap_b:
        xb[1000:1010, 0, :] = np.nan
    a = write_c3d(tmp_path / "trialX_cam_markerless.c3d", ["p0", "p1", "p2", "p3"], xa, fs_a, "m")
    b = write_c3d(tmp_path / "trialX_vicon.c3d", ["LTOE", "RTOE", "LHEE"], xb, fs_b, "mm")
    return a, b


def events_for(times_b: list[float], drift: float = DRIFT) -> list[tuple[str, str]]:
    """Exact event pairs (frame_A, frame_B) at given B times (B frames integer)."""
    rows = []
    for tb in times_b:
        fb = round(tb * 100)
        fa = (OFFSET + (1 + drift) * fb / 100) * 240
        rows.append((f"{fa:.6f}", str(fb)))
    return rows


# --------------------------------------------------------------------------- reading
def test_read_trial_metadata(tmp_path):
    a, b = make_pair(tmp_path)
    ta = smr.read_c3d_trial(a)
    tb = smr.read_c3d_trial(b)
    assert ta.rate == 240 and ta.n_frames == 7200 and ta.units == "m"
    assert ta.labels == ["p0", "p1", "p2", "p3"]
    assert tb.rate == 100 and tb.n_frames == 2800 and tb.units == "mm"
    assert tb.duration == pytest.approx(28.0)
    assert ta.marker_choices()[2] == "[2] p2"


def test_invalid_files(tmp_path):
    bad = tmp_path / "bad.c3d"
    bad.write_bytes(b"not a c3d")
    with pytest.raises(smr.SyncMultiRateError, match="Invalid or unreadable"):
        smr.read_c3d_trial(bad)
    with pytest.raises(smr.SyncMultiRateError, match="not found"):
        smr.read_c3d_trial(tmp_path / "missing.c3d")
    txt = tmp_path / "x.csv"
    txt.write_text("a")
    with pytest.raises(smr.SyncMultiRateError, match="Not a .c3d"):
        smr.read_c3d_trial(txt)


def test_resolve_marker(tmp_path):
    a, b = make_pair(tmp_path)
    ta, tb = smr.read_c3d_trial(a), smr.read_c3d_trial(b)
    assert smr.resolve_marker(tb, "LTOE") == 0
    assert smr.resolve_marker(tb, "rtoe") == 1
    assert smr.resolve_marker(ta, "2") == 2
    assert smr.resolve_marker(ta, "#2") == 2
    assert smr.resolve_marker(ta, "3", index_base=1) == 2
    assert smr.resolve_marker(ta, "[1] p1") == 1
    with pytest.raises(smr.SyncMultiRateError, match="not found"):
        smr.resolve_marker(tb, "RANK")
    with pytest.raises(smr.SyncMultiRateError, match="out of range"):
        smr.resolve_marker(ta, "15")


# --------------------------------------------------------------------------- model
def test_single_pair_offset_and_multi_pair_drift(tmp_path):
    a, b = make_pair(tmp_path)
    ta, tb = smr.read_c3d_trial(a), smr.read_c3d_trial(b)
    one = smr.parse_event_pairs(events_for([5.0]), ta, tb)
    m1 = smr.fit_event_model(one, 240, 100)
    assert m1.drift == 0
    assert m1.offset_s == pytest.approx(OFFSET + DRIFT * 5.0, abs=1e-9)

    pairs = smr.parse_event_pairs(events_for([2.0, 9.0, 15.5, 24.0]), ta, tb)
    m = smr.fit_event_model(pairs, 240, 100)
    assert m.offset_s == pytest.approx(OFFSET, abs=1e-9)
    assert m.drift == pytest.approx(DRIFT, rel=1e-6)
    res = smr.event_residuals(pairs, m, 240, 100)
    assert max(abs(r["residual_s"]) for r in res) < 1e-9


def test_event_validation(tmp_path):
    a, b = make_pair(tmp_path)
    ta, tb = smr.read_c3d_trial(a), smr.read_c3d_trial(b)
    assert smr.parse_event_pairs([("", ""), (None, None)], ta, tb) == []
    with pytest.raises(smr.SyncMultiRateError, match="fill both"):
        smr.parse_event_pairs([("10", "")], ta, tb)
    with pytest.raises(smr.SyncMultiRateError, match="out of range"):
        smr.parse_event_pairs([("10", "999999")], ta, tb)
    with pytest.raises(smr.SyncMultiRateError, match="numbers"):
        smr.parse_event_pairs([("abc", "1")], ta, tb)
    # 1-based frame numbering
    assert smr.parse_event_pairs([("1", "1")], ta, tb, frame_base=1) == [(0.0, 0.0)]
    with pytest.raises(smr.SyncMultiRateError, match="At least 1"):
        smr.build_plan(smr.SyncConfig(str(a), str(b)))


def test_xcorr_recovers_offset(tmp_path):
    a, b = make_pair(tmp_path, drift=0.0)
    ta, tb = smr.read_c3d_trial(a), smr.read_c3d_trial(b)
    res = smr.xcorr_offset(ta, "2", tb, "LTOE", axis="X")
    assert res.fs_used == 240
    assert res.offset_s == pytest.approx(OFFSET, abs=1.0 / 240)
    assert res.peak_corr > 0.99
    assert not res.inverted


def test_xcorr_inverted_polarity(tmp_path):
    a, b = make_pair(tmp_path, drift=0.0)
    ta, tb = smr.read_c3d_trial(a), smr.read_c3d_trial(b)
    tb.points[:, 0, 0] *= -1
    res = smr.xcorr_offset(ta, "p2", tb, "LTOE", allow_inverted=True)
    assert res.inverted
    assert res.offset_s == pytest.approx(OFFSET, abs=1.0 / 240)


# --------------------------------------------------------------------------- filter / resample
def test_butterworth_nan_aware():
    fs = 100.0
    t = np.arange(1000) / fs
    x = np.sin(2 * np.pi * 1 * t) + 0.3 * np.sin(2 * np.pi * 30 * t)
    x[400:420] = np.nan
    y, short = smr.butterworth_lowpass(x, fs, 6.0, 4)
    assert np.isnan(y[400:420]).all() and np.isfinite(y[:400]).all()
    assert short == 0
    core = slice(100, 350)
    assert np.max(np.abs(y[core] - np.sin(2 * np.pi * t[core]))) < 0.02
    with pytest.raises(smr.SyncMultiRateError, match="Nyquist"):
        smr.butterworth_lowpass(x, fs, 60.0, 4)


@pytest.mark.parametrize("method", ["cubic", "linear"])
def test_resample_up_and_down_keeps_gaps(method):
    fs = 100.0
    n = 500
    t = np.arange(n) / fs
    pts = np.zeros((n, 1, 3))
    pts[:, 0, 0] = np.sin(2 * np.pi * 0.7 * t)
    pts[200:205, 0, :] = np.nan
    for fs_out in (240.0, 30.0):
        q = np.arange(int((n - 1) / fs * fs_out) + 1) / fs_out
        out = smr.resample_points(pts, fs, q, method)
        in_gap = (q * fs > 199 + 1e-6) & (q * fs < 205 - 1e-6)
        assert np.isnan(out[in_gap, 0, 0]).all()
        ok = ~in_gap
        err = np.abs(out[ok, 0, 0] - np.sin(2 * np.pi * 0.7 * q[ok]))
        assert np.nanmax(err) < (1e-4 if method == "cubic" else 3e-3)
        assert np.isfinite(out[ok, 0, 0]).all()


# --------------------------------------------------------------------------- full plan
def test_plan_events_resample_equal_frames(tmp_path):
    a, b = make_pair(tmp_path, gap_b=True)
    cfg = smr.SyncConfig(
        str(a),
        str(b),
        events=events_for([2.0, 12.0, 24.0]),
        marker_a="2",
        marker_b="LTOE",
        target_rate="B",
        method="cubic",
    )
    plan = smr.build_plan(cfg)
    assert plan.n_frames_a == plan.n_frames_b
    assert plan.model.drift == pytest.approx(DRIFT, rel=1e-5)
    # intersection: B starts at OFFSET in A clock and also ends first
    assert plan.t_start == pytest.approx(OFFSET, abs=1e-6)
    assert plan.t_end == pytest.approx(OFFSET + (1 + DRIFT) * 2799 / 100, abs=1e-6)
    # B resampled in A clock equals the true signal (mm) at output times
    t_true = plan.t_start + plan.times_b
    yb = plan.points_b[:, 0, 0]
    ok = np.isfinite(yb)
    assert (~ok).sum() > 0  # the gap stayed missing, not bridged
    assert np.max(np.abs(yb[ok] - 1000 * (true_signal(t_true[ok]) + 0.4))) < 0.5  # mm
    ya = plan.points_a[:, 2, 0]
    assert np.max(np.abs(ya - (true_signal(t_true) + 0.2))) < 1e-4  # m


def test_plan_trim_options_and_errors(tmp_path):
    a, b = make_pair(tmp_path)
    ev = events_for([5.0, 20.0])
    p = smr.build_plan(
        smr.SyncConfig(
            str(a),
            str(b),
            events=ev,
            trim_start="event1",
            trim_end="frame",
            trim_end_frame=2000,
            trim_end_ref="B",
            target_rate=50.0,
            method="linear",
        )
    )
    assert p.t_start == pytest.approx(float(ev[0][0]) / 240)
    assert p.t_start + p.times_a[-1] <= p.model.b_to_a(2000 / 100) + 1e-9
    assert p.rate_out_a == p.rate_out_b == 50.0 and p.n_frames_a == p.n_frames_b
    p_a = smr.build_plan(smr.SyncConfig(str(a), str(b), events=ev, trim_start="A"))
    assert p_a.t_start == 0 and any("beyond" in w for w in p_a.warnings)
    assert np.isnan(p_a.points_b[0]).all()  # B has no data before OFFSET
    with pytest.raises(smr.SyncMultiRateError, match="No temporal intersection"):
        smr.build_plan(smr.SyncConfig(str(a), str(b), events=[("0", "2799")]))
    with pytest.raises(smr.SyncMultiRateError, match="after trim start"):
        smr.build_plan(
            smr.SyncConfig(
                str(a), str(b), events=ev, trim_end="frame", trim_end_frame=10, trim_end_ref="A"
            )
        )
    with pytest.raises(smr.SyncMultiRateError, match="needs one marker"):
        smr.build_plan(smr.SyncConfig(str(a), str(b), offset_source="xcorr"))


def test_plan_no_resample_native(tmp_path):
    a, b = make_pair(tmp_path)
    p = smr.build_plan(smr.SyncConfig(str(a), str(b), events=events_for([5.0]), resample=False))
    assert p.rate_out_a == 240 and p.rate_out_b == 100
    assert p.n_frames_a != p.n_frames_b
    assert any("native rate" in w for w in p.warnings)


# --------------------------------------------------------------------------- export
def test_export_roundtrip(tmp_path):
    a, b = make_pair(tmp_path)
    cfg = smr.SyncConfig(
        str(a),
        str(b),
        events=events_for([3.0, 21.0]),
        marker_a="p2",
        marker_b="LTOE",
        output_dir=str(tmp_path / "synced_trialX"),
    )
    plan = smr.build_plan(cfg)
    files = smr.export_plan(plan)
    names = {p.name for p in files.values()}
    assert names == {
        "trialX_cam_markerless_sync.c3d",
        "trialX_vicon_sync.c3d",
        "trialX_cam_markerless_sync.csv",
        "trialX_vicon_sync.csv",
        "sync_report.csv",
        "sync_plot.png",
    }
    ca = ezc3d.c3d(str(files["c3d_A"]))
    cb = ezc3d.c3d(str(files["c3d_B"]))
    assert ca["parameters"]["POINT"]["UNITS"]["value"] == ["m"]
    assert cb["parameters"]["POINT"]["LABELS"]["value"] == ["LTOE", "RTOE", "LHEE"]
    assert ca["data"]["points"].shape[2] == cb["data"]["points"].shape[2] == plan.n_frames_a
    assert cb["parameters"]["POINT"]["RATE"]["value"][0] == 100.0
    assert "VAILA_SYNC" in cb["parameters"]
    with files["csv_B"].open() as fh:
        rows = list(csv.reader(fh))
    assert rows[0][:5] == ["frame", "time_s", "LTOE_X", "LTOE_Y", "LTOE_Z"]
    assert len(rows) - 1 == plan.n_frames_b
    report = files["report"].read_text()
    for key in (
        "fs_A,240.0",
        "fs_B,100.0",
        "interpolation_method,cubic",
        "offset_s,",
        "drift,",
        "residual_s",
    ):
        assert key in report
    # second export never overwrites the first
    files2 = smr.export_plan(plan)
    assert files2["report"].parent != files["report"].parent


def test_default_names(tmp_path):
    assert (
        smr.default_base_name("x/d01_L_ah_c02_monomkless.c3d", "y/d01_L_ah_vicon.c3d") == "d01_L_ah"
    )
    assert smr.default_base_name("x/abc.c3d", "y/zzz.c3d") == "abc"


def test_cli_suggest_and_export(tmp_path, capsys):
    a, b = make_pair(tmp_path, drift=0.0)
    assert (
        smr.main(
            ["--a", str(a), "--b", str(b), "--marker-a", "2", "--marker-b", "LTOE", "--suggest"]
        )
        == 0
    )
    assert "offset = +1.85" in capsys.readouterr().out
    out = tmp_path / "cli_out"
    assert (
        smr.main(
            [
                "--a",
                str(a),
                "--b",
                str(b),
                "--event",
                "1000:300",
                "--rate",
                "A",
                "--no-c3d",
                "--output-dir",
                str(out),
            ]
        )
        == 0
    )
    assert (out / "trialX_vicon_sync.csv").exists() and not (out / "trialX_vicon_sync.c3d").exists()
    assert (
        smr.main(
            ["--a", str(a), "--b", str(b), "--marker-a", "99", "--marker-b", "LTOE", "--suggest"]
        )
        == 2
    )
