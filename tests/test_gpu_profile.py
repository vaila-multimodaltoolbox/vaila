"""
Tests for vaila.gpu_profile (per-machine GPU profile).

No GPU, no network, no real ~/.vaila: every test points VAILA_GPU_PROFILE at a temporary file and
detect_hardware() is monkeypatched. The only test that touches the machine calls nvidia-smi alone
(never torch.cuda) and is skipped when nvidia-smi is missing.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from vaila import gpu_profile as gp

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_DEFAULT = Path.home() / ".vaila" / "gpu_profile.json"

FAKE_HW = {
    "cuda": True,
    "gpu_name": "NVIDIA GeForce RTX 4090",
    "sm": "sm_89",
    "total_gib": 23.563,
    "free_gib": 22.7,
    "n_gpus": 1,
    "driver": "620.73.04",
    "torch_version": "2.13.0+cu129",
    "cuda_version": "12.9",
    "host_ram_total_gib": 64.0,
    "host_ram_available_gib": 40.0,
    "cpu_count": 24,
    "platform": "Linux-test",
    "python": "3.12.0",
}
CPU_HW = {
    **FAKE_HW,
    "cuda": False,
    "gpu_name": None,
    "sm": None,
    "total_gib": 0.0,
    "free_gib": None,
    "n_gpus": 0,
    "driver": None,
}


@pytest.fixture(autouse=True)
def profile_env(tmp_path, monkeypatch):
    """Every test writes to a temporary profile, never to ~/.vaila."""
    p = tmp_path / "gpu_profile.json"
    monkeypatch.setenv(gp.PROFILE_ENV, str(p))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    return p


@pytest.fixture
def fake_hw(monkeypatch):
    hw = dict(FAKE_HW)
    monkeypatch.setattr(gp, "detect_hardware", lambda: dict(hw))
    return hw


def cal(frames_peaks: list[tuple[int, float]], *, oom: set[int] | None = None, seconds=10.0):
    """Calibration dict in the real sam3_vram_calibration.json layout (per-chunk records)."""
    oom = oom or set()
    chunks = [
        {
            "gpu_name": "NVIDIA GeForce RTX 4090",
            "sm": "sm_89",
            "total_gib": 23.563,
            "free_gib_start": 22.709,
            "model_alloc_gib": 3.353,
            "model_load_peak_gib": 3.353,
            "frames": f,
            "session_frames": f,
            "peak_gib": peak,
            "seconds": seconds,
            "offload": False,
            "oom": f in oom,
        }
        for f, peak in frames_peaks
    ]
    return {
        "gpu_name": "NVIDIA GeForce RTX 4090",
        "model_load_peak_gib": 3.353,
        "frames": sum(f for f, _ in frames_peaks),
        "chunk_size": max(f for f, _ in frames_peaks),
        "chunks": chunks,
    }


def line(f: int, fixed: float = 2.0, slope_mib: float = 40.0) -> tuple[int, float]:
    return f, fixed + slope_mib / 1024.0 * f


# ---------------------------------------------------------------------------------------------
# detection
# ---------------------------------------------------------------------------------------------
def test_detect_without_torch_and_nvidia_smi(monkeypatch):
    monkeypatch.setattr(gp, "_query_nvidia_smi", lambda: None)
    monkeypatch.setattr(gp, "_probe_torch_gpus", lambda: None)
    monkeypatch.setattr(gp, "_torch_version", lambda: None)
    # Other tests may have imported torch; ``detect_hardware`` reads its CUDA version from
    # ``sys.modules``.  Hide it for this test only (restored automatically).
    monkeypatch.setitem(sys.modules, "torch", None)
    hw = gp.detect_hardware()
    assert hw["cuda"] is False
    assert hw["gpu_name"] is None and hw["sm"] is None
    assert hw["total_gib"] == 0.0 and hw["n_gpus"] == 0
    assert hw["torch_version"] is None and hw["cuda_version"] is None
    for key in (
        "free_gib",
        "driver",
        "host_ram_total_gib",
        "host_ram_available_gib",
        "cpu_count",
        "platform",
        "python",
    ):
        assert key in hw
    assert gp.fingerprint(hw) == "cpu|nosm|0GiB|notorch"
    assert gp.vram_class(hw["total_gib"]) == "<=8"


def test_parse_nvidia_smi_csv_and_visible_devices(monkeypatch):
    text = (
        "NVIDIA GeForce RTX 4090, 24564, 16424, 620.73.04, 8.9\n"
        "NVIDIA GeForce RTX 3060, 12288, 12000, 620.73.04, 8.6\n"
    )
    gpus = gp._parse_nvidia_smi_csv(text)
    assert gpus[0]["sm"] == "sm_89" and gpus[1]["sm"] == "sm_86"
    assert gpus[0]["total_gib"] == pytest.approx(23.988, abs=0.01)
    assert gpus[0]["free_gib"] == pytest.approx(16.039, abs=0.01)
    assert gp._parse_nvidia_smi_csv("garbage\n,,\n") == []
    # old driver without compute_cap
    assert gp._parse_nvidia_smi_csv("Tesla T4, 15360, 15000, 470.1")[0]["sm"] is None

    monkeypatch.setattr(gp, "_query_nvidia_smi", lambda: gpus)
    monkeypatch.setattr(gp, "_probe_torch_gpus", lambda: None)
    assert gp.detect_hardware()["gpu_name"].endswith("4090")
    assert gp.detect_hardware()["n_gpus"] == 2
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert gp.detect_hardware()["gpu_name"].endswith("3060")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert gp.detect_hardware()["cuda"] is False


def test_cuda_version_from_torch_suffix():
    assert gp._cuda_from_torch_version("2.13.0+cu130") == "13.0"
    assert gp._cuda_from_torch_version("2.13.0+cu129") == "12.9"
    assert gp._cuda_from_torch_version("2.4.0+cu118") == "11.8"
    assert gp._cuda_from_torch_version("2.13.0+cpu") is None
    assert gp._cuda_from_torch_version(None) is None


@pytest.mark.parametrize(
    ("total", "expected"),
    [
        (0, "<=8"),
        (7.6, "<=8"),
        (8.0, "<=8"),
        (9.77, "12"),
        (11.76, "12"),
        (15.6, "16"),
        (19.5, "24"),
        (23.563, "24"),
        (23.99, "24"),
        (31.8, "32"),
        (47.5, "48+"),
        (79.6, "48+"),
    ],
)
def test_vram_class(total, expected):
    assert gp.vram_class(total) == expected


def test_fingerprint_stable_and_private(monkeypatch):
    import getpass
    import socket

    fp = gp.fingerprint(FAKE_HW)
    assert fp == "NVIDIA GeForce RTX 4090|sm_89|24GiB|torch2.13"
    # volatile / personal-ish fields do not change it
    other = {**FAKE_HW, "free_gib": 1.0, "host_ram_available_gib": 1.0, "platform": "x"}
    assert gp.fingerprint(other) == fp
    # same card through nvidia-smi (23.99 GiB) or torch (23.563 GiB) gives the same key
    assert gp.fingerprint({**FAKE_HW, "total_gib": 23.99}) == fp
    # a torch minor upgrade is a different machine profile
    assert gp.fingerprint({**FAKE_HW, "torch_version": "2.14.1+cu130"}) != fp
    low = fp.lower()
    for private in (socket.gethostname(), getpass.getuser(), str(Path.home())):
        if private and len(private) > 3:
            assert private.lower() not in low
    assert "/" not in fp and "\\" not in fp


def test_import_does_not_import_torch():
    code = (
        "import importlib.util, sys;"
        f"s = importlib.util.spec_from_file_location('gp', r'{REPO_ROOT / 'vaila' / 'gpu_profile.py'}');"
        "m = importlib.util.module_from_spec(s); sys.modules['gp'] = m; s.loader.exec_module(m);"
        "assert 'torch' not in sys.modules; print('ok')"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"


@pytest.mark.skipif(shutil.which("nvidia-smi") is None, reason="nvidia-smi not installed")
def test_real_nvidia_smi_query_only():
    gpus = gp._query_nvidia_smi()  # nvidia-smi only: no torch, no CUDA context
    if gpus is None:
        pytest.skip("nvidia-smi present but reports no GPU")
    assert gpus[0]["total_gib"] > 0 and gpus[0]["gpu_name"]


# ---------------------------------------------------------------------------------------------
# file I/O
# ---------------------------------------------------------------------------------------------
def test_default_path_follows_env_and_home(profile_env, monkeypatch):
    assert gp.default_profile_path() == profile_env
    monkeypatch.delenv(gp.PROFILE_ENV)
    assert gp.default_profile_path() == Path.home() / ".vaila" / "gpu_profile.json"


def test_save_load_roundtrip_is_atomic(profile_env, monkeypatch):
    prof = gp.load_profile()
    assert prof == {"schema": gp.SCHEMA, "machines": {}}
    prof["machines"]["k"] = {"hardware": {}, "tasks": {}, "updated": "t"}
    gp.save_profile(prof)
    assert gp.load_profile() == prof
    assert [p.name for p in profile_env.parent.iterdir()] == [profile_env.name]  # no .tmp left

    # a failure during the final replace leaves the previous file intact and no temp behind
    before = profile_env.read_text()

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(gp.os, "replace", boom)
    with pytest.raises(OSError):
        gp.save_profile({"schema": gp.SCHEMA, "machines": {"other": {}}})
    monkeypatch.undo()
    assert profile_env.read_text() == before
    assert [p.name for p in profile_env.parent.iterdir()] == [profile_env.name]


@pytest.mark.parametrize(
    "content", ["{not json", '["list"]', '{"schema": "other", "machines": {}}']
)
def test_corrupted_profile_becomes_bad_backup(profile_env, content):
    profile_env.write_text(content)
    assert gp.load_profile() == {"schema": gp.SCHEMA, "machines": {}}
    bad = profile_env.with_name(profile_env.name + ".bad")
    assert bad.read_text() == content
    assert not profile_env.exists()


def test_record_detection_is_idempotent(profile_env, monkeypatch):
    hw = dict(FAKE_HW)
    monkeypatch.setattr(gp, "detect_hardware", lambda: dict(hw))
    e1 = gp.record_detection()
    first = profile_env.read_bytes()
    hw["free_gib"] = 3.0  # volatile: must not rewrite
    hw["host_ram_available_gib"] = 1.0
    e2 = gp.record_detection()
    assert profile_env.read_bytes() == first
    assert e1["hardware"] == e2["hardware"]
    assert "free_gib" not in e1["hardware"]
    prof = gp.load_profile()
    assert list(prof["machines"]) == [gp.fingerprint(FAKE_HW)]
    hw["driver"] = "999.0"  # a real change updates the same entry
    gp.record_detection()
    prof = gp.load_profile()
    assert len(prof["machines"]) == 1
    assert next(iter(prof["machines"].values()))["hardware"]["driver"] == "999.0"


def test_record_detection_without_gpu(fake_hw, monkeypatch):
    monkeypatch.setattr(gp, "detect_hardware", lambda: dict(CPU_HW))
    entry = gp.record_detection()
    assert entry["hardware"]["cuda"] is False


# ---------------------------------------------------------------------------------------------
# SAM 3 learning
# ---------------------------------------------------------------------------------------------
def test_linear_fit_recovers_parameters(fake_hw):
    state = gp.record_sam3_run(cal([line(32), line(64), line(96)]))
    fit = state["fit"]
    assert fit["fixed_gib"] == pytest.approx(2.0, abs=0.01)
    assert fit["slope_mib"] == pytest.approx(40.0, abs=0.5)
    assert fit["n_distinct"] == 3
    assert state["max_ok_frames"] == 96 and state["oom_frames"] is None
    assert state["model_load_peak_gib"] == pytest.approx(3.353)


def test_linear_fit_tolerates_noise(fake_hw):
    pts = [
        (f, p + d)
        for (f, p), d in zip(
            [line(32), line(64), line(96), line(128)], [0.03, -0.02, 0.02, -0.03], strict=True
        )
    ]
    fit = gp.record_sam3_run(cal(pts))["fit"]
    assert fit["fixed_gib"] == pytest.approx(2.0, abs=0.15)
    assert fit["slope_mib"] == pytest.approx(40.0, abs=4.0)


def test_single_size_keeps_only_peak_no_fit(fake_hw):
    state = gp.record_sam3_run(cal([(32, 5.4), (32, 5.7), (32, 5.5)]))
    assert state["fit"] is None
    assert state["max_ok_frames"] == 32
    obs = state["observations"]
    assert len(obs) == 1 and obs[0]["peak_gib"] == 5.7  # worst case of repeated chunks


def test_nearby_sizes_are_not_fitted(fake_hw):
    # 26 vs 32 frames: a slope through them is noise, so no fit
    assert gp.record_sam3_run(cal([line(32), line(26)]))["fit"] is None


def test_fit_accumulates_across_runs(fake_hw):
    gp.record_sam3_run(cal([line(32)]))
    state = gp.record_sam3_run(cal([line(64)]))
    assert state["runs"] == 2
    assert state["fit"]["slope_mib"] == pytest.approx(40.0, abs=0.5)


def test_oom_is_not_erased_by_smaller_success_but_relaxed_by_larger(fake_hw):
    s = gp.record_sam3_run(cal([line(32), (128, 0.0)], oom={128}))
    assert s["oom_frames"] == 128 and s["max_ok_frames"] == 32
    s = gp.record_sam3_run(cal([line(64)]))  # smaller success
    assert s["oom_frames"] == 128 and s["max_ok_frames"] == 64
    s = gp.record_sam3_run(cal([line(96), (160, 0.0)], oom={160}))
    assert s["oom_frames"] == 128  # still the smallest OOM
    s = gp.record_sam3_run(cal([line(144)]))  # larger than 128, smaller than 160
    assert s["oom_frames"] == 160 and s["max_ok_frames"] == 144
    # the OOM chunk's own record never enters the linear fit
    assert all(o["frames"] != 160 for o in s["observations"] if not o["oom"])


def test_failed_run_marks_largest_chunk_as_oom(fake_hw):
    s = gp.record_sam3_run(cal([line(32), line(64)]), ok=False)
    assert s["oom_frames"] == 64
    s = gp.record_sam3_run({"chunk_size": 200, "frames": 400}, ok=False)
    assert s["oom_frames"] == 64  # min kept; 200 recorded too
    assert 200 in s["oom_marks"]


def test_observations_capped_and_record_accepts_path(fake_hw, tmp_path):
    f = tmp_path / "sam3_vram_calibration.json"
    for i in range(70):
        f.write_text(json.dumps(cal([line(32 + i)])))
        state = gp.record_sam3_run(f)
    assert len(state["observations"]) == gp.MAX_OBSERVATIONS
    assert state["observations"][-1]["frames"] == 32 + 69
    assert state["max_ok_frames"] == 32 + 69


def test_aggregation_keeps_size_diversity_of_one_big_run(fake_hw):
    many = [line(32)] * 40 + [line(26)]
    state = gp.record_sam3_run(cal(many))
    assert len(state["observations"]) == 2  # one per (frames, oom), not one per chunk


# ---------------------------------------------------------------------------------------------
# recommendations
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("total", "expected"),
    [(6.0, 16), (11.7, 32), (15.6, 48), (23.563, 96), (31.8, 128), (47.5, 256)],
)
def test_recommend_class_defaults(total, expected):
    hw = {**FAKE_HW, "total_gib": total}
    rec = gp.recommend_sam3(hw)
    assert rec["chunk_size"] == expected
    assert rec["source"] == "class-default" and rec["next_probe"] is None
    assert gp.recommend_sam3(hw, n_frames=10)["chunk_size"] == 10


def test_recommend_is_pure_and_cpu_safe(profile_env):
    rec = gp.recommend_sam3(dict(CPU_HW))
    assert rec["source"] == "class-default" and rec["chunk_size"] == 16
    assert not profile_env.exists()


def test_recommend_learned_fit(fake_hw):
    gp.record_sam3_run(cal([line(32), line(64), line(96)]))
    rec = gp.recommend_sam3(fake_hw)
    # floor((0.88 * 23.563 - 2.0) * 1024 / 40) = 479 -> multiple of 8 -> 472
    assert rec["limit_fit"] == 479
    assert rec["chunk_size"] == 472 and rec["source"] == "learned"
    assert rec["next_probe"] == 120  # min(1.25 * 96, 479)
    assert gp.recommend_sam3(fake_hw, n_frames=426)["chunk_size"] == 426
    assert gp.recommend_sam3(fake_hw, n_frames=100)["next_probe"] == 100
    assert gp.recommend_sam3(fake_hw, n_frames=96)["next_probe"] is None
    # less free VRAM -> smaller limit
    small = gp.recommend_sam3(fake_hw, free_gib=10.0)
    assert small["chunk_size"] == 8 * (int((0.88 * 10 - 2.0) * 1024 / 40) // 8)
    assert small["chunk_size"] < rec["chunk_size"]


def test_recommend_next_probe_limited_by_fit(fake_hw):
    gp.record_sam3_run(cal([line(32), line(64), line(96)], oom=set()))
    rec = gp.recommend_sam3(fake_hw, free_gib=6.0)
    # limit_fit = floor((0.88*6 - 2) * 1024 / 40) = 83
    assert rec["limit_fit"] == 83
    assert rec["chunk_size"] == 80
    assert rec["next_probe"] is None  # 80 < max_ok 96: nothing to grow into


def test_recommend_caps_at_085_of_oom_and_floor_16(fake_hw):
    gp.record_sam3_run(cal([line(32), line(64), line(96), (200, 0.0)], oom={200}))
    rec = gp.recommend_sam3(fake_hw)
    assert rec["chunk_size"] <= 0.85 * 200 and rec["chunk_size"] == 168
    assert rec["cap_oom"] == 170
    assert rec["next_probe"] == 120

    # only an OOM, nothing proven: back off from it, never below 16
    gp.save_profile(gp._empty_profile())
    gp.record_sam3_run(cal([(40, 0.0)], oom={40}))
    assert gp.recommend_sam3(fake_hw)["chunk_size"] == 32
    gp.save_profile(gp._empty_profile())
    gp.record_sam3_run(cal([(18, 0.0)], oom={18}))
    assert gp.recommend_sam3(fake_hw)["chunk_size"] == 16
    gp.save_profile(gp._empty_profile())
    gp.record_sam3_run(cal([(10, 0.0)], oom={10}))
    assert gp.recommend_sam3(fake_hw)["chunk_size"] == 5  # OOM below the floor: half of it


def test_recommend_without_fit_uses_proven_chunk(fake_hw):
    gp.record_sam3_run(cal([line(64)]))
    rec = gp.recommend_sam3(fake_hw)
    assert rec["chunk_size"] == 64 and rec["source"] == "learned"
    assert rec["next_probe"] == 80  # 1.25 * 64
    gp.record_sam3_run(cal([(100, 0.0)], oom={100}))
    rec = gp.recommend_sam3(fake_hw)
    assert rec["chunk_size"] == 64
    assert rec["next_probe"] == 80  # min(80, 0.85 * 100)
    gp.record_sam3_run(cal([(70, 0.0)], oom={70}))
    rec = gp.recommend_sam3(fake_hw)
    assert rec["chunk_size"] == 59  # capped at floor(0.85 * 70)
    assert rec["next_probe"] is None


def test_recommend_growth_is_cautious_each_round(fake_hw):
    """next_probe never jumps more than 1.25x the largest proven chunk (chunk_size may, once a fit exists)."""
    gp.record_sam3_run(cal([line(32)]))
    proven = 32
    for _ in range(6):
        rec = gp.recommend_sam3(fake_hw)
        probe = rec["next_probe"]
        assert probe is not None and proven < probe <= 1.25 * proven
        assert probe % 8 == 0
        gp.record_sam3_run(cal([line(probe)]))
        proven = probe
    assert gp.recommend_sam3(fake_hw)["max_ok_frames"] == proven


# ---------------------------------------------------------------------------------------------
# hooks for other tools
# ---------------------------------------------------------------------------------------------
def test_record_task_run_and_recommend_batch(fake_hw):
    st = gp.record_task_run("yolo", {"batch": 16, "peak_gib": 6.1, "oom": False})
    assert st["runs"] == 1 and st["observations"][0]["batch"] == 16
    for i in range(70):
        st = gp.record_task_run("yolo", {"batch": i})
    assert len(st["observations"]) == gp.MAX_OBSERVATIONS
    with pytest.raises(TypeError):
        gp.record_task_run("yolo", {"bad": object()})
    for task, table in (("yolo", gp.YOLO_BATCH_BY_CLASS), ("sapiens2", gp.SAPIENS2_BATCH_BY_CLASS)):
        for total, cls in (
            (6, "<=8"),
            (11.7, "12"),
            (15.6, "16"),
            (23.5, "24"),
            (31.8, "32"),
            (47, "48+"),
        ):
            rec = gp.recommend_batch(task, {**FAKE_HW, "total_gib": total})
            assert rec["batch"] == table[cls] and rec["source"] == "class-default"
    assert [gp.YOLO_BATCH_BY_CLASS[c] for c in gp.VRAM_CLASSES] == [4, 8, 16, 32, 32, 64]
    assert [gp.SAPIENS2_BATCH_BY_CLASS[c] for c in gp.VRAM_CLASSES] == [1, 1, 2, 2, 4, 4]
    with pytest.raises(ValueError):
        gp.recommend_batch("nope", dict(FAKE_HW))


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------
def test_cli_detect_json_and_write(fake_hw, capsys, profile_env):
    assert gp.main(["detect", "--json"]) == 0
    out = capsys.readouterr().out
    assert json.loads(out)["gpu_name"] == "NVIDIA GeForce RTX 4090"
    assert not profile_env.exists()
    assert gp.main(["detect", "--write"]) == 0
    text = capsys.readouterr().out
    assert "RTX 4090" in text and "class 24" in text and "fingerprint" in text
    assert gp.fingerprint(FAKE_HW) in gp.load_profile()["machines"]


def test_cli_detect_without_gpu_exits_zero(monkeypatch, capsys, profile_env):
    monkeypatch.setattr(gp, "detect_hardware", lambda: dict(CPU_HW))
    assert gp.main(["detect", "--write"]) == 0
    assert "no CUDA GPU detected; CPU defaults will be used" in capsys.readouterr().out
    assert gp.main(["detect", "--json"]) == 0
    cap = capsys.readouterr()
    assert json.loads(cap.out)["cuda"] is False  # stdout stays pure JSON
    assert "no CUDA GPU detected" in cap.err


def test_cli_show_reset_only_this_machine(fake_hw, capsys, monkeypatch):
    assert gp.main(["show"]) == 0
    assert "no profile for this machine" in capsys.readouterr().out
    gp.record_detection()
    prof = gp.load_profile()
    prof["machines"]["other-gpu|sm_75|8GiB|torch2.0"] = {
        "hardware": {},
        "tasks": {},
        "updated": "t",
    }
    gp.save_profile(prof)
    assert gp.main(["show"]) == 0
    assert json.loads(capsys.readouterr().out)["fingerprint"] == gp.fingerprint(FAKE_HW)
    # without --yes and without a terminal: refuse
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert gp.main(["reset"]) == 2
    assert gp.fingerprint(FAKE_HW) in gp.load_profile()["machines"]
    assert gp.main(["reset", "--yes"]) == 0
    machines = gp.load_profile()["machines"]
    assert list(machines) == ["other-gpu|sm_75|8GiB|torch2.0"]
    assert gp.main(["reset", "--yes"]) == 0  # nothing left: still exit 0


def test_cli_record_real_format(fake_hw, capsys, tmp_path):
    f = tmp_path / "sam3_vram_calibration.json"
    f.write_text(json.dumps(cal([line(32), line(64), line(96)])))
    assert gp.main(["record", str(f)]) == 0
    out = capsys.readouterr().out
    assert "max_ok_frames=96" in out and "chunk_size=472" in out
    f.write_text(json.dumps(cal([(128, 0.0)], oom=set())))
    assert gp.main(["record", str(f), "--failed"]) == 0
    assert (
        gp.load_profile()["machines"][gp.fingerprint(FAKE_HW)]["tasks"]["sam3"]["oom_frames"] == 128
    )
    assert gp.main(["record", str(tmp_path / "missing.json")]) == 1
    assert "cannot read calibration" in capsys.readouterr().err


def test_cli_help():
    with pytest.raises(SystemExit) as exc:
        gp.main(["--help"])
    assert exc.value.code == 0


def test_cli_module_runs_as_script(tmp_path):
    env = {**os.environ, gp.PROFILE_ENV: str(tmp_path / "p.json"), "CUDA_VISIBLE_DEVICES": "-1"}
    r = subprocess.run(
        [sys.executable, str(REPO_ROOT / "vaila" / "gpu_profile.py"), "detect", "--json"],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["cuda"] is False


# ---------------------------------------------------------------------------------------------
# safety net: the real ~/.vaila must never be written
# ---------------------------------------------------------------------------------------------
def test_real_default_path_is_never_written(fake_hw, tmp_path):
    def snap():
        return (
            REAL_DEFAULT.exists(),
            REAL_DEFAULT.stat().st_mtime_ns if REAL_DEFAULT.exists() else None,
        )

    before = snap()
    assert gp.default_profile_path() != REAL_DEFAULT
    gp.record_detection()
    gp.record_sam3_run(cal([line(32), line(64)]))
    gp.record_task_run("yolo", {"batch": 8})
    gp.recommend_sam3(fake_hw)
    gp.main(["detect", "--write"])
    gp.main(["reset", "--yes"])
    assert snap() == before
    assert (
        not list(REAL_DEFAULT.parent.glob("gpu_profile.json.*"))
        if REAL_DEFAULT.parent.exists()
        else True
    )


@pytest.mark.parametrize("value", ["off", "0", "FALSE", "disabled"])
def test_profile_off_never_writes_a_file(monkeypatch, tmp_path, value):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(gp.PROFILE_ENV, value)
    assert gp.profile_disabled() is True
    gp.save_profile({"schema": "vaila_gpu_profile_v1", "machines": {}})
    gp.record_detection()
    assert list(tmp_path.iterdir()) == []
