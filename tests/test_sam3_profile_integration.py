"""
Project: vailá
Script: test_sam3_profile_integration.py
Author: Paulo Roberto Pereira Santiago
Update Date: 12 December 2026
Version: 0.4.19

The learned per-machine GPU profile (``vaila.gpu_profile``) inside the SAM 3 run: chunk choice,
one record per video written by the coordinator, failures that never break the run, and the
off switches (``VAILA_GPU_PROFILE=off`` / ``--no-gpu-profile``).

No GPU and no SAM 3: ``torch`` and the heavy steps are faked, ``gpu_profile.detect_hardware`` is
patched, and ``conftest.py`` points ``VAILA_GPU_PROFILE`` at a temporary file.
"""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path
from typing import Any

import pytest

import vaila.gpu_profile as gp
import vaila.vaila_sam as sam

GIB = 1024**3

HW: dict[str, Any] = {
    "cuda": True,
    "gpu_name": "Fake RTX 4090",
    "sm": "sm_89",
    "total_gib": 23.5,
    "free_gib": 22.0,
    "n_gpus": 1,
    "driver": "580.0",
    "torch_version": "2.13.0+cu130",
    "cuda_version": "13.0",
    "host_ram_total_gib": 64.0,
    "host_ram_available_gib": 50.0,
    "cpu_count": 16,
    "platform": "test",
    "python": "3.12",
}


def _fake_torch(monkeypatch: pytest.MonkeyPatch, total_gib: float, free_gib: float) -> None:
    props = types.SimpleNamespace(total_memory=int(total_gib * GIB), major=8, minor=9, name="Fake")
    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        current_device=lambda: 0,
        get_device_properties=lambda _d=0: props,
        mem_get_info=lambda _d=None: (int(free_gib * GIB), int(total_gib * GIB)),
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))


@pytest.fixture(autouse=True)
def _hardware(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gp, "detect_hardware", lambda: dict(HW))


def _teach(tmp_profile: Path | None = None) -> None:
    """Learn max_ok=200 and a linear fit (2.0 GiB + 30 MiB/frame) from two proven chunks."""
    cal = {
        "chunks": [
            {"session_frames": 100, "frames": 100, "peak_gib": 5.0, "seconds": 10.0},
            {"session_frames": 200, "frames": 200, "peak_gib": 8.0, "seconds": 20.0},
        ]
    }
    gp.record_sam3_run(cal, ok=True, path=tmp_profile)


def _video(tmp_path: Path, name: str = "clip.mp4") -> Path:
    video = tmp_path / name
    video.write_bytes(b"")
    return video


def _plan(video: Path, **kwargs: Any) -> dict[str, Any]:
    return sam._sam3_plan_video_path(video, max_input_frames=None, n_frames=2084, **kwargs)


# ------------------------------------------------------------------ (a) without a profile


def test_without_learning_chunk_is_the_estimator_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_torch(monkeypatch, 23.5, 22.0)
    plan = _plan(_video(tmp_path))
    profile = sam._sam3_vram_profile()
    assert profile is not None
    # estimator: class ceiling 256 -> 0.85 margin
    assert plan["chunk"] == sam._sam3_pick_chunk_size(profile) == int(256 * 0.85)
    assert plan["gpu_profile"]["source"] == "class-default"
    line = sam._sam3_gpu_banner_line(
        profile, frames=2084, chunk=plan["chunk"], offload=False, learned=plan["gpu_profile"]
    )
    assert "profile=class-default" in line
    assert "max_ok" not in line


# ------------------------------------------------------------------ (b) learned profile


def test_learned_profile_may_pass_the_class_ceiling_in_steps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_torch(monkeypatch, 23.5, 22.0)
    _teach()
    plan = _plan(_video(tmp_path))
    profile = sam._sam3_vram_profile()
    assert profile is not None
    estimator_chunk = sam._sam3_pick_chunk_size(profile)
    rec = plan["gpu_profile"]
    assert rec["source"] == "learned" and rec["max_ok_frames"] == 200
    assert rec["chunk_size"] > 400  # the fit alone would allow more
    # min(recommended, ceil8(2 x 200) = 400, hard cap of the free VRAM now)
    hard = int(0.85 * profile["budget_gib"] * 1024 / profile["per_frame_mib"])
    assert plan["chunk"] == min(400, hard)
    assert estimator_chunk < plan["chunk"] <= 400
    line = sam._sam3_gpu_banner_line(
        profile, frames=2084, chunk=plan["chunk"], offload=False, learned=rec
    )
    assert "profile=learned max_ok=200" in line
    assert f"next_probe={rec['next_probe']}" in line


def test_learned_profile_never_exceeds_twice_the_proven_chunk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_torch(monkeypatch, 23.5, 22.0)
    cal = {"chunks": [{"session_frames": 64, "frames": 64, "peak_gib": 3.0, "seconds": 5.0}]}
    gp.record_sam3_run(cal, ok=True)
    plan = _plan(_video(tmp_path))
    assert plan["gpu_profile"]["source"] == "learned"
    assert 16 <= plan["chunk"] <= 128


def test_learned_profile_is_capped_by_the_free_vram_now(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _teach()
    _fake_torch(monkeypatch, 23.5, 12.0)  # another process holds the rest of the card
    plan = _plan(_video(tmp_path))
    profile = sam._sam3_vram_profile()
    assert profile is not None
    hard = int(0.85 * profile["budget_gib"] * 1024 / profile["per_frame_mib"])
    assert plan["chunk"] == max(16, min(hard, 400))
    assert plan["chunk"] < 200


def test_learned_profile_never_goes_below_16_and_oom_hint_still_wins() -> None:
    profile = {
        "total_gib": 23.5,
        "free_gib": 8.0,
        "budget_gib": 0.3,
        "safe_frames": 16.0,
        "per_frame_mib": 29.81,
    }
    learned = {
        "source": "learned",
        "chunk_size": 400,
        "max_ok_frames": 200,
        "next_probe": 248,
        "limit_fit": 600,  # a linear fit exists: the extrapolated limit rules, in 2x steps
    }
    assert sam._sam3_pick_chunk_size(profile, learned=learned) == 16
    big = dict(profile, free_gib=22.0, budget_gib=15.6, safe_frames=256.0)
    assert sam._sam3_pick_chunk_size(big, learned=learned) == 400
    assert sam._sam3_pick_chunk_size(big, learned=learned, oom_hint=96) == 96


# ------------------------------------------------------------------ (c) explicit wins


def test_explicit_chunk_size_beats_the_learned_profile(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_torch(monkeypatch, 23.5, 22.0)
    _teach()
    plan = _plan(_video(tmp_path), chunk_size=24)
    assert plan["chunk"] == 24
    plan_forced = _plan(_video(tmp_path), chunk_size=1000, force_chunked=True)
    assert plan_forced["chunk"] == 1000
    profile = sam._sam3_vram_profile()
    learned = plan["gpu_profile"]
    assert sam._sam3_pick_chunk_size(profile, explicit=24, learned=learned) == 24


# ------------------------------------------------------------------ (d) one record per video


def _spy_record(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_record(calibration: Any, *, ok: bool = True, path: Any = None) -> dict[str, Any]:
        calls.append({"cal": calibration, "ok": ok, "pid": os.getpid()})
        return {
            "fit": {"fixed_gib": 2.0, "slope_mib": 30.0},
            "max_ok_frames": 128,
            "oom_frames": None,
        }

    monkeypatch.setattr(gp, "record_sam3_run", fake_record)
    return calls


def _drive_main(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    extra_argv: list[str],
    *,
    n_videos: int = 1,
    n_frames: int = 2084,
    chunked: tuple[bool, str] = (True, ""),
    chunk_writes: dict[str, Any] | None = None,
    child_rc: int = 0,
    child_writes: dict[str, Any] | None = None,
) -> tuple[list[list[str]], list[Path]]:
    """Run ``main()`` as the batch coordinator with every heavy step faked."""
    _fake_torch(monkeypatch, 23.5, 22.0)
    src = tmp_path / "videos"
    src.mkdir()
    for i in range(n_videos):
        _video(src, f"clip{i}.mp4")
    gpu_cmds: list[list[str]] = []
    chunk_dirs: list[Path] = []

    def fake_gpu(cmd: list[str], **_kw: object) -> object:
        gpu_cmds.append(list(cmd))
        if child_writes is not None:
            out = Path(cmd[cmd.index("--video-output-dir") + 1])
            (out / sam._SAM3_CALIBRATION_FILE).write_text(json.dumps(child_writes))
        return types.SimpleNamespace(returncode=child_rc)

    def fake_chunked(_video: Path, out_dir: Path, **_kw: object) -> tuple[bool, str]:
        chunk_dirs.append(out_dir)
        if chunk_writes is not None:
            (out_dir / sam._SAM3_CALIBRATION_FILE).write_text(json.dumps(chunk_writes))
        return chunked

    monkeypatch.setattr(sam, "_video_frame_count", lambda _p: n_frames)
    monkeypatch.setattr(sam, "run_isolated_gpu_subprocess", fake_gpu)
    monkeypatch.setattr(sam, "_process_video_chunked", fake_chunked)
    monkeypatch.setattr(sam, "validate_sam_run_complete", lambda *_a, **_k: (True, "complete"))
    monkeypatch.setattr(sam, "ensure_sam3_checkpoint", lambda *_a, **_k: None)
    monkeypatch.setattr(sam, "_sam3_guard_cuda_cli", lambda *_a, **_k: None)
    monkeypatch.setattr(sam, "_warn_host_ram_for_videos", lambda *_a, **_k: None)
    monkeypatch.setattr(sam, "_host_ram_adjusted_auto_max_frames", lambda *_a, **_k: None)
    monkeypatch.setattr(sam.importlib.util, "find_spec", lambda _name: object())
    monkeypatch.delenv("SAM3_MAX_FRAMES", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vaila_sam.py",
            "-i",
            str(src),
            "-o",
            str(tmp_path / "out"),
            "-t",
            "person",
            "--postprocess-points",
            "none",
            *extra_argv,
        ],
    )
    try:
        sam.main()
    except SystemExit as exc:
        assert exc.code in (0, 3, None), exc.code
    return gpu_cmds, chunk_dirs


GOOD_CHUNKS = {
    "chunks": [
        {"session_frames": 96, "frames": 96, "peak_gib": 4.5, "seconds": 8.0},
        {"session_frames": 128, "frames": 128, "peak_gib": 5.4, "seconds": 11.0},
    ]
}
OOM_ROW = {"session_frames": 400, "frames": 400, "peak_gib": 21.9, "oom": True, "seconds": 3.0}


def test_coordinator_records_once_per_video_after_chunked_success(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = _spy_record(monkeypatch)
    _gpu, chunk_dirs = _drive_main(monkeypatch, tmp_path, [], n_videos=2, chunk_writes=GOOD_CHUNKS)
    assert len(chunk_dirs) == 2
    assert len(calls) == 2  # one per video, not one per chunk
    assert all(c["ok"] is True and c["pid"] == os.getpid() for c in calls)
    assert [c["session_frames"] for c in calls[0]["cal"]["chunks"]] == [96, 128]
    out = capsys.readouterr().out
    assert out.count("[SAM3 profile] learned: fit=2.0+30.0MiB/frame max_ok=128 oom=none") == 2


def test_coordinator_records_once_after_a_single_pass_child(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _spy_record(monkeypatch)
    single = {"frames": 120, "session_frames": 120, "peak_gib": 5.0, "seconds": 9.0}
    gpu_cmds, chunk_dirs = _drive_main(
        monkeypatch, tmp_path, ["--no-auto-chunk"], child_writes=single
    )
    assert len(gpu_cmds) == 1 and "--no-chunked-fallback" in gpu_cmds[0]
    assert not chunk_dirs
    assert len(calls) == 1 and calls[0]["ok"] is True


def test_coordinator_records_oom_with_ok_false_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _spy_record(monkeypatch)
    failed = dict(GOOD_CHUNKS, chunks=[*GOOD_CHUNKS["chunks"], OOM_ROW])
    _drive_main(
        monkeypatch,
        tmp_path,
        [],
        chunked=(False, "All chunks failed: CUDA out of memory"),
        chunk_writes=failed,
    )
    assert len(calls) == 1
    assert calls[0]["ok"] is False
    assert any(c.get("oom") for c in calls[0]["cal"]["chunks"])


def test_oom_without_any_calibration_file_still_marks_the_attempted_chunk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _spy_record(monkeypatch)
    _drive_main(
        monkeypatch, tmp_path, [], chunked=(False, "chunk 1: CUDA out of memory"), chunk_writes=None
    )
    assert len(calls) == 1 and calls[0]["ok"] is False
    rows = calls[0]["cal"]["chunks"]
    assert len(rows) == 1 and rows[0]["oom"] is True and rows[0]["session_frames"] >= 16


def test_a_non_oom_failure_teaches_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = _spy_record(monkeypatch)
    _drive_main(monkeypatch, tmp_path, [], chunked=(False, "ffmpeg exited with 1"))
    assert calls == []


def test_oom_inside_a_successful_run_is_learned_with_ok_true(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A chunk that OOMed and was halved: the merged file carries the failed attempt."""
    calls = _spy_record(monkeypatch)
    merged = dict(GOOD_CHUNKS, failed_attempts=[OOM_ROW])
    _drive_main(monkeypatch, tmp_path, [], chunk_writes=merged)
    assert len(calls) == 1 and calls[0]["ok"] is True
    assert sum(1 for c in calls[0]["cal"]["chunks"] if c.get("oom")) == 1


def test_child_with_no_chunked_fallback_never_records(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _spy_record(monkeypatch)
    _fake_torch(monkeypatch, 23.5, 22.0)
    video = _video(tmp_path)
    out = tmp_path / "child_out"
    out.mkdir()
    (out / sam._SAM3_CALIBRATION_FILE).write_text(json.dumps(GOOD_CHUNKS))
    monkeypatch.setattr(sam, "run_sam3_on_video", lambda *_a, **_k: None)
    monkeypatch.setattr(sam, "_release_sam3_gpu_memory", lambda: None)
    monkeypatch.setattr(sam, "_video_frame_count", lambda _p: 100)
    ok, _msg = sam._process_one_video_with_oom_retry(
        video,
        out,
        text_prompt="person",
        frame_index=0,
        checkpoint=None,
        max_input_frames=0,
        save_overlay_mp4=False,
        save_mask_png=False,
        frame_by_frame_fallback=False,
        no_chunked_fallback=True,
    )
    assert ok is True
    assert calls == []


def test_in_process_coordinator_records_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``--no-isolate-batch`` / GUI path: ``_process_one_video_with_oom_retry`` is the coordinator."""
    calls = _spy_record(monkeypatch)
    _fake_torch(monkeypatch, 23.5, 22.0)
    video = _video(tmp_path)
    out = tmp_path / "out"
    out.mkdir()

    def fake_run(*_a: object, **_k: object) -> None:
        (out / sam._SAM3_CALIBRATION_FILE).write_text(json.dumps(GOOD_CHUNKS))

    monkeypatch.setattr(sam, "run_sam3_on_video", fake_run)
    monkeypatch.setattr(sam, "_release_sam3_gpu_memory", lambda: None)
    monkeypatch.setattr(sam, "_video_frame_count", lambda _p: 100)
    ok, _msg = sam._process_one_video_with_oom_retry(
        video,
        out,
        text_prompt="person",
        frame_index=0,
        checkpoint=None,
        max_input_frames=0,
        save_overlay_mp4=False,
        save_mask_png=False,
        frame_by_frame_fallback=False,
    )
    assert ok is True
    assert len(calls) == 1 and calls[0]["ok"] is True


def test_a_stale_calibration_file_from_an_older_run_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / sam._SAM3_CALIBRATION_FILE
    path.write_text(json.dumps(GOOD_CHUNKS))
    old = path.stat().st_mtime - 3600
    os.utime(path, (old, old))
    import time

    assert sam._sam3_profile_calibration(tmp_path, ok=True, since=time.time()) is None
    assert sam._sam3_profile_calibration(tmp_path, ok=True, since=None) is not None


def test_real_record_round_trip_prints_the_profile_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / sam._SAM3_CALIBRATION_FILE).write_text(json.dumps(GOOD_CHUNKS))
    sam._sam3_gpu_profile_record(tmp_path, ok=True)
    out = capsys.readouterr().out
    assert "[SAM3 profile] learned: fit=" in out
    assert "max_ok=128 oom=none next_probe=" in out
    assert Path(os.environ["VAILA_GPU_PROFILE"]).is_file()


# ------------------------------------------------------------------ (e) the profile never breaks a run


def test_profile_failures_do_not_break_planning_or_recording(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _fake_torch(monkeypatch, 23.5, 22.0)

    def boom(*_a: object, **_k: object) -> None:
        raise RuntimeError("profile exploded")

    monkeypatch.setattr(gp, "record_detection", boom)
    monkeypatch.setattr(gp, "recommend_sam3", boom)
    monkeypatch.setattr(gp, "record_sam3_run", boom)
    plan = _plan(_video(tmp_path))
    assert plan["path"] == "chunked" and plan["gpu_profile"] is None
    assert plan["chunk"] == int(256 * 0.85)  # the estimator carried on
    (tmp_path / sam._SAM3_CALIBRATION_FILE).write_text(json.dumps(GOOD_CHUNKS))
    sam._sam3_gpu_profile_record(tmp_path, ok=True)  # must not raise
    out = capsys.readouterr().out
    assert "[SAM3 profile] unavailable (RuntimeError: profile exploded)" in out
    assert "[SAM3 profile] not recorded (RuntimeError: profile exploded)" in out


def test_missing_gpu_profile_module_is_tolerated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _fake_torch(monkeypatch, 23.5, 22.0)

    def no_module() -> Any:
        raise ImportError("no gpu_profile here")

    monkeypatch.setattr(sam, "_sam3_gpu_profile_module", no_module)
    plan = _plan(_video(tmp_path))
    assert plan["gpu_profile"] is None and plan["chunk"] == int(256 * 0.85)
    assert "[SAM3 profile] unavailable" in capsys.readouterr().out


def test_failing_profile_does_not_stop_the_coordinator(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(gp, "record_detection", boom)
    monkeypatch.setattr(gp, "record_sam3_run", boom)
    _gpu, chunk_dirs = _drive_main(monkeypatch, tmp_path, [], chunk_writes=GOOD_CHUNKS)
    assert len(chunk_dirs) == 1  # the video was still processed
    assert "[SAM3 profile]" in capsys.readouterr().out


# ------------------------------------------------------------------ (f) off switches


def _no_profile_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []
    for name in ("record_detection", "recommend_sam3", "record_sam3_run", "load_profile"):

        def spy(*_a: object, _n: str = name, **_k: object) -> dict[str, Any]:
            seen.append(_n)
            return {}

        monkeypatch.setattr(gp, name, spy)
    return seen


@pytest.mark.parametrize("word", ["off", "OFF", "0", "false", "none"])
def test_env_off_disables_reading_and_writing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, word: str
) -> None:
    seen = _no_profile_calls(monkeypatch)
    monkeypatch.setenv("VAILA_GPU_PROFILE", word)
    _gpu, chunk_dirs = _drive_main(monkeypatch, tmp_path, [], chunk_writes=GOOD_CHUNKS)
    assert len(chunk_dirs) == 1
    assert seen == []
    assert not Path("off").exists() and not Path(word).exists()


def test_flag_no_gpu_profile_disables_reading_and_writing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _no_profile_calls(monkeypatch)
    profile_file = Path(os.environ["VAILA_GPU_PROFILE"])
    _gpu, chunk_dirs = _drive_main(
        monkeypatch, tmp_path, ["--no-gpu-profile"], chunk_writes=GOOD_CHUNKS
    )
    assert len(chunk_dirs) == 1
    assert seen == []
    assert not profile_file.exists()
    assert sam._SAM3_GPU_PROFILE_FLAG_OFF is True


def test_flag_is_reset_on_the_next_main_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    _drive_main(monkeypatch, first, ["--no-gpu-profile"], chunk_writes=GOOD_CHUNKS)
    assert sam._SAM3_GPU_PROFILE_FLAG_OFF is True
    _drive_main(monkeypatch, second, [], chunk_writes=GOOD_CHUNKS)
    assert sam._SAM3_GPU_PROFILE_FLAG_OFF is False


def test_cli_exposes_the_new_flag_in_english(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["vaila_sam.py", "--help"])
    with pytest.raises(SystemExit):
        sam.main()
    out = " ".join(capsys.readouterr().out.split())
    assert "--no-gpu-profile" in out
    assert "learned per-machine GPU profile" in out


# ------------------------------------------------------------------ (g) the real profile is untouched


def test_suite_never_writes_the_real_profile(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    real = Path.home() / ".vaila" / "gpu_profile.json"

    def state() -> tuple[bool, int | None]:
        return (real.exists(), real.stat().st_mtime_ns if real.exists() else None)

    before = state()
    env_path = Path(os.environ["VAILA_GPU_PROFILE"])
    assert env_path != real and real.parent not in env_path.parents
    assert gp.default_profile_path() == env_path
    _fake_torch(monkeypatch, 23.5, 22.0)
    _teach()
    (tmp_path / sam._SAM3_CALIBRATION_FILE).write_text(json.dumps(GOOD_CHUNKS))
    sam._sam3_gpu_profile_record(tmp_path, ok=True)
    assert env_path.is_file()  # written, but in the temporary location
    assert state() == before


def test_oom_text_detection_accepts_the_chunking_sentinel() -> None:
    assert sam._sam3_text_is_oom(sam._sam3_needs_chunking_message("anything"))
    assert sam._sam3_text_is_oom("CUDA Out Of Memory")
    assert not sam._sam3_text_is_oom("ffmpeg exited with 1")


# ------------------------------------------------------------------ growth by steps and proven single pass


def _learn(frames: int, peak_gib: float, *, oom: bool = False) -> None:
    row: dict[str, Any] = {"session_frames": frames, "frames": frames, "seconds": 10.0}
    if oom:
        row["oom"] = True
    else:
        row["peak_gib"] = peak_gib
    gp.record_sam3_run({"chunks": [row]}, ok=not oom)


def _plan_n(video: Path, n_frames: int, **kwargs: Any) -> dict[str, Any]:
    return sam._sam3_plan_video_path(video, max_input_frames=None, n_frames=n_frames, **kwargs)


def test_no_fit_grows_to_next_probe_instead_of_repeating_the_proven_chunk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_torch(monkeypatch, 23.5, 22.0)
    _learn(217, 10.76)
    plan = _plan_n(_video(tmp_path), 400)
    rec = plan["gpu_profile"]
    assert rec["max_ok_frames"] == 217 and rec["next_probe"] == 264
    assert rec["chunk_size"] == 217  # the module alone would repeat the proven size
    assert plan["path"] == "chunked" and plan["chunk"] == 264
    # never more than the clip itself
    assert _plan_n(_video(tmp_path, "b.mp4"), 250, force_chunked=True)["chunk"] == 250


def test_known_oom_caps_the_chunk_at_085_of_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_torch(monkeypatch, 23.5, 22.0)
    _learn(217, 10.76)
    _learn(250, 0.0, oom=True)
    plan = _plan_n(_video(tmp_path), 400)
    assert plan["gpu_profile"]["oom_frames"] == 250
    assert 16 <= plan["chunk"] <= int(0.85 * 250) == 212


def test_proven_single_pass_keeps_every_frame(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _fake_torch(monkeypatch, 23.5, 22.0)
    _learn(400, 13.5)
    plan = _plan_n(_video(tmp_path), 400)
    assert plan["path"] == "single-pass" and plan["max_frames"] == 400
    assert "proven by profile: max_ok=400" in plan["reason"]
    sam._sam3_announce_plan(plan, print)
    out = capsys.readouterr().out
    assert "[SAM3] path=single-pass frames=400" in out and "proven by profile: max_ok=400" in out
    # a clip shorter than what was proven also qualifies; a longer one does not
    assert _plan_n(_video(tmp_path, "s.mp4"), 300)["path"] == "single-pass"
    assert _plan_n(_video(tmp_path, "l.mp4"), 600)["path"] == "chunked"


def test_proven_single_pass_needs_the_vram_to_fit_now(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _learn(400, 13.5)
    _fake_torch(monkeypatch, 23.5, 12.0)  # the card is shared right now
    assert _plan_n(_video(tmp_path), 400)["path"] == "chunked"


def test_clip_longer_than_proven_keeps_chunks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_torch(monkeypatch, 23.5, 22.0)
    _learn(217, 10.76)
    plan = _plan_n(_video(tmp_path), 400)
    assert plan["path"] == "chunked" and plan["max_frames"] is None


def test_explicit_options_beat_the_proven_single_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_torch(monkeypatch, 23.5, 22.0)
    _learn(400, 13.5)
    video = _video(tmp_path)
    assert _plan_n(video, 400, force_chunked=True)["path"] == "chunked"
    forced = _plan_n(video, 400, force_chunked=True, chunk_size=80)
    assert forced["chunk"] == 80
    no_auto = _plan_n(video, 400, no_auto_chunk=True)
    assert no_auto["path"] == "single-pass" and no_auto["max_frames"] is None
    sized = _plan_n(video, 400, chunk_size=64)
    assert sized["path"] == "chunked" and sized["chunk"] == 64
    explicit_frames = _plan_n(video, 400, max_frames_explicit=True)
    assert explicit_frames["path"] == "single-pass" and explicit_frames["max_frames"] is None


def test_proven_single_pass_sends_every_frame_to_the_child_and_the_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_torch(monkeypatch, 23.5, 22.0)
    _learn(400, 13.5)
    gpu_cmds, chunk_dirs = _drive_main(monkeypatch, tmp_path, [], n_frames=400)
    assert not chunk_dirs and len(gpu_cmds) == 1
    cmd = gpu_cmds[0]
    assert cmd[cmd.index("--max-frames") + 1] == "400"


def test_oom_at_the_probe_size_is_remembered_and_the_next_run_backs_off(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_torch(monkeypatch, 23.5, 22.0)
    _learn(217, 10.76)
    first = _plan_n(_video(tmp_path), 400)
    probe = first["chunk"]
    assert probe == 264
    # that run OOMed at the probe size: the coordinator records ok=False with the OOM row
    out = tmp_path / "run1"
    out.mkdir()
    oom_row = {"session_frames": probe, "frames": probe, "oom": True, "seconds": 5.0}
    (out / sam._SAM3_CALIBRATION_FILE).write_text(json.dumps({"chunks": [oom_row]}))
    sam._sam3_gpu_profile_record(out, ok=False)
    second = _plan_n(_video(tmp_path, "b.mp4"), 400)
    assert second["gpu_profile"]["oom_frames"] == probe
    assert second["chunk"] <= int(0.85 * probe)  # 224
    assert second["chunk"] >= 217  # not below what was proven, the limit allows it


def test_in_process_proven_single_pass_passes_every_frame_to_sam(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_torch(monkeypatch, 23.5, 22.0)
    _learn(400, 13.5)
    seen: list[Any] = []
    monkeypatch.setattr(sam, "run_sam3_on_video", lambda *_a, **k: seen.append(k))
    monkeypatch.setattr(sam, "_release_sam3_gpu_memory", lambda: None)
    monkeypatch.setattr(sam, "_video_frame_count", lambda _p: 400)
    out = tmp_path / "out"
    out.mkdir()
    ok, _msg = sam._process_one_video_with_oom_retry(
        _video(tmp_path),
        out,
        text_prompt="person",
        frame_index=0,
        checkpoint=None,
        max_input_frames=None,
        save_overlay_mp4=False,
        save_mask_png=False,
        frame_by_frame_fallback=False,
    )
    assert ok is True
    assert seen and seen[0]["max_input_frames"] == 400
