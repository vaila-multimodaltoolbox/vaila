"""Tests for the SAM 3 VRAM plan (estimator, OOM routing, chunk sizing, offload).

Project: vailá
Created: 12 December 2026
Version: 0.4.19

No GPU needed: ``torch`` is replaced by a tiny fake in ``sys.modules`` and
``run_sam3_on_video`` / ``_process_video_chunked`` are faked, so these tests run
anywhere (CI, CPU laptops) and never touch a real SAM 3 session.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

import vaila.vaila_sam as sam

GIB = 1024**3


def _fake_torch(
    monkeypatch: pytest.MonkeyPatch,
    total_gib: float,
    free_gib: float,
    *,
    name: str = "Fake GPU",
    major: int = 8,
    minor: int = 9,
    available: bool = True,
) -> None:
    """Install a fake ``torch`` exposing only what the VRAM planners read."""
    props = types.SimpleNamespace(
        total_memory=int(total_gib * GIB), major=major, minor=minor, name=name
    )
    cuda = types.SimpleNamespace(
        is_available=lambda: available,
        current_device=lambda: 0,
        get_device_properties=lambda _d=0: props,
        get_device_name=lambda _d=0: name,
        get_device_capability=lambda _d=0: (major, minor),
        mem_get_info=lambda _d=None: (int(free_gib * GIB), int(total_gib * GIB)),
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))


def _profile(total_gib: float, free_gib: float, safe_frames: int) -> dict[str, float]:
    return {"total_gib": total_gib, "free_gib": free_gib, "safe_frames": float(safe_frames)}


# --------------------------------------------------------------------------- (a) estimator


@pytest.mark.parametrize(
    ("total_gib", "free_gib"),
    [(8.0, 7.2), (12.0, 11.0), (24.0, 23.0), (32.0, 29.6)],
)
def test_estimator_never_absurd(
    monkeypatch: pytest.MonkeyPatch, total_gib: float, free_gib: float
) -> None:
    _fake_torch(monkeypatch, total_gib, free_gib)
    prof = sam._sam3_vram_profile()
    assert prof is not None
    safe = int(prof["safe_frames"])
    assert safe >= 16
    # 32 GiB / 29.6 GiB free used to give ~6300 frames (3.6 MiB per frame).
    assert safe <= 400


def test_estimator_grows_with_vram(monkeypatch: pytest.MonkeyPatch) -> None:
    values: list[int] = []
    for total, free in [(8.0, 7.2), (12.0, 11.0), (24.0, 23.0), (32.0, 29.6)]:
        _fake_torch(monkeypatch, total, free)
        prof = sam._sam3_vram_profile()
        assert prof is not None
        values.append(int(prof["safe_frames"]))
    assert values == sorted(values)
    assert len(set(values)) == len(values), values
    # 32 GiB must give "a few hundred", not thousands.
    assert 100 <= values[-1] <= 400


def test_estimator_uses_exact_image_cost_and_keeps_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_torch(monkeypatch, 32.0, 29.6, name="NVIDIA GeForce RTX 5090", major=12, minor=0)
    prof = sam._sam3_vram_profile()
    assert prof is not None
    for key in (
        "total_gib",
        "free_gib",
        "budget_gib",
        "safe_frames",
        "model_gib",
        "processing_gib",
        "headroom_gib",
        "per_frame_mib",
    ):
        assert key in prof
    assert prof["image_mib"] == pytest.approx(1008 * 1008 * 3 * 2 / 1024**2)
    assert prof["tracked_mib"] > 0
    assert prof["per_frame_mib"] == pytest.approx(prof["image_mib"] + prof["tracked_mib"])
    raw = int(prof["budget_gib"] * 1024 / prof["per_frame_mib"])
    # The measured per-frame cost makes the budget math generous; the class ceiling binds.
    assert prof["safe_frames"] == max(16, min(raw, sam._sam3_vram_class_ceiling(32.0)))
    assert prof["gpu_name"] == "NVIDIA GeForce RTX 5090"
    assert prof["sm"] == "sm_120"


def test_estimator_without_cuda_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_torch(monkeypatch, 24.0, 23.0, available=False)
    assert sam._sam3_vram_profile() is None


def test_runtime_banner_keeps_safe_auto_frames_text() -> None:
    src = Path(sam.__file__).read_text(encoding="utf-8")
    assert "safe auto frames=" in src


# --------------------------------------------------------------------------- (b)/(c) OOM routing


def _stub_retry_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    n_frames: int,
    run_exc: BaseException,
    total_gib: float = 32.0,
    free_gib: float = 29.6,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Fake torch + ``run_sam3_on_video`` (always OOMs) + ``_process_video_chunked``."""
    _fake_torch(monkeypatch, total_gib, free_gib)
    run_calls: list[dict[str, object]] = []
    chunk_calls: list[dict[str, object]] = []

    def fake_run(*_args: object, **kwargs: object) -> None:
        run_calls.append(dict(kwargs))
        raise run_exc

    def fake_chunked(*_args: object, **kwargs: object) -> tuple[bool, str]:
        chunk_calls.append(dict(kwargs))
        return True, ""

    def must_not_recode(*_a: object, **_k: object) -> object:
        raise AssertionError("no recode / ffmpeg on the OOM path")

    monkeypatch.setattr(sam, "run_sam3_on_video", fake_run)
    monkeypatch.setattr(sam, "_process_video_chunked", fake_chunked)
    monkeypatch.setattr(sam, "_release_sam3_gpu_memory", lambda: None)
    monkeypatch.setattr(sam, "_video_frame_count", lambda _p: n_frames)
    monkeypatch.setattr(sam, "_maybe_downscale_video_long_edge", must_not_recode)
    monkeypatch.setattr(sam.subprocess, "run", must_not_recode)
    monkeypatch.setattr(sam.subprocess, "Popen", must_not_recode)
    return run_calls, chunk_calls


def _oom_exception(last_propagated: int) -> BaseException:
    """The exception ``run_sam3_on_video`` raises on a propagation OOM."""
    cls = getattr(sam, "_Sam3PropagationOOM", None)
    if cls is not None:
        return cls("CUDA out of memory during propagation", last_propagated=last_propagated)
    return RuntimeError("CUDA out of memory while propagating (legacy shape)")


def test_propagation_oom_runs_once_and_goes_to_chunks_with_hint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video = tmp_path / "v.mp4"
    video.write_bytes(b"")
    run_calls, chunk_calls = _stub_retry_env(
        monkeypatch, n_frames=2084, run_exc=_oom_exception(148)
    )
    ok, _msg = sam._process_one_video_with_oom_retry(
        video,
        tmp_path / "out",
        text_prompt="person",
        frame_index=0,
        checkpoint=None,
        max_input_frames=0,  # explicit full clip: the single pass is legitimately tried
        save_overlay_mp4=False,
        save_mask_png=False,
        frame_by_frame_fallback=False,
    )
    assert ok is True
    # (b) exactly one in-process attempt; no 1280/960/640/512 long-edge cascade.
    assert len(run_calls) == 1
    assert all(c.get("max_input_long_edge") in (None, 0) for c in run_calls)
    assert len(chunk_calls) == 1
    # 0.7 * 148 = 103.6 -> 103
    assert chunk_calls[0]["oom_chunk_hint"] == 103


def test_propagation_oom_auto_mode_no_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video = tmp_path / "v.mp4"
    video.write_bytes(b"")
    run_calls, chunk_calls = _stub_retry_env(
        monkeypatch, n_frames=2084, run_exc=_oom_exception(148)
    )
    ok, _ = sam._process_one_video_with_oom_retry(
        video,
        tmp_path / "out",
        text_prompt="person",
        frame_index=0,
        checkpoint=None,
        max_input_frames=None,
        save_overlay_mp4=False,
        save_mask_png=False,
        frame_by_frame_fallback=False,
        no_auto_chunk=True,  # force the single pass so the OOM path is exercised
    )
    assert ok is True
    assert len(run_calls) == 1
    assert len(chunk_calls) == 1
    assert chunk_calls[0]["oom_chunk_hint"] == 103


def test_plain_cuda_oom_at_load_also_has_no_in_process_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """OOM in start_session (nothing propagated) leaves orphan tensors: never retry here."""
    video = tmp_path / "v.mp4"
    video.write_bytes(b"")
    run_calls, chunk_calls = _stub_retry_env(
        monkeypatch,
        n_frames=2084,
        run_exc=RuntimeError("CUDA out of memory while loading the video into SAM3."),
    )
    ok, _ = sam._process_one_video_with_oom_retry(
        video,
        tmp_path / "out",
        text_prompt="person",
        frame_index=0,
        checkpoint=None,
        max_input_frames=0,
        save_overlay_mp4=False,
        save_mask_png=False,
        frame_by_frame_fallback=False,
    )
    assert ok is True
    assert len(run_calls) == 1
    assert len(chunk_calls) == 1
    assert chunk_calls[0].get("oom_chunk_hint") is None


def test_child_oom_writes_hint_file_and_returns_sentinel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video = tmp_path / "v.mp4"
    video.write_bytes(b"")
    out = tmp_path / "out"
    run_calls, chunk_calls = _stub_retry_env(
        monkeypatch, n_frames=2084, run_exc=_oom_exception(148)
    )
    ok, err = sam._process_one_video_with_oom_retry(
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
    assert ok is False
    assert sam._is_sam3_needs_chunking_error(err)
    assert len(run_calls) == 1
    assert chunk_calls == []
    hint_file = out / "_sam3_chunk_hint.json"
    assert hint_file.is_file()
    assert json.loads(hint_file.read_text(encoding="utf-8"))["chunk_hint"] == 103
    assert sam._sam3_read_chunk_hint(out) == 103
    assert not hint_file.exists()  # reading consumes it


class _FakeOOMError(RuntimeError):
    """Named like torch's exception so ``_is_cuda_oom_error`` recognises it."""


_FakeOOMError.__name__ = "OutOfMemoryError"


class _FakePredictor:
    def __init__(self, n_ok: int) -> None:
        self.n_ok = n_ok

    def handle_stream_request(self, _req: dict) -> object:
        for i in range(self.n_ok):
            yield {"frame_index": i, "outputs": {"i": i}}
        raise _FakeOOMError("CUDA out of memory. Tried to allocate 20.00 MiB")


def test_stream_propagation_counts_frames_at_oom(monkeypatch: pytest.MonkeyPatch) -> None:
    import contextlib

    monkeypatch.setattr(sam, "_sam_frame_outputs_to_numpy", lambda raw: raw)
    outputs: dict[int, dict] = {}
    with pytest.raises(sam._Sam3PropagationOOM) as info:
        sam._sam3_stream_propagation(
            _FakePredictor(148),
            {"type": "propagate_in_video"},
            outputs,
            contextlib.nullcontext(),
            session_frames=2084,
            max_input_frames=0,
            max_input_long_edge=1920,
        )
    exc = info.value
    assert exc.last_propagated == 148
    assert exc.chunk_hint == 103
    assert isinstance(exc, sam._Sam3NeedsChunkedFallback)  # existing handlers stop the ladders
    assert sam._SAM3_NEEDS_CHUNKING_SENTINEL in str(exc)
    assert len(outputs) == 148


def test_chunk_hint_math() -> None:
    assert sam._sam3_chunk_hint_from_oom(148) == 103
    assert sam._sam3_chunk_hint_from_oom(20) == 16  # floor
    assert sam._sam3_chunk_hint_from_oom(0) is None  # nothing propagated: no hint
    assert sam._sam3_chunk_hint_from_oom(None) is None


def test_chunk_subprocess_does_not_force_a_1280_recode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """(c) the chunk children used to be forced to 1280px: a useless recode on 1080p."""
    _fake_torch(monkeypatch, 24.0, 23.0)
    video = tmp_path / "video.mp4"
    video.write_bytes(b"")
    chunk = tmp_path / "chunk.mp4"
    chunk.write_bytes(b"")
    cmds: list[list[str]] = []

    def fake_gpu(cmd: list[str], **_kw: object) -> object:
        cmds.append(list(cmd))
        return types.SimpleNamespace(returncode=sam.EXIT_NEEDS_CHUNKING)

    monkeypatch.setattr(sam, "_video_frame_count", lambda _p: 16)
    monkeypatch.setattr(sam, "_split_video_into_chunks", lambda *_a, **_k: [(chunk, 0, 16)])
    monkeypatch.setattr(sam, "run_isolated_gpu_subprocess", fake_gpu)
    sam._process_video_chunked(
        video,
        tmp_path / "out",
        text_prompt="person",
        frame_index=0,
        checkpoint=None,
        max_input_frames=None,
        save_overlay_mp4=False,
        save_mask_png=False,
        chunk_size=16,
    )
    assert cmds
    cmd = cmds[0]
    assert cmd[cmd.index("--max-input-long-edge") + 1] != "1280"


# --------------------------------------------------------------------------- (d) chunk size


def test_chunk_size_floor_and_small_gpu_cap() -> None:
    small = _profile(12.0, 11.0, 300)
    assert sam._sam3_pick_chunk_size(small) == 48  # < 16 GiB capped at 48
    assert sam._sam3_pick_chunk_size(_profile(8.0, 7.2, 16)) == 16
    assert sam._sam3_pick_chunk_size(_profile(8.0, 7.2, 5)) == 16  # floor
    assert sam._sam3_pick_chunk_size(small, oom_hint=10) == 16  # floor beats a tiny hint
    assert sam._sam3_pick_chunk_size(None) == 48  # no probe: old default


def test_chunk_size_large_gpu_uses_estimator_with_margin_and_hint() -> None:
    big = _profile(24.0, 23.0, 212)
    assert sam._sam3_pick_chunk_size(big) == int(212 * 0.85)  # 180
    assert sam._sam3_pick_chunk_size(big, oom_hint=103) == 103
    assert sam._sam3_pick_chunk_size(big, oom_hint=900) == int(212 * 0.85)


def test_explicit_chunk_size_always_wins() -> None:
    big = _profile(24.0, 23.0, 212)
    assert sam._sam3_pick_chunk_size(big, explicit=500) == 500
    assert sam._sam3_pick_chunk_size(big, oom_hint=50, explicit=500) == 500
    assert sam._sam3_pick_chunk_size(_profile(8.0, 7.2, 16), explicit=200) == 200


# --------------------------------------------------------------------------- (e) auto chunk plan


def test_plan_goes_chunked_when_clip_exceeds_safe_frames() -> None:
    prof = _profile(32.0, 29.6, 300)
    plan = sam._sam3_plan_video_path(
        Path("v.mp4"), max_input_frames=None, n_frames=2084, profile=prof
    )
    assert plan["path"] == "chunked"
    assert plan["auto"] is True
    assert plan["chunk"] == int(300 * 0.85)
    assert plan["frames"] == 2084


def test_plan_single_pass_when_clip_fits() -> None:
    prof = _profile(32.0, 29.6, 300)
    plan = sam._sam3_plan_video_path(
        Path("v.mp4"), max_input_frames=None, n_frames=250, profile=prof
    )
    assert plan["path"] == "single-pass"
    assert plan["chunk"] is None


def test_plan_flags_chunked_and_no_auto_chunk() -> None:
    prof = _profile(32.0, 29.6, 300)
    forced = sam._sam3_plan_video_path(
        Path("v.mp4"), max_input_frames=None, n_frames=100, profile=prof, force_chunked=True
    )
    assert forced["path"] == "chunked"
    off = sam._sam3_plan_video_path(
        Path("v.mp4"), max_input_frames=None, n_frames=2084, profile=prof, no_auto_chunk=True
    )
    assert off["path"] == "single-pass"
    both = sam._sam3_plan_video_path(
        Path("v.mp4"),
        max_input_frames=None,
        n_frames=2084,
        profile=prof,
        force_chunked=True,
        no_auto_chunk=True,
    )
    assert both["path"] == "chunked"  # --chunked is an explicit order


def test_plan_respects_explicit_max_frames_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    prof = _profile(32.0, 29.6, 300)
    monkeypatch.delenv("SAM3_MAX_FRAMES", raising=False)
    for explicit in (0, 64, 4000):
        plan = sam._sam3_plan_video_path(
            Path("v.mp4"), max_input_frames=explicit, n_frames=2084, profile=prof
        )
        assert plan["path"] == "single-pass", explicit
    monkeypatch.setenv("SAM3_MAX_FRAMES", "128")
    plan = sam._sam3_plan_video_path(
        Path("v.mp4"), max_input_frames=None, n_frames=2084, profile=prof
    )
    assert plan["path"] == "single-pass"


def test_plan_explicit_chunk_size_is_used() -> None:
    prof = _profile(32.0, 29.6, 300)
    plan = sam._sam3_plan_video_path(
        Path("v.mp4"), max_input_frames=None, chunk_size=64, n_frames=2084, profile=prof
    )
    assert plan["path"] == "chunked"
    assert plan["chunk"] == 64


def test_plan_without_cuda_probe_stays_single_pass() -> None:
    plan = sam._sam3_plan_video_path(
        Path("v.mp4"), max_input_frames=None, n_frames=2084, profile=None, probe=False
    )
    assert plan["path"] == "single-pass"


def test_auto_plan_routes_to_chunked_before_any_single_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video = tmp_path / "v.mp4"
    video.write_bytes(b"")
    run_calls, chunk_calls = _stub_retry_env(
        monkeypatch, n_frames=2084, run_exc=RuntimeError("must not run")
    )
    ok, _ = sam._process_one_video_with_oom_retry(
        video,
        tmp_path / "out",
        text_prompt="person",
        frame_index=0,
        checkpoint=None,
        max_input_frames=None,
        save_overlay_mp4=False,
        save_mask_png=False,
        frame_by_frame_fallback=False,
    )
    assert ok is True
    assert run_calls == []  # no single pass that is bound to fail
    assert len(chunk_calls) == 1


def test_auto_plan_not_used_by_chunk_children(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``--no-chunked-fallback`` processes never decide on chunking: the coordinator does."""
    video = tmp_path / "v.mp4"
    video.write_bytes(b"")
    run_calls, chunk_calls = _stub_retry_env(
        monkeypatch, n_frames=2084, run_exc=RuntimeError("stop")
    )
    sam._process_one_video_with_oom_retry(
        video,
        tmp_path / "out",
        text_prompt="person",
        frame_index=0,
        checkpoint=None,
        max_input_frames=None,
        save_overlay_mp4=False,
        save_mask_png=False,
        frame_by_frame_fallback=False,
        no_chunked_fallback=True,
    )
    assert len(run_calls) == 1
    assert chunk_calls == []


def test_cli_exposes_chunked_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    src = Path(sam.__file__).read_text(encoding="utf-8")
    assert '"--chunked"' in src
    assert '"--no-auto-chunk"' in src


# --------------------------------------------------------------------------- GPU banner


def test_gpu_banner_line_format() -> None:
    prof = {
        "gpu_name": "NVIDIA GeForce RTX 5090",
        "sm": "sm_120",
        "total_gib": 31.4,
        "free_gib": 29.6,
        "per_frame_mib": 75.8,
        "safe_frames": 300.0,
    }
    line = sam._sam3_gpu_banner_line(prof, frames=2084, chunk=255, offload=False)
    assert line.startswith("[SAM3 GPU] NVIDIA GeForce RTX 5090 sm_120 | ")
    assert "31.4/29.6 GiB" in line
    assert "class=32" in line
    assert "frames=2084 chunk=255" in line
    assert "offload=off" in line
    assert "per-frame=75.8 MiB" in line
    assert sam._sam3_vram_class(8.0) == "<=12"
    assert sam._sam3_vram_class(12.0) == "<=12"
    assert sam._sam3_vram_class(23.5) == "24"
    assert sam._sam3_vram_class(31.4) == "32"
    single = sam._sam3_gpu_banner_line(prof, frames=100, chunk=None, offload=True)
    assert "chunk=-" in single
    assert "offload=on" in single


# --------------------------------------------------------------------------- (f) offload


def test_offload_default_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SAM3_OFFLOAD", raising=False)
    host = {"total_gib": 128.0, "available_gib": 121.0, "used_pct": 5.0}
    assert sam._sam3_offload_wanted(2084, host=host) is False
    monkeypatch.setenv("SAM3_OFFLOAD", "0")
    assert sam._sam3_offload_wanted(2084, host=host) is False


def test_offload_forced_and_auto_with_ram_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SAM3_OFFLOAD", "1")
    assert sam._sam3_offload_wanted(2084, host={"available_gib": 1.0}) is True
    monkeypatch.setenv("SAM3_OFFLOAD", "auto")
    need = 3 * 2084 * sam.SAM3_IMAGE_MIB / 1024 + 16  # ~ 51.5 GiB
    assert need == pytest.approx(51.5, abs=0.3)
    assert sam._sam3_offload_wanted(2084, host={"available_gib": 121.0}) is True
    assert sam._sam3_offload_wanted(2084, host={"available_gib": need - 1}) is False
    assert sam._sam3_offload_wanted(2084, host={"available_gib": need + 1}) is True
    monkeypatch.setattr(sam, "_host_ram_profile", lambda: None)
    assert sam._sam3_offload_wanted(2084, host=None) is False  # unknown RAM: stay off


def _install_fake_sam3(
    monkeypatch: pytest.MonkeyPatch, *, good_video_sig: bool, good_tracker_sig: bool
) -> tuple[type, type]:
    class Video:
        def init_state(self, resource_path, async_loading_frames=False, **kw):  # noqa: ANN001
            return ("video", resource_path, kw)

    class VideoOK:
        def init_state(
            self, resource_path, offload_video_to_cpu=False, async_loading_frames=False, **kw
        ):  # noqa: ANN001
            return ("video", resource_path, offload_video_to_cpu)

        def _init_new_tracker_state(self, inference_state):  # noqa: ANN001
            return inference_state

    class Tracker:
        def init_state(self, video_height=None, **kw):  # noqa: ANN001
            return ("tracker", kw)

    class TrackerOK:
        def init_state(self, video_height=None, offload_state_to_cpu=False, **kw):  # noqa: ANN001
            return ("tracker", offload_state_to_cpu)

    video_cls = VideoOK if good_video_sig else Video
    tracker_cls = TrackerOK if good_tracker_sig else Tracker
    svi = types.ModuleType("sam3.model.sam3_video_inference")
    svi.Sam3VideoInference = video_cls  # type: ignore[attr-defined]
    svi.Sam3VideoInferenceWithInstanceInteractivity = video_cls  # type: ignore[attr-defined]
    stp = types.ModuleType("sam3.model.sam3_tracking_predictor")
    stp.Sam3TrackerPredictor = tracker_cls  # type: ignore[attr-defined]
    pkg = types.ModuleType("sam3")
    model = types.ModuleType("sam3.model")
    model.sam3_video_inference = svi  # type: ignore[attr-defined]
    model.sam3_tracking_predictor = stp  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sam3", pkg)
    monkeypatch.setitem(sys.modules, "sam3.model", model)
    monkeypatch.setitem(sys.modules, "sam3.model.sam3_video_inference", svi)
    monkeypatch.setitem(sys.modules, "sam3.model.sam3_tracking_predictor", stp)
    monkeypatch.setattr(sam, "_SAM3_OFFLOAD_PATCHED", False)
    monkeypatch.setattr(sam, "_SAM3_OFFLOAD_ENABLED", False)
    return video_cls, tracker_cls


def test_offload_patch_injects_only_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    video_cls, tracker_cls = _install_fake_sam3(
        monkeypatch, good_video_sig=True, good_tracker_sig=True
    )
    assert sam._patch_sam3_offload_to_cpu() is True
    sam._SAM3_OFFLOAD_ENABLED = False
    assert video_cls().init_state("clip.mp4")[2] is False
    assert tracker_cls().init_state(video_height=1)[1] is False
    sam._SAM3_OFFLOAD_ENABLED = True  # read at call time, not at patch time
    assert video_cls().init_state("clip.mp4")[2] is True
    assert tracker_cls().init_state(video_height=1)[1] is True
    # an explicit caller choice is never overridden
    assert video_cls().init_state("clip.mp4", offload_video_to_cpu=False)[2] is False


@pytest.mark.parametrize(("good_video", "good_tracker"), [(False, True), (True, False)])
def test_offload_patch_incompatible_signature_is_skipped(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    good_video: bool,
    good_tracker: bool,
) -> None:
    video_cls, tracker_cls = _install_fake_sam3(
        monkeypatch, good_video_sig=good_video, good_tracker_sig=good_tracker
    )
    before = (video_cls.init_state, tracker_cls.init_state)
    assert sam._patch_sam3_offload_to_cpu() is False  # no exception
    assert (video_cls.init_state, tracker_cls.init_state) == before  # nothing was patched
    assert "offload" in capsys.readouterr().out.lower()


def test_offload_patch_missing_sam3_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    for mod in ("sam3.model.sam3_video_inference", "sam3.model.sam3_tracking_predictor"):
        monkeypatch.setitem(sys.modules, mod, None)  # makes ``import`` raise ImportError
    monkeypatch.setattr(sam, "_SAM3_OFFLOAD_PATCHED", False)
    assert sam._patch_sam3_offload_to_cpu() is False


def test_offload_policy_enables_flag_only_when_wanted_and_patchable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_sam3(monkeypatch, good_video_sig=True, good_tracker_sig=True)
    monkeypatch.setenv("SAM3_OFFLOAD", "0")
    assert sam._sam3_apply_offload_policy(2084) is False
    assert sam._SAM3_OFFLOAD_ENABLED is False
    monkeypatch.setenv("SAM3_OFFLOAD", "1")
    assert sam._sam3_apply_offload_policy(2084) is True
    assert sam._SAM3_OFFLOAD_ENABLED is True
    monkeypatch.setenv("SAM3_OFFLOAD", "0")  # the GUI batch reuses the process
    assert sam._sam3_apply_offload_policy(10) is False
    assert sam._SAM3_OFFLOAD_ENABLED is False


# --------------------------------------------------------------------------- calibration


def test_calibration_disabled_by_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SAM3_CALIBRATION", "0")
    assert sam._sam3_calibration_enabled() is False
    assert sam._sam3_write_calibration(tmp_path, {"frames": 1}) is None
    assert not (tmp_path / "sam3_vram_calibration.json").exists()


def test_calibration_enabled_by_default_and_writes_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("SAM3_CALIBRATION", raising=False)
    assert sam._sam3_calibration_enabled() is True
    path = sam._sam3_write_calibration(tmp_path, {"frames": 148, "peak_gib": 20.5})
    assert path == tmp_path / "sam3_vram_calibration.json"
    assert json.loads(path.read_text(encoding="utf-8"))["frames"] == 148


def test_calibration_never_breaks_without_cuda(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("SAM3_CALIBRATION", raising=False)
    _fake_torch(monkeypatch, 24.0, 23.0, available=False)
    cal = sam._sam3_calibration_begin()
    assert cal is None
    # finishing a missing calibration is a no-op
    assert sam._sam3_calibration_finish(None, tmp_path, frames=10, session_frames=10) is None
    # a torch with no cuda attributes at all must not raise either
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace())
    assert sam._sam3_calibration_begin() is None


def test_calibration_record_fields(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("SAM3_CALIBRATION", raising=False)
    _fake_torch(monkeypatch, 24.0, 23.0, name="NVIDIA GeForce RTX 4090", major=8, minor=9)
    fake = sys.modules["torch"]
    peak = {"v": 20.0 * GIB}
    fake.cuda.max_memory_allocated = lambda _d=None: int(peak["v"])  # type: ignore[attr-defined]
    fake.cuda.memory_allocated = lambda _d=None: int(6.5 * GIB)  # type: ignore[attr-defined]
    fake.cuda.reset_peak_memory_stats = lambda _d=None: None  # type: ignore[attr-defined]
    cal = sam._sam3_calibration_begin()
    assert cal is not None
    sam._sam3_calibration_after_model_load(cal)
    path = sam._sam3_calibration_finish(
        cal, tmp_path, frames=100, session_frames=100, offload=False, oom=False
    )
    assert path is not None
    rec = json.loads(path.read_text(encoding="utf-8"))
    for key in (
        "gpu_name",
        "sm",
        "total_gib",
        "free_gib_start",
        "model_load_peak_gib",
        "frames",
        "peak_gib",
        "mib_per_frame_estimate",
        "seconds",
        "offload",
    ):
        assert key in rec, key
    assert rec["gpu_name"] == "NVIDIA GeForce RTX 4090"
    assert rec["sm"] == "sm_89"
    assert rec["frames"] == 100
    assert rec["peak_gib"] == pytest.approx(20.0)
    # (20.0 - 6.5) GiB over 100 propagated frames = 138.24 MiB per frame
    assert rec["mib_per_frame_estimate"] == pytest.approx((20.0 - 6.5) * 1024 / 100)
    assert rec["offload"] is False


def test_chunk_calibrations_are_merged_before_chunk_dirs_are_deleted(tmp_path: Path) -> None:
    dirs = []
    for i, (frames, peak) in enumerate([(120, 18.0), (120, 19.0), (60, 12.0)]):
        d = tmp_path / "_chunks" / f"out_{i:06d}"
        d.mkdir(parents=True)
        (d / "sam3_vram_calibration.json").write_text(
            json.dumps(
                {
                    "gpu_name": "G",
                    "sm": "sm_89",
                    "total_gib": 24.0,
                    "free_gib_start": 23.0,
                    "frames": frames,
                    "peak_gib": peak,
                    "mib_per_frame_estimate": 100.0 + i,
                    "seconds": 10.0,
                    "offload": False,
                }
            ),
            encoding="utf-8",
        )
        dirs.append(d)
    out = tmp_path / "final"
    out.mkdir()
    path = sam._sam3_merge_chunk_calibrations(dirs, out, chunk_size=120)
    assert path == out / "sam3_vram_calibration.json"
    rec = json.loads(path.read_text(encoding="utf-8"))
    assert rec["frames"] == 300
    assert rec["peak_gib"] == pytest.approx(19.0)
    assert rec["seconds"] == pytest.approx(30.0)
    assert rec["chunk_size"] == 120
    assert len(rec["chunks"]) == 3


# --------------------------------------------------------------------------- coordinator (main)


def _run_main(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    extra_argv: list[str],
    *,
    child_rc: int | None = None,
    write_hint: int | None = None,
    ok_codes: tuple[int | None, ...] = (0, None),
) -> tuple[list[list[str]], list[dict[str, object]]]:
    """Drive ``main()`` as the batch coordinator with every heavy step faked."""
    _fake_torch(monkeypatch, 32.0, 29.6)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"")
    out_parent = tmp_path / "out"
    gpu_cmds: list[list[str]] = []
    chunk_calls: list[dict[str, object]] = []

    def fake_gpu(cmd: list[str], **_kw: object) -> object:
        gpu_cmds.append(list(cmd))
        if write_hint is not None:
            out_dir = Path(cmd[cmd.index("--video-output-dir") + 1])
            sam._sam3_write_chunk_hint(out_dir, last_propagated=148, chunk_hint=write_hint)
        return types.SimpleNamespace(returncode=child_rc if child_rc is not None else 0)

    def fake_chunked(*_a: object, **kw: object) -> tuple[bool, str]:
        chunk_calls.append(dict(kw))
        return True, ""

    monkeypatch.setattr(sam, "_video_frame_count", lambda _p: 2084)
    monkeypatch.setattr(sam, "run_isolated_gpu_subprocess", fake_gpu)
    monkeypatch.setattr(sam, "_process_video_chunked", fake_chunked)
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
            str(video),
            "-o",
            str(out_parent),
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
        assert exc.code in ok_codes, exc.code
    return gpu_cmds, chunk_calls


def test_coordinator_auto_chunks_without_spawning_a_single_pass_child(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gpu_cmds, chunk_calls = _run_main(monkeypatch, tmp_path, [])
    out = capsys.readouterr().out
    assert gpu_cmds == []  # no single-pass child that is bound to OOM
    assert len(chunk_calls) == 1
    assert chunk_calls[0].get("oom_chunk_hint") is None
    assert "path=chunked(auto) frames=2084 chunk=" in out
    assert "[SAM3 GPU]" in out


def test_coordinator_no_auto_chunk_runs_child_and_reads_oom_hint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gpu_cmds, chunk_calls = _run_main(
        monkeypatch,
        tmp_path,
        ["--no-auto-chunk"],
        child_rc=sam.EXIT_NEEDS_CHUNKING,
        write_hint=103,
    )
    out = capsys.readouterr().out
    assert len(gpu_cmds) == 1  # the child ran once, no cascade
    assert "--no-chunked-fallback" in gpu_cmds[0]  # the child never chunks: the coordinator does
    assert len(chunk_calls) == 1
    assert chunk_calls[0]["oom_chunk_hint"] == 103
    assert "path=single-pass" in out


def test_coordinator_explicit_max_frames_keeps_single_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    gpu_cmds, chunk_calls = _run_main(
        monkeypatch, tmp_path, ["--max-frames", "0"], child_rc=0, ok_codes=(3,)
    )
    # rc=0 then fails ``validate_sam_run_complete`` (no real output) -> reported as a failure,
    # but the decision under test is that a single-pass child was launched and no chunking.
    assert len(gpu_cmds) == 1
    assert chunk_calls == []


def test_chunked_flag_forces_chunks_for_a_short_clip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_torch(monkeypatch, 32.0, 29.6)
    plan = sam._sam3_plan_video_path(
        tmp_path / "x.mp4", max_input_frames=None, n_frames=40, force_chunked=True
    )
    assert plan["path"] == "chunked"
    assert plan["auto"] is False


def test_failed_chunk_calibration_survives_the_halving_wipe(tmp_path: Path) -> None:
    failed = tmp_path / "_chunks" / "out_000000"
    failed.mkdir(parents=True)
    (failed / "sam3_vram_calibration.json").write_text(
        json.dumps({"frames": 148, "peak_gib": 30.0, "oom": True}), encoding="utf-8"
    )
    final = tmp_path / "final"
    final.mkdir()
    sam._sam3_stash_failed_calibrations([failed], final, chunk_size=255)
    good = tmp_path / "_chunks2" / "out_000000"
    good.mkdir(parents=True)
    (good / "sam3_vram_calibration.json").write_text(
        json.dumps({"frames": 100, "peak_gib": 18.0, "mib_per_frame_estimate": 90.0}),
        encoding="utf-8",
    )
    path = sam._sam3_merge_chunk_calibrations([good], final, chunk_size=127)
    assert path is not None
    rec = json.loads(path.read_text(encoding="utf-8"))
    assert rec["failed_attempts"][0]["oom"] is True
    assert rec["failed_attempts"][0]["chunk_size_attempted"] == 255
    assert not (final / "sam3_vram_calibration_failed.json").exists()
