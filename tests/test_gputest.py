"""Tests for GPU, PyTorch, CUDA, and AI Stack diagnostics (vaila/gputest.py).

Update Date: 14 December 2026
Version: 0.4.19
"""

from __future__ import annotations

import pytest

from vaila import gputest
from vaila.vaila_cli_hints import CLI_HINTS_BY_HANDLER
from vaila.vaila_cli_menu import VAILA_MENU_ENTRIES


def test_check_pytorch_and_cuda_returns_valid_result() -> None:
    result = gputest.check_pytorch_and_cuda()
    assert isinstance(result, gputest.DiagnosticResult)
    assert result.target == "PyTorch & CUDA Core"
    assert result.status in ("OK", "WARNING", "FAIL")
    assert len(result.details) > 0
    assert result.summary != ""


def test_check_markerless2d_yolo26_returns_valid_result() -> None:
    result = gputest.check_markerless2d_yolo26()
    assert isinstance(result, gputest.DiagnosticResult)
    assert "markerless2d_yolo26" in result.script_path
    assert result.status in ("OK", "WARNING", "FAIL")
    assert len(result.details) > 0


def test_check_yolov26track_returns_valid_result() -> None:
    result = gputest.check_yolov26track()
    assert isinstance(result, gputest.DiagnosticResult)
    assert "yolov26track" in result.script_path
    assert result.status in ("OK", "WARNING", "FAIL")
    assert len(result.details) > 0


def test_check_sam3sapiens2_returns_valid_result() -> None:
    result = gputest.check_sam3sapiens2()
    assert isinstance(result, gputest.DiagnosticResult)
    assert "sam3sapiens2" in result.script_path
    assert result.status in ("OK", "WARNING", "FAIL")
    assert len(result.details) > 0


def test_check_sam3dinov3_returns_valid_result() -> None:
    result = gputest.check_sam3dinov3()
    assert isinstance(result, gputest.DiagnosticResult)
    assert "sam3dinov3" in result.script_path
    assert result.status in ("OK", "WARNING", "FAIL")
    assert len(result.details) > 0


def test_run_gpu_diagnostics_aggregates_all_checks() -> None:
    results = gputest.run_gpu_diagnostics(verbose=False)
    assert isinstance(results, list)
    assert len(results) == 5
    targets = [r.target for r in results]
    assert "PyTorch & CUDA Core" in targets
    assert any("markerless2d_yolo26" in t for t in targets)
    assert any("yolov26track" in t for t in targets)
    assert any("sam3sapiens2" in t for t in targets)
    assert any("sam3dinov3" in t for t in targets)


def test_diagnostic_remediation_on_missing_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    r_sapiens = gputest.check_sam3sapiens2()
    assert r_sapiens.status == "FAIL"
    assert any("CUDA" in d for d in r_sapiens.details)
    assert len(r_sapiens.remediation) > 0

    r_sam3d = gputest.check_sam3dinov3()
    assert r_sam3d.status == "FAIL"
    assert any("CUDA" in d for d in r_sam3d.details)
    assert len(r_sam3d.remediation) > 0


def test_cli_menu_and_hints_registration() -> None:
    menu_codes = {entry.code: entry for entry in VAILA_MENU_ENTRIES}
    assert "GPUTEST" in menu_codes
    assert menu_codes["GPUTEST"].handler == "run_gpu_test"
    assert "run_gpu_test" in CLI_HINTS_BY_HANDLER


def test_vaila_app_has_gpu_test_handler() -> None:
    import importlib.util
    from pathlib import Path

    root_vaila = Path(__file__).resolve().parents[1] / "vaila.py"
    spec = importlib.util.spec_from_file_location("vaila_main", root_vaila)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert hasattr(module.Vaila, "run_gpu_test")


# --------------------------------------------------------------------------- machine profile
CHECKS = (
    "check_pytorch_and_cuda",
    "check_markerless2d_yolo26",
    "check_yolov26track",
    "check_sam3sapiens2",
    "check_sam3dinov3",
)


@pytest.fixture
def fast_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the five (slow, hardware dependent) checks by instant fakes."""
    for name in CHECKS:
        monkeypatch.setattr(
            gputest,
            name,
            lambda n=name: gputest.DiagnosticResult(n, n + ".py", "OK", "fake", ["d"]),
        )


def _profile_machines(path) -> dict:
    import json

    return json.loads(path.read_text(encoding="utf-8"))["machines"]


def test_gpu_test_saves_the_machine_profile(
    fast_checks: None, _isolate_gpu_profile, capsys: pytest.CaptureFixture[str]
) -> None:
    assert not _isolate_gpu_profile.exists()
    results = gputest.run_gpu_diagnostics(verbose=True)
    assert len(results) == 5
    machines = _profile_machines(_isolate_gpu_profile)
    assert len(machines) == 1
    (entry,) = machines.values()
    assert "hardware" in entry and entry["hardware"]
    assert "Machine profile saved" in capsys.readouterr().out


def test_gpu_test_profile_is_idempotent(fast_checks: None, _isolate_gpu_profile) -> None:
    gputest.run_gpu_diagnostics(verbose=False)
    first = _isolate_gpu_profile.read_text(encoding="utf-8")
    gputest.run_gpu_diagnostics(verbose=False)
    assert _isolate_gpu_profile.read_text(encoding="utf-8") == first


def test_gpu_test_keeps_what_sam3_already_learned(fast_checks: None, _isolate_gpu_profile) -> None:
    """The GPU Test only refreshes the hardware; it must not erase the learned SAM 3 data."""
    import json

    gputest.run_gpu_diagnostics(verbose=False)
    data = json.loads(_isolate_gpu_profile.read_text(encoding="utf-8"))
    key = next(iter(data["machines"]))
    data["machines"][key].setdefault("tasks", {})["sam3"] = {"max_ok_frames": 217}
    _isolate_gpu_profile.write_text(json.dumps(data), encoding="utf-8")
    gputest.run_gpu_diagnostics(verbose=False)
    after = json.loads(_isolate_gpu_profile.read_text(encoding="utf-8"))
    assert after["machines"][key]["tasks"]["sam3"] == {"max_ok_frames": 217}


def test_gpu_test_can_skip_the_profile(fast_checks: None, _isolate_gpu_profile) -> None:
    gputest.run_gpu_diagnostics(verbose=False, save_profile=False)
    assert not _isolate_gpu_profile.exists()


def test_gpu_test_respects_profile_off(
    fast_checks: None,
    _isolate_gpu_profile,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VAILA_GPU_PROFILE", "off")
    assert gputest.save_machine_profile() is None
    gputest.run_gpu_diagnostics(verbose=True)
    assert not _isolate_gpu_profile.exists()
    assert not (tmp_path / "off").exists()
    assert "not saved" in capsys.readouterr().out


def test_gpu_test_never_fails_when_the_profile_cannot_be_written(
    fast_checks: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vaila import gpu_profile

    def boom(*_a, **_k):
        raise OSError("read-only home")

    monkeypatch.setattr(gpu_profile, "record_detection", boom)
    assert gputest.save_machine_profile() is None
    assert len(gputest.run_gpu_diagnostics(verbose=False)) == 5


def test_gpu_test_cli_flag_no_save_profile(
    fast_checks: None, _isolate_gpu_profile, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.argv", ["gputest.py", "--quiet", "--no-save-profile"])
    gputest.main()
    assert not _isolate_gpu_profile.exists()
    monkeypatch.setattr("sys.argv", ["gputest.py", "--quiet"])
    gputest.main()
    assert _isolate_gpu_profile.exists()
