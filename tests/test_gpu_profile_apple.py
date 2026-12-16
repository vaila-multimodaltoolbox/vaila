"""Apple Silicon paths of the machine profile (vaila/gpu_profile.py).

No Mac and no GPU are needed: the Mac is faked with monkeypatch.

Update Date: 15 December 2026
Version: 0.4.19
"""

from __future__ import annotations

import pytest

from vaila import apple_silicon as asi
from vaila import gpu_profile as gp

GIB = 1024**3


def _fake_mac(monkeypatch: pytest.MonkeyPatch, chip: str, gib: int) -> None:
    info = {
        "is_apple_silicon": True,
        "chip": chip,
        "unified_gib": float(gib),
        "mps_available": True,
        "macos_version": "15.2",
        "system": "Darwin",
        "machine": "arm64",
    }
    monkeypatch.setattr(asi, "detect_apple_silicon", lambda: dict(info))
    monkeypatch.setattr(gp, "_query_nvidia_smi", lambda: None)
    monkeypatch.setattr(gp, "_probe_torch_gpus", lambda: None)


def test_mac_is_described_as_mps_not_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_mac(monkeypatch, "Apple M2 Max", 96)
    hw = gp.detect_hardware()
    assert hw["backend"] == "mps"
    assert hw["cuda"] is False
    assert hw["sm"] == "mps"
    assert hw["gpu_name"] == "Apple M2 Max"
    assert hw["total_gib"] == 96.0
    assert hw["apple"]["chip_family"] == "M2"


def test_fingerprint_tells_chips_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_mac(monkeypatch, "Apple M2 Max", 96)
    a = gp.fingerprint(gp.detect_hardware())
    _fake_mac(monkeypatch, "Apple M6 Max", 128)
    b = gp.fingerprint(gp.detect_hardware())
    assert a != b
    assert "Apple M2 Max" in a and "96GiB" in a


def test_sam3_is_never_planned_on_a_mac(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _fake_mac(monkeypatch, "Apple M3 Ultra", 128)
    monkeypatch.setenv("VAILA_GPU_PROFILE", str(tmp_path / "p.json"))
    rec = gp.recommend_sam3(gp.detect_hardware())
    assert rec["chunk_size"] >= 16
    assert gp.detect_hardware()["cuda"] is False


def test_yolo_batch_on_mac_uses_unified_memory_classes(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_mac(monkeypatch, "Apple M6 Max", 128)
    rec = gp.recommend_batch("yolo", gp.detect_hardware())
    assert rec["vram_class"] == "96+"
    assert rec["batch"] == 32
    assert "not measured" in rec["reason"]


def test_summary_shows_the_chip_line(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_mac(monkeypatch, "Apple M2 Max", 96)
    text = gp._summary(gp.detect_hardware())
    assert "Apple silicon: Apple M2 Max, 96 GiB unified memory" in text
    assert "SAM 3" in text and "CUDA" in text


def test_linux_without_gpu_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gp, "_query_nvidia_smi", lambda: None)
    monkeypatch.setattr(gp, "_probe_torch_gpus", lambda: None)
    monkeypatch.setattr(asi, "detect_apple_silicon", lambda: {"is_apple_silicon": False})
    hw = gp.detect_hardware()
    assert hw["backend"] == "cpu"
    assert hw["cuda"] is False
    assert "apple" not in hw
