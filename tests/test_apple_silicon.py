"""Tests for Apple Silicon detection (vaila/apple_silicon.py).

These run on any machine: no Mac, no GPU and no torch are needed. A Mac is described by
keyword arguments.

Update Date: 15 December 2026
Version: 0.4.19
"""

from __future__ import annotations

import pytest

from vaila import apple_silicon as asi

GIB = 1024**3


def _mac(chip: str, gib: int, macos: str = "15.2", mps: bool = True) -> dict:
    return asi.detect_apple_silicon(
        system="Darwin",
        machine="arm64",
        memsize_bytes=gib * GIB,
        chip=chip,
        macos=macos,
        mps_available=mps,
    )


@pytest.mark.parametrize(
    ("system", "machine"),
    [("Linux", "x86_64"), ("Windows", "AMD64"), ("Darwin", "x86_64")],
)
def test_non_apple_silicon_is_reported_without_error(system: str, machine: str) -> None:
    info = asi.detect_apple_silicon(system=system, machine=machine)
    assert info["is_apple_silicon"] is False
    assert info["unified_gib"] == 0.0
    assert info["mps_available"] is False


def test_m2_max_96_gib_is_described() -> None:
    info = _mac("Apple M2 Max", 96)
    assert info["is_apple_silicon"] is True
    assert info["unified_gib"] == 96.0
    assert info["mps_available"] is True
    assert asi.describe(info) == "Apple M2 Max · 96 GiB unified · MPS"


def test_m6_128_gib_is_described_and_classified() -> None:
    info = _mac("Apple M6 Max", 128)
    assert asi.chip_family(info["chip"]) == "M6"
    assert asi.yolo_limits(info["unified_gib"])["class"] == "96+"


def test_unknown_chip_name_still_works() -> None:
    info = _mac("", 16)
    assert info["chip"] == "Apple silicon"
    assert asi.chip_family(info["chip"]) is None


@pytest.mark.parametrize(
    ("chip", "family"),
    [("Apple M1", "M1"), ("Apple M2 Max", "M2"), ("Apple M3 Ultra", "M3"), ("Apple M5 Pro", "M5")],
)
def test_chip_family(chip: str, family: str) -> None:
    assert asi.chip_family(chip) == family


@pytest.mark.parametrize(
    ("version", "supported"),
    [("14.0", True), ("15.2", True), ("26.1", True), ("13.6", False), ("", False), (None, False)],
)
def test_macos_14_is_the_floor_of_the_pinned_torch_wheel(version, supported: bool) -> None:
    assert asi.is_supported_macos(version) is supported


def test_mps_fallback_is_set_on_apple_silicon() -> None:
    env: dict[str, str] = {}
    original = asi.detect_apple_silicon
    asi.detect_apple_silicon = lambda: {"is_apple_silicon": True}  # type: ignore[assignment]
    try:
        assert asi.configure_mps_env(env) is True
    finally:
        asi.detect_apple_silicon = original  # type: ignore[assignment]
    assert env[asi.MPS_FALLBACK_ENV] == "1"


def test_mps_fallback_respects_the_users_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(asi, "detect_apple_silicon", lambda: {"is_apple_silicon": True})
    env = {asi.MPS_FALLBACK_ENV: "0"}
    assert asi.configure_mps_env(env) is False
    assert env[asi.MPS_FALLBACK_ENV] == "0"


def test_mps_fallback_does_nothing_elsewhere(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(asi, "detect_apple_silicon", lambda: {"is_apple_silicon": False})
    env: dict[str, str] = {}
    assert asi.configure_mps_env(env) is False
    assert env == {}


@pytest.mark.parametrize(
    ("gib", "cls"),
    [(16, "<=16"), (32, "24-32"), (64, "48-64"), (96, "96+"), (128, "96+")],
)
def test_yolo_limits_classes(gib: float, cls: str) -> None:
    limits = asi.yolo_limits(gib)
    assert limits["class"] == cls
    assert limits["measured"] is False
    assert limits["batch"] >= 4


def test_describe_is_empty_off_apple() -> None:
    assert asi.describe({"is_apple_silicon": False}) == ""


def test_module_never_imports_torch() -> None:
    import subprocess
    import sys

    code = "import sys; import vaila.apple_silicon as a; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
