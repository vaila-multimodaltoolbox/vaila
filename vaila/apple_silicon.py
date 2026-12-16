"""
Project: vailá
Script: apple_silicon.py
Authors: Paulo Santiago
Email: paulosantiago@usp.br
GitHub: https://github.com/vaila-multimodaltoolbox/vaila
Creation Date: 15 December 2026
Update Date: 15 December 2026
Version: 0.4.19

Description:
    Apple Silicon (M1 to M6) detection for vailá. It reads the chip name, the unified memory
    and the macOS version, and sets the PyTorch MPS fallback before torch is imported.

    Nothing here imports torch, and nothing here uses the GPU. On Linux and Windows every
    function returns the "not Apple Silicon" answer without error.

    The batch and image-size defaults from ``yolo_limits`` are per-class estimates. They are
    not measurements; they are labelled as such in the help pages.

License:
--------
This program is licensed under the GNU Affero General Public License v3.0.
For more details, visit: https://www.gnu.org/licenses/agpl-3.0.html
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
from typing import Any

#: Environment variable that makes PyTorch run unsupported MPS operators on the CPU.
MPS_FALLBACK_ENV = "PYTORCH_ENABLE_MPS_FALLBACK"

#: Unified-memory classes (GiB) and the YOLO defaults for each. Estimates, not measurements.
YOLO_LIMITS_BY_UNIFIED_GIB: tuple[tuple[float, str, dict[str, int]], ...] = (
    (20.0, "<=16", {"batch": 4, "imgsz": 640}),
    (40.0, "24-32", {"batch": 8, "imgsz": 960}),
    (80.0, "48-64", {"batch": 16, "imgsz": 960}),
    (1e9, "96+", {"batch": 32, "imgsz": 1280}),
)


def _sysctl(key: str) -> str | None:
    try:
        out = subprocess.run(
            ["sysctl", "-n", key],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = out.stdout.strip()
    return value or None


def _chip_name() -> str | None:
    brand = _sysctl("machdep.cpu.brand_string")
    if brand:
        return brand
    return None


def _macos_version() -> str | None:
    try:
        out = subprocess.run(
            ["sw_vers", "-productVersion"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def _mps_available() -> bool:
    """True when torch is already imported and reports MPS. Never imports torch itself."""
    import sys

    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    try:
        return bool(torch_mod.backends.mps.is_available())
    except Exception:
        return False


def detect_apple_silicon(
    *,
    system: str | None = None,
    machine: str | None = None,
    memsize_bytes: int | None = None,
    chip: str | None = None,
    macos: str | None = None,
    mps_available: bool | None = None,
) -> dict[str, Any]:
    """Describe this machine as an Apple Silicon Mac, or say that it is not one.

    The keyword arguments exist so the tests can describe any Mac without owning one; in normal
    use they are read from the system.
    """
    system = system or platform.system()
    machine = machine or platform.machine()
    is_mac_arm = system == "Darwin" and machine.lower() in ("arm64", "aarch64")
    if not is_mac_arm:
        return {
            "is_apple_silicon": False,
            "chip": None,
            "unified_gib": 0.0,
            "mps_available": False,
            "macos_version": None,
            "system": system,
            "machine": machine,
        }

    if memsize_bytes is None:
        raw = _sysctl("hw.memsize")
        memsize_bytes = int(raw) if raw and raw.isdigit() else None
    if chip is None:
        chip = _chip_name()
    if macos is None:
        macos = _macos_version()
    if mps_available is None:
        mps_available = _mps_available()

    unified = round(memsize_bytes / 1024**3, 1) if memsize_bytes else 0.0
    return {
        "is_apple_silicon": True,
        "chip": chip or "Apple silicon",
        "unified_gib": unified,
        "mps_available": bool(mps_available),
        "macos_version": macos,
        "system": system,
        "machine": machine,
    }


def chip_family(chip: str | None) -> str | None:
    """'Apple M2 Max' -> 'M2'. None when the name does not look like an M-series chip."""
    if not chip:
        return None
    match = re.search(r"\bM(\d+)\b", chip)
    return f"M{match.group(1)}" if match else None


def is_supported_macos(version: str | None) -> bool:
    """The PyTorch wheel pinned in uv.lock is built for macOS 14 and newer (arm64)."""
    if not version:
        return False
    try:
        major = int(version.split(".")[0])
    except ValueError:
        return False
    return major >= 14


def configure_mps_env(environ: dict[str, str] | None = None) -> bool:
    """Set ``PYTORCH_ENABLE_MPS_FALLBACK=1`` on Apple Silicon, unless the user already chose.

    Call it before ``import torch``. Returns True when the variable was set by this call. Does
    nothing (and returns False) on any other platform.
    """
    env = os.environ if environ is None else environ
    info = detect_apple_silicon()
    if not info["is_apple_silicon"]:
        return False
    if MPS_FALLBACK_ENV in env:
        return False
    env[MPS_FALLBACK_ENV] = "1"
    return True


def yolo_limits(unified_gib: float | None) -> dict[str, Any]:
    """Batch and image-size defaults for a unified-memory size. Labelled as estimates."""
    gib = float(unified_gib or 0.0)
    for limit, name, values in YOLO_LIMITS_BY_UNIFIED_GIB:
        if gib <= limit:
            return {"class": name, **values, "measured": False}
    return {"class": "96+", **YOLO_LIMITS_BY_UNIFIED_GIB[-1][2], "measured": False}


def describe(info: dict[str, Any] | None = None) -> str:
    """One line for terminals and GUI status bars, e.g. 'Apple M2 Max · 96 GiB unified · MPS'."""
    info = info or detect_apple_silicon()
    if not info["is_apple_silicon"]:
        return ""
    mps = "MPS" if info["mps_available"] else "MPS not reported yet"
    return f"{info['chip']} · {info['unified_gib']:g} GiB unified · {mps}"
