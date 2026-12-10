#!/usr/bin/env python3
"""
===============================================================================
bin/install_report.py
===============================================================================
Author: Paulo Roberto Pereira Santiago
Email: paulosantiago@usp.br
GitHub: https://github.com/vaila-multimodaltoolbox/vaila
Creation Date: 10 December 2026
Update Date: 10 December 2026
Version: 0.4.19

Description:
------------
Post-install environment report for vailá. Run at the end of every installer
(Linux, macOS, Windows) and on demand. It tells the user, in one screen:

  * what is working (OK),
  * what works but is degraded or optional (WARN),
  * what is broken or missing (FAIL),
  * the exact command to fix each item ("What you can do").

Checks: Python / uv, CUDA wheel integrity, PyTorch backend (CUDA, Apple
Metal/MPS or CPU) with a real tensor test, NVIDIA driver + hybrid-GPU
(iGPU/NVIDIA) status, FFmpeg/FFprobe with real test encodes (CPU libx264,
NVIDIA NVENC, Apple VideoToolbox), TensorRT, ONNX Runtime providers and the
core Python imports (OpenCV, MediaPipe, Ultralytics, Tkinter, ...).

The report never fails the installer: exit code is always 0 unless
``--strict`` is given (then 1 when any FAIL is found).

Usage:
------
    .venv/bin/python bin/install_report.py             # Linux / macOS
    .venv\\Scripts\\python.exe bin\\install_report.py    # Windows
    uv run --no-sync python bin/install_report.py [--json] [--strict] [--no-color]

License:
--------
This program is licensed under the GNU Affero General Public License v3.0.
For more details, visit: https://www.gnu.org/licenses/agpl-3.0.html
===============================================================================
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.util
import io
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OK, WARN, FAIL, INFO = "OK", "WARN", "FAIL", "INFO"


@dataclass
class Check:
    status: str
    name: str
    detail: str = ""
    fix: str = ""


def _run(cmd: list[str], timeout: int = 20) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, str(exc)


def _is_linux() -> bool:
    return sys.platform.startswith("linux")


def _is_mac() -> bool:
    return sys.platform == "darwin"


def _is_win() -> bool:
    return sys.platform.startswith("win")


# --------------------------------------------------------------------------- #
# Individual checks
# --------------------------------------------------------------------------- #
def check_python() -> Check:
    v = sys.version_info
    label = f"{v.major}.{v.minor}.{v.micro} ({platform.machine()})"
    if (v.major, v.minor) == (3, 12):
        return Check(OK, "Python", label)
    return Check(
        WARN,
        "Python",
        f"{label}; vailá requires 3.12",
        "uv python install 3.12 && uv venv --python 3.12",
    )


def check_uv() -> Check:
    uv = shutil.which("uv")
    if not uv:
        return Check(
            WARN,
            "uv",
            "not found in PATH",
            "https://docs.astral.sh/uv/getting-started/installation/",
        )
    _, out = _run([uv, "--version"])
    return Check(OK, "uv", out.strip())


def _load_module(name: str, path: Path):
    """Load a module from a file path without importing its package."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def check_wheel_integrity() -> Check:
    path = ROOT / "bin" / "verify_cuda_libs.py"
    if not path.exists():
        return Check(INFO, "Wheel integrity", "verify_cuda_libs.py not found")
    try:
        mod = _load_module("verify_cuda_libs", path)
        broken = mod.find_broken_packages()
    except Exception as exc:  # noqa: BLE001
        return Check(INFO, "Wheel integrity", f"could not verify: {exc}")
    if not broken:
        return Check(OK, "Wheel integrity", "NVIDIA/PyTorch wheel files all present")
    names = ", ".join(n for n, _, _ in broken)
    flags = " ".join(f"--reinstall-package {n}" for n, _, _ in broken)
    return Check(
        FAIL,
        "Wheel integrity",
        f"files missing on disk: {names}",
        f"uv sync --no-group cpu --group cuda {flags}   (use `--group cuda129` on drivers < 580)",
    )


def _nvidia_smi() -> dict[str, str] | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    rc, out = _run(
        [
            exe,
            "--query-gpu=name,driver_version,memory.total,memory.used",
            "--format=csv,noheader,nounits",
        ]
    )
    if rc != 0 or not out.strip():
        return {"error": out.strip() or "nvidia-smi failed"}
    first = out.strip().splitlines()[0].split(",")
    if len(first) < 4:
        return {"error": out.strip()}
    name, drv, total, used = (x.strip() for x in first[:4])
    return {"name": name, "driver": drv, "total": total, "used": used}


def check_nvidia_driver(smi: dict[str, str] | None) -> Check:
    if _is_mac():
        return Check(INFO, "NVIDIA driver", "not applicable on macOS")
    if smi is None:
        return Check(INFO, "NVIDIA driver", "no NVIDIA GPU / nvidia-smi not found (CPU mode)")
    if "error" in smi:
        return Check(
            FAIL,
            "NVIDIA driver",
            smi["error"][:120],
            "Install/repair the NVIDIA driver (Linux: `sudo ubuntu-drivers autoinstall`, then reboot)",
        )
    detail = f"{smi['name']} | driver {smi['driver']} | {smi['used']}/{smi['total']} MiB used"
    try:
        major = int(smi["driver"].split(".")[0])
    except ValueError:
        major = 0
    if major and major < 580:
        return Check(
            WARN,
            "NVIDIA driver",
            detail + " (driver < 580: CUDA 13 wheels unsupported)",
            "uv sync --no-group cpu --group cuda129   (or update the driver to >= 580)",
        )
    return Check(OK, "NVIDIA driver", detail)


def check_hybrid_gpu(smi: dict[str, str] | None) -> Check | None:
    """Linux Optimus/PRIME: is the desktop on the iGPU, leaving NVIDIA free?"""
    if not _is_linux() or smi is None or "error" in smi:
        return None
    rc, out = _run(["lspci", "-d", "8086:"]) if shutil.which("lspci") else (1, "")
    has_igpu = rc == 0 and any(k in out for k in ("VGA", "Display"))
    if not has_igpu:
        return None
    prime = ""
    if shutil.which("prime-select"):
        prime = _run(["prime-select", "query"])[1].strip()
    used = int(smi["used"]) if smi["used"].isdigit() else 0
    detail = f"Intel iGPU + NVIDIA; PRIME={prime or 'n/a'}; NVIDIA VRAM in use {used} MiB"
    if prime == "on-demand":
        return Check(OK, "Hybrid GPU", detail + " (desktop on iGPU, NVIDIA free)")
    if prime == "nvidia":
        return Check(
            WARN,
            "Hybrid GPU",
            detail + " (desktop is drawn by the NVIDIA GPU)",
            "sudo prime-select on-demand && sudo reboot   (frees VRAM for vailá)",
        )
    if prime == "intel":
        return Check(
            FAIL,
            "Hybrid GPU",
            detail + " (NVIDIA powered off: CUDA unavailable)",
            "sudo prime-select on-demand && sudo reboot",
        )
    return Check(INFO, "Hybrid GPU", detail)


def check_torch(smi: dict[str, str] | None) -> list[Check]:
    try:
        import torch  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        return [
            Check(
                FAIL,
                "PyTorch",
                f"import failed: {str(exc).splitlines()[0][:110]}",
                "Run `uv run --no-sync python bin/verify_cuda_libs.py`, then "
                "`uv sync --no-group cpu --group cuda` (CPU/macOS: `uv sync`)",
            )
        ]

    ver = torch.__version__
    out: list[Check] = []
    try:
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            free, total = torch.cuda.mem_get_info()
            x = torch.randn(1024, 1024, device="cuda")
            (x @ x).sum().item()
            out.append(
                Check(
                    OK,
                    "PyTorch (CUDA)",
                    f"{ver} | {name} | {free / 2**20:.0f}/{total / 2**20:.0f} MiB free | "
                    f"CUDA {torch.version.cuda} | matmul on GPU ok",
                )
            )
            return out
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            x = torch.randn(1024, 1024, device="mps")
            (x @ x).sum().item()
            out.append(Check(OK, "PyTorch (Metal/MPS)", f"{ver} | Apple GPU | matmul on MPS ok"))
            return out
    except Exception as exc:  # noqa: BLE001
        out.append(
            Check(
                FAIL,
                "PyTorch (GPU)",
                f"{ver} | GPU test failed: {str(exc).splitlines()[0][:100]}",
                "Check driver / reboot; `uv run --no-sync python vaila/gputest.py` for details",
            )
        )
        return out

    # No accelerator visible to torch.
    if smi is not None and "error" not in smi and "+cu" not in ver:
        out.append(
            Check(
                WARN,
                "PyTorch (CPU)",
                f"{ver} is a CPU build but an NVIDIA GPU ({smi['name']}) was found",
                "uv sync --no-group cpu --group cuda   (then always `uv run --no-sync`)",
            )
        )
    elif smi is not None and "error" not in smi:
        out.append(
            Check(
                FAIL,
                "PyTorch (CUDA)",
                f"{ver} has CUDA wheels but torch.cuda.is_available() is False",
                "Update driver (>= 580 for cu130) and reboot; or `--group cuda129` for older drivers",
            )
        )
    elif _is_mac():
        out.append(
            Check(
                WARN,
                "PyTorch (CPU)",
                f"{ver} | Metal/MPS not available (Intel Mac or old macOS): CPU only",
            )
        )
    else:
        out.append(Check(INFO, "PyTorch (CPU)", f"{ver} | no GPU detected: CPU mode (slower)"))
    return out


def _load_ffmpeg_utils():
    path = ROOT / "vaila" / "ffmpeg_utils.py"
    if not path.exists():
        return None
    try:
        return _load_module("_vaila_ffmpeg_utils", path)
    except Exception:  # noqa: BLE001
        return None


def _test_encode(ffmpeg: str, codec: str, extra: list[str]) -> tuple[bool, str]:
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi",
        "-i", "testsrc=size=1280x720:rate=30", "-t", "1", "-c:v", codec,
        *extra, "-pix_fmt", "yuv420p", "-f", "null", "-",
    ]  # fmt: skip
    rc, out = _run(cmd, timeout=30)
    if rc == 0:
        return True, ""
    lines = [ln for ln in out.strip().splitlines() if ln.strip()]
    return False, (lines[-1] if lines else "unknown error")[:110]


def check_ffmpeg(smi: dict[str, str] | None) -> list[Check]:
    fu = _load_ffmpeg_utils()
    ffmpeg = ""
    if fu is not None:
        with contextlib.suppress(Exception):
            ffmpeg = fu.get_ffmpeg_path()
    ffmpeg = ffmpeg if ffmpeg and (shutil.which(ffmpeg) or Path(ffmpeg).exists()) else ""
    ffmpeg = ffmpeg or shutil.which("ffmpeg") or ""
    install_hint = {
        "linux": "sudo apt install ffmpeg   (or `bash bin/download_ffmpeg.sh`)",
        "darwin": "brew install ffmpeg",
        "win32": "winget install Gyan.FFmpeg   (or re-run install_vaila_win.ps1)",
    }.get(sys.platform, "install FFmpeg and put it in PATH")
    if not ffmpeg:
        return [Check(FAIL, "FFmpeg", "not found", install_hint)]

    _, vout = _run([ffmpeg, "-version"])
    first = vout.splitlines()[0] if vout else "unknown version"
    out = [Check(OK, "FFmpeg", f"{first.strip()} ({ffmpeg})")]

    probe = shutil.which("ffprobe") or str(Path(ffmpeg).with_name("ffprobe"))
    if not (shutil.which("ffprobe") or Path(probe).exists() or Path(probe + ".exe").exists()):
        out.append(Check(WARN, "FFprobe", "not found", install_hint))

    ok, err = _test_encode(ffmpeg, "libx264", ["-preset", "ultrafast"])
    out.append(
        Check(OK, "FFmpeg CPU (libx264)", "test encode ok")
        if ok
        else Check(FAIL, "FFmpeg CPU (libx264)", err, install_hint)
    )

    if _is_mac():
        ok, err = _test_encode(ffmpeg, "h264_videotoolbox", ["-b:v", "8M"])
        out.append(
            Check(OK, "FFmpeg GPU (VideoToolbox)", "test encode ok")
            if ok
            else Check(
                WARN,
                "FFmpeg GPU (VideoToolbox)",
                f"{err}; vailá will use CPU",
                "brew reinstall ffmpeg",
            )
        )
    elif smi is not None and "error" not in smi:
        ok, err = _test_encode(ffmpeg, "h264_nvenc", ["-preset", "p5"])
        out.append(
            Check(OK, "FFmpeg GPU (NVENC)", "test encode ok")
            if ok
            else Check(
                WARN,
                "FFmpeg GPU (NVENC)",
                f"{err}; vailá will use CPU (libx264)",
                "Use an FFmpeg build with NVENC matching your driver (`bash bin/download_ffmpeg.sh`)",
            )
        )
    else:
        out.append(Check(INFO, "FFmpeg GPU", "no NVIDIA/Apple GPU encoder available: CPU only"))

    if fu is not None:
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                chosen = fu.detect_ffmpeg_video_encoder()
            tag = "GPU" if chosen in getattr(fu, "HARDWARE_VIDEO_ENCODERS", ()) else "CPU"
            out.append(Check(INFO, "FFmpeg encoder vailá will use", f"{chosen} ({tag})"))
        except Exception:  # noqa: BLE001
            pass
    return out


def check_tensorrt(smi: dict[str, str] | None) -> Check | None:
    if _is_mac() or smi is None or "error" in smi:
        return None
    try:
        import tensorrt  # noqa: PLC0415

        return Check(OK, "TensorRT", f"{tensorrt.__version__} (YOLO .engine export available)")
    except Exception:  # noqa: BLE001
        return Check(
            INFO,
            "TensorRT",
            "not installed (optional: faster YOLO inference)",
            "uv sync --no-group cpu --group cuda   (cuda group includes tensorrt)",
        )


def check_onnxruntime() -> Check | None:
    try:
        ort = importlib.import_module("onnxruntime")
    except Exception:  # noqa: BLE001
        return None
    prov = ort.get_available_providers()
    return Check(INFO, "ONNX Runtime", f"{ort.__version__} | providers: {', '.join(prov)}")


CORE_IMPORTS = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scipy", "scipy"),
    ("matplotlib", "matplotlib"),
    ("cv2", "OpenCV"),
    ("mediapipe", "MediaPipe"),
    ("ultralytics", "Ultralytics (YOLO)"),
    ("ezc3d", "ezc3d (C3D)"),
    ("tkinter", "Tkinter (GUI)"),
]


def check_imports() -> list[Check]:
    ok_names: list[str] = []
    out: list[Check] = []
    for mod, label in CORE_IMPORTS:
        try:
            importlib.import_module(mod)
            ok_names.append(label)
        except Exception as exc:  # noqa: BLE001
            fix = "uv sync (re-run the installer)"
            if mod == "tkinter":
                fix = {
                    "linux": "sudo apt install python3-tk",
                    "darwin": "brew install python-tk@3.12",
                }.get(sys.platform, "reinstall Python with Tcl/Tk support")
            out.append(Check(FAIL, f"Import {label}", str(exc).splitlines()[0][:100], fix))
    out.insert(0, Check(OK, "Core imports", ", ".join(ok_names) or "none"))
    return out


def check_display() -> Check | None:
    if _is_linux() and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return Check(
            INFO,
            "Display",
            "no DISPLAY/WAYLAND_DISPLAY (headless shell): GUI not testable here",
        )
    return None


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def collect() -> list[Check]:
    smi = _nvidia_smi()
    checks: list[Check] = [check_python(), check_uv(), check_wheel_integrity()]
    checks.append(check_nvidia_driver(smi))
    for c in (check_hybrid_gpu(smi),):
        if c:
            checks.append(c)
    checks.extend(check_torch(smi))
    checks.extend(check_ffmpeg(smi))
    for c in (check_tensorrt(smi), check_onnxruntime(), check_display()):
        if c:
            checks.append(c)
    checks.extend(check_imports())
    return checks


def render(checks: list[Check], color: bool) -> str:
    sym = {OK: "✔", WARN: "▲", FAIL: "✘", INFO: "•"}
    col = {OK: "32", WARN: "33", FAIL: "31", INFO: "36"}

    def paint(status: str, text: str) -> str:
        return f"\033[{col[status]}m{text}\033[0m" if color else text

    width = max(len(c.name) for c in checks)
    lines = ["", "=" * 70, " vailá — installation report", "=" * 70]
    for c in checks:
        lines.append(f" {paint(c.status, sym[c.status])} {c.name:<{width}}  {c.detail}")
    n = {s: sum(c.status == s for c in checks) for s in (OK, WARN, FAIL, INFO)}
    lines += [
        "-" * 70,
        f" {n[OK]} ok · {n[WARN]} warning(s) · {n[FAIL]} failure(s) · {n[INFO]} info",
    ]
    todo = [c for c in checks if c.fix and c.status in (WARN, FAIL, INFO)]
    if todo:
        lines += ["", " What you can do:"]
        seen: set[str] = set()
        for c in todo:
            if c.fix in seen:
                continue
            seen.add(c.fix)
            lines.append(f"  {paint(c.status, sym[c.status])} {c.name}: {c.fix}")
    verdict = (
        "Everything required is working."
        if n[FAIL] == 0
        else "Fix the failures above, then re-run: bin/install_report.py"
    )
    lines += ["", f" {verdict}", "=" * 70, ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="vailá post-install environment report")
    ap.add_argument("--json", action="store_true", help="print machine-readable JSON")
    ap.add_argument("--strict", action="store_true", help="exit 1 when any FAIL is found")
    ap.add_argument("--no-color", action="store_true")
    args = ap.parse_args(argv)

    checks = collect()
    if args.json:
        print(json.dumps([asdict(c) for c in checks], indent=2, ensure_ascii=False))
    else:
        color = sys.stdout.isatty() and not args.no_color and not os.environ.get("NO_COLOR")
        print(render(checks, color))
    failed = any(c.status == FAIL for c in checks)
    return 1 if (args.strict and failed) else 0


if __name__ == "__main__":
    sys.exit(main())
