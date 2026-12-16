"""
Project: vailá
Script: gpu_profile.py
Authors: Paulo Santiago
Email: paulosantiago@usp.br
GitHub: https://github.com/vaila-multimodaltoolbox/vaila
Creation Date: 12 December 2026
Update Date: 15 December 2026
Version: 0.4.19

Description:
    Per-machine GPU profile that vailá learns by itself: it stores what the computer is
    (GPU, VRAM, driver, torch) and what the heavy video-AI tools (SAM 3 first; later
    SAM3+DINOv3, Sapiens2, YOLO) proved they can do on it, so the next run starts "as far as
    the machine holds" instead of from a fixed guess.

    The profile is one JSON file (``~/.vaila/gpu_profile.json``; override with the
    ``VAILA_GPU_PROFILE`` environment variable) with the schema::

        {"schema": "vaila_gpu_profile_v1",
         "machines": {"<fingerprint>": {"hardware": {...},
                                         "tasks": {"sam3": {...}},
                                         "updated": "<iso>"}}}

    The fingerprint is GPU name + sm + rounded VRAM + torch major.minor; it never contains the
    hostname, the user name or any path.

    Design notes:
    - Importing this module never imports torch. Detection reads ``nvidia-smi`` (no CUDA context,
      so it is safe while another job is using the GPU) and the torch version from the package
      metadata; torch itself is only imported as a last resort when ``nvidia-smi`` is missing.
    - ``vaila.hardware_manager.HardwareManager`` is intentionally not used here: importing it loads
      ultralytics, rewrites ultralytics settings and builds TensorRT configs, which is too heavy and
      too side-effectful for an install-time step. It stays the owner of the TensorRT/YOLO export
      profile; this module owns the learned VRAM limits.
    - Writes are atomic (temporary file + ``os.replace``); a corrupted file is moved to ``.bad`` and
      replaced by an empty profile.
    - Every class default below is PROVISIONAL until the calibration runs measure it.

Usage (CLI):
    python -m vaila.gpu_profile detect [--write] [--json]
    python -m vaila.gpu_profile show
    python -m vaila.gpu_profile reset [--yes]
    python -m vaila.gpu_profile record /path/to/sam3_vram_calibration.json [--failed]

Usage (Python):
    from vaila.gpu_profile import record_detection, record_sam3_run, recommend_sam3
    record_detection()                       # install step
    record_sam3_run("sam3_vram_calibration.json")
    recommend_sam3(n_frames=426)["chunk_size"]
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = "vaila_gpu_profile_v1"
PROFILE_ENV = "VAILA_GPU_PROFILE"

# --- Provisional class defaults (PROVISIONAL until the calibration measures them) -------------
VRAM_CLASSES: tuple[str, ...] = ("<=8", "12", "16", "24", "32", "48+")
# Upper bound (GiB, as reported by the driver) of each class; the last one is open-ended.
_VRAM_CLASS_LIMITS: tuple[tuple[float, str], ...] = (
    (8.5, "<=8"),
    (12.5, "12"),
    (17.0, "16"),
    (26.0, "24"),
    (34.0, "32"),
)
# provisório até a calibração: SAM 3 chunk (frames per session) when nothing was learned yet.
SAM3_CHUNK_BY_CLASS: dict[str, int] = {
    "<=8": 16,
    "12": 32,
    "16": 48,
    "24": 96,
    "32": 128,
    "48+": 256,
}
# provisório até a calibração: YOLO batch per VRAM class (not measured yet).
YOLO_BATCH_BY_CLASS: dict[str, int] = {
    "<=8": 4,
    "12": 8,
    "16": 16,
    "24": 32,
    "32": 32,
    "48+": 64,
}
# provisório até a calibração: Sapiens2 batch per VRAM class (not measured yet).
SAPIENS2_BATCH_BY_CLASS: dict[str, int] = {
    "<=8": 1,
    "12": 1,
    "16": 2,
    "24": 2,
    "32": 4,
    "48+": 4,
}
BATCH_DEFAULTS: dict[str, dict[str, int]] = {
    "yolo": YOLO_BATCH_BY_CLASS,
    "sapiens2": SAPIENS2_BATCH_BY_CLASS,
}

# --- SAM 3 learning knobs --------------------------------------------------------------------
MAX_OBSERVATIONS = 60  # recent observations kept per task
SAM3_VRAM_FRACTION = 0.88  # share of free/total VRAM the fitted limit may use (headroom)
SAM3_OOM_FRACTION = 0.85  # never recommend above this share of the smallest OOM chunk
SAM3_MIN_CHUNK = 16  # recommended chunk floor
SAM3_GROWTH = 1.25  # next probe is at most 1.25x the largest proven chunk
SAM3_ROUND = 8  # chunk / probe sizes are multiples of this
# A line through points a few frames apart is noise: require a real spread of chunk sizes.
FIT_MIN_SPAN_FRAMES = 16
FIT_MIN_SPAN_FRACTION = 0.25
MAX_OOM_MARKS = 16


# =============================================================================================
# Paths and file I/O
# =============================================================================================
_OFF_VALUES = frozenset({"off", "0", "false", "no", "none", "disabled"})


def profile_disabled() -> bool:
    """True when ``$VAILA_GPU_PROFILE`` is ``off``/``0``/``false``...: learning is turned off."""
    return os.environ.get(PROFILE_ENV, "").strip().lower() in _OFF_VALUES


def default_profile_path() -> Path:
    """Profile location: ``$VAILA_GPU_PROFILE`` if set, else ``~/.vaila/gpu_profile.json``."""
    override = os.environ.get(PROFILE_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".vaila" / "gpu_profile.json"


def _resolve(path: str | os.PathLike[str] | None) -> Path:
    return Path(path).expanduser() if path is not None else default_profile_path()


def _empty_profile() -> dict[str, Any]:
    return {"schema": SCHEMA, "machines": {}}


def load_profile(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Read the profile. Missing file -> empty profile; corrupted file -> moved to ``.bad``."""
    p = _resolve(path)
    if not p.is_file():
        return _empty_profile()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if (
            not isinstance(data, dict)
            or data.get("schema") != SCHEMA
            or not isinstance(data.get("machines"), dict)
        ):
            raise ValueError("unexpected profile structure")
        return data
    except (OSError, ValueError):
        bad = p.with_name(p.name + ".bad")
        with contextlib.suppress(OSError):
            os.replace(p, bad)
            print(
                f"[gpu_profile] unreadable profile moved to {bad}; starting empty", file=sys.stderr
            )
        return _empty_profile()


def save_profile(profile: dict[str, Any], path: str | os.PathLike[str] | None = None) -> Path:
    """Write the profile atomically (temporary file in the same folder + ``os.replace``)."""
    p = _resolve(path)
    if path is None and profile_disabled():
        return p  # disabled by the user: never create a file called "off"
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(profile, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, p)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise
    return p


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# =============================================================================================
# Hardware detection (no torch import at module import time)
# =============================================================================================
def _torch_version() -> str | None:
    try:
        return importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return None


def _cuda_from_torch_version(version: str | None) -> str | None:
    """``2.13.0+cu130`` -> ``13.0``; CPU/MPS/unknown builds -> None."""
    m = re.search(r"\+cu(\d+)$", version or "")
    if not m or len(m.group(1)) < 2:
        return None
    return f"{m.group(1)[:-1]}.{m.group(1)[-1]}"


def _parse_nvidia_smi_csv(text: str) -> list[dict[str, Any]]:
    """Parse ``name,memory.total,memory.free,driver_version[,compute_cap]`` CSV (nounits)."""
    gpus: list[dict[str, Any]] = []
    for line in text.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            total = float(parts[1]) / 1024.0
            free = float(parts[2]) / 1024.0
        except ValueError:
            continue
        sm = None
        if len(parts) >= 5 and re.fullmatch(r"\d+\.\d+", parts[4]):
            sm = "sm_" + parts[4].replace(".", "")
        gpus.append(
            {
                "gpu_name": parts[0],
                "total_gib": round(total, 3),
                "free_gib": round(free, 3),
                "driver": parts[3] or None,
                "sm": sm,
            }
        )
    return gpus


def _query_nvidia_smi() -> list[dict[str, Any]] | None:
    """GPUs reported by ``nvidia-smi`` (no CUDA context), or None if it is unavailable."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    for fields in (
        "name,memory.total,memory.free,driver_version,compute_cap",
        "name,memory.total,memory.free,driver_version",  # old drivers lack compute_cap
    ):
        try:
            r = subprocess.run(
                [exe, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if r.returncode == 0:
            gpus = _parse_nvidia_smi_csv(r.stdout)
            return gpus or None
    return None


def _probe_torch_gpus() -> list[dict[str, Any]] | None:
    """Last resort when ``nvidia-smi`` is missing: ask torch (late import, CUDA builds only)."""
    version = _torch_version()
    if version is None or "+cpu" in version or importlib.util.find_spec("torch") is None:
        return None
    try:
        import torch  # late import: keeps the module import and the install step fast

        if not torch.cuda.is_available():
            return None
        gpus: list[dict[str, Any]] = []
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            gpus.append(
                {
                    "gpu_name": props.name,
                    "total_gib": round(props.total_memory / 1024**3, 3),
                    "free_gib": None,
                    "driver": None,
                    "sm": f"sm_{props.major}{props.minor}",
                }
            )
        return gpus or None
    except Exception:
        return None


def _visible_gpu_index() -> int:
    """First GPU index honouring CUDA_VISIBLE_DEVICES (indices only; -1 = hidden -> None)."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return 0
    first = raw.split(",")[0].strip()
    if first.isdigit():
        return int(first)
    return -1 if first in ("", "-1") else 0


def _host_ram_gib() -> tuple[float | None, float | None]:
    try:
        import psutil

        vm = psutil.virtual_memory()
        return round(vm.total / 1024**3, 2), round(vm.available / 1024**3, 2)
    except Exception:
        pass
    try:  # Linux fallback without psutil
        info: dict[str, float] = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            info[key] = float(rest.split()[0]) / 1024**2
        return round(info["MemTotal"], 2), round(info.get("MemAvailable", 0.0), 2)
    except Exception:
        return None, None


def detect_hardware() -> dict[str, Any]:
    """Describe this machine. Works without torch, without nvidia-smi and without a GPU.

    On an Apple Silicon Mac there is no CUDA GPU: the chip (e.g. ``Apple M2 Max``) is stored as
    the GPU name, the unified memory as ``total_gib``, ``sm`` is ``mps`` and ``backend`` is
    ``mps``. ``cuda`` stays False, so SAM 3 (CUDA only) is never planned on a Mac.
    """
    gpus = _query_nvidia_smi() or _probe_torch_gpus() or []
    idx = _visible_gpu_index()
    gpu = gpus[idx] if 0 <= idx < len(gpus) else None
    tv = _torch_version()
    torch_mod = sys.modules.get("torch")
    cuda_ver = _cuda_from_torch_version(tv)
    if cuda_ver is None and torch_mod is not None:
        cuda_ver = getattr(getattr(torch_mod, "version", None), "cuda", None)
    ram_total, ram_avail = _host_ram_gib()
    apple = None if gpu is not None else _apple_info()
    if apple is not None:
        backend = "mps"
        gpu_name, sm, total = apple["chip"], "mps", apple["unified_gib"]
    else:
        backend = "cuda" if gpu is not None else "cpu"
        gpu_name = gpu["gpu_name"] if gpu else None
        sm = gpu["sm"] if gpu else None
        total = gpu["total_gib"] if gpu else 0.0
    hw = {
        "cuda": gpu is not None,
        "backend": backend,
        "gpu_name": gpu_name,
        "sm": sm,
        "total_gib": total,
        "free_gib": gpu["free_gib"] if gpu else None,
        "n_gpus": len(gpus),
        "driver": gpu["driver"] if gpu else None,
        "torch_version": tv,
        "cuda_version": cuda_ver,
        "host_ram_total_gib": ram_total,
        "host_ram_available_gib": ram_avail,
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    if apple is not None:
        hw["apple"] = {
            "macos": apple["macos_version"],
            "chip_family": apple["chip_family"],
            "mps_available": apple["mps_available"],
        }
    return hw


def _apple_info() -> dict[str, Any] | None:
    """Apple Silicon description, or None on any other machine (never raises)."""
    try:
        from . import apple_silicon as asi
    except ImportError:  # standalone execution
        import apple_silicon as asi  # ty: ignore[unresolved-import]
    try:
        info = asi.detect_apple_silicon()
    except Exception:
        return None
    if not info.get("is_apple_silicon"):
        return None
    info["chip_family"] = asi.chip_family(info.get("chip"))
    return info


def vram_class(total_gib: float | None) -> str:
    """VRAM class: ``<=8``, ``12``, ``16``, ``24``, ``32`` or ``48+`` (driver-reported GiB)."""
    total = float(total_gib or 0.0)
    for limit, name in _VRAM_CLASS_LIMITS:
        if total <= limit:
            return name
    return "48+"


def fingerprint(hw: dict[str, Any]) -> str:
    """Stable machine key: GPU name | sm | rounded VRAM | torch major.minor (no personal data)."""
    name = re.sub(r"\s+", " ", str(hw.get("gpu_name") or "cpu")).strip()
    sm = hw.get("sm") or "nosm"
    total = int(round(float(hw.get("total_gib") or 0.0)))
    m = re.match(r"(\d+)\.(\d+)", str(hw.get("torch_version") or ""))
    torch_mm = f"torch{m.group(1)}.{m.group(2)}" if m else "notorch"
    return f"{name}|{sm}|{total}GiB|{torch_mm}"


# Fields that change from run to run; kept out of the stored hardware so detection is idempotent.
_VOLATILE_HW_KEYS = ("free_gib", "host_ram_available_gib")


def _stable_hw(hw: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in hw.items() if k not in _VOLATILE_HW_KEYS}


def _machine_entry(profile: dict[str, Any], hw: dict[str, Any]) -> dict[str, Any]:
    machines = profile.setdefault("machines", {})
    entry = machines.setdefault(
        fingerprint(hw), {"hardware": _stable_hw(hw), "tasks": {}, "updated": _now()}
    )
    entry.setdefault("tasks", {})
    return entry


def record_detection(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Store this machine's hardware (what the installer calls). Idempotent. Returns the entry."""
    hw = detect_hardware()
    profile = load_profile(path)
    machines = profile["machines"]
    key = fingerprint(hw)
    stable = _stable_hw(hw)
    entry = machines.get(key)
    if entry is None or entry.get("hardware") != stable:
        entry = _machine_entry(profile, hw)
        entry["hardware"] = stable
        entry["updated"] = _now()
        save_profile(profile, path)
    return entry


# =============================================================================================
# SAM 3 learning
# =============================================================================================
def _fit_line(points: list[tuple[int, float]]) -> dict[str, float] | None:
    """Least squares ``peak_gib = fixed_gib + slope_mib / 1024 * frames`` (None if not reliable)."""
    xs = [float(f) for f, _ in points]
    if len(set(xs)) < 2:
        return None
    span = max(xs) - min(xs)
    if span < max(FIT_MIN_SPAN_FRAMES, FIT_MIN_SPAN_FRACTION * max(xs)):
        return None
    n = len(points)
    mx = sum(xs) / n
    my = sum(p for _, p in points) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (p - my) for x, (_, p) in zip(xs, points, strict=True)) / sxx
    fixed = my - slope * mx
    if slope <= 0:
        return None
    rmse = math.sqrt(
        sum((fixed + slope * x - p) ** 2 for x, (_, p) in zip(xs, points, strict=True)) / n
    )
    return {
        "fixed_gib": round(fixed, 4),
        "slope_mib": round(slope * 1024.0, 4),
        "n_points": n,
        "n_distinct": len(set(xs)),
        "rmse_gib": round(rmse, 4),
    }


def _num(value: Any) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _observations_from_calibration(cal: dict[str, Any]) -> list[dict[str, Any]]:
    """Aggregate the per-chunk records of one calibration file by (frames, oom)."""
    chunks = cal.get("chunks")
    rows = chunks if isinstance(chunks, list) and chunks else [cal]
    groups: dict[tuple[int, bool], dict[str, Any]] = {}
    for c in rows:
        if not isinstance(c, dict):
            continue
        frames = _num(c.get("session_frames", c.get("frames")))
        if frames is None or frames <= 0:
            continue
        oom = bool(c.get("oom"))
        peak = _num(c.get("peak_gib"))
        if peak is None and not oom:
            continue
        g = groups.setdefault(
            (int(frames), oom), {"frames": int(frames), "oom": oom, "peaks": [], "secs": []}
        )
        if peak is not None:
            g["peaks"].append(peak)
        sec = _num(c.get("seconds"))
        if sec is not None:
            g["secs"].append(sec)
    out: list[dict[str, Any]] = []
    for g in groups.values():
        out.append(
            {
                "frames": g["frames"],
                # Worst case of the repeated chunks: the limit must hold for the heaviest one.
                "peak_gib": round(max(g["peaks"]), 3) if g["peaks"] else None,
                "seconds": round(sum(g["secs"]) / len(g["secs"]), 2) if g["secs"] else None,
                "oom": g["oom"],
            }
        )
    return sorted(out, key=lambda o: o["frames"])


def _new_sam3_state() -> dict[str, Any]:
    return {
        "observations": [],
        "fit": None,
        "max_ok_frames": None,
        "oom_frames": None,
        "oom_marks": [],
        "model_load_peak_gib": None,
        "runs": 0,
        "updated": None,
    }


def _apply_observation(state: dict[str, Any], obs: dict[str, Any]) -> None:
    frames = int(obs["frames"])
    state["observations"].append(obs)
    del state["observations"][:-MAX_OBSERVATIONS]
    marks = [int(m) for m in state.get("oom_marks", [])]
    if obs["oom"]:
        marks.append(frames)
    else:
        prev = state.get("max_ok_frames")
        state["max_ok_frames"] = frames if prev is None else max(int(prev), frames)
        # A success only relaxes OOM marks it is larger than; a smaller success never erases one.
        marks = [m for m in marks if m > frames]
    marks = sorted(set(marks))[:MAX_OOM_MARKS]
    state["oom_marks"] = marks
    state["oom_frames"] = marks[0] if marks else None


def record_sam3_run(
    calibration: dict[str, Any] | str | os.PathLike[str],
    *,
    ok: bool = True,
    path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Learn from a ``sam3_vram_calibration.json`` (dict or file path). Returns the sam3 state.

    ``ok=False`` means the run died out of memory: when no chunk is flagged ``oom`` already, the
    largest chunk of the file (or its ``chunk_size``) is recorded as an OOM.
    """
    if not isinstance(calibration, dict):
        calibration = json.loads(Path(calibration).read_text(encoding="utf-8"))
    assert isinstance(calibration, dict)
    observations = _observations_from_calibration(calibration)
    if not ok and not any(o["oom"] for o in observations):
        size = max((o["frames"] for o in observations), default=None)
        if size is None:
            size = int(_num(calibration.get("chunk_size")) or _num(calibration.get("frames")) or 0)
        if size > 0:
            observations.append(
                {"frames": int(size), "peak_gib": None, "seconds": None, "oom": True}
            )
    hw = detect_hardware()
    profile = load_profile(path)
    entry = _machine_entry(profile, hw)
    state = entry["tasks"].setdefault("sam3", _new_sam3_state())
    for key, default in _new_sam3_state().items():
        state.setdefault(key, default)
    for obs in observations:
        _apply_observation(state, obs)
    points = [
        (int(o["frames"]), float(o["peak_gib"]))
        for o in state["observations"]
        if not o["oom"] and o.get("peak_gib") is not None
    ]
    state["fit"] = _fit_line(points)
    loads = [
        v
        for v in [_num(calibration.get("model_load_peak_gib"))]
        + [
            _num(c.get("model_load_peak_gib"))
            for c in calibration.get("chunks", [])
            if isinstance(c, dict)
        ]
        if v is not None
    ]
    if loads:
        state["model_load_peak_gib"] = round(max(loads), 3)
    state["runs"] = int(state.get("runs") or 0) + 1
    state["updated"] = entry["updated"] = _now()
    save_profile(profile, path)
    return state


def _round_down(value: float, step: int = SAM3_ROUND) -> int:
    return int(math.floor(value / step) * step)


def recommend_sam3(
    hw: dict[str, Any] | None = None,
    *,
    free_gib: float | None = None,
    n_frames: int | None = None,
    path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Chunk size for SAM 3 on this machine (read-only over the profile).

    Returns ``{"chunk_size", "source" ("learned"|"class-default"), "reason", "next_probe"}`` plus
    the numbers behind the decision. ``next_probe`` is the cautious next size to try (at most
    1.25x the largest chunk already proven, never above the fitted/OOM limit), or None.
    """
    hw = hw if hw is not None else detect_hardware()
    total = float(hw.get("total_gib") or 0.0)
    cls = vram_class(total)
    default = SAM3_CHUNK_BY_CLASS[cls]
    entry = load_profile(path)["machines"].get(fingerprint(hw))
    state = (entry or {}).get("tasks", {}).get("sam3") or {}
    fit = state.get("fit")
    max_ok = state.get("max_ok_frames")
    oom = state.get("oom_frames")

    def _cap_n(chunk: int) -> int:
        return min(chunk, int(n_frames)) if n_frames and int(n_frames) > 0 else chunk

    base = {"vram_class": cls, "max_ok_frames": max_ok, "oom_frames": oom}
    if not (fit or max_ok or oom):
        return {
            **base,
            "chunk_size": _cap_n(default),
            "source": "class-default",
            "reason": f"nothing learned yet; provisional default for the {cls} GiB VRAM class",
            "next_probe": None,
        }

    budget = float(free_gib) if free_gib is not None else total
    limit_fit: int | None = None
    if fit and float(fit.get("slope_mib") or 0) > 0:
        avail_mib = (SAM3_VRAM_FRACTION * budget - float(fit["fixed_gib"])) * 1024.0
        limit_fit = max(0, int(avail_mib // float(fit["slope_mib"])))
    cap_oom = int(math.floor(SAM3_OOM_FRACTION * int(oom))) if oom else None

    if limit_fit is not None and fit:
        chunk = _round_down(limit_fit)
        reason = f"linear fit (fixed {fit['fixed_gib']} GiB, {fit['slope_mib']} MiB/frame)"
    elif max_ok:
        chunk = int(max_ok)
        reason = f"largest chunk proven without OOM ({max_ok} frames)"
    else:
        chunk = _round_down(cap_oom or 0)
        reason = "no chunk finished yet; backing off from the OOM"
    if cap_oom is not None and chunk > cap_oom:
        chunk = _round_down(cap_oom) if limit_fit is not None else cap_oom
        reason += f", capped at 0.85 x OOM chunk ({oom})"
    if chunk < SAM3_MIN_CHUNK:
        # The floor wins, except when the OOM itself happened at or below the floor.
        chunk = max(1, int(oom) // 2) if oom and int(oom) <= SAM3_MIN_CHUNK else SAM3_MIN_CHUNK
    chunk = _cap_n(chunk)

    next_probe: int | None = None
    if max_ok:
        ceiling = [x for x in (limit_fit, cap_oom) if x is not None]
        raw = min([SAM3_GROWTH * int(max_ok), *ceiling])
        probe = _round_down(raw)
        if n_frames and int(n_frames) > 0:
            probe = min(probe, int(n_frames))
        next_probe = probe if probe > int(max_ok) else None
    return {
        **base,
        "chunk_size": chunk,
        "source": "learned",
        "reason": reason,
        "next_probe": next_probe,
        "limit_fit": limit_fit,
        "cap_oom": cap_oom,
    }


# =============================================================================================
# Generic hooks for the other tools (heavy calibration comes later)
# =============================================================================================
def record_task_run(
    task: str, observation: dict[str, Any], *, path: str | os.PathLike[str] | None = None
) -> dict[str, Any]:
    """Append one JSON-serialisable observation (batch, peak_gib, seconds, oom...) for ``task``."""
    json.dumps(observation)  # fail early on non-serialisable data
    hw = detect_hardware()
    profile = load_profile(path)
    entry = _machine_entry(profile, hw)
    state = entry["tasks"].setdefault(task, {"observations": [], "runs": 0, "updated": None})
    state.setdefault("observations", []).append(dict(observation))
    del state["observations"][:-MAX_OBSERVATIONS]
    state["runs"] = int(state.get("runs") or 0) + 1
    state["updated"] = entry["updated"] = _now()
    save_profile(profile, path)
    return state


def recommend_batch(
    task: str,
    hw: dict[str, Any] | None = None,
    path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Batch size for ``yolo`` / ``sapiens2``: class defaults for now (provisional, not measured)."""
    table = BATCH_DEFAULTS.get(task)
    if table is None:
        raise ValueError(f"unknown task {task!r}; known: {', '.join(sorted(BATCH_DEFAULTS))}")
    hw = hw if hw is not None else detect_hardware()
    if hw.get("backend") == "mps" and task == "yolo":
        try:
            from . import apple_silicon as asi
        except ImportError:  # standalone execution
            import apple_silicon as asi  # ty: ignore[unresolved-import]

        limits = asi.yolo_limits(hw.get("total_gib"))
        return {
            "task": task,
            "batch": limits["batch"],
            "vram_class": limits["class"],
            "source": "class-default",
            "reason": (
                f"Apple unified-memory class {limits['class']} GiB (estimate, not measured yet)"
            ),
        }
    cls = vram_class(hw.get("total_gib"))
    return {
        "task": task,
        "batch": table[cls],
        "vram_class": cls,
        "source": "class-default",
        "reason": f"provisional default for the {cls} GiB VRAM class (not measured yet)",
    }


# =============================================================================================
# CLI
# =============================================================================================
NO_GPU_MESSAGE = "no CUDA GPU detected; CPU defaults will be used"


def _summary(hw: dict[str, Any]) -> str:
    lines = []
    if hw["cuda"]:
        free = f", {hw['free_gib']:.1f} GiB free" if hw.get("free_gib") is not None else ""
        lines.append(
            f"GPU: {hw['gpu_name']} ({hw['sm'] or 'sm ?'}), {hw['total_gib']:.1f} GiB total{free}, "
            f"driver {hw['driver'] or '?'}, {hw['n_gpus']} GPU(s), class {vram_class(hw['total_gib'])}"
        )
    elif hw.get("backend") == "mps":
        apple = hw.get("apple") or {}
        lines.append(
            f"Apple silicon: {hw['gpu_name']}, {hw['total_gib']:g} GiB unified memory, "
            f"macOS {apple.get('macos') or '?'}, MPS "
            f"{'available' if apple.get('mps_available') else 'not reported yet'} "
            "(SAM 3 / Sapiens2 / SAM 3D Body need CUDA; YOLO runs on MPS)"
        )
    else:
        lines.append(NO_GPU_MESSAGE)
    lines.append(
        f"torch {hw['torch_version'] or 'not installed'} (CUDA {hw['cuda_version'] or '-'}) | "
        f"CPU {hw['cpu_count']} threads | RAM {hw['host_ram_available_gib']}/"
        f"{hw['host_ram_total_gib']} GiB | Python {hw['python']}"
    )
    lines.append(f"fingerprint: {fingerprint(hw)}")
    return "\n".join(lines)


def _cmd_detect(args: argparse.Namespace) -> int:
    hw = detect_hardware()
    # With --json stdout stays pure JSON; human messages go to stderr.
    human = sys.stderr if args.json else sys.stdout
    if args.json:
        print(json.dumps(hw, indent=2, sort_keys=True))
        if not hw["cuda"]:
            print(NO_GPU_MESSAGE, file=human)
    else:
        print(_summary(hw))
    if args.write:
        record_detection()
        print(f"profile written: {default_profile_path()}", file=human)
    return 0


def _cmd_show(_: argparse.Namespace) -> int:
    hw = detect_hardware()
    entry = load_profile()["machines"].get(fingerprint(hw))
    if entry is None:
        print(f"no profile for this machine yet ({fingerprint(hw)}); run: detect --write")
        return 0
    print(json.dumps({"fingerprint": fingerprint(hw), **entry}, indent=2, sort_keys=True))
    return 0


def _cmd_reset(args: argparse.Namespace) -> int:
    key = fingerprint(detect_hardware())
    profile = load_profile()
    if key not in profile["machines"]:
        print("nothing to reset for this machine")
        return 0
    if not args.yes:
        if not sys.stdin.isatty():
            print("refusing to reset without --yes", file=sys.stderr)
            return 2
        if input(f"Delete the learned profile of {key}? [y/N] ").strip().lower() != "y":
            print("aborted")
            return 1
    del profile["machines"][key]
    save_profile(profile)
    print(f"reset: {key}")
    return 0


def _cmd_record(args: argparse.Namespace) -> int:
    try:
        state = record_sam3_run(args.calibration, ok=not args.failed)
    except (OSError, ValueError) as exc:
        print(f"cannot read calibration {args.calibration}: {exc}", file=sys.stderr)
        return 1
    rec = recommend_sam3()
    fit = state.get("fit")
    print(
        f"sam3 learned: runs={state['runs']} max_ok_frames={state['max_ok_frames']} "
        f"oom_frames={state['oom_frames']} fit="
        + (f"{fit['fixed_gib']} GiB + {fit['slope_mib']} MiB/frame" if fit else "n/a")
    )
    print(
        f"recommendation: chunk_size={rec['chunk_size']} ({rec['source']}) "
        f"next_probe={rec['next_probe']} - {rec['reason']}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m vaila.gpu_profile",
        description=f"Per-machine GPU profile (file: ${PROFILE_ENV} or ~/.vaila/gpu_profile.json).",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("detect", help="print this machine's hardware summary")
    d.add_argument("--write", action="store_true", help="store it in the profile")
    d.add_argument("--json", action="store_true", help="print the raw JSON")
    d.set_defaults(func=_cmd_detect)
    s = sub.add_parser("show", help="show the stored profile of this machine")
    s.set_defaults(func=_cmd_show)
    r = sub.add_parser("reset", help="delete only this machine's entry")
    r.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    r.set_defaults(func=_cmd_reset)
    rec = sub.add_parser("record", help="learn from a sam3_vram_calibration.json")
    rec.add_argument("calibration", help="path to sam3_vram_calibration.json")
    rec.add_argument("--failed", action="store_true", help="the run died out of memory")
    rec.set_defaults(func=_cmd_record)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
