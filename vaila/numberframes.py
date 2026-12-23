"""
numberframes.py
===============================================================================
Author: Paulo R. P. Santiago
Email: paulosantiago@usp.br
GitHub: https://github.com/vaila-multimodaltoolbox/vaila
Creation Date: 10 October 2024
Update Date: 23 December 2026
Version: 0.4.19
Python Version: 3.12.14

Description:
------------
Metadata info tool (Frame C -> Video and Image -> Metadata info).

1. Extract metadata: frame count, display / average / capture FPS, duration,
   resolution, rotation, codec and container for every video in a folder.
   Results are shown in a sortable Tkinter table and written to
   ``processed_metadata_<timestamp>/`` (aligned ``.txt``, tabular ``.csv`` and
   full ``.json`` with the raw ffprobe output).
2. Adjust real FPS: retag container FPS (stream-copy remux with re-encode
   fallback) so Cut Video / Make Sync file read the capture rate from the file;
   writes ``processed_fpsfix_<timestamp>/`` + ``fpsfix_summary.csv``.

Notes:
------
- ffprobe (``ffmpeg_utils.get_ffprobe_path``) is the primary source; OpenCV is
  only a fallback when ffprobe cannot read the file.
- Every frame count carries its source: ``container`` (nb_frames), ``packets``
  (ffprobe -count_packets), ``opencv`` or ``estimated`` (duration x FPS).
- Android slow-motion clips expose ``com.android.capture.fps``; when present it
  becomes the recommended sampling rate.
- Display FPS (r_frame_rate) differing from the average FPS flags variable
  frame rate (VFR) footage.

Usage:
------
    uv run vaila/numberframes.py                              # GUI
    uv run vaila/numberframes.py --dir /path/to/videos        # GUI on a folder
    uv run vaila/numberframes.py --dir /path/to/videos --cli  # headless
    uv run vaila/numberframes.py --set-fps 29.97 --dir /path/to/videos --cli

License:
--------
This program is licensed under the GNU Lesser General Public License v3.0.
For more details, visit: https://www.gnu.org/licenses/lgpl-3.0.html
===============================================================================
"""

from __future__ import annotations

import contextlib
import csv
import json
import os
import queue
import shlex
import subprocess
import sys
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

from rich import print
from rich.markup import escape

try:
    from .camera_metadata import describe, read_camera_info
    from .ffmpeg_utils import (
        get_ffmpeg_path,
        get_ffmpeg_video_encoding_args,
        get_ffprobe_path,
        get_video_encode_ffmpeg_path,
        run_ffmpeg_encode_with_fallback,
    )
except ImportError:
    from camera_metadata import describe, read_camera_info  # ty: ignore[unresolved-import]
    from ffmpeg_utils import (  # ty: ignore[unresolved-import]
        get_ffmpeg_path,
        get_ffmpeg_video_encoding_args,
        get_ffprobe_path,
        get_video_encode_ffmpeg_path,
        run_ffmpeg_encode_with_fallback,
    )

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm")
FPS_MATCH_ABS = 0.05
FPS_MATCH_REL = 1e-3
CAPTURE_FPS_TAG = "com.android.capture.fps"


def parse_fps_fraction(text: str) -> Fraction:
    """Parse a positive FPS from a float or ``num/den`` string as a Fraction."""
    raw = (text or "").strip().replace(",", ".")
    if not raw:
        raise ValueError("FPS value is empty")
    try:
        if "/" in raw:
            num_s, den_s = raw.split("/", 1)
            num = Fraction(num_s.strip())
            den = Fraction(den_s.strip())
            if den == 0:
                raise ValueError("FPS denominator cannot be zero")
            rate = num / den
        else:
            rate = Fraction(raw).limit_denominator(100_000)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"Invalid FPS value: {text!r}") from exc
    if not 0 < float(rate) < 10_000.0:
        raise ValueError(f"FPS must be between 0 and 10000 (got {float(rate)})")
    return Fraction(rate)


def parse_fps_value(text: str) -> float:
    """Parse a positive FPS from a float or ``num/den`` fraction string."""
    return float(parse_fps_fraction(text))


def fps_rates_match(a: float, b: float) -> bool:
    """True when two FPS rates are close enough for container retag checks."""
    return abs(float(a) - float(b)) <= max(FPS_MATCH_ABS, FPS_MATCH_REL * max(abs(a), abs(b), 1.0))


def fps_to_rational(fps: float | Fraction | str, *, max_den: int = 1001) -> tuple[int, int]:
    """Map FPS to a reduced ``num/den`` pair for ffmpeg timescale/setts."""
    if isinstance(fps, str):
        frac = parse_fps_fraction(fps)
    elif isinstance(fps, Fraction):
        frac = fps
    else:
        rate = float(fps)
        if not 0.0 < rate < 10_000.0:
            raise ValueError(f"FPS must be between 0 and 10000 (got {rate})")
        frac = Fraction(rate).limit_denominator(max_den)
    frac = Fraction(frac).limit_denominator(max(max_den, frac.denominator))
    if frac.numerator <= 0 or frac.denominator <= 0:
        raise ValueError(f"Could not rationalize FPS {fps}")
    return int(frac.numerator), int(frac.denominator)


def _positive_float(value: Any) -> float | None:
    """Return ``value`` as a float when it is a finite positive number, else None."""
    try:
        number = float(str(value).strip().replace(",", "."))
    except (TypeError, ValueError):
        return None
    return number if 0.0 < number < float("inf") else None


def _positive_int(value: Any) -> int | None:
    number = _positive_float(value)
    return int(number) if number is not None else None


def get_precise_video_metadata(video_path):
    """Probe one video with a single ffprobe JSON call.

    Returns a dict with ``fps`` (average rate, else r_frame_rate, else None),
    ``r_fps``/``avg_fps``, ``width``/``height`` (rotation-aware), ``nb_frames``
    (``frames_estimated`` True when derived from duration x FPS), codec and
    container names, ``rotation`` and the raw ffprobe JSON under ``_raw_json``.
    Returns None when ffprobe fails or the file has no video stream.
    """
    try:
        cmd = [
            get_ffprobe_path(),
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(video_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(result.stdout or "{}")

        video_stream = next(
            (s for s in data.get("streams", []) if s.get("codec_type") == "video"), None
        )
        if not video_stream:
            return None
        fmt = data.get("format", {}) or {}

        r_frame_rate_str = video_stream.get("r_frame_rate") or "0/0"
        avg_frame_rate_str = video_stream.get("avg_frame_rate") or "0/0"
        r_fps = _fraction_to_float(r_frame_rate_str)
        avg_fps = _fraction_to_float(avg_frame_rate_str)
        r_fps = r_fps if r_fps and r_fps > 0 else None
        avg_fps = avg_fps if avg_fps and avg_fps > 0 else None
        fps = avg_fps or r_fps

        duration = _positive_float(fmt.get("duration")) or _positive_float(
            video_stream.get("duration")
        )

        nb_frames = _positive_int(video_stream.get("nb_frames"))
        frames_estimated = False
        if nb_frames is None and duration and fps:
            nb_frames = int(round(duration * fps))
            frames_estimated = True

        rotation = 0
        for sd in video_stream.get("side_data_list", []):
            if sd.get("side_data_type") == "Display Matrix" and "rotation" in sd:
                try:
                    rotation = int(float(sd["rotation"]))
                    break
                except (ValueError, TypeError):
                    pass
        if rotation == 0 and "tags" in video_stream:
            rotate_tag = video_stream["tags"].get("rotate")
            if rotate_tag:
                with contextlib.suppress(ValueError, TypeError):
                    rotation = int(float(rotate_tag))
        rotation = rotation % 360

        raw_width = int(video_stream.get("width") or 0)
        raw_height = int(video_stream.get("height") or 0)
        if rotation in (90, 270):
            width, height = raw_height, raw_width
        else:
            width, height = raw_width, raw_height

        return {
            "fps": fps,
            "r_fps": r_fps,
            "avg_fps": avg_fps,
            "width": width or None,
            "height": height or None,
            "codec": video_stream.get("codec_name", "unknown"),
            "codec_long": video_stream.get("codec_long_name", "unknown"),
            "container": fmt.get("format_name", "unknown"),
            "container_long": fmt.get("format_long_name", "unknown"),
            "r_frame_rate": r_frame_rate_str,
            "avg_frame_rate": avg_frame_rate_str,
            "duration": duration,
            "nb_frames": nb_frames,
            "frames_estimated": frames_estimated,
            "rotation": rotation,
            "size_bytes": _positive_int(fmt.get("size")),
            "bitrate": _positive_int(fmt.get("bit_rate")),
            "_raw_json": data,
        }
    except subprocess.CalledProcessError as e:
        reason = (e.stderr or "").strip().splitlines()
        detail = reason[-1] if reason else f"exit status {e.returncode}"
        print(f"Warning: ffprobe could not read {escape(str(video_path))}: {escape(detail)}")
        return None
    except Exception as e:
        print(f"Warning: ffprobe failed for {escape(str(video_path))}: {escape(str(e))}")
        return None


def _count_video_packets(video_path) -> int | None:
    """Exact frame count by demuxing (no decode); slower than reading nb_frames."""
    cmd = [
        get_ffprobe_path(),
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_packets",
        "-show_entries",
        "stream=nb_read_packets",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=300)
    except (subprocess.SubprocessError, OSError):
        return None
    token = (result.stdout or "").strip().split(",")[0].strip()
    return _positive_int(token)


def _opencv_metadata(video_path) -> dict[str, Any] | None:
    """Minimal metadata through OpenCV, used only when ffprobe cannot read the file."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return None
        fps = _positive_float(cap.get(cv2.CAP_PROP_FPS))
        frames = _positive_int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = _positive_int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = _positive_int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    return {
        "fps": fps,
        "r_fps": None,
        "avg_fps": fps,
        "width": width,
        "height": height,
        "codec": "unknown",
        "codec_long": "unknown",
        "container": "unknown",
        "container_long": "unknown",
        "r_frame_rate": None,
        "avg_frame_rate": None,
        "duration": frames / fps if frames and fps else None,
        "nb_frames": frames,
        "frames_estimated": False,
        "rotation": 0,
        "size_bytes": _positive_int(os.path.getsize(video_path)),
        "bitrate": None,
        "_raw_json": {},
    }


def _find_capture_fps(raw: dict[str, Any]) -> float | None:
    """Read Android ``com.android.capture.fps`` from format or stream tags."""
    tag_sets = [(raw.get("format") or {}).get("tags") or {}]
    tag_sets.extend((s.get("tags") or {}) for s in raw.get("streams", []))
    for tags in tag_sets:
        for key, value in tags.items():
            if str(key).lower() == CAPTURE_FPS_TAG:
                fps = _positive_float(value)
                if fps:
                    return fps
    return None


def get_video_info(video_path, *, verbose: bool = True) -> dict[str, Any]:
    """Collect the metadata summary of one video (never raises).

    On failure returns ``{"file_name", "path", "error"}``.
    """
    path = str(video_path)
    name = os.path.basename(path)
    try:
        meta = get_precise_video_metadata(path)
        source = "container"
        if meta is None:
            meta = _opencv_metadata(path)
            source = "opencv"
            if meta is None:
                raise ValueError("neither ffprobe nor OpenCV could read the file")
        elif meta.get("nb_frames") is None or meta.get("frames_estimated"):
            packets = _count_video_packets(path)
            if packets:
                meta["nb_frames"] = packets
                source = "packets"
            elif meta.get("nb_frames") is not None:
                source = "estimated"
            else:
                cv_meta = _opencv_metadata(path)
                if cv_meta and cv_meta.get("nb_frames"):
                    meta["nb_frames"] = cv_meta["nb_frames"]
                    source = "opencv"
                else:
                    source = "unknown"

        r_fps = meta.get("r_fps")
        avg_fps = meta.get("avg_fps")
        display_fps = r_fps or meta.get("fps")
        average_fps = avg_fps or meta.get("fps")
        capture_fps = _find_capture_fps(meta.get("_raw_json") or {})
        is_vfr = bool(r_fps and avg_fps and not fps_rates_match(r_fps, avg_fps))
        width, height = meta.get("width"), meta.get("height")

        info: dict[str, Any] = {
            "file_name": name,
            "path": path,
            "frame_count": meta.get("nb_frames"),
            "frame_count_source": source,
            "display_fps": display_fps,
            "avg_fps": average_fps,
            "capture_fps": capture_fps,
            "recommended_sampling_hz": capture_fps or average_fps or display_fps,
            "is_vfr": is_vfr,
            "r_frame_rate": meta.get("r_frame_rate"),
            "avg_frame_rate": meta.get("avg_frame_rate"),
            "resolution": f"{width}x{height}" if width and height else "unknown",
            "width": width,
            "height": height,
            "rotation": meta.get("rotation") or 0,
            "duration": meta.get("duration"),
            "codec_name": meta.get("codec"),
            "codec_long_name": meta.get("codec_long"),
            "container_format": meta.get("container"),
            "container_long_name": meta.get("container_long"),
            "size_bytes": meta.get("size_bytes"),
            "bitrate": meta.get("bitrate"),
            "camera": read_camera_info(path),
            "_raw_json": meta.get("_raw_json", {}),
        }
        if verbose:
            print(
                f"  {escape(name)}: {format_frames(info)} frames, "
                f"{format_fps(average_fps, info['avg_frame_rate'])} fps, "
                f"{format_duration(info['duration'])}, {info['resolution']}, {info['codec_name']}"
            )
        return info
    except Exception as e:
        if verbose:
            print(f"  [red]Error[/red] {escape(name)}: {escape(str(e))}")
        return {"file_name": name, "path": path, "error": str(e)}


# --------------------------------------------------------------------------- #
# Formatting helpers (shared by terminal, text report, clipboard and GUI)
# --------------------------------------------------------------------------- #


def _simple_fraction(frac_str: str | None) -> Fraction | None:
    """Reduce an ffprobe ``num/den`` rate; None when it is not a readable fraction."""
    if not frac_str or "/" not in frac_str:
        return None
    try:
        num, den = (int(p) for p in frac_str.split("/", 1))
    except ValueError:
        return None
    if num <= 0 or den <= 0:
        return None
    frac = Fraction(num, den)
    return frac if frac.denominator <= 1001 else None


def format_fps(value: float | None, frac_str: str | None = None) -> str:
    """``59.94 (60000/1001)``, ``30`` or ``N/A``."""
    if not value or value <= 0:
        return "N/A"
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    frac = _simple_fraction(frac_str)
    if frac is not None and frac.denominator != 1:
        return f"{text} ({frac.numerator}/{frac.denominator})"
    return text


def format_duration(seconds: float | None) -> str:
    """``HH:MM:SS.mmm`` or ``N/A``."""
    if not seconds or seconds <= 0:
        return "N/A"
    total_ms = int(round(seconds * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def format_frames(info: dict[str, Any]) -> str:
    """Frame count, prefixed with ``~`` when it is only an estimate."""
    count = info.get("frame_count")
    if count is None:
        return "N/A"
    return f"~{count}" if info.get("frame_count_source") == "estimated" else str(count)


def _format_bytes(num: int | None) -> str:
    if not num:
        return "N/A"
    size = float(num)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} GiB"


def info_warnings(info: dict[str, Any]) -> list[str]:
    """Human-readable issues worth checking before using a video for analysis."""
    if "error" in info:
        return []
    warnings: list[str] = []
    display, avg, capture = info.get("display_fps"), info.get("avg_fps"), info.get("capture_fps")
    if info.get("is_vfr"):
        warnings.append(
            f"variable frame rate: display {format_fps(display)} fps vs average {format_fps(avg)} fps"
        )
    source = info.get("frame_count_source")
    if source == "estimated":
        warnings.append("frame count estimated from duration x FPS (container has no nb_frames)")
    elif source == "unknown":
        warnings.append("frame count unavailable")
    if capture and avg and not fps_rates_match(capture, avg):
        warnings.append(
            f"capture FPS {format_fps(capture)} differs from container {format_fps(avg)} fps"
            " (use Adjust real FPS)"
        )
    if not display and not avg:
        warnings.append("FPS unavailable")
    return warnings


SUMMARY_COLUMNS: tuple[tuple[str, str, int], ...] = (
    ("file", "File", 260),
    ("frames", "Frames", 80),
    ("display_fps", "Display FPS", 140),
    ("avg_fps", "Avg FPS", 140),
    ("capture_fps", "Capture FPS", 95),
    ("duration", "Duration", 105),
    ("resolution", "Resolution", 95),
    ("rotation", "Rot", 50),
    ("codec", "Codec", 70),
    ("vfr", "VFR", 50),
)


def summary_row(info: dict[str, Any]) -> list[str]:
    """One table row (strings) aligned with ``SUMMARY_COLUMNS``."""
    if "error" in info:
        return [str(info.get("file_name")), "ERROR"] + [""] * (len(SUMMARY_COLUMNS) - 2)
    rotation = int(info.get("rotation") or 0)
    return [
        str(info.get("file_name")),
        format_frames(info),
        format_fps(info.get("display_fps"), info.get("r_frame_rate")),
        format_fps(info.get("avg_fps"), info.get("avg_frame_rate")),
        format_fps(info.get("capture_fps")) if info.get("capture_fps") else "-",
        format_duration(info.get("duration")),
        str(info.get("resolution")),
        f"{rotation}°",
        str(info.get("codec_name") or "unknown"),
        "yes" if info.get("is_vfr") else "no",
    ]


def details_lines(info: dict[str, Any]) -> list[tuple[str, str]]:
    """Label/value pairs describing one video in full."""
    if "error" in info:
        return [("Path", str(info.get("path"))), ("Error", str(info.get("error")))]
    duration = info.get("duration")
    recommended = info.get("recommended_sampling_hz")
    bitrate = info.get("bitrate")
    lines = [
        ("Path", str(info.get("path"))),
        ("Frames", f"{info.get('frame_count')} (source: {info.get('frame_count_source')})"),
        (
            "Duration",
            f"{format_duration(duration)} ({duration:.6f} s)" if duration else "N/A",
        ),
        (
            "Display FPS",
            f"{format_fps(info.get('display_fps'))}  [r_frame_rate={info.get('r_frame_rate')}]",
        ),
        (
            "Average FPS",
            f"{format_fps(info.get('avg_fps'))}  [avg_frame_rate={info.get('avg_frame_rate')}]",
        ),
        ("Capture FPS", format_fps(info.get("capture_fps")) if info.get("capture_fps") else "-"),
        ("Recommended Hz", f"{recommended:.9g}" if recommended else "N/A"),
        ("Variable FPS", "yes" if info.get("is_vfr") else "no"),
        ("Resolution", f"{info.get('resolution')} (rotation {info.get('rotation') or 0}°)"),
        ("Codec", f"{info.get('codec_name')} ({info.get('codec_long_name')})"),
        ("Container", f"{info.get('container_format')} ({info.get('container_long_name')})"),
        ("File size", _format_bytes(info.get("size_bytes"))),
        ("Bitrate", f"{bitrate / 1e6:.2f} Mb/s" if bitrate else "N/A"),
        ("Camera / Lens", describe(info.get("camera") or {})),
    ]
    lines.extend(("Warning", w) for w in info_warnings(info))
    return lines


def _text_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        widths = [max(w, len(c)) for w, c in zip(widths, row, strict=True)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    lines = [fmt.format(*headers), "  ".join("-" * w for w in widths)]
    lines.extend(fmt.format(*row) for row in rows)
    return "\n".join(line.rstrip() for line in lines)


def _list_video_paths(directory_path: str | None, video_files: list[str] | None) -> list[str]:
    """Resolve absolute video paths from a directory and/or explicit file list."""
    if video_files:
        return [os.path.abspath(f) for f in video_files]
    if not directory_path or not os.path.isdir(directory_path):
        return []
    names = sorted(
        (f for f in os.listdir(directory_path) if f.lower().endswith(VIDEO_EXTENSIONS)),
        key=str.lower,
    )
    return [os.path.join(directory_path, f) for f in names]


def _fpsfix_comment(source_name: str, source_fps: float, target_fps: float, method: str) -> str:
    return (
        f"vaila numberframes fpsfix: source={source_name} "
        f"source_fps={source_fps:.6f} target_fps={target_fps:.6f} method={method}"
    )


def _run_ffmpeg(cmd: list[str]) -> tuple[bool, str]:
    """Run ffmpeg; return (ok, stderr_tail)."""
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    err = (result.stderr or result.stdout or "").strip()
    if result.returncode != 0:
        return False, err[-2000:] if err else f"ffmpeg exit {result.returncode}"
    return True, err[-500:] if err else ""


def _fraction_to_float(frac_str: str | None) -> float | None:
    if not frac_str or frac_str == "0/0":
        return None
    try:
        if "/" in frac_str:
            num, den = map(int, frac_str.split("/", 1))
            return float(num) / den if den else None
        return float(frac_str)
    except (ValueError, ZeroDivisionError):
        return None


def _verify_fpsfix(
    out_path: Path,
    *,
    target_fps: float,
    frames_in: int | None,
) -> tuple[bool, dict[str, Any]]:
    """Probe output; require matching FPS and (when known) unchanged frame count."""
    meta = get_precise_video_metadata(out_path)
    if not meta:
        return False, {"error": "ffprobe failed on output"}
    r_fps = _fraction_to_float(meta.get("r_frame_rate"))
    avg_fps = _fraction_to_float(meta.get("avg_frame_rate"))
    out_fps = float(r_fps or avg_fps or meta.get("fps") or 0.0)
    frames_out = meta.get("nb_frames")
    duration_out = meta.get("duration")
    ok_fps = fps_rates_match(out_fps, target_fps) or (
        avg_fps is not None and fps_rates_match(avg_fps, target_fps)
    )
    ok_frames = True
    if frames_in is not None and frames_out is not None:
        ok_frames = int(frames_out) == int(frames_in)
    return ok_fps and ok_frames, {
        "fps_out": out_fps,
        "frames_out": frames_out,
        "duration_out": duration_out,
        "ok_fps": ok_fps,
        "ok_frames": ok_frames,
    }


def build_fpsfix_copy_cmd(
    src: Path,
    out_path: Path,
    real_fps: float | Fraction | str,
    *,
    comment: str,
) -> list[str]:
    """Build stream-copy remux that rewrites PTS to ``real_fps`` (no pixel re-encode).

    Uses the ``setts`` bitstream filter. For MP4/MOV also sets
    ``-video_track_timescale`` so avg/r rates and OpenCV agree.
    """
    num, den = fps_to_rational(real_fps)
    fps_expr = f"({num}/{den})" if den != 1 else str(num)
    cmd = [
        get_ffmpeg_path(),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-map",
        "0",
        "-c",
        "copy",
        "-bsf:v",
        f"setts=ts=N/TB/{fps_expr}:duration=1/TB/{fps_expr}",
        "-metadata",
        f"comment={comment}",
    ]
    if src.suffix.lower() in {".mp4", ".mov", ".m4v"} or out_path.suffix.lower() in {
        ".mp4",
        ".mov",
        ".m4v",
    }:
        cmd.extend(["-video_track_timescale", str(num)])
        if out_path.suffix.lower() in {".mp4", ".m4v", ".mov"}:
            cmd.extend(["-movflags", "+faststart"])
    cmd.append(str(out_path))
    return cmd


def run_fpsfix_reencode(
    src: Path,
    out_path: Path,
    real_fps: float | Fraction | str,
    *,
    comment: str,
) -> tuple[bool, str]:
    """Re-encode fallback that rewrites PTS at ``real_fps`` (GPU then CPU)."""
    num, den = fps_to_rational(real_fps)
    rate = float(num) / float(den)
    fps_s = f"{num}/{den}" if den != 1 else str(num)
    fps_float_s = f"{rate:.6f}".rstrip("0").rstrip(".")
    prefix = [
        get_video_encode_ffmpeg_path(),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-vf",
        f"setpts=N/({fps_float_s}*TB)",
        "-r",
        fps_s,
    ]
    suffix = [
        "-c:a",
        "copy",
        "-metadata",
        f"comment={comment}",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    try:
        run_ffmpeg_encode_with_fallback(prefix, suffix)
        return True, ""
    except (subprocess.CalledProcessError, RuntimeError, OSError) as exc:
        # Last resort: force libx264 args without hardware path.
        cmd = [
            get_ffmpeg_path(),
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-vf",
            f"setpts=N/({fps_float_s}*TB)",
            "-r",
            fps_s,
            *get_ffmpeg_video_encoding_args("libx264"),
            "-c:a",
            "copy",
            "-metadata",
            f"comment={comment}",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        ok, err = _run_ffmpeg(cmd)
        if ok:
            return True, ""
        return False, err or str(exc)


def adjust_video_fps(
    src: str | Path,
    real_fps: float | Fraction | str,
    out_path: str | Path,
) -> dict[str, Any]:
    """Retag one video to ``real_fps`` (stream copy, then re-encode fallback).

    Keeps every frame; reported duration becomes ``nb_frames / real_fps``.
    """
    src_path = Path(src)
    dest = Path(out_path)
    try:
        if isinstance(real_fps, str):
            rate_frac = parse_fps_fraction(real_fps)
        elif isinstance(real_fps, Fraction):
            rate_frac = real_fps
        else:
            rate_frac = Fraction(float(real_fps)).limit_denominator(1001)
        rate = float(rate_frac)
        if not 0.0 < rate < 10_000.0:
            raise ValueError(f"Invalid real FPS: {rate}")
    except (ValueError, ZeroDivisionError, TypeError) as exc:
        return {
            "file_name": src_path.name,
            "ok": False,
            "error": f"Invalid real FPS: {exc}",
            "method": None,
        }

    dest.parent.mkdir(parents=True, exist_ok=True)
    meta_in = get_precise_video_metadata(src_path) or {}
    fps_in = float(meta_in.get("fps") or 0.0)
    frames_in = meta_in.get("nb_frames")
    duration_in = meta_in.get("duration")

    row: dict[str, Any] = {
        "file_name": src_path.name,
        "source_path": str(src_path),
        "output_path": str(dest),
        "fps_in": fps_in if fps_in > 0 else None,
        "fps_out": None,
        "frames_in": frames_in,
        "frames_out": None,
        "duration_in": duration_in,
        "duration_out": None,
        "method": None,
        "ok": False,
        "error": None,
    }

    if fps_in > 0 and fps_rates_match(fps_in, rate):
        # Already correct: still write a copy so the batch folder is complete.
        comment = _fpsfix_comment(src_path.name, fps_in, rate, "copy")
        cmd = build_fpsfix_copy_cmd(src_path, dest, rate_frac, comment=comment)
        ok, err = _run_ffmpeg(cmd)
        if not ok:
            row["error"] = err
            return row
        verified, probe = _verify_fpsfix(dest, target_fps=rate, frames_in=frames_in)
        row.update(
            method="copy",
            ok=verified,
            fps_out=probe.get("fps_out"),
            frames_out=probe.get("frames_out"),
            duration_out=probe.get("duration_out"),
            error=None if verified else "Output FPS/frames did not match after copy",
        )
        return row

    comment_copy = _fpsfix_comment(src_path.name, fps_in or 0.0, rate, "copy")
    cmd_copy = build_fpsfix_copy_cmd(src_path, dest, rate_frac, comment=comment_copy)
    ok, err = _run_ffmpeg(cmd_copy)
    if ok:
        verified, probe = _verify_fpsfix(dest, target_fps=rate, frames_in=frames_in)
        if verified:
            row.update(
                method="copy",
                ok=True,
                fps_out=probe.get("fps_out"),
                frames_out=probe.get("frames_out"),
                duration_out=probe.get("duration_out"),
            )
            return row
        _unlink_quiet(dest)
        copy_fail_reason = (
            f"copy verification failed (fps_ok={probe.get('ok_fps')}, "
            f"frames_ok={probe.get('ok_frames')})"
        )
    else:
        copy_fail_reason = err
        _unlink_quiet(dest)

    comment_re = _fpsfix_comment(src_path.name, fps_in or 0.0, rate, "reencode")
    ok, err = run_fpsfix_reencode(src_path, dest, rate_frac, comment=comment_re)
    if not ok:
        row["error"] = f"copy failed ({copy_fail_reason}); reencode failed ({err})"
        _unlink_quiet(dest)
        return row

    # Re-encode may alter nb_frames slightly; require FPS match only.
    verified, probe = _verify_fpsfix(dest, target_fps=rate, frames_in=None)
    row.update(
        method="reencode",
        ok=bool(probe.get("ok_fps")),
        fps_out=probe.get("fps_out"),
        frames_out=probe.get("frames_out"),
        duration_out=probe.get("duration_out"),
        error=None
        if probe.get("ok_fps")
        else f"reencode verification failed after copy failure ({copy_fail_reason})",
    )
    if not row["ok"]:
        _unlink_quiet(dest)
    return row


def _unlink_quiet(path: Path) -> None:
    """Best-effort remove of a failed output file."""
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


def _format_fpsfix_cli(
    *,
    real_fps: float,
    directory_path: str | None,
    video_files: list[str] | None,
) -> str:
    fps_s = f"{real_fps:.6g}"
    parts = [f"uv run vaila/numberframes.py --set-fps {shlex.quote(fps_s)}"]
    if directory_path:
        parts.append(f"--dir {shlex.quote(str(directory_path))}")
    if video_files:
        parts.extend(shlex.quote(str(p)) for p in video_files)
    parts.append("--cli")
    return " ".join(parts)


def _write_fpsfix_summary(out_dir: Path, rows: list[dict[str, Any]], real_fps: float) -> Path:
    summary = out_dir / "fpsfix_summary.csv"
    fieldnames = [
        "file_name",
        "ok",
        "method",
        "target_fps",
        "fps_in",
        "fps_out",
        "frames_in",
        "frames_out",
        "duration_in",
        "duration_out",
        "output_path",
        "error",
    ]
    with open(summary, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "file_name": row.get("file_name"),
                    "ok": row.get("ok"),
                    "method": row.get("method"),
                    "target_fps": real_fps,
                    "fps_in": row.get("fps_in"),
                    "fps_out": row.get("fps_out"),
                    "frames_in": row.get("frames_in"),
                    "frames_out": row.get("frames_out"),
                    "duration_in": row.get("duration_in"),
                    "duration_out": row.get("duration_out"),
                    "output_path": row.get("output_path"),
                    "error": row.get("error") or "",
                }
            )
    return summary


def _print_equivalent_cli(cli: str) -> None:
    print("\n" + "=" * 60)
    print(">> vaila/numberframes: Equivalent CLI")
    print(f">>   {escape(cli)}")
    print("=" * 60 + "\n")


# --------------------------------------------------------------------------- #
# Tkinter plumbing (one Tk root per process)
# --------------------------------------------------------------------------- #


def _tk_parent() -> tuple[Any, bool]:
    """Return ``(root, owns_root)``.

    Inside the vailá GUI the existing root is reused (a second ``tk.Tk()`` in
    the same process destabilises Tcl); standalone, a hidden root is created
    and the caller must run ``mainloop()`` / ``destroy()`` it.
    """
    import tkinter as tk

    root = getattr(tk, "_default_root", None)
    if root is not None:
        try:
            if root.winfo_exists():
                return root, False
        except tk.TclError:
            pass
    root = tk.Tk()
    root.withdraw()
    return root, True


def _release_tk_on_main_thread() -> None:
    """Finalize a destroyed Tk root now: Tcl aborts if a worker thread's GC deletes it later."""
    import gc

    gc.collect()


def _open_in_file_manager(path: str | Path) -> None:
    if sys.platform.startswith("win"):
        getattr(os, "startfile")(str(path))  # noqa: B009
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def _run_background_job(
    parent: Any,
    owns_root: bool,
    title: str,
    total: int,
    job: Callable[[Callable[[int, str], None]], Any],
    on_done: Callable[[Any, BaseException | None], None],
) -> None:
    """Run ``job(progress)`` in a worker thread behind a small progress dialog."""
    import tkinter as tk
    from tkinter import ttk

    messages: queue.Queue[tuple[Any, ...]] = queue.Queue()
    win = tk.Toplevel(parent)
    win.title(title)
    win.resizable(False, False)
    win.protocol("WM_DELETE_WINDOW", lambda: None)
    frame = ttk.Frame(win, padding=16)
    frame.pack(fill="both", expand=True)
    label = ttk.Label(frame, text="Starting...", width=64)
    label.pack(anchor="w", pady=(0, 8))
    bar = ttk.Progressbar(frame, maximum=max(total, 1), length=460, mode="determinate")
    bar.pack(fill="x")

    def progress(done: int, text: str) -> None:
        messages.put(("progress", done, text))

    def runner() -> None:
        try:
            messages.put(("done", job(progress), None))
        except Exception as exc:
            messages.put(("done", None, exc))

    def poll() -> None:
        try:
            while True:
                msg = messages.get_nowait()
                if msg[0] == "progress":
                    bar["value"] = msg[1]
                    label.configure(text=msg[2])
                    continue
                win.destroy()
                on_done(msg[1], msg[2])
                if owns_root:
                    parent.destroy()
                return
        except queue.Empty:
            pass
        win.after(100, poll)

    threading.Thread(target=runner, daemon=True).start()
    win.after(100, poll)
    if owns_root:
        parent.mainloop()
        _release_tk_on_main_thread()


# --------------------------------------------------------------------------- #
# Adjust real FPS
# --------------------------------------------------------------------------- #


def _coerce_fps_fraction(real_fps: float | Fraction | str) -> Fraction:
    if isinstance(real_fps, str):
        return parse_fps_fraction(real_fps)
    if isinstance(real_fps, Fraction):
        rate_frac = real_fps
    else:
        rate_frac = Fraction(float(real_fps)).limit_denominator(1001)
    if not 0.0 < float(rate_frac) < 10_000.0:
        raise ValueError(f"FPS must be between 0 and 10000 (got {float(rate_frac)})")
    return rate_frac


def _ask_real_fps(parent: Any) -> Fraction | None:
    from tkinter import messagebox, simpledialog

    while True:
        typed = simpledialog.askstring(
            "Adjust real FPS",
            "Enter the real (capture) FPS for all selected videos.\n"
            "Float or fraction (e.g. 29.97 or 30000/1001).\n"
            "Keeps every frame; duration becomes frames / real FPS.",
            parent=parent,
        )
        if typed is None or not typed.strip():
            return None
        try:
            return parse_fps_fraction(typed)
        except ValueError as exc:
            messagebox.showerror("Adjust real FPS", str(exc), parent=parent)


def run_fpsfix_batch(
    abs_paths: list[str],
    rate_frac: Fraction,
    out_dir: Path,
    *,
    progress: Callable[[int, str], None] | None = None,
) -> list[dict[str, Any]]:
    """Retag every video into ``out_dir`` and write ``fpsfix_summary.csv``."""
    rate = float(rate_frac)
    total = len(abs_paths)
    rows: list[dict[str, Any]] = []
    for index, src in enumerate(abs_paths):
        src_path = Path(src)
        if progress:
            progress(index, f"Adjusting {src_path.name} ({index + 1}/{total})")
        print(f"\nAdjusting {escape(src_path.name)} -> {rate:g} fps ...")
        row = adjust_video_fps(src_path, rate_frac, out_dir / src_path.name)
        rows.append(row)
        if row.get("ok"):
            print(
                f"  OK ({row.get('method')}) "
                f"{format_fps(row.get('fps_in'))} -> {format_fps(row.get('fps_out'))} fps, "
                f"frames {row.get('frames_in')} -> {row.get('frames_out')}"
            )
        else:
            print(f"  [red]FAILED[/red]: {escape(str(row.get('error')))}")
    if progress:
        progress(total, "Writing summary...")
    summary = _write_fpsfix_summary(out_dir, rows, rate)
    ok_n = sum(1 for r in rows if r.get("ok"))
    print(f"\nDone: {ok_n}/{len(rows)} succeeded.")
    print(f"Summary: {escape(str(summary))}")
    return rows


def adjust_videos_fps(
    directory_path: str | None = None,
    video_files: list[str] | None = None,
    real_fps: float | Fraction | str | None = None,
    show_gui: bool = True,
) -> Path | None:
    """Batch-retag videos to a shared real FPS; write ``processed_fpsfix_<ts>/``.

    Headless (``show_gui=False``) runs synchronously. With the GUI the batch
    runs in a worker thread behind a progress dialog and the output directory
    is returned immediately.
    """
    print(f"Running script: {Path(__file__).name}")
    print(f"Script directory: {Path(__file__).parent}")
    print("Starting Adjust real FPS...")

    root: Any = None
    owns_root = False
    if show_gui:
        root, owns_root = _tk_parent()

    def _abort(message: str) -> None:
        print(message)
        if owns_root and root is not None:
            root.destroy()

    rate_frac: Fraction | None = None
    if real_fps is not None:
        try:
            rate_frac = _coerce_fps_fraction(real_fps)
        except (ValueError, TypeError, ZeroDivisionError) as exc:
            _abort(f"Error: {exc}")
            return None
    if rate_frac is None:
        if root is None:
            _abort("Error: --set-fps is required in CLI mode.")
            return None
        rate_frac = _ask_real_fps(root)
        if rate_frac is None:
            _abort("Cancelled: no FPS entered.")
            return None

    if not directory_path and not video_files:
        if root is None:
            _abort("Error: No directory or files provided in CLI mode.")
            return None
        from tkinter import filedialog

        directory_path = filedialog.askdirectory(
            parent=root, title="Select the directory containing videos to retag"
        )
        if not directory_path:
            _abort("Cancelled: no directory selected.")
            return None

    abs_paths = _list_video_paths(directory_path, video_files)
    if not abs_paths:
        if root is not None:
            from tkinter import messagebox

            messagebox.showinfo(
                "Adjust real FPS", f"No video files found in:\n{directory_path}", parent=root
            )
        _abort("Error: No video files found.")
        return None

    rate = float(rate_frac)
    base_dir = directory_path or os.path.dirname(abs_paths[0])
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(base_dir) / f"processed_fpsfix_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    _print_equivalent_cli(
        _format_fpsfix_cli(real_fps=rate, directory_path=directory_path, video_files=video_files)
    )
    print(f"Target real FPS: {rate:g}")
    print(f"Output directory: {escape(str(out_dir))}")

    if root is None:
        run_fpsfix_batch(abs_paths, rate_frac, out_dir)
        return out_dir

    final_rate = rate_frac

    def _job(progress: Callable[[int, str], None]) -> list[dict[str, Any]]:
        return run_fpsfix_batch(abs_paths, final_rate, out_dir, progress=progress)

    def _done(rows: Any, exc: BaseException | None) -> None:
        from tkinter import messagebox

        if exc is not None:
            messagebox.showerror("Adjust real FPS", f"Adjust real FPS failed:\n{exc}", parent=root)
            return
        failed = [r for r in rows if not r.get("ok")]
        message = (
            f"Finished {len(rows) - len(failed)}/{len(rows)} videos at {rate:g} fps.\n\n"
            f"Output:\n{out_dir}"
        )
        if failed:
            names = "\n".join(str(r.get("file_name")) for r in failed[:10])
            message += f"\n\nFailed (see fpsfix_summary.csv):\n{names}"
            messagebox.showwarning("Adjust real FPS", message, parent=root)
        else:
            messagebox.showinfo("Adjust real FPS", message, parent=root)

    _run_background_job(root, owns_root, "Adjust real FPS", len(abs_paths), _job, _done)
    return out_dir


# --------------------------------------------------------------------------- #
# Extract metadata: outputs
# --------------------------------------------------------------------------- #

METADATA_CSV_FIELDS = (
    "file_name",
    "path",
    "frame_count",
    "frame_count_source",
    "display_fps",
    "r_frame_rate",
    "avg_fps",
    "avg_frame_rate",
    "capture_fps",
    "recommended_sampling_hz",
    "is_vfr",
    "duration",
    "width",
    "height",
    "rotation",
    "codec_name",
    "container_format",
    "size_bytes",
    "bitrate",
    "warnings",
    "error",
)


def _format_metadata_cli(directory_path: str | None, video_files: list[str] | None) -> str:
    parts = ["uv run vaila/numberframes.py"]
    if video_files:
        parts.extend(shlex.quote(str(p)) for p in video_files)
    elif directory_path:
        parts.append(f"--dir {shlex.quote(str(directory_path))}")
    parts.append("--cli")
    return " ".join(parts)


def write_metadata_outputs(
    infos: list[dict[str, Any]], base_dir: str | Path, out_dir: Path
) -> dict[str, Path]:
    """Write the aligned text report, CSV table and full JSON into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "basic": out_dir / "video_metadata_basic.txt",
        "csv": out_dir / "video_metadata.csv",
        "json": out_dir / "video_metadata_full.json",
    }
    n_err = sum(1 for i in infos if "error" in i)

    headers = [title for _key, title, _width in SUMMARY_COLUMNS]
    report = [
        "vailá - video metadata",
        f"Directory : {base_dir}",
        f"Generated : {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"Videos    : {len(infos)} ({n_err} errors)",
        "",
        _text_table(headers, [summary_row(i) for i in infos]),
        "",
        "Frames prefixed with ~ are estimated from duration x FPS.",
    ]
    label_width = max(len(label) for i in infos for label, _ in details_lines(i)) if infos else 0
    for info in infos:
        report.extend(["", "=" * 72, str(info.get("file_name")), "-" * 72])
        report.extend(f"  {label:<{label_width}} : {value}" for label, value in details_lines(info))
    files["basic"].write_text("\n".join(report) + "\n", encoding="utf-8")

    with open(files["csv"], "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for info in infos:
            row = {k: info.get(k) for k in METADATA_CSV_FIELDS}
            row["warnings"] = "; ".join(info_warnings(info))
            row["error"] = info.get("error") or ""
            writer.writerow(row)

    with open(files["json"], "w", encoding="utf-8") as f:
        json.dump(infos, f, indent=2, ensure_ascii=False, default=str)
    return files


def extract_videos_metadata(
    abs_paths: list[str],
    base_dir: str | Path,
    *,
    out_dir: Path | None = None,
    progress: Callable[[int, dict[str, Any]], None] | None = None,
) -> tuple[list[dict[str, Any]], Path, dict[str, Path]]:
    """Probe all videos in parallel and write ``processed_metadata_<ts>/``."""
    if out_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path(base_dir) / f"processed_metadata_{timestamp}"
    infos: list[dict[str, Any]] = []
    if abs_paths:
        workers = min(len(abs_paths), max(2, os.cpu_count() or 4))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(get_video_info, p): p for p in abs_paths}
            for done, fut in enumerate(as_completed(futures), start=1):
                path = futures[fut]
                try:
                    info = fut.result()
                except Exception as exc:
                    info = {"file_name": os.path.basename(path), "path": path, "error": str(exc)}
                infos.append(info)
                if progress:
                    progress(done, info)
    infos.sort(key=lambda d: str(d.get("file_name", "")).lower())
    files = write_metadata_outputs(infos, base_dir, out_dir)
    return infos, out_dir, files


def print_metadata_summary(
    infos: list[dict[str, Any]], files: dict[str, Path] | None = None
) -> None:
    from rich.console import Console
    from rich.table import Table

    console = Console()
    if not console.is_terminal:
        console = Console(width=160)
    table = Table(title="Video metadata", header_style="bold cyan", title_style="bold")
    name_width = min(max((len(str(i.get("file_name", ""))) for i in infos), default=4), 32)
    for key, title, _width in SUMMARY_COLUMNS:
        if key == "file":
            table.add_column(title, overflow="fold", justify="left", min_width=name_width)
        else:
            table.add_column(title, no_wrap=True, justify="right")
    for info in infos:
        style = "red" if "error" in info else ("yellow" if info_warnings(info) else None)
        table.add_row(*(escape(c) for c in summary_row(info)), style=style)
    console.print()
    console.print(table)
    for info in infos:
        name = escape(str(info.get("file_name")))
        if "error" in info:
            console.print(f"  [red]error[/red] {name}: {escape(str(info['error']))}")
        for warning in info_warnings(info):
            console.print(f"  [yellow]check[/yellow] {name}: {escape(warning)}")
    if files:
        console.print()
        for label, path in (("Report", "basic"), ("Table", "csv"), ("Full JSON", "json")):
            console.print(f"{label:>10}: {escape(str(files[path]))}")


# --------------------------------------------------------------------------- #
# Extract metadata: results window
# --------------------------------------------------------------------------- #


class MetadataResultsWindow:
    """Sortable table of video metadata, filled live by a worker thread."""

    def __init__(
        self, parent: Any, abs_paths: list[str], base_dir: str, *, owns_root: bool = False
    ) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.parent = parent
        self.owns_root = owns_root
        self.abs_paths = abs_paths
        self.base_dir = base_dir
        self.infos: dict[str, dict[str, Any]] = {}
        self.out_dir: Path | None = None
        self._messages: queue.Queue[tuple[Any, ...]] = queue.Queue()
        self._sort_column = "file"
        self._sort_ascending = True

        win = tk.Toplevel(parent)
        self.win = win
        win.title("vailá - Video metadata")
        win.geometry("1200x660")
        win.minsize(820, 420)
        win.protocol("WM_DELETE_WINDOW", self.close)
        win.bind("<Escape>", lambda _e: self.close())

        header = ttk.Frame(win, padding=(12, 10, 12, 4))
        header.pack(fill="x")
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text="Video metadata", font=("TkDefaultFont", 13, "bold")).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(header, text=f"Folder: {base_dir}").grid(row=1, column=0, sticky="w")
        self.output_label = ttk.Label(header, text="Output: written when the analysis finishes")
        self.output_label.grid(row=2, column=0, sticky="w")
        self.status_label = ttk.Label(header, text=f"Analyzing 0/{len(abs_paths)} videos...")
        self.status_label.grid(row=3, column=0, sticky="w", pady=(6, 0))
        self.progress = ttk.Progressbar(header, maximum=max(len(abs_paths), 1))
        self.progress.grid(row=4, column=0, sticky="ew", pady=(2, 4))

        paned = ttk.PanedWindow(win, orient="vertical")
        paned.pack(fill="both", expand=True, padx=12)

        table_frame = ttk.Frame(paned)
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(
            table_frame,
            columns=[key for key, _t, _w in SUMMARY_COLUMNS],
            show="headings",
            selectmode="extended",
        )
        for key, title, width in SUMMARY_COLUMNS:
            self.tree.heading(key, text=title, command=lambda k=key: self._sort_by(k))
            self.tree.column(
                key,
                width=width,
                minwidth=40,
                anchor="w" if key == "file" else "center",
                stretch=key == "file",
            )
        ysb = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        xsb = ttk.Scrollbar(table_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        ysb.grid(row=0, column=1, sticky="ns")
        xsb.grid(row=1, column=0, sticky="ew")
        self.tree.tag_configure("warn", background="#fff4cc")
        self.tree.tag_configure("error", background="#f8d0d0", foreground="#7a0000")
        self.tree.bind("<<TreeviewSelect>>", self._on_select)
        paned.add(table_frame, weight=3)

        details_frame = ttk.LabelFrame(paned, text="Details", padding=6)
        self.details = tk.Text(
            details_frame, height=10, wrap="none", font="TkFixedFont", relief="flat"
        )
        self.details.pack(fill="both", expand=True)
        self.details.configure(state="disabled")
        paned.add(details_frame, weight=1)

        footer = ttk.Frame(win, padding=(12, 8))
        footer.pack(fill="x")
        ttk.Label(
            footer,
            text="Yellow: check (VFR, estimated frames, capture FPS)   Red: read error   "
            "~: estimated frame count",
            foreground="#555555",
        ).pack(side="left")
        ttk.Button(footer, text="Close", command=self.close).pack(side="right")
        self.btn_fps = ttk.Button(
            footer, text="Adjust real FPS...", command=self.adjust_fps, state="disabled"
        )
        self.btn_fps.pack(side="right", padx=(0, 6))
        self.btn_copy = ttk.Button(
            footer, text="Copy summary", command=self.copy_summary, state="disabled"
        )
        self.btn_copy.pack(side="right", padx=(0, 6))
        self.btn_open = ttk.Button(
            footer, text="Open output folder", command=self.open_output, state="disabled"
        )
        self.btn_open.pack(side="right", padx=(0, 6))

        threading.Thread(target=self._worker, daemon=True).start()
        win.after(100, self._poll)

    # ----- worker / polling ------------------------------------------------ #

    def _worker(self) -> None:
        try:
            infos, out_dir, files = extract_videos_metadata(
                self.abs_paths,
                self.base_dir,
                progress=lambda done, info: self._messages.put(("info", done, info)),
            )
            print_metadata_summary(infos, files)
            self._messages.put(("done", out_dir))
        except Exception as exc:
            self._messages.put(("failed", str(exc)))

    def _alive(self) -> bool:
        try:
            return bool(self.win.winfo_exists())
        except Exception:
            return False

    def _poll(self) -> None:
        if not self._alive():
            return
        try:
            while True:
                msg = self._messages.get_nowait()
                if msg[0] == "info":
                    self._add_row(msg[2])
                    self.progress["value"] = msg[1]
                    self.status_label.configure(
                        text=f"Analyzing {msg[1]}/{len(self.abs_paths)} videos..."
                    )
                elif msg[0] == "done":
                    self._finish(msg[1])
                    return
                else:
                    from tkinter import messagebox

                    self.status_label.configure(text=f"Failed: {msg[1]}")
                    messagebox.showerror("Video metadata", msg[1], parent=self.win)
                    return
        except queue.Empty:
            pass
        self.win.after(100, self._poll)

    def _add_row(self, info: dict[str, Any]) -> None:
        iid = str(len(self.infos))
        self.infos[iid] = info
        if "error" in info:
            tags: tuple[str, ...] = ("error",)
        elif info_warnings(info):
            tags = ("warn",)
        else:
            tags = ()
        self.tree.insert("", "end", iid=iid, values=summary_row(info), tags=tags)

    def _finish(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        total = len(self.infos)
        n_err = sum(1 for i in self.infos.values() if "error" in i)
        n_warn = sum(1 for i in self.infos.values() if info_warnings(i))
        self.progress["value"] = self.progress["maximum"]
        self.output_label.configure(text=f"Output: {out_dir}")
        self.status_label.configure(
            text=f"Done: {total} video(s), {n_warn} to check, {n_err} error(s). "
            "Click a column header to sort."
        )
        for button in (self.btn_open, self.btn_copy, self.btn_fps):
            button.configure(state="normal")
        self._sort_by("file", ascending=True)
        children = self.tree.get_children()
        if children:
            self.tree.selection_set(children[0])
            self.tree.focus(children[0])

    # ----- table interaction ---------------------------------------------- #

    @staticmethod
    def _sort_value(info: dict[str, Any], column: str) -> Any:
        if column == "file":
            return str(info.get("file_name", "")).lower()
        if "error" in info:
            return None
        width, height = info.get("width"), info.get("height")
        return {
            "frames": info.get("frame_count"),
            "display_fps": info.get("display_fps"),
            "avg_fps": info.get("avg_fps"),
            "capture_fps": info.get("capture_fps"),
            "duration": info.get("duration"),
            "resolution": width * height if width and height else None,
            "rotation": info.get("rotation"),
            "codec": str(info.get("codec_name") or "").lower(),
            "vfr": int(bool(info.get("is_vfr"))),
        }.get(column)

    def _sort_by(self, column: str, ascending: bool | None = None) -> None:
        if ascending is None:
            ascending = not self._sort_ascending if column == self._sort_column else True
        self._sort_column, self._sort_ascending = column, ascending
        values = {iid: self._sort_value(info, column) for iid, info in self.infos.items()}
        present = sorted(
            (iid for iid, v in values.items() if v is not None),
            key=lambda iid: values[iid],
            reverse=not ascending,
        )
        missing = [iid for iid, v in values.items() if v is None]
        for index, iid in enumerate(present + missing):
            self.tree.move(iid, "", index)
        for key, title, _width in SUMMARY_COLUMNS:
            arrow = (" ▲" if ascending else " ▼") if key == column else ""
            self.tree.heading(key, text=title + arrow)

    def _on_select(self, _event: Any = None) -> None:
        selection = self.tree.selection()
        if not selection:
            return
        info = self.infos[selection[0]]
        lines = details_lines(info)
        width = max(len(label) for label, _ in lines)
        text = f"{info.get('file_name')}\n" + "\n".join(
            f"  {label:<{width}} : {value}" for label, value in lines
        )
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        self.details.insert("1.0", text)
        self.details.configure(state="disabled")

    # ----- actions --------------------------------------------------------- #

    def open_output(self) -> None:
        if self.out_dir is None:
            return
        try:
            _open_in_file_manager(self.out_dir)
        except OSError as exc:
            from tkinter import messagebox

            messagebox.showerror("Open output folder", str(exc), parent=self.win)

    def copy_summary(self) -> None:
        headers = [title for _key, title, _width in SUMMARY_COLUMNS]
        rows = [summary_row(self.infos[iid]) for iid in self.tree.get_children()]
        text = "\n".join("\t".join(r) for r in [headers, *rows])
        self.win.clipboard_clear()
        self.win.clipboard_append(text)
        self.status_label.configure(
            text=f"Copied {len(rows)} row(s) to the clipboard (tab-separated)."
        )

    def adjust_fps(self) -> None:
        selection = self.tree.selection() or self.tree.get_children()
        paths = [
            str(self.infos[iid]["path"]) for iid in selection if "error" not in self.infos[iid]
        ]
        if not paths:
            return
        adjust_videos_fps(video_files=paths, show_gui=True)

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.win.destroy()
        if self.owns_root:
            with contextlib.suppress(Exception):
                self.parent.destroy()


# --------------------------------------------------------------------------- #
# Extract metadata: entry point
# --------------------------------------------------------------------------- #


def count_frames_in_videos(directory_path=None, video_files=None, show_gui=True) -> Path | None:
    """Extract metadata for a folder or file list.

    Headless returns the ``processed_metadata_<ts>/`` directory. With the GUI a
    results window opens (inside the vailá GUI it is non-blocking) and None is
    returned.
    """
    print(f"Running script: {Path(__file__).name}")
    print(f"Script directory: {Path(__file__).parent}")
    print("Starting video metadata extraction...")

    if not show_gui:
        abs_paths = _list_video_paths(directory_path, video_files)
        if not abs_paths:
            if directory_path or video_files:
                print("Error: No video files found.")
            else:
                print("Error: No directory or files provided in CLI mode.")
            return None
        base_dir = str(directory_path or os.path.dirname(abs_paths[0]))
        _print_equivalent_cli(_format_metadata_cli(directory_path, video_files))
        infos, out_dir, files = extract_videos_metadata(abs_paths, base_dir)
        print_metadata_summary(infos, files)
        return out_dir

    from tkinter import filedialog, messagebox

    root, owns_root = _tk_parent()
    if not directory_path and not video_files:
        directory_path = filedialog.askdirectory(
            parent=root, title="Select the directory containing videos"
        )
        if not directory_path:
            print("Cancelled: no directory selected.")
            if owns_root:
                root.destroy()
            return None

    abs_paths = _list_video_paths(directory_path, video_files)
    if not abs_paths:
        messagebox.showinfo(
            "Video metadata",
            f"No video files ({', '.join(VIDEO_EXTENSIONS)}) found in:\n{directory_path}",
            parent=root,
        )
        if owns_root:
            root.destroy()
        return None

    base_dir = str(directory_path or os.path.dirname(abs_paths[0]))
    _print_equivalent_cli(_format_metadata_cli(directory_path, video_files))
    print(f"Analyzing {len(abs_paths)} video(s) in {escape(base_dir)}")
    MetadataResultsWindow(root, abs_paths, base_dir, owns_root=owns_root)
    if owns_root:
        root.mainloop()
        _release_tk_on_main_thread()
    return None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Extract high-precision frame/metadata from videos, "
            "or retag container FPS (Adjust real FPS)."
        ),
        epilog="""
Examples:
  # GUI: pick a folder, results in a sortable table
  python numberframes.py

  # GUI on a given folder
  python numberframes.py --dir /path/to/videos

  # Headless metadata (writes processed_metadata_<timestamp>/)
  python numberframes.py --dir /path/to/videos --cli
  python numberframes.py /path/to/video1.mp4 /path/to/video2.avi --cli

  # Retag all videos in a directory to the real capture FPS
  python numberframes.py --set-fps 29.97 --dir /path/to/videos --cli
  python numberframes.py --set-fps 30000/1001 video1.mp4 video2.mp4 --cli
        """,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("videos", nargs="*", help="Specific video files to process")
    parser.add_argument("--dir", "-d", help="Directory containing videos to process")
    parser.add_argument("--cli", action="store_true", help="Run without GUI display")
    parser.add_argument(
        "--set-fps",
        metavar="FPS",
        help="Adjust real FPS (float or num/den). Writes processed_fpsfix_<timestamp>/",
    )
    args = parser.parse_args()
    show_gui_flag = not args.cli

    if args.set_fps is not None:
        try:
            cli_rate = parse_fps_fraction(args.set_fps)
        except ValueError as exc:
            parser.error(str(exc))
        adjust_videos_fps(
            directory_path=args.dir,
            video_files=args.videos or None,
            real_fps=cli_rate,
            show_gui=show_gui_flag,
        )
    else:
        result = count_frames_in_videos(
            directory_path=args.dir,
            video_files=args.videos or None,
            show_gui=show_gui_flag,
        )
        if not show_gui_flag and result is None:
            sys.exit(1)
