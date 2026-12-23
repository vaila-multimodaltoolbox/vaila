"""
===============================================================================
camera_metadata.py
===============================================================================
Author: Paulo R. P. Santiago
Creation Date: 23 December 2026
Update Date: 23 December 2026
Version: 0.4.19

Camera model and lens mode of a video, read from the GoPro GPMF box of the MP4
(``moov/udta/GPMF``). Only the box headers and that small box are read, so large
files are fast. Serial numbers are never read into the result.

Re-encoded videos lose the box; only the brand may then be known.

    python vaila/camera_metadata.py video.MP4
===============================================================================
"""

from __future__ import annotations

import json
import os
import struct
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any, BinaryIO

# GPMF keys that are copied. CASN, CAME and MUID identify the unit: left out on purpose.
_KEYS = ("MINF", "VFOV", "EISE", "DZOM", "ZFOV", "VRES", "VFPS", "FMWR")
_LENS_NAMES = {
    "W": "wide",
    "S": "superview",
    "L": "linear",
    "N": "narrow",
    "X": "max superview",
    "H": "hyperview",
}
_NUMBERS = {"b": "b", "B": "B", "s": "h", "S": "H", "l": "i", "L": "I", "f": "f", "d": "d"}


def _boxes(handle: BinaryIO, start: int, end: int) -> Iterator[tuple[bytes, int, int]]:
    position = start
    while position + 8 <= end:
        handle.seek(position)
        size, kind = struct.unpack(">I4s", handle.read(8))
        header = 8
        if size == 1:
            size, header = struct.unpack(">Q", handle.read(8))[0], 16
        elif size == 0:
            size = end - position
        if size < header:
            return
        yield kind, position + header, min(position + size, end)
        position += size


def _gpmf_box(path: Path) -> bytes | None:
    with open(path, "rb") as handle:
        for kind, start, end in _boxes(handle, 0, os.path.getsize(path)):
            if kind != b"moov":
                continue
            for kind2, start2, end2 in _boxes(handle, start, end):
                if kind2 != b"udta":
                    continue
                for kind3, start3, end3 in _boxes(handle, start2, end2):
                    if kind3 == b"GPMF":
                        handle.seek(start3)
                        return handle.read(min(end3 - start3, 1 << 20))
    return None


def _klv(buffer: bytes, found: dict[str, Any]) -> None:
    position = 0
    while position + 8 <= len(buffer):
        key, kind = buffer[position : position + 4], buffer[position + 4 : position + 5]
        length = buffer[position + 5] * struct.unpack(">H", buffer[position + 6 : position + 8])[0]
        data = buffer[position + 8 : position + 8 + length]
        if key == b"\x00\x00\x00\x00":
            return
        if kind == b"\x00":
            _klv(data, found)
        else:
            name = key.decode("latin1")
            code = kind.decode("latin1")
            if name in _KEYS and name not in found:
                if code == "c":
                    found[name] = data.split(b"\0")[0].decode("latin1").strip()
                elif code in _NUMBERS:
                    item = _NUMBERS[code]
                    count = len(data) // struct.calcsize(item)
                    values = struct.unpack(f">{count}{item}", data[: count * struct.calcsize(item)])
                    found[name] = values[0] if count == 1 else list(values)
        position += 8 + (length + 3) // 4 * 4


def read_camera_info(video: str | Path) -> dict[str, Any]:
    """Brand, model and lens mode; an empty dict when nothing is known."""
    path = Path(video)
    try:
        box = _gpmf_box(path)
        if box is None:
            with open(path, "rb") as handle:
                head = handle.read(1 << 16)
                handle.seek(max(0, os.path.getsize(path) - (1 << 21)))
                tail = handle.read()
            if b"GoPro " in head or b"GoPro " in tail:  # MP4 handler names
                return {"brand": "GoPro", "source": "handler name"}
            return {}
    except (OSError, struct.error):
        return {}
    found: dict[str, Any] = {}
    _klv(box, found)
    if "MINF" not in found:
        return {}
    info: dict[str, Any] = {"brand": "GoPro", "source": "GPMF", "model": found["MINF"]}
    if "VFOV" in found:
        info["lens_mode"] = found["VFOV"]
        info["lens"] = _LENS_NAMES.get(found["VFOV"], f"unknown ({found['VFOV']})")
    if "EISE" in found:
        info["hypersmooth"] = found["EISE"] == "Y"
    if "DZOM" in found:
        info["digital_zoom"] = found["DZOM"] == "Y"
    if "ZFOV" in found:
        info["diagonal_fov_deg"] = round(float(found["ZFOV"]), 2)
    if isinstance(found.get("VRES"), list):
        info["recorded_width"], info["recorded_height"] = found["VRES"][:2]
    if isinstance(found.get("VFPS"), list) and found["VFPS"][1]:
        info["recorded_fps"] = round(found["VFPS"][0] / found["VFPS"][1], 6)
    if "FMWR" in found:
        info["firmware"] = found["FMWR"]
    return info


def describe(info: dict[str, Any]) -> str:
    """One line such as ``GoPro HERO10 Black, superview, HyperSmooth off``."""
    if not info:
        return "N/A"
    parts = [f"{info['brand']} {info.get('model', '(model unknown)')}"]
    if "lens" in info:
        parts.append(info["lens"])
    if "hypersmooth" in info:
        parts.append(f"HyperSmooth {'on' if info['hypersmooth'] else 'off'}")
    if info.get("digital_zoom"):
        parts.append("digital zoom on")
    return ", ".join(parts)


if __name__ == "__main__":
    for argument in sys.argv[1:]:
        print(json.dumps(read_camera_info(argument), indent=1))
