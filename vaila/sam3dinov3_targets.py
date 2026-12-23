"""
Project: vailá
Script: sam3dinov3_targets.py
Authors: Paulo Santiago
Email: paulosantiago@usp.br
GitHub: https://github.com/vaila-multimodaltoolbox/vaila

Creation Date: 22 December 2026
Update Date: 23 December 2026
Version: 0.4.19

Description:
    Target mode of ``sam3dinov3.py``: choose ONE person (and optionally one ball)
    on a single frame and follow only those through the whole video.

    1. ``preview``: SAM 3 image model with the text prompts "person" and
       "sports ball" on one frame; writes a numbered PNG and a JSON.
    2. ``track``: the SAM 3 *tracker* alone (no per-frame detector), seeded with
       the chosen boxes. A YOLO26 pass on a crop around each target then checks
       the tracker. Where the detector contradicts it, the path is rebuilt from
       detections between two trusted frames; what cannot be confirmed is marked
       ``predicted`` or ``lost`` and is never reported as a measurement.

    3. ``select`` (batch): instead of typing IDs, a ``regions.toml`` says where
       each object (person, ball, any other name) is expected at the start. The
       largest and most central detection inside its region is chosen; an object
       sharing the person's region is judged by its distance to the person's feet.

    The chosen person is written with ID 1; the preview number is kept as source.

    Status per frame:
        tracked     SAM 3 tracker, confirmed by the detector
        unverified  SAM 3 tracker, detector silent
        reacquired  tracker was wrong or empty; detector position used
        predicted   no measurement, interpolated (separate columns)
        lost        no measurement

Usage:
    python vaila/sam3dinov3_targets.py preview -i video.mp4 -o outdir
    python vaila/sam3dinov3_targets.py track -i video.mp4 -o sam_dir \
        --selection sam_dir/targets_selection.json
    python vaila/sam3dinov3_targets.py select --request request.json

License:
    This program is licensed under the GNU Affero General Public License v3.0.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import tomllib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SELECTION_FILE = "targets_selection.json"
PREVIEW_JSON = "targets_preview.json"
PREVIEW_PNG = "targets_preview.png"
SELECTION_DIR = "selection"
REPORT_CSV = "selection_report.csv"
# Weight of the box size against the distance to the region centre.
SIZE_WEIGHT = 0.6
DEFAULT_SEARCH = {"max_seconds": 2.0, "step_seconds": 0.25}
MEASURED = ("tracked", "unverified", "reacquired")
STATUSES = (*MEASURED, "predicted", "lost")

# class name -> (preview prefix, SAM 3 prompt, score threshold, COCO class)
CLASSES = {
    "person": ("P", "person", 0.3, 0),
    "ball": ("B", "sports ball", 0.2, 32),
}
BALL_REFINE_PROMPTS = ("ball", "soccer ball", "futsal ball")
# The chosen person is written with this ID; the preview number is only its source.
OUTPUT_PERSON_ID = 1
NAME_ALIASES = {"sports ball": "ball", "soccer ball": "ball", "futsal ball": "ball"}

SUPPORT_IOU = 0.3
CONTRA_CONF = 0.15
CONTRA_MIN_FRAMES = 5
CONTRA_MIN_FRACTION = 0.3
REPAIR_MIN_COVERAGE = 0.3
MAX_PREDICT_GAP = 30

Box = list[float]
SimFn = Callable[[int, Box], float]


def _log(message: str) -> None:
    print(f">> vaila/sam3dinov3_targets: {message}", flush=True)


# --------------------------------------------------------------------------- #
# geometry and selection
# --------------------------------------------------------------------------- #
def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _center(box: Sequence[float]) -> tuple[float, float]:
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def _size(box: Sequence[float]) -> float:
    return max(box[2] - box[0], box[3] - box[1], 1.0)


def number_detections(dets: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    """NMS, then number left-to-right (``P1``, ``P2``, ...)."""
    kept: list[dict[str, Any]] = []
    for det in sorted(dets, key=lambda d: -float(d["score"])):
        if all(box_iou(det["box"], other["box"]) < 0.5 for other in kept):
            kept.append(det)
    kept.sort(key=lambda d: (d["box"][0], d["box"][1]))
    return [{**d, "label": f"{prefix}{i}", "id": i} for i, d in enumerate(kept, start=1)]


def canonical_name(name: str) -> str:
    """``"Sports  Ball"`` -> ``ball``; any other object keeps its words (the SAM 3 prompt)."""
    text = " ".join(str(name).lower().split())
    return NAME_ALIASES.get(text, text)


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def class_spec(name: str) -> tuple[str, str, float]:
    """Preview label prefix, SAM 3 prompt and score threshold of an object."""
    if name in CLASSES:
        prefix, prompt, threshold, _coco = CLASSES[name]
        return prefix, prompt, threshold
    return f"{slug(name)}_", name, 0.3


def target_names(selection: dict[str, Any]) -> list[str]:
    """Followed objects, person first, then the ball, then the others."""
    ball = ["ball"] if selection.get("ball") else []
    return ["person", *ball, *sorted(selection.get("extra") or {})]


def target_entry(selection: dict[str, Any], name: str) -> dict[str, Any]:
    return selection[name] if name in ("person", "ball") else selection["extra"][name]


def video_info(path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {path}")
    info = {
        "name": path.name,
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    return info


def resolve_selection(
    video_path: Path,
    preview_path: Path | None,
    person_id: int | None,
    ball_id: int | None = None,
    ball_box: Sequence[float] | None = None,
    person_box: Sequence[float] | None = None,
    frame: int = 0,
    object_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Turn the user's IDs/boxes into the seed that the tracker receives.

    Raises ``ValueError`` when an ID does not exist, the preview belongs to another
    video, or no person was chosen (the 3D stage needs one).
    """
    info = video_info(video_path)
    preview: dict[str, Any] = {}
    if preview_path is not None:
        preview = json.loads(Path(preview_path).read_text(encoding="utf-8"))
        theirs = preview.get("video", {})
        for key in ("name", "width", "height", "n_frames"):
            if theirs.get(key) != info[key]:
                raise ValueError(
                    f"{preview_path} was made for another video "
                    f"({key}: {theirs.get(key)} != {info[key]})"
                )
        frame = int(preview.get("frame", 0))

    def _pick(kind: str, number: int | None, box: Sequence[float] | None) -> dict | None:
        if box is not None:
            x1, y1, x2, y2 = (float(v) for v in box)
            if x2 - x1 < 2 or y2 - y1 < 2:
                raise ValueError(f"--{kind}-box must be x1 y1 x2 y2 with x2>x1 and y2>y1")
            return {"id": int(number or 1), "box": [x1, y1, x2, y2], "manual": True}
        if number is None:
            return None
        items = preview.get("detections", {}).get(kind, [])
        for det in items:
            if int(det["id"]) == int(number):
                return {"id": int(number), "box": [float(v) for v in det["box"]]}
        raise ValueError(
            f"{kind} ID {number} is not in the preview "
            f"(available: {[int(d['id']) for d in items] or 'none, run --preview-targets'})"
        )

    person = _pick("person", person_id, person_box)
    if person is None:
        raise ValueError("Choose the person to follow with --person-id (see --preview-targets).")
    selection = {
        "video": info,
        "frame": int(frame),
        "person": person,
        "ball": _pick("ball", ball_id, ball_box),
        "output_id": OUTPUT_PERSON_ID,
    }
    extra: dict[str, Any] = {}
    for item in object_ids or []:
        name, separator, number = str(item).rpartition("=")
        name = canonical_name(name)
        if not separator or not slug(name) or not number.strip().isdigit():
            raise ValueError(f"--object-id must be NAME=N (got {item!r})")
        if name in ("person", "ball"):
            raise ValueError(f"use --{name}-id for the {name}")
        extra[name] = _pick(name, int(number), None)
    if extra:
        selection["extra"] = extra
    # Every object asked for by the regions keeps its CSV columns, found or not.
    requested = {n for n in preview.get("chosen", {}) if n not in ("person", "ball")}
    if requested | set(extra):
        selection["requested"] = sorted(requested | set(extra))
    return selection


def selection_signature(selection: dict[str, Any] | None) -> str | None:
    """Stable text used to refuse resuming a run made for other targets."""
    if not selection:
        return None
    keys = {k: selection.get(k) for k in ("video", "frame", "person", "ball")}
    if selection.get("extra"):
        keys["extra"] = selection["extra"]
    if "output_id" in selection:  # absent in runs that kept the preview number
        keys["output_id"] = selection["output_id"]
    return json.dumps(keys, sort_keys=True)


def saved_signature(sam_dir: Path) -> str | None:
    path = Path(sam_dir) / SELECTION_FILE
    if not path.is_file():
        return None
    try:
        return selection_signature(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError):
        return None


# --------------------------------------------------------------------------- #
# selection by initial region (CPU)
# --------------------------------------------------------------------------- #
def _check_region(name: str, value: Any) -> list[float]:
    try:
        x1, y1, x2, y2 = (float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"region '{name}' must be [x1, y1, x2, y2]") from exc
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError(
            f"region '{name}' must be fractions of the frame with 0 <= x1 < x2 <= 1 "
            f"and 0 <= y1 < y2 <= 1 (got {[x1, y1, x2, y2]})"
        )
    return [x1, y1, x2, y2]


def load_regions(path: Path) -> dict[str, Any]:
    """Read ``regions.toml``: ``[regions] <object> = [x1, y1, x2, y2]``, ``person`` required.

    Any object name (English) is a SAM 3 prompt. Several objects may share one box.
    """
    try:
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"could not read regions file {path}: {exc}") from exc
    objects: dict[str, list[float]] = {}
    slugs: set[str] = set()
    for key, value in data.get("regions", {}).items():
        name = canonical_name(key)
        if not slug(name) or slug(name) in slugs:
            raise ValueError(f"{path}: object name {key!r} is empty or repeated")
        slugs.add(slug(name))
        objects[name] = _check_region(name, value)
    if "person" not in objects:
        raise ValueError(f"{path} needs [regions] person = [x1, y1, x2, y2]")
    search = {**DEFAULT_SEARCH, **data.get("search", {})}
    if float(search["step_seconds"]) <= 0 or float(search["max_seconds"]) < 0:
        raise ValueError("[search] needs step_seconds > 0 and max_seconds >= 0")
    # person first, then the ball, then the others
    order = sorted(objects, key=lambda n: (n != "person", n != "ball", n))
    return {
        "objects": {name: objects[name] for name in order},
        "max_seconds": float(search["max_seconds"]),
        "step_seconds": float(search["step_seconds"]),
    }


def save_regions(path: Path, objects: Mapping[str, Sequence[float]]) -> Path:
    """Write ``regions.toml`` (fractions of the frame)."""
    lines = ["# Initial regions as fractions of the frame (0-1): x1, y1, x2, y2", "[regions]"]
    for key, box in objects.items():
        name = canonical_name(key)
        values = ", ".join(f"{v:.4f}" for v in _check_region(name, box))
        toml_key = name if re.fullmatch(r"[a-z0-9_-]+", name) else json.dumps(name)
        lines.append(f"{toml_key} = [{values}]")
    lines += ["", "[search]"]
    lines += [f"{key} = {value}" for key, value in DEFAULT_SEARCH.items()]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def regions_hash(regions: dict[str, Any]) -> str:
    text = json.dumps(regions, sort_keys=True)
    return hashlib.sha1(text.encode(), usedforsecurity=False).hexdigest()[:12]


def pick_in_region(
    detections: Sequence[dict[str, Any]],
    region: Sequence[float],
    width: int,
    height: int,
    kind: str,
    reference: tuple[float, float] | None = None,
) -> tuple[dict[str, Any] | None, int]:
    """Largest and most central detection inside the region, and the candidate count.

    A person counts as inside when the feet (bottom centre) are; anything else when its
    centre is. "Central" means close to ``reference`` (pixels), by default the region centre.
    """
    x1, y1, x2, y2 = (v * s for v, s in zip(region, (width, height, width, height), strict=True))
    found: list[tuple[dict[str, Any], float, float]] = []
    for det in detections:
        cx, cy = _center(det["box"])
        if kind == "person":
            cy = det["box"][3]
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            bx1, by1, bx2, by2 = det["box"]
            area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            mx, my = _center(det["box"])
            rx, ry = reference or ((x1 + x2) / 2, (y1 + y2) / 2)
            distance = math.hypot(mx - rx, my - ry)
            found.append((det, area, distance))
    if not found:
        return None, 0
    largest = max(area for _, area, _ in found) or 1.0
    half_diagonal = math.hypot(x2 - x1, y2 - y1) / 2 or 1.0

    def _score(item: tuple[dict[str, Any], float, float]) -> float:
        _det, area, distance = item
        centrality = max(0.0, 1.0 - distance / half_diagonal)
        return SIZE_WEIGHT * area / largest + (1 - SIZE_WEIGHT) * centrality

    return max(found, key=_score)[0], len(found)


def seed_frames(regions: dict[str, Any], fps: float, n_frames: int, start: int = 0) -> list[int]:
    """Frames tried, in order, until the targets show up inside their regions."""
    fps = fps if fps and fps > 0 else 30.0
    step = max(1, round(regions["step_seconds"] * fps))
    last = min(n_frames - 1, start + round(regions["max_seconds"] * fps))
    return list(range(min(start, max(n_frames - 1, 0)), last + 1, step)) or [0]


def choose_seed(
    detect: Callable[[int], dict[str, list[dict[str, Any]]]],
    frames: Sequence[int],
    regions: dict[str, Any],
    width: int,
    height: int,
) -> dict[str, Any]:
    """First frame with every object in place; else the one with the person and most objects."""
    objects = regions["objects"]
    best: dict[str, Any] | None = None
    best_found = -1
    for frame in frames:
        detections = detect(frame)
        chosen: dict[str, int | None] = {}
        candidates: dict[str, int] = {}
        person: dict[str, Any] | None = None
        for name, region in objects.items():
            # An object drawn with the person is the athlete's: prefer the one at their feet.
            reference = None
            if person is not None and region == objects["person"]:
                reference = (_center(person["box"])[0], person["box"][3])
            det, count = pick_in_region(
                detections.get(name, []), region, width, height, name, reference
            )
            if name == "person":
                person = det
            chosen[name] = det["id"] if det else None
            candidates[name] = count
        flags = [f"no_{slug(n)}" for n in objects if chosen[n] is None]
        flags += [f"ambiguous_{slug(n)}" for n in objects if candidates[n] > 1]
        result = {
            "frame": frame,
            "detections": detections,
            "chosen": chosen,
            "flags": flags,
            "candidates": candidates,
        }
        if all(chosen[n] is not None for n in objects):
            return result
        found = -1 if person is None else sum(v is not None for v in chosen.values())
        if best is None or found > best_found:
            best, best_found = result, found
    if best is None:
        raise ValueError("no frame to search")
    return best


def load_saved_choice(folder: Path, video_path: Path, signature: str) -> dict[str, Any] | None:
    """An earlier selection for the same video and regions (``chosen`` may be hand-edited)."""
    path = Path(folder) / PREVIEW_JSON
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if data.get("regions_hash") != signature or data.get("video") != video_info(video_path):
        return None
    return data


def write_selection_report(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    fields = ["video", "status", "frame", "person_id", "ball_id", "other_ids", "candidates"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _report_row(name: str, data: dict[str, Any]) -> dict[str, Any]:
    chosen = data.get("chosen", {})
    person = chosen.get("person")
    # "chosen" may have been edited by hand: report what will actually run.
    filled = {f"no_{slug(k)}" for k, number in chosen.items() if number is not None}
    flags = [f for f in data.get("flags", []) if f not in filled]
    others = [
        f"{k}={v}" for k, v in chosen.items() if k not in ("person", "ball") and v is not None
    ]
    return {
        "video": name,
        "status": "+".join(flags) or "ok",
        "frame": data.get("frame", ""),
        "person_id": "" if person is None else person,
        "ball_id": "" if chosen.get("ball") is None else chosen["ball"],
        "other_ids": ";".join(others),
        "candidates": ";".join(f"{k}={v}" for k, v in data.get("candidates", {}).items()),
    }


# --------------------------------------------------------------------------- #
# verification and repair (CPU only)
# --------------------------------------------------------------------------- #
def _best_path(
    nodes: list[list[tuple[Box, float]]],
    start: Box,
    end: Box | None,
) -> dict[int, tuple[Box, float]]:
    """Most probable sequence of detections between two trusted boxes.

    ``nodes[k]`` holds the candidates ``(box, conf)`` of the k-th frame of the run.
    Frames may be skipped (at a cost); speed above a size-based limit is forbidden.
    """
    v0 = max(12.0, 0.5 * _size(start))
    vmax = max(60.0, 2.0 * _size(start))
    n = len(nodes)

    def _step(a: Box, b: Box, gap: int) -> float | None:
        ca, cb = _center(a), _center(b)
        speed = math.hypot(cb[0] - ca[0], cb[1] - ca[1]) / gap
        if speed > vmax:
            return None
        return -0.5 * (speed / v0) ** 2 - 0.6 * (gap - 1)

    best: list[list[float]] = []
    back: list[list[tuple[int, int] | None]] = []
    for k, frame_nodes in enumerate(nodes):
        scores: list[float] = []
        links: list[tuple[int, int] | None] = []
        for box, conf in frame_nodes:
            reward = 1.0 + math.log(max(conf, 0.02) / 0.02)
            value, link = -math.inf, None
            first = _step(start, box, k + 1)
            if first is not None:
                value = first + reward
            for j in range(max(0, k - MAX_PREDICT_GAP), k):
                for m, (prev, _conf) in enumerate(nodes[j]):
                    step = _step(prev, box, k - j)
                    if step is not None and best[j][m] + step + reward > value:
                        value, link = best[j][m] + step + reward, (j, m)
            scores.append(value)
            links.append(link)
        best.append(scores)
        back.append(links)

    top, cursor = -math.inf, None
    for k in range(n):
        for m, (box, _conf) in enumerate(nodes[k]):
            if not math.isfinite(best[k][m]):
                continue
            tail = _step(box, end, n - k) if end is not None else -0.6 * (n - 1 - k)
            if tail is not None and best[k][m] + tail > top:
                top, cursor = best[k][m] + tail, (k, m)
    path: dict[int, tuple[Box, float]] = {}
    while cursor is not None:
        k, m = cursor
        path[k] = nodes[k][m]
        cursor = back[k][m]
    return path


def _drop_distractors(
    candidates: list[list[tuple[Box, float]]], boxes: list[Box | None], supported: list[bool]
) -> list[list[tuple[Box, float]]]:
    """Remove other objects (a second ball, a cone, another player) from unsure frames.

    Whatever the detector sees beside the target while the target is confirmed cannot
    be the target; the same detection is ignored up to ``MAX_PREDICT_GAP`` frames away.
    """
    others: list[list[Box]] = [
        [
            c
            for c, conf in candidates[i]
            if conf >= CONTRA_CONF and box_iou(c, boxes[i]) < 0.05  # ty: ignore
        ]
        if supported[i]
        else []
        for i in range(len(boxes))
    ]

    def _is_distractor(frame: int, box: Box) -> bool:
        cx, cy = _center(box)
        for i in range(max(0, frame - MAX_PREDICT_GAP), min(len(boxes), frame + MAX_PREDICT_GAP)):
            for other in others[i]:
                ox, oy = _center(other)
                # 2 px/frame of allowance for a panning camera
                if math.hypot(ox - cx, oy - cy) < 0.8 * _size(other) + 2.0 * abs(frame - i):
                    return True
        return False

    return [
        found if supported[k] else [(c, s) for c, s in found if not _is_distractor(k, c)]
        for k, found in enumerate(candidates)
    ]


def _round_boxes(
    out: list[Box | None], status: list[str], candidates: list[list[tuple[Box, float]]]
) -> None:
    """A ball is round: use it to clean the tracker's boxes (in place).

    A confirmed box much larger than the matching detection (ball + shoe) takes the
    detector box; an unconfirmed box that is elongated or oversized is not a ball.
    """
    for i, box in enumerate(out):
        if box is None:
            continue
        w, h = box[2] - box[0], box[3] - box[1]
        if status[i] == "tracked":
            matches = [c for c, _ in candidates[i] if box_iou(box, c) > SUPPORT_IOU]
            if matches:
                best = max(matches, key=lambda c: box_iou(box, c))
                if w * h > 1.5 * (best[2] - best[0]) * (best[3] - best[1]):
                    out[i] = list(best)
        elif status[i] == "unverified":
            near = [
                _size(out[k])  # ty: ignore[invalid-argument-type]
                for k in range(max(0, i - 15), min(len(out), i + 16))
                if status[k] == "tracked" and out[k] is not None
            ]
            elongated = max(w, h) > 1.3 * max(1.0, min(w, h))
            if elongated or (near and _size(box) > 1.3 * float(np.median(near))):
                out[i], status[i] = None, "lost"


def repair_track(
    boxes: list[Box | None],
    candidates: list[list[tuple[Box, float]]],
    seed_frame: int,
    similarity: SimFn | None = None,
    min_similarity: float = 0.5,
    round_target: bool = False,
) -> tuple[list[Box | None], list[str], list[Box | None]]:
    """Cross-check the tracker with the detector.

    Returns ``(measured boxes, status per frame, predicted boxes)``. A frame has a
    box in exactly one of the two lists, or in neither when it is ``lost``.
    """
    n = len(boxes)
    supported = [
        b is not None and any(box_iou(b, c) > SUPPORT_IOU for c, _ in candidates[i])
        for i, b in enumerate(boxes)
    ]
    if 0 <= seed_frame < n and boxes[seed_frame] is not None:
        supported[seed_frame] = True
    candidates = _drop_distractors(candidates, boxes, supported)

    contradicted = [False] * n
    for i, box in enumerate(boxes):
        if box is None or supported[i]:
            continue
        cx, cy = _center(box)
        for cand, conf in candidates[i]:
            ox, oy = _center(cand)
            if (
                conf >= CONTRA_CONF
                and box_iou(box, cand) < 0.05
                and math.hypot(ox - cx, oy - cy) < 8.0 * _size(box)
            ):
                contradicted[i] = True
                break

    out: list[Box | None] = list(boxes)
    status = [
        "tracked" if supported[i] else ("unverified" if b is not None else "lost")
        for i, b in enumerate(boxes)
    ]

    i = 0
    while i < n:
        if supported[i]:
            i += 1
            continue
        j = i
        while j < n and not supported[j]:
            j += 1
        run = range(i, j)
        n_contra = sum(contradicted[k] for k in run)
        broken = any(boxes[k] is None for k in run) or (
            n_contra >= CONTRA_MIN_FRAMES and n_contra >= CONTRA_MIN_FRACTION * len(run)
        )
        before = boxes[i - 1] if i > 0 else None
        after = boxes[j] if j < n else None
        anchor = before if before is not None else after
        if broken and anchor is not None:
            nodes: list[list[tuple[Box, float]]] = []
            for k in run:
                keep = []
                for cand, conf in candidates[k]:
                    if not 0.4 <= _size(cand) / _size(anchor) <= 2.5:
                        continue
                    if similarity is not None and similarity(k, cand) < min_similarity:
                        continue
                    keep.append((cand, conf))
                nodes.append(keep)
            if before is not None:
                path = _best_path(nodes, before, after)
            else:  # run at the start of the video: walk backwards from the anchor
                rev = _best_path(nodes[::-1], anchor, None)
                path = {len(nodes) - 1 - k: v for k, v in rev.items()}
            if len(path) >= REPAIR_MIN_COVERAGE * len(run):
                for offset, k in enumerate(run):
                    if offset in path:
                        out[k], status[k] = list(path[offset][0]), "reacquired"
                    else:
                        out[k], status[k] = None, "lost"
        i = j

    if round_target:
        _round_boxes(out, status, candidates)

    predicted: list[Box | None] = [None] * n
    known = [k for k in range(n) if out[k] is not None]
    for a, b in zip(known, known[1:], strict=False):
        if 1 < b - a <= MAX_PREDICT_GAP + 1:
            box_a, box_b = out[a], out[b]
            assert box_a is not None and box_b is not None
            for k in range(a + 1, b):
                t = (k - a) / (b - a)
                predicted[k] = [p + t * (q - p) for p, q in zip(box_a, box_b, strict=True)]
                status[k] = "predicted"
    return out, status, predicted


# --------------------------------------------------------------------------- #
# output files
# --------------------------------------------------------------------------- #
def _num(value: float | None) -> str:
    return "" if value is None else f"{value:.2f}"


def write_target_tracks_csv(
    path: Path,
    boxes: list[Box | None],
    status: list[str],
    predicted: list[Box | None],
    scores: list[float],
) -> None:
    header = "frame,status,x_px,y_px,w_px,h_px,cx_px,cy_px,bottom_x,bottom_y,score,pred_cx,pred_cy"
    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header.split(","))
        for i, box in enumerate(boxes):
            if box is None:
                cells = [""] * 9
            else:
                cx, cy = _center(box)
                values = (box[0], box[1], box[2] - box[0], box[3] - box[1], cx, cy, cx, box[3])
                cells = [_num(v) for v in values] + [_num(scores[i])]
            pred = predicted[i]
            pxy = _center(pred) if pred is not None else (None, None)
            writer.writerow([i, status[i], *cells, _num(pxy[0]), _num(pxy[1])])


def read_target_tracks_csv(path: Path) -> dict[int, dict[str, Any]]:
    """``frame -> {status, box|None}`` for the overlay and the pixel CSV."""
    rows: dict[int, dict[str, Any]] = {}
    with Path(path).open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            box = None
            if row["x_px"]:
                x, y = float(row["x_px"]), float(row["y_px"])
                box = [x, y, x + float(row["w_px"]), y + float(row["h_px"])]
            rows[int(row["frame"])] = {"status": row["status"], "box": box}
    return rows


def pixel_legend(extra_names: Sequence[str] = ()) -> dict[str, str]:
    """Meaning of every point of ``<stem>_targets_pixel.csv`` (p1-p3 never move)."""
    legend = {"p1": "person feet", "p2": "ball bottom", "p3": "ball centre"}
    for index, name in enumerate(extra_names):
        legend[f"p{4 + 2 * index}"] = f"{name} bottom"
        legend[f"p{5 + 2 * index}"] = f"{name} centre"
    return legend


def write_pixel_csv(
    path: Path,
    n_frames: int,
    person_feet: dict[int, tuple[float, float]],
    ball: dict[int, dict[str, Any]],
    extra: dict[str, dict[int, dict[str, Any]]] | None = None,
) -> None:
    """getpixelvideo layout for DLT2D: p1 person feet, then bottom and centre of each object."""
    extra = extra or {}
    points = len(pixel_legend(list(extra)))
    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["frame", *(f"p{i}_{a}" for i in range(1, points + 1) for a in "xy")])
        for i in range(n_frames):
            row = [*person_feet.get(i, (None, None))]
            for rows in (ball, *extra.values()):
                box = rows.get(i, {}).get("box")
                if box is None:
                    row += [None, None, None, None]
                else:
                    cx, cy = _center(box)
                    row += [cx, box[3], cx, cy]
            writer.writerow([i, *(_num(v) for v in row)])


def write_sam_dir(
    sam_dir: Path,
    info: dict[str, Any],
    person_id: int,
    boxes: list[Box | None],
    polygons: list[list[list[list[int]]]],
    scores: list[float],
) -> None:
    """Person track in the layout read by ``load_sam_guidance``."""
    sam_dir = Path(sam_dir)
    contour_frames = []
    with (sam_dir / "sam_tracks.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        columns = "frame obj_id x_px y_px w_px h_px score area_px cx_px cy_px"
        writer.writerow(columns.split())
        for i, box in enumerate(boxes):
            if box is None:
                continue
            w, h = box[2] - box[0], box[3] - box[1]
            cx, cy = _center(box)
            polys = polygons[i]
            area = sum(cv2.contourArea(np.asarray(p, dtype=np.int32)) for p in polys) or w * h
            writer.writerow(
                [i, person_id, _num(box[0]), _num(box[1]), _num(w), _num(h)]
                + [f"{scores[i]:.3f}", int(area), _num(cx), _num(cy)]
            )
            if polys:
                contour_frames.append(
                    {"frame": i, "objects": [{"obj_id": person_id, "polygons": polys}]}
                )
    header = {k: info[k] for k in ("width", "height", "n_frames")}
    (sam_dir / "sam_contours.json").write_text(
        json.dumps({**header, "frames": contour_frames}), encoding="utf-8"
    )
    (sam_dir / "sam_frames_meta.csv").write_text(
        "frame\n" + "".join(f"{i}\n" for i in range(len(boxes))), encoding="utf-8"
    )


# --------------------------------------------------------------------------- #
# GPU: preview
# --------------------------------------------------------------------------- #
def _vaila_sam() -> Any:
    try:
        from . import vaila_sam
    except ImportError:
        import vaila_sam  # ty: ignore[unresolved-import]
    return vaila_sam


def _checkpoint_kwargs(vs: Any, checkpoint: Path | None) -> dict[str, Any]:
    """Local SAM 3 weights when present, otherwise let SAM 3 fetch them from HF."""
    path = vs._resolve_sam3_checkpoint_file(checkpoint)
    if path is None:
        return {"load_from_HF": True}
    return {"checkpoint_path": str(path), "load_from_HF": False}


def _read_frame(video_path: Path, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"could not read frame {index} of {video_path}")
    return frame


def _load_detector(checkpoint: Path | None = None) -> Any:
    """SAM 3 image model + processor (load once, reuse for every frame)."""
    vs = _vaila_sam()
    vs._patch_sam3_disable_perpetual_tracker_autocast()
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    model = build_sam3_image_model(
        bpe_path=str(vs._resolve_bpe_path()),
        **_checkpoint_kwargs(vs, checkpoint),
    )
    return Sam3Processor(model, confidence_threshold=min(c[2] for c in CLASSES.values()))


def _detect_frame(
    processor: Any, image: np.ndarray, names: Sequence[str] = tuple(CLASSES)
) -> dict[str, list[dict[str, Any]]]:
    """Numbered detections of every requested object on one BGR frame."""
    import torch
    from PIL import Image

    height, width = image.shape[:2]

    def _detect(state: Any, prompt: str, threshold: float, ox: int = 0, oy: int = 0) -> list:
        processor.reset_all_prompts(state)
        result = processor.set_text_prompt(prompt, state)
        found = zip(
            result["boxes"].float().cpu().numpy(),
            result["scores"].float().cpu().numpy(),
            strict=True,
        )
        return [
            {
                "box": [float(b[0]) + ox, float(b[1]) + oy, float(b[2]) + ox, float(b[3]) + oy],
                "score": round(float(s), 3),
            }
            for b, s in found
            if s >= threshold
        ]

    detections: dict[str, list[dict[str, Any]]] = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        state = processor.set_image(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
        for kind in names:
            prefix, prompt, threshold = class_spec(kind)
            detections[kind] = number_detections(_detect(state, prompt, threshold), prefix)
        # A ball is a few pixels wide: redo each one on a crop, where it is larger.
        for det in detections.get("ball", []):
            cx, cy = _center(det["box"])
            x0 = int(min(max(cx - 130, 0), max(width - 260, 0)))
            y0 = int(min(max(cy - 100, 0), max(height - 200, 0)))
            crop = image[y0 : y0 + 200, x0 : x0 + 260]
            state = processor.set_image(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
            refined = [
                r
                for prompt in BALL_REFINE_PROMPTS
                for r in _detect(state, prompt, 0.2, x0, y0)
                if box_iou(r["box"], det["box"]) > 0.3
            ]
            if refined:
                det["box"] = max(refined, key=lambda r: r["score"])["box"]
    return detections


def _draw_preview(
    image: np.ndarray,
    detections: dict[str, list[dict[str, Any]]],
    path: Path,
    regions: dict[str, Any] | None = None,
    chosen: dict[str, Any] | None = None,
) -> None:
    canvas = image.copy()
    height, width = canvas.shape[:2]
    colors = {"person": (0, 255, 0), "ball": (0, 0, 255)}
    objects = (regions or {}).get("objects", {})
    boxes: dict[tuple[float, ...], list[str]] = {}
    for kind, region in objects.items():
        boxes.setdefault(tuple(region), []).append(kind)
    for region, kinds in boxes.items():
        x1, y1, x2, y2 = (
            round(v * s) for v, s in zip(region, (width, height, width, height), strict=True)
        )
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 255), 1)
        label = " + ".join(kinds) + " region"
        cv2.putText(canvas, label, (x1 + 4, y1 + 20), 0, 0.6, (0, 255, 255), 2)
    for kind, found in detections.items():
        color = colors.get(kind, (255, 160, 0))
        for det in found:
            picked = bool(chosen) and chosen.get(kind) == det["id"]
            x1, y1, x2, y2 = (round(v) for v in det["box"])
            text = det["label"] + (" *" if picked else "")
            shade = (255, 0, 255) if picked else color
            cv2.rectangle(canvas, (x1, y1), (x2, y2), shade, 4 if picked else 2)
            cv2.putText(canvas, text, (x1, max(20, y1 - 6)), 0, 0.8, (0, 0, 0), 5)
            cv2.putText(canvas, text, (x1, max(20, y1 - 6)), 0, 0.8, shade, 2)
    cv2.imwrite(str(path), canvas)


def run_preview(
    video_path: Path, out_dir: Path, frame: int = 0, checkpoint: Path | None = None
) -> Path:
    """Detect people and balls on one frame; write the numbered PNG and JSON."""
    image = _read_frame(video_path, frame)
    detections = _detect_frame(_load_detector(checkpoint), image)
    out_dir.mkdir(parents=True, exist_ok=True)
    _draw_preview(image, detections, out_dir / PREVIEW_PNG)
    path = out_dir / PREVIEW_JSON
    payload = {"video": video_info(video_path), "frame": frame, "detections": detections}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _log(
        f"Preview: {len(detections['person'])} people, {len(detections['ball'])} balls -> "
        f"{out_dir / PREVIEW_PNG}"
    )
    return path


def select_videos(
    videos: Sequence[Path],
    regions: dict[str, Any],
    out_dir: Path,
    start_frame: int = 0,
    checkpoint: Path | None = None,
) -> Path:
    """Choose the targets of every video by region; write one preview folder each.

    A video that fails is reported and does not stop the others.
    """
    signature = regions_hash(regions)
    processor: Any = None
    rows: list[dict[str, Any]] = []
    for video in videos:
        folder = Path(out_dir) / video.stem
        try:
            data: Any = load_saved_choice(folder, video, signature)
            if data is None:
                (folder / PREVIEW_JSON).unlink(missing_ok=True)
                info = video_info(video)
                cap = cv2.VideoCapture(str(video))
                fps = cap.get(cv2.CAP_PROP_FPS)
                cap.release()
                if processor is None:
                    processor = _load_detector(checkpoint)
                images: dict[int, np.ndarray] = {}

                def _detect(
                    frame: int,
                    video: Path = video,
                    images: dict = images,
                    detector: Any = processor,
                ) -> dict:
                    images[frame] = _read_frame(video, frame)
                    return _detect_frame(detector, images[frame], list(regions["objects"]))

                choice = choose_seed(
                    _detect,
                    seed_frames(regions, fps, info["n_frames"], start_frame),
                    regions,
                    info["width"],
                    info["height"],
                )
                folder.mkdir(parents=True, exist_ok=True)
                _draw_preview(
                    images[choice["frame"]],
                    choice["detections"],
                    folder / PREVIEW_PNG,
                    regions,
                    choice["chosen"],
                )
                data = {"video": info, "regions_hash": signature, **choice}
                (folder / PREVIEW_JSON).write_text(
                    json.dumps(data, indent=2) + "\n", encoding="utf-8"
                )
            rows.append(_report_row(video.name, data))
        except Exception as exc:  # one bad file must not lose the batch
            rows.append({"video": video.name, "status": f"error: {exc}"})
        row = rows[-1]
        _log(
            f"Select {video.name}: {row['status']} frame={row.get('frame', '')} "
            f"P={row.get('person_id', '')} B={row.get('ball_id', '')}"
        )
    report = Path(out_dir) / REPORT_CSV
    write_selection_report(report, rows)
    _log(f"Selection report: {report}")
    return report


# --------------------------------------------------------------------------- #
# GPU: tracking
# --------------------------------------------------------------------------- #
class _LazyFrames:
    """``inference_state['images']`` decoded on demand, so long videos fit in RAM.

    Decodes and resizes with ``decord``, as SAM 3's own loader does: ``cv2.resize``
    aliases when shrinking 1920 px and loses a ball of a few pixels.
    """

    def __init__(self, video_path: Path, size: int) -> None:
        import decord

        self.reader = decord.VideoReader(str(video_path), width=size, height=size)
        self.cache: dict[int, Any] = {}

    def __len__(self) -> int:
        return len(self.reader)

    def __getitem__(self, index: int) -> Any:
        import torch

        if index not in self.cache:
            if len(self.cache) >= 8:
                self.cache.pop(next(iter(self.cache)))
            frame = torch.from_numpy(self.reader[index].asnumpy()).permute(2, 0, 1)
            # Mean/std of SAM 3's loader defaults (``load_video_frames``).
            mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
            std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
            self.cache[index] = (frame.float() / 255.0 - mean) / std
        return self.cache[index]


def _mask_box_polygons(mask: np.ndarray) -> tuple[Box | None, list[list[list[int]]]]:
    ys, xs = np.nonzero(mask)
    if len(xs) < 4:
        return None, []
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    polygons = [c.reshape(-1, 2).tolist() for c in contours if len(c) >= 3]
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)], polygons


def _track_with_sam3(
    video_path: Path, selection: dict[str, Any], checkpoint: Path | None = None
) -> dict[str, dict[str, list]]:
    """One SAM 3 tracker state with every target: the backbone runs once per frame."""
    import torch

    vs = _vaila_sam()
    vs._patch_sam3_disable_perpetual_tracker_autocast()
    from sam3.model_builder import build_sam3_video_model

    info = selection["video"]
    n, width, height = info["n_frames"], info["width"], info["height"]
    seed = int(selection["frame"])
    model = build_sam3_video_model(
        bpe_path=str(vs._resolve_bpe_path()),
        **_checkpoint_kwargs(vs, checkpoint),
    )
    tracker: Any = model.tracker
    tracker.backbone = model.detector.backbone

    names = target_names(selection)
    out: dict[str, dict[str, list[Any]]] = {
        k: {"boxes": [None] * n, "polygons": [[] for _ in range(n)], "scores": [0.0] * n}
        for k in names
    }
    with torch.autocast("cuda", dtype=torch.bfloat16), torch.inference_mode():
        state = tracker.init_state(
            video_height=height,
            video_width=width,
            num_frames=n,
            offload_state_to_cpu=n > 1500,
        )
        state["images"] = _LazyFrames(video_path, tracker.image_size)
        for obj_id, name in enumerate(names, start=1):
            box = np.asarray(target_entry(selection, name)["box"], np.float32)
            scale = np.array([width, height, width, height], np.float32)
            tracker.add_new_points_or_box(state, seed, obj_id, box=box / scale)
        for reverse in (False, True):
            if reverse and seed == 0:
                break
            for frame, ids, _low, masks, scores in tracker.propagate_in_video(
                state, seed, n, reverse, tqdm_disable=True, propagate_preflight=True
            ):
                for row, obj_id in enumerate(ids):
                    name = names[obj_id - 1]
                    box, polygons = _mask_box_polygons((masks[row, 0] > 0).cpu().numpy())
                    out[name]["boxes"][frame] = box
                    out[name]["polygons"][frame] = polygons
                    out[name]["scores"][frame] = float(scores[row].float().sigmoid())
                if frame % 100 == 0:
                    _log(f"SAM3 tracker frame {frame}/{n}")
    del model, tracker, state
    torch.cuda.empty_cache()
    return out


def _detector_weights() -> Path | None:
    models = Path(__file__).resolve().parent / "models"
    for name in ("yolo26x.pt", "yolo26m.pt", "yolo26n.pt"):
        if (models / name).is_file():
            return models / name
    return None


def _detector_classes(weights: Path) -> dict[str, int]:
    """Object name -> class number of the verification detector (COCO)."""
    from ultralytics import YOLO

    names: Any = YOLO(str(weights)).names
    classes = {str(label).lower(): int(number) for number, label in names.items()}
    classes["ball"] = CLASSES["ball"][3]
    return classes


def _detect_candidates(
    video_path: Path, boxes: list[Box | None], coco_class: int, weights: Path
) -> list[list[tuple[Box, float]]]:
    """YOLO on a crop that follows the tracker (targets are small in the full frame)."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    cap = cv2.VideoCapture(str(video_path))
    last = next((b for b in boxes if b is not None), None)
    out: list[list[tuple[Box, float]]] = []
    for box in boxes:
        ok, frame = cap.read()
        last = box if box is not None else last
        if not ok or last is None:
            out.append([])
            continue
        height, width = frame.shape[:2]
        side = int(max(320, 2.5 * _size(last)))
        cx, cy = _center(last)
        x0 = int(min(max(cx - side / 2, 0), max(width - side, 0)))
        y0 = int(min(max(cy - side / 2, 0), max(height - side, 0)))
        results: Any = model.predict(
            frame[y0 : y0 + side, x0 : x0 + side],
            imgsz=640,
            conf=0.02,
            classes=[coco_class],
            verbose=False,
        )
        result = results[0]
        out.append(
            [
                ([float(b[0]) + x0, float(b[1]) + y0, float(b[2]) + x0, float(b[3]) + y0], float(c))
                for b, c in zip(
                    result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy(), strict=True
                )
            ]
        )
    cap.release()
    return out


def _osnet_embedder() -> Callable[[np.ndarray], np.ndarray]:
    """L2-normalised OSNet (boxmot) appearance feature of one BGR crop."""
    import torch
    from boxmot.reid.factory import create_reid_encoder
    from boxmot.reid.specs import ReIDEncoderSpec

    weights = Path(__file__).resolve().parent / "models" / "osnet_x0_25_msmt17.pt"
    if not weights.is_file():
        raise FileNotFoundError(weights)
    encoder = create_reid_encoder(
        ReIDEncoderSpec(
            backend="pytorch",
            artifact=str(weights),
            artifact_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
    )
    runtime: Any = getattr(encoder, "_runtime")  # noqa: B009 - boxmot has no public accessor

    def _embed(crop: np.ndarray) -> np.ndarray:
        xyxy = np.array([[0, 0, crop.shape[1], crop.shape[0]]], dtype=np.float32)
        feature = np.asarray(runtime.get_features(xyxy, crop)).ravel()
        return feature / (np.linalg.norm(feature) + 1e-9)

    return _embed


def _appearance_similarity(
    video_path: Path, kind: str, boxes: list[Box | None], trusted: list[int]
) -> SimFn:
    """Similarity (0-1) to trusted crops: OSNet ReID for people, colour for the ball."""
    cap = cv2.VideoCapture(str(video_path))

    def _crop(frame_index: int, box: Box) -> np.ndarray:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        x1, y1, x2, y2 = (max(0, int(v)) for v in box)
        crop = frame[y1 : y2 + 1, x1 : x2 + 1] if ok else None
        return crop if crop is not None and crop.size else np.zeros((8, 8, 3), np.uint8)

    def _colour(crop: np.ndarray) -> np.ndarray:
        h, w = crop.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        axes = (max(1, int(w * 0.45)), max(1, int(h * 0.45)))
        cv2.ellipse(mask, (w // 2, h // 2), axes, 0, 0, 360, 255, -1)
        hist = cv2.calcHist(
            [cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)],
            [0, 1, 2],
            mask,
            [12, 6, 4],
            [0, 180, 0, 256, 0, 256],
        )
        return np.sqrt(hist.ravel() / (hist.sum() + 1e-9))

    embed: Callable[[np.ndarray], np.ndarray] = _colour
    if kind == "person":
        try:
            embed = _osnet_embedder()
        except Exception as exc:  # optional dependency: colour is the fallback
            _log(f"OSNet ReID unavailable ({exc}); using colour appearance for the person")

    step = max(1, len(trusted) // 15)
    bank = []
    for i in trusted[::step][:30]:
        box = boxes[i]
        if box is not None:
            bank.append(embed(_crop(i, box)))

    def _similarity(frame_index: int, box: Box) -> float:
        if not bank:
            return 1.0
        feature = embed(_crop(frame_index, box))
        return max(float(np.dot(feature, ref)) for ref in bank)

    return _similarity


def run_track(
    video_path: Path, sam_dir: Path, selection: dict[str, Any], checkpoint: Path | None = None
) -> None:
    """Track the chosen targets, verify them and write the SAM-like run directory."""
    sam_dir.mkdir(parents=True, exist_ok=True)
    raw = _track_with_sam3(video_path, selection, checkpoint)
    weights = _detector_weights()
    if weights is None:
        _log("WARNING: no yolo26*.pt under vaila/models; targets are NOT verified")
    classes = _detector_classes(weights) if weights is not None else {}

    results: dict[str, tuple[list, list, list]] = {}
    for name, data in raw.items():
        boxes = data["boxes"]
        seed = int(selection["frame"])
        coco = classes.get(name)
        if weights is None or coco is None:
            if weights is not None:
                _log(f"{name}: not a class of the detector, the SAM 3 track is NOT verified")
            candidates: list[list[tuple[Box, float]]] = [[] for _ in boxes]
            similarity = None
        else:
            candidates = _detect_candidates(video_path, boxes, coco, weights)
            trusted = [
                i
                for i, b in enumerate(boxes)
                if b is not None and any(box_iou(b, c) > SUPPORT_IOU for c, _ in candidates[i])
            ]
            similarity = _appearance_similarity(video_path, name, boxes, trusted)
        measured, status, predicted = repair_track(
            boxes, candidates, seed, similarity, round_target=name == "ball" and bool(weights)
        )
        results[name] = (measured, status, predicted)
        write_target_tracks_csv(
            sam_dir / f"{video_path.stem}_{slug(name)}_tracks.csv",
            measured,
            status,
            predicted,
            data["scores"],
        )
        _log(f"{name}: " + " ".join(f"{s}={status.count(s)}" for s in STATUSES if s in status))

    measured, status, _predicted = results["person"]
    polygons = [
        [] if status[i] == "reacquired" else raw["person"]["polygons"][i]
        for i in range(len(measured))
    ]
    write_sam_dir(
        sam_dir,
        selection["video"],
        OUTPUT_PERSON_ID,
        measured,
        polygons,
        raw["person"]["scores"],
    )
    (sam_dir / SELECTION_FILE).write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="SAM3+DINOv3 target mode (GPU stages)")
    parser.add_argument("command", choices=["preview", "track", "select"])
    parser.add_argument("-i", "--input", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--request", type=Path, help="Batch selection request JSON (select)")
    parser.add_argument("--frame", type=int, default=0, help="Preview frame")
    parser.add_argument("--selection", type=Path, help="Selection JSON (track)")
    parser.add_argument("--checkpoint", type=Path, help="SAM 3 weights")
    args = parser.parse_args(argv)
    if args.command == "select":
        if args.request is None:
            parser.error("select requires --request")
        request = json.loads(args.request.read_text(encoding="utf-8"))
        checkpoint = request.get("checkpoint")
        select_videos(
            [Path(v) for v in request["videos"]],
            request["regions"],
            Path(request["out_dir"]),
            int(request.get("start_frame", 0)),
            Path(checkpoint) if checkpoint else None,
        )
        return
    if args.input is None or args.output is None:
        parser.error(f"{args.command} requires -i and -o")
    if args.command == "preview":
        run_preview(args.input, args.output, args.frame, args.checkpoint)
        return
    if args.selection is None:
        parser.error("track requires --selection")
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    run_track(args.input, args.output, selection, args.checkpoint)


if __name__ == "__main__":
    main()
