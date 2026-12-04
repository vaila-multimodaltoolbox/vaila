"""getpixelvideo scrub bar: the right end of the bar is the LAST frame.

Update Date: 04 December 2026
Version: 0.4.19

The frame bar mapped a frame to ``frame / total_frames`` of its width, so the last frame
(``total_frames - 1``) was drawn one frame short of the right end and the thumb could never
touch it (a 44-frame clip on a 2352 px bar stopped 54 px short). The map now puts frame 0 at the
left end and the last frame at the right end, both inclusive, for the thumb, the click, the drag
and the marker strip above the bar. Playing and the frame numbering are not touched.

The helper tests are pure. The window test runs the real window in a subprocess
(``SDL_VIDEODRIVER=dummy``, events posted by a thread): real mouse use is NOT covered.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

import vaila.getpixelvideo as gpv

REPO = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- pure helpers


@pytest.mark.parametrize("total", [2, 3, 44, 93, 1000])
@pytest.mark.parametrize("width", [300, 1000, 2352])
def test_both_ends_of_the_bar_are_the_first_and_the_last_frame(total: int, width: int) -> None:
    assert gpv.scrub_frame_from_x(0, width, total) == 0
    assert gpv.scrub_frame_from_x(width, width, total) == total - 1
    assert gpv.scrub_x_from_frame(0, width, total) == 0
    assert gpv.scrub_x_from_frame(total - 1, width, total) == width


def test_the_user_clip_44_frames_on_a_2352_px_bar_reaches_the_end() -> None:
    # AMX7365_sub8_kicE.mp4: 44 frames. Old map: last frame at int(43 / 44 * 2352) = 2298.
    assert gpv.scrub_x_from_frame(43, 2352, 44) == 2352
    assert gpv.scrub_frame_from_x(2352, 2352, 44) == 43
    # Old map: a click 40 px before the end gave frame 42; now it still shows the last frame.
    assert gpv.scrub_frame_from_x(2352 - 20, 2352, 44) == 43


@pytest.mark.parametrize("total", [2, 5, 44, 93])
def test_frame_to_x_to_frame_round_trip_is_exact_when_the_bar_is_wider_than_the_clip(
    total: int,
) -> None:
    width = 1200
    for f in range(total):
        assert gpv.scrub_frame_from_x(gpv.scrub_x_from_frame(f, width, total), width, total) == f


def test_bar_map_is_monotonic_and_stays_inside_the_clip() -> None:
    total, width = 93, 777
    frames = [gpv.scrub_frame_from_x(x, width, total) for x in range(-5, width + 6)]
    assert frames == sorted(frames)
    assert min(frames) == 0 and max(frames) == total - 1


def test_degenerate_clips_do_not_divide_by_zero() -> None:
    assert gpv.scrub_frame_from_x(10, 100, 1) == 0
    assert gpv.scrub_frame_from_x(10, 100, 0) == 0
    assert gpv.scrub_frame_from_x(10, 0, 50) == 0
    assert gpv.scrub_x_from_frame(0, 100, 1) == 0


@pytest.mark.parametrize(("total", "width"), [(44, 2352), (100, 100), (3, 1000), (1000, 300)])
def test_strip_columns_partition_every_frame_exactly_once(total: int, width: int) -> None:
    owner = [0] * total
    for px in range(width):
        f0, f1 = gpv.scrub_column_frame_range(px, width, total)
        assert 0 <= f0 < f1 <= total
        for f in range(f0, f1):
            owner[f] += 1
    if width >= total:  # sparse strip: columns may share a frame, none may be empty or skip one
        assert min(owner) >= 1
    else:  # dense strip: every frame belongs to exactly one column
        assert owner == [1] * total


def test_the_last_column_owns_the_last_frame() -> None:
    for total, width in [(44, 2352), (1000, 300), (2, 50)]:
        f0, f1 = gpv.scrub_column_frame_range(width - 1, width, total)
        assert f1 == total and f0 <= total - 1


def test_strip_click_on_the_right_end_selects_the_last_frame() -> None:
    assert (
        gpv.frame_index_from_marker_timeline_x(
            mouse_x=2352, strip_left=0, strip_width=2352, denom_frames=44, marked_sorted=[]
        )
        == 43
    )
    # A marked last frame is found in the last column.
    assert (
        gpv.frame_index_from_marker_timeline_x(
            mouse_x=2351, strip_left=0, strip_width=2352, denom_frames=44, marked_sorted=[43]
        )
        == 43
    )


# --------------------------------------------------------------------------- real window

N_FRAMES = 40

_DRIVER = r"""
import os, sys, threading, time
os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
import pygame
import vaila.getpixelvideo as gpv

video, action = sys.argv[1], sys.argv[2]
seen = []


class LogFont:
    def __init__(self, font):
        self._font = font

    def render(self, text, *args, **kwargs):
        if text.startswith("Frame: "):
            seen.append(text)
        return self._font.render(text, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._font, name)


_sysfont = pygame.font.SysFont
pygame.font.SysFont = lambda *a, **k: LogFont(_sysfont(*a, **k))


def post(kind, x, y):
    pygame.event.post(pygame.event.Event(kind, pos=(x, y), button=1))
    time.sleep(0.4)


def white_near(surf, x, y):
    # the thumb is a white circle of radius 8 centred on the bar
    return sum(
        1
        for dx in range(-3, 4)
        for dy in range(-3, 4)
        if tuple(surf.get_at((x + dx, y + dy)))[:3] == (255, 255, 255)
    )


def script():
    while not pygame.display.get_init() or pygame.display.get_surface() is None:
        time.sleep(0.1)
    time.sleep(2.0)
    surf = pygame.display.get_surface()
    w, h = surf.get_size()
    left, right, y = 10, w - 10, h - 10  # bar: 10 px margins, 10 px high, 5 px above the bottom
    print(f"BAR {left} {right} {y}", flush=True)
    if action == "click_end":
        post(pygame.MOUSEBUTTONDOWN, right, y)
        post(pygame.MOUSEBUTTONUP, right, y)
    elif action == "drag_past_end":
        post(pygame.MOUSEBUTTONDOWN, left + 5, y)
        pygame.event.post(pygame.event.Event(pygame.MOUSEMOTION, pos=(w + 300, y), rel=(1, 0), buttons=(1, 0, 0)))
        time.sleep(0.5)
        post(pygame.MOUSEBUTTONUP, w + 300, y)
    time.sleep(0.8)
    print("FRAME " + (seen[-1] if seen else "?"), flush=True)
    print(f"WHITE_AT_RIGHT_END {white_near(surf, right, y)}", flush=True)
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, mod=0, unicode=""))


threading.Thread(target=script, daemon=True).start()
gpv.run_getpixelvideo(initial_media_path=video, initial_source_type="video")
"""


def _make_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 30.0, (320, 240))
    for i in range(N_FRAMES):
        img = np.full((240, 320, 3), 40, np.uint8)
        cv2.circle(img, (20 + 6 * i, 120), 12, (255, 255, 255), -1)
        writer.write(img)
    writer.release()


def _run(video: Path, action: str, repo: Path = REPO) -> dict[str, str]:
    env = {**os.environ, "PYTHONPATH": str(repo)}
    done = subprocess.run(
        [sys.executable, "-c", _DRIVER, str(video), action],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        cwd=repo,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    out = {}
    for line in done.stdout.splitlines():
        for key in ("BAR", "FRAME", "WHITE_AT_RIGHT_END"):
            if line.startswith(key + " "):
                out[key] = line[len(key) + 1 :]
    return out


def test_window_click_on_the_right_end_shows_the_last_frame_and_the_thumb_is_there(
    tmp_path: Path,
) -> None:
    video = tmp_path / "clip.mp4"
    _make_video(video)
    got = _run(video, "click_end")
    assert f"{N_FRAMES}/{N_FRAMES}" in got["FRAME"], got  # HUD counts from 1: 40/40 is frame 39
    assert int(got["WHITE_AT_RIGHT_END"]) > 0, got  # the thumb sits on the right end of the bar


def test_window_drag_past_the_right_end_stops_on_the_last_frame(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    _make_video(video)
    got = _run(video, "drag_past_end")
    assert f"{N_FRAMES}/{N_FRAMES}" in got["FRAME"], got
    assert int(got["WHITE_AT_RIGHT_END"]) > 0, got
