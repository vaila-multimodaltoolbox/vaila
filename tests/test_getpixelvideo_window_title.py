"""getpixelvideo window title: the video file name and its FPS, then the build line.

Update Date: 04 December 2026
Version: 0.4.19

The title bar showed only ``vailá getpixelvideo — Update: … Version: …``. It now starts with the
video file name and its FPS, so the user always sees which file and which rate the tool is using
(``vailá getpixelvideo — clip.mp4 · 29.97 fps — Update: … Version: …``). The helper tests are
pure; the window test runs the real window in a subprocess (``SDL_VIDEODRIVER=dummy``) and reads
the caption SDL received.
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


def test_title_has_the_file_name_then_the_fps_then_the_build_line() -> None:
    title = gpv.getpixelvideo_window_title("/data/run 1/AMX7365_sub8_kicE.mp4", 59.94006)
    assert title.startswith("vailá getpixelvideo — AMX7365_sub8_kicE.mp4 · 59.94 fps — ")
    assert title.endswith(gpv.GETPIXELVIDEO_BUILD_LINE)
    assert "/data" not in title  # the folder is never shown, only the file name


@pytest.mark.parametrize(
    ("fps", "text"),
    [(30.0, "30 fps"), (29.97003, "29.97 fps"), (23.976, "23.976 fps"), (120, "120 fps")],
)
def test_fps_is_written_without_trailing_zeros(fps: float, text: str) -> None:
    assert f"· {text} —" in gpv.getpixelvideo_window_title("a.mp4", fps)


def test_image_sequence_shows_the_folder_name() -> None:
    assert "frames_png · 30 fps" in gpv.getpixelvideo_window_title("/x/frames_png", 30.0)


@pytest.mark.parametrize("fps", [None, 0, -5, float("nan"), float("inf"), "abc"])
def test_unusable_fps_is_left_out_but_the_name_stays(fps) -> None:
    title = gpv.getpixelvideo_window_title("clip.mp4", fps)
    assert "clip.mp4" in title and "fps" not in title


def test_without_a_video_the_title_is_the_plain_product_title() -> None:
    assert gpv.getpixelvideo_window_title() == gpv.GETPIXELVIDEO_WINDOW_TITLE
    assert gpv.getpixelvideo_window_title("", None) == gpv.GETPIXELVIDEO_WINDOW_TITLE


# --------------------------------------------------------------------------- real window

_DRIVER = r"""
import os, sys, threading, time
os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
import pygame
import vaila.getpixelvideo as gpv

video = sys.argv[1]


def script():
    while not pygame.display.get_init() or pygame.display.get_surface() is None:
        time.sleep(0.1)
    time.sleep(2.0)
    print("CAPTION " + pygame.display.get_caption()[0], flush=True)
    # a resize re-creates the window: the title must survive it
    w, h = pygame.display.get_surface().get_size()
    pygame.event.post(pygame.event.Event(pygame.VIDEORESIZE, size=(w + 40, h + 30), w=w + 40, h=h + 30))
    time.sleep(1.0)
    print("CAPTION_AFTER_RESIZE " + pygame.display.get_caption()[0], flush=True)
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, mod=0, unicode=""))


threading.Thread(target=script, daemon=True).start()
gpv.run_getpixelvideo(initial_media_path=video, initial_source_type="video")
"""


def _make_video(path: Path, fps: float = 25.0, n: int = 30) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, (320, 240))
    for i in range(n):
        img = np.full((240, 320, 3), 40, np.uint8)
        cv2.circle(img, (20 + 8 * i, 120), 12, (255, 255, 255), -1)
        writer.write(img)
    writer.release()


def test_window_shows_the_file_name_and_the_fps_in_the_title_bar(tmp_path: Path) -> None:
    video = tmp_path / "my_clip_AMX.mp4"
    _make_video(video, fps=25.0)
    done = subprocess.run(
        [sys.executable, "-c", _DRIVER, str(video)],
        env={**os.environ, "PYTHONPATH": str(REPO)},
        capture_output=True,
        text=True,
        timeout=180,
        cwd=REPO,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    got = {
        line.split(" ", 1)[0]: line.split(" ", 1)[1]
        for line in done.stdout.splitlines()
        if line.startswith("CAPTION")
    }
    assert "my_clip_AMX.mp4 · 25 fps" in got["CAPTION"], got
    assert gpv.GETPIXELVIDEO_BUILD_LINE in got["CAPTION"], got
    assert "my_clip_AMX.mp4 · 25 fps" in got["CAPTION_AFTER_RESIZE"], got
