"""getpixelvideo speed unit: a toolbar button with 3 states (m/s + km/h, m/s, km/h).

Update Date: 07 December 2026
Version: 0.4.19

``Spd`` sits on the top row of the toolbar next to ``FPS``; each click goes
``both -> m/s -> km/h -> both``, the Kick panel shares the state, ``--speed-unit`` opens in a
given state, and the numbers the user reads show the unit(s) of that state. The stored values and
the CSVs stay in m/s.

The window runs in a subprocess with ``SDL_VIDEODRIVER=dummy`` (events posted by a thread, a font
wrapper logs what the window renders): real mouse use is NOT covered. The kick folder is the one
of ``test_getpixelvideo_kick_measure`` (written into ``tmp_path``: no GPU, no model).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pygame
import pytest

from tests.test_getpixelvideo_kick_measure import kick_folder  # noqa: F401  (fixture)
from vaila import quickmeasure as qm

REPO = Path(__file__).resolve().parents[1]

LABELS = {"both": "Spd: m/s · km/h", "m/s": "Spd: m/s", "km/h": "Spd: km/h"}
COMPACT = {"both": "m/s·km/h", "m/s": "m/s", "km/h": "km/h"}  # windows narrower than 960 px

# ``mode`` "direct": run_getpixelvideo(...); "cli": the file as __main__ with sys.argv, so the
# real command-line parser handles ``--speed-unit`` / ``--kick-run``.
_DRIVER = r"""
import json, os, re, runpy, sys, threading, time
os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
import pygame

video, run, actions, mode = sys.argv[1], sys.argv[2], sys.argv[3].split(), sys.argv[4]
extra = json.loads(sys.argv[5])
repo = os.getcwd()
SEEN = set()
WIDTHS = set()

BUTTON_TEXTS = set(json.loads(sys.argv[6]))  # the 6 toolbar labels (normal + compact)

class LogFont:
    # logs the speed texts the window draws, to prove what the user would read
    def __init__(self, font, size):
        self._font = font
        self._size = size
    def render(self, text, *args, **kwargs):
        if text in BUTTON_TEXTS and self._size <= 11:
            SEEN.add("TB " + text)  # the toolbar button
        elif "m/s" in text or "km/h" in text or text.startswith(("Speed unit", "MODE ", "Measure", "Velocity")):
            SEEN.add(text)
        surf = self._font.render(text, *args, **kwargs)
        if re.match(r"Frame \d+:", text) and surf.get_width() not in WIDTHS:  # the mode-8 HUD
            WIDTHS.add(surf.get_width())
            print("HUDW", surf.get_width(), flush=True)
        return surf
    def __getattr__(self, name):
        return getattr(self._font, name)

SHOT = []
_flip = pygame.display.flip
def _flip_and_shoot():
    _flip()
    if SHOT:
        pygame.image.save(pygame.display.get_surface(), SHOT.pop(0))
pygame.display.flip = _flip_and_shoot

_sysfont = pygame.font.SysFont
pygame.font.SysFont = lambda *a, **k: LogFont(_sysfont(*a, **k), a[1] if len(a) > 1 else 12)

def window_module():
    return sys.modules.get("vaila.getpixelvideo") or sys.modules["__main__"]

def key(k):
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=k, mod=0, unicode=""))
    time.sleep(0.4)

def click(x, y):
    pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(x, y), button=1))
    time.sleep(0.15)
    pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, pos=(x, y), button=1))
    time.sleep(0.6)

if mode == "cli":  # the file runs as __main__ with its stand-alone imports: patch that copy
    sys.path.insert(0, os.path.join(repo, "vaila"))
    import kick_panel as kpm
else:
    from vaila import kick_panel as kpm
PANELS = []
_panel_draw = kpm.KickPanel.draw
def _draw(self, *a, **k):
    _panel_draw(self, *a, **k)
    PANELS[:] = [self]
kpm.KickPanel.draw = _draw
_panel_txt = kpm.KickPanel._txt
def _txt(self, text, *a, **k):  # the panel caches rendered text: log it on every draw instead
    if "m/s" in text or "km/h" in text:
        SEEN.add(text)
    return _panel_txt(self, text, *a, **k)
kpm.KickPanel._txt = _txt

def toolbar(name):
    for _ in range(100):
        rect = window_module().TOOLBAR_HIT_RECTS.get(name)
        if rect is not None:
            return rect
        time.sleep(0.1)
    raise SystemExit(f"no toolbar rect {name}")

def _script():
    while not pygame.display.get_init() or pygame.display.get_surface() is None:
        time.sleep(0.1)
    time.sleep(2.0)
    for a in actions:
        if a.startswith("mark"):  # what is rendered once the last click has settled
            time.sleep(0.3)
            SEEN.clear()
            time.sleep(0.7)
            print("SEG " + a + " " + json.dumps(sorted(SEEN)), flush=True)
            SEEN.clear()
        elif a == "Zrects":
            surf = pygame.display.get_surface()
            rects = {k: [r.x, r.y, r.w, r.h] for k, r in window_module().TOOLBAR_HIT_RECTS.items()}
            print("RECTS " + json.dumps({"size": list(surf.get_size()), "rects": rects}), flush=True)
        elif a.startswith("B"):
            x, y = toolbar(a[1:]).center
            click(x, y)
        elif a.startswith("P"):
            x, y = PANELS[0].hit_rects[a[1:]].center
            click(x, y)
        elif a.startswith("L"):
            x, y = a[1:].split(",")
            click(int(x), int(y))
        elif a == "Zdump":
            print("PANEL " + json.dumps({"unit": PANELS[0].speed_unit if PANELS else None}), flush=True)
        elif a.startswith("Zshot"):  # Zshot:PATH of the whole window, saved by the window thread
            SHOT.append(a.split(":", 1)[1])  # right after a complete frame (no half-drawn one)
            for _ in range(100):
                if not SHOT:
                    break
                time.sleep(0.05)
        elif a == "wait":
            time.sleep(1.0)
        elif a == "esc":
            key(pygame.K_ESCAPE)
        elif a == "right":
            key(pygame.K_RIGHT)
        elif a.startswith("d"):
            key(getattr(pygame, "K_" + a[1:]))
    key(pygame.K_ESCAPE)

def script():
    try:
        _script()
    except BaseException:  # a failed step must not leave the window open until the timeout
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        os._exit(3)

threading.Thread(target=script, daemon=True).start()
if mode == "cli":
    argv = ["getpixelvideo.py", "-f", video, *extra]
    sys.argv = argv
    sys.path.insert(0, os.path.join(repo, "vaila"))
    runpy.run_path(os.path.join(repo, "vaila", "getpixelvideo.py"), run_name="__main__")
else:
    import vaila.getpixelvideo as gpv
    gpv.run_getpixelvideo(
        initial_media_path=video, initial_source_type="video", initial_kick_run=run or None
    )
"""


def _make_video(path: Path, size: tuple[int, int] = (320, 240), n: int = 8) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 30.0, size)
    for i in range(n):
        writer.write(np.full((size[1], size[0], 3), 40 + 10 * i, np.uint8))
    writer.release()
    return path


def _drive(
    video: Path,
    actions: str,
    *,
    run: Path | None = None,
    mode: str = "direct",
    extra: list[str] | None = None,
    timeout: int = 180,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO)
    return subprocess.run(
        [
            sys.executable,
            "-c",
            _DRIVER,
            str(video),
            str(run or ""),
            actions,
            mode,
            json.dumps(extra or []),
            json.dumps(sorted(set(LABELS.values()) | set(COMPACT.values()))),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=REPO,
    )


def _segments(done: subprocess.CompletedProcess[str]) -> dict[str, list[str]]:
    assert done.returncode == 0, done.stderr[-2000:]
    out: dict[str, list[str]] = {}
    for line in done.stdout.splitlines():
        if line.startswith("SEG "):
            name, payload = line[4:].split(" ", 1)
            out[name] = json.loads(payload)
    return out


def _rects(done: subprocess.CompletedProcess[str]) -> dict:
    lines = [ln[6:] for ln in done.stdout.splitlines() if ln.startswith("RECTS ")]
    assert lines, done.stdout[-1500:] + done.stderr[-1500:]
    return json.loads(lines[-1])


def _spd(texts: list[str]) -> list[str]:
    """The toolbar button label(s) rendered (``TB`` prefix of the driver removed)."""
    return [t[3:] for t in texts if t.startswith("TB ")]


def _readings(texts: list[str]) -> list[str]:
    """The speed readings the user reads: a number followed by a unit."""
    return [t for t in texts if re.search(r"\d\s*(m/s|km/h)", t) and not t.startswith("TB ")]


# ----------------------------------------------------------------------------------------------
# (a) the button exists and has its own room on the top row
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize(("size", "label"), [((320, 240), "compact"), ((1400, 700), "normal")])
def test_window_the_button_is_on_the_top_row_next_to_fps_and_overlaps_nothing(
    tmp_path: Path, size: tuple[int, int], label: str
) -> None:
    video = _make_video(tmp_path / "clip.mp4", size)

    done = _drive(video, "Zrects")

    assert done.returncode == 0, done.stderr[-2000:]
    got = _rects(done)
    rects = {k: pygame.Rect(*v) for k, v in got["rects"].items()}
    assert "speed_unit" in rects, sorted(rects)
    spd, fps = rects["speed_unit"], rects["fps"]
    assert spd.y == fps.y and spd.height == fps.height  # the same (top) row, same height
    assert spd.left >= fps.right  # right after FPS, never on top of it
    top_row = {k: r for k, r in rects.items() if k != "speed_unit" and r.y == fps.y}
    assert not [k for k, r in top_row.items() if r.colliderect(spd)], label
    if label == "normal":  # the compact 860 px window already pushes Guide / Help off its edge
        assert spd.right <= got["size"][0]


# ----------------------------------------------------------------------------------------------
# (b) the label cycles and the terminal says so
# ----------------------------------------------------------------------------------------------
def test_window_the_label_cycles_and_the_terminal_mirror_prints_each_state(
    tmp_path: Path,
) -> None:
    video = _make_video(tmp_path / "clip.mp4", (1400, 700))

    done = _drive(
        video,
        "wait mark0 Bspeed_unit mark1 Bspeed_unit mark2 Bspeed_unit mark3",
    )

    segs = _segments(done)
    assert _spd(segs["mark0"]) == [LABELS["both"]], segs
    assert _spd(segs["mark1"]) == [LABELS["m/s"]], segs
    assert _spd(segs["mark2"]) == [LABELS["km/h"]], segs
    assert _spd(segs["mark3"]) == [LABELS["both"]], segs
    lines = [
        ln for ln in done.stdout.splitlines() if ln.startswith(">> vaila/getpixelvideo: speed")
    ]
    assert lines == [
        ">> vaila/getpixelvideo: speed unit -> m/s",
        ">> vaila/getpixelvideo: speed unit -> km/h",
        ">> vaila/getpixelvideo: speed unit -> both",
    ], done.stdout
    # the footer message the user reads (it stays on screen after the click)
    assert "Speed unit: m/s" in segs["mark1"], segs["mark1"]
    assert "Speed unit: km/h" in segs["mark2"], segs["mark2"]
    assert "Speed unit: m/s and km/h" in segs["mark3"], segs["mark3"]


# ----------------------------------------------------------------------------------------------
# (c) the Kick panel and the toolbar are one state
# ----------------------------------------------------------------------------------------------
_METRIC = "Ptab:2 Pperson:3 Ptab:3 Pkind:speed Padd_metric"


def _now(texts: list[str]) -> list[str]:
    """Panel value lines and the labels above the video of the metric (readings only)."""
    return _readings(texts)


def test_window_kick_metric_text_follows_the_button_and_the_panel_step_3(
    kick_folder: dict,  # noqa: F811
) -> None:
    video, run = kick_folder["video"], kick_folder["run"]

    done = _drive(
        video,
        run=run,
        actions=(
            f"{_METRIC} wait mark0 Zdump "
            "Bspeed_unit mark1 Zdump Bspeed_unit mark2 Zdump "
            "Pspeed_unit:both mark3 Zdump Pspeed_unit:km/h mark4 Zdump"
        ),
    )

    segs = _segments(done)
    panels = [
        json.loads(ln[6:])["unit"] for ln in done.stdout.splitlines() if ln.startswith("PANEL ")
    ]
    both = " ".join(_now(segs["mark0"]))
    assert "m/s" in both and "km/h" in both, segs["mark0"]  # starts with both units
    assert _spd(segs["mark0"]) == [COMPACT["both"]]  # the 320 px video opens a compact window
    only_ms = " ".join(_now(segs["mark1"]))
    assert "m/s" in only_ms and "km/h" not in only_ms, segs["mark1"]  # one click: m/s
    assert _spd(segs["mark1"]) == [COMPACT["m/s"]]
    only_kmh = " ".join(_now(segs["mark2"]))
    assert "km/h" in only_kmh and "m/s" not in only_kmh, segs["mark2"]  # two clicks: km/h
    # the panel's own buttons (step 3) change the toolbar label and the readings too
    assert _spd(segs["mark3"]) == [COMPACT["both"]], segs["mark3"]
    assert "km/h" in " ".join(_now(segs["mark3"])) and "m/s" in " ".join(_now(segs["mark3"]))
    assert _spd(segs["mark4"]) == [COMPACT["km/h"]], segs["mark4"]
    assert "m/s" not in " ".join(_now(segs["mark4"])), segs["mark4"]
    assert panels == ["both", "m/s", "km/h", "both", "km/h"], panels


# ----------------------------------------------------------------------------------------------
# (d) a measured velocity shows both units; the CSV stays in m/s
# ----------------------------------------------------------------------------------------------
def test_window_measured_velocity_badge_shows_both_units_and_the_csv_stays_in_ms(
    kick_folder: dict,  # noqa: F811
) -> None:
    video, run = kick_folder["video"], kick_folder["run"]

    done = _drive(
        video,
        run=run,
        actions="dq d4 L160,150 right L190,150 wait mark0 Bspeed_unit mark1",
    )

    segs = _segments(done)
    badge0 = [t for t in _readings(segs["mark0"]) if "m/s" in t and "km/h" in t]
    assert badge0, segs["mark0"]  # the result badge: "x m/s (y km/h)"
    badge1 = _readings(segs["mark1"])
    assert badge1 and not any("km/h" in t for t in badge1), segs["mark1"]
    results = pd.read_csv(
        next(video.parent.glob("processed_quickmeasure_*/*_quickmeasure_results.csv"))
    )
    row = results[results["type"] == "velocity"].iloc[0]
    assert str(row["unit"]) == "m/s"
    assert float(row["value"]) > 0.0  # SI value: the same number the badge shows in m/s
    shown = badge0[0].split("m/s")[0].split()[-1]
    assert float(shown) == pytest.approx(float(row["value"]), abs=0.01)


# ----------------------------------------------------------------------------------------------
# (e) --speed-unit
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("unit", ["both", "m/s", "km/h"])
def test_cli_speed_unit_opens_in_that_state(tmp_path: Path, unit: str) -> None:
    video = _make_video(tmp_path / "clip.mp4", (1400, 700))

    done = _drive(video, "wait mark0", mode="cli", extra=["--speed-unit", unit])

    segs = _segments(done)
    assert _spd(segs["mark0"]) == [LABELS[unit]], segs


def test_cli_speed_unit_reaches_the_kick_panel_and_the_metric_text(
    kick_folder: dict,  # noqa: F811
) -> None:
    video, run = kick_folder["video"], kick_folder["run"]

    done = _drive(
        video,
        run=None,
        actions=f"{_METRIC} wait mark0 Zdump",
        mode="cli",
        extra=["--kick-run", str(run), "--speed-unit", "m/s"],
    )

    segs = _segments(done)
    now = " ".join(_now(segs["mark0"]))
    assert "m/s" in now and "km/h" not in now, segs["mark0"]
    assert _spd(segs["mark0"]) == [COMPACT["m/s"]], segs["mark0"]
    assert '"unit": "m/s"' in done.stdout


@pytest.mark.parametrize(
    "extra", [["--speed-unit", "mph"], ["--speed-unit"], ["--speed-unit", "-f"]]
)
def test_cli_speed_unit_invalid_value_stops_with_a_message(
    tmp_path: Path, extra: list[str]
) -> None:
    video = _make_video(tmp_path / "clip.mp4")

    done = _drive(video, "wait", mode="cli", extra=extra, timeout=60)

    assert done.returncode != 0
    assert "--speed-unit" in done.stderr
    assert "both" in done.stderr and "m/s" in done.stderr and "km/h" in done.stderr


# ----------------------------------------------------------------------------------------------
# (f) long text never draws past the window
# ----------------------------------------------------------------------------------------------
def test_fit_text_surface_is_clipped_to_the_window_width() -> None:
    import vaila.getpixelvideo as gpv

    pygame.font.init()
    font = pygame.font.SysFont("verdana", 11)
    text = "Frame 12: s 42.10 m  z 1.20 m  v " + "11.2 m/s (40.3 km/h)  " * 8
    assert font.size(text)[0] > 300
    surf = gpv.render_text_fit(font, text, 300, (255, 255, 255), (0, 0, 0))
    assert surf.get_width() <= 300
    assert surf.get_height() == font.get_height()
    short = gpv.render_text_fit(font, "v 1.0 m/s (3.6 km/h)", 300, (255, 255, 255), (0, 0, 0))
    assert short.get_width() == font.size("v 1.0 m/s (3.6 km/h)")[0]  # fits: untouched
    assert gpv.render_text_fit(font, text, 0, (255, 255, 255), (0, 0, 0)).get_width() <= 1


def test_fit_text_keeps_the_start_and_marks_the_cut() -> None:
    import vaila.getpixelvideo as gpv

    pygame.font.init()
    font = pygame.font.SysFont("verdana", 11)
    assert gpv.fit_text(font, "abc", 500) == "abc"
    cut = gpv.fit_text(font, "Frame 12: v 11.2 m/s (40.3 km/h) a 1.0 m/s2 (3.6 km/h/s)", 120)
    assert cut.startswith("Frame") and cut.endswith("…")
    assert font.size(cut)[0] <= 120


def test_window_mode_8_hud_with_both_units_stays_inside_a_narrow_window(
    kick_folder: dict,  # noqa: F811
) -> None:
    video, run = kick_folder["video"], kick_folder["run"]

    # Mode 8: the line on the grass (2 clicks), then the ball in 2 frames: the HUD has v and a.
    done = _drive(
        video,
        run=run,
        actions="Ptab:3 Pmeasure:8 L120,150 L220,150 L150,140 right L180,140 wait mark0",
    )

    segs = _segments(done)
    hud = [t for t in segs["mark0"] if t.startswith("Frame ") or t.startswith("Line plane")]
    assert hud, segs["mark0"]
    assert all(len(t) < 200 for t in hud)
    # the surface of the HUD was measured in the window: never wider than the 860 px window
    widths = [int(ln.split()[1]) for ln in done.stdout.splitlines() if ln.startswith("HUDW ")]
    assert not widths or max(widths) <= 860, widths


def test_the_both_unit_texts_are_what_the_helpers_say() -> None:
    # The texts the window shows come from quickmeasure: keep the toolbar labels in step with it.
    assert [qm.speed_unit_button_label(u) for u in qm.SPEED_UNIT_CYCLE] == [
        LABELS["both"],
        LABELS["m/s"],
        LABELS["km/h"],
    ]
