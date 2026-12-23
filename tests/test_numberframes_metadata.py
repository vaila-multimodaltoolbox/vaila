"""Tests for numberframes Extract metadata (formatting, ffprobe parsing, outputs)."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from vaila import numberframes

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def _fake_probe(monkeypatch: pytest.MonkeyPatch, payload: dict) -> None:
    def fake_run(cmd, *args, **kwargs):
        if "-count_packets" in cmd:
            raise subprocess.CalledProcessError(1, cmd)
        return SimpleNamespace(stdout=json.dumps(payload), stderr="", returncode=0)

    monkeypatch.setattr(numberframes.subprocess, "run", fake_run)


def _stream(**overrides) -> dict:
    stream = {
        "codec_type": "video",
        "codec_name": "h264",
        "width": 1920,
        "height": 1080,
        "r_frame_rate": "60000/1001",
        "avg_frame_rate": "60000/1001",
        "nb_frames": "430",
    }
    stream.update(overrides)
    return stream


@pytest.mark.parametrize(
    ("value", "frac", "expected"),
    [
        (60000 / 1001, "60000/1001", "59.94 (60000/1001)"),
        (30.0, "30/1", "30"),
        (59.940060001, "4296000/71671", "59.94"),
        (None, None, "N/A"),
        (0.0, "0/0", "N/A"),
    ],
)
def test_format_fps(value, frac, expected) -> None:
    assert numberframes.format_fps(value, frac) == expected


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(7.206833, "00:00:07.207"), (3725.5, "01:02:05.500"), (None, "N/A"), (0.0, "N/A")],
)
def test_format_duration(seconds, expected) -> None:
    assert numberframes.format_duration(seconds) == expected


def test_precise_metadata_no_fabricated_fps(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_probe(
        monkeypatch,
        {
            "streams": [_stream(r_frame_rate="0/0", avg_frame_rate="0/0", nb_frames="N/A")],
            "format": {"duration": "2.0"},
        },
    )
    meta = numberframes.get_precise_video_metadata("x.mp4")
    assert meta is not None
    assert meta["fps"] is None
    assert meta["nb_frames"] is None


def test_estimated_frames_are_labelled(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_probe(
        monkeypatch,
        {
            "streams": [_stream(nb_frames="N/A", r_frame_rate="30/1", avg_frame_rate="30/1")],
            "format": {"duration": "2.0"},
        },
    )
    monkeypatch.setattr(numberframes, "_opencv_metadata", lambda _p: None)
    info = numberframes.get_video_info("x.mkv", verbose=False)
    assert info["frame_count"] == 60
    assert info["frame_count_source"] == "estimated"
    assert numberframes.format_frames(info) == "~60"
    assert any("estimated" in w for w in numberframes.info_warnings(info))


def test_capture_fps_and_vfr(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_probe(
        monkeypatch,
        {
            "streams": [_stream(r_frame_rate="120/1", avg_frame_rate="30/1")],
            "format": {"duration": "14.3", "tags": {"com.android.capture.fps": "240.000000"}},
        },
    )
    info = numberframes.get_video_info("slowmo.mp4", verbose=False)
    assert info["capture_fps"] == pytest.approx(240.0)
    assert info["recommended_sampling_hz"] == pytest.approx(240.0)
    assert info["is_vfr"] is True
    assert info["frame_count_source"] == "container"
    warnings = " ".join(numberframes.info_warnings(info))
    assert "variable frame rate" in warnings and "capture FPS" in warnings


def test_summary_row_error() -> None:
    row = numberframes.summary_row({"file_name": "bad.mp4", "error": "boom"})
    assert row[:2] == ["bad.mp4", "ERROR"]
    assert len(row) == len(numberframes.SUMMARY_COLUMNS)


def test_outputs_in_processed_metadata_dir(tmp_path: Path, monkeypatch) -> None:
    _fake_probe(
        monkeypatch,
        {"streams": [_stream()], "format": {"duration": "7.206833", "size": "1000"}},
    )
    for name in ("b.mp4", "a.mp4", "notes.txt"):
        (tmp_path / name).write_bytes(b"")
    infos, out_dir, files = numberframes.extract_videos_metadata(
        numberframes._list_video_paths(str(tmp_path), None), tmp_path
    )
    assert out_dir.parent == tmp_path
    assert out_dir.name.startswith("processed_metadata_")
    assert [i["file_name"] for i in infos] == ["a.mp4", "b.mp4"]
    with open(files["csv"], encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["file_name"] for r in rows] == ["a.mp4", "b.mp4"]
    assert rows[0]["frame_count"] == "430"
    report = files["basic"].read_text(encoding="utf-8")
    assert "59.94 (60000/1001)" in report and "00:00:07.207" in report
    assert json.loads(files["json"].read_text(encoding="utf-8"))[0]["frame_count"] == 430


@pytest.mark.skipif(not HAS_FFMPEG, reason="FFmpeg required")
def test_cli_end_to_end_real_clip(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=160x120:rate=60000/1001",
            "-frames:v",
            "30",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(clip),
        ],
        check=True,
        capture_output=True,
    )
    out_dir = numberframes.count_frames_in_videos(directory_path=str(tmp_path), show_gui=False)
    assert out_dir is not None and out_dir.is_dir()
    data = json.loads((out_dir / "video_metadata_full.json").read_text(encoding="utf-8"))
    assert data[0]["frame_count"] == 30
    assert data[0]["frame_count_source"] == "container"
    assert numberframes.fps_rates_match(data[0]["avg_fps"], 60000 / 1001)
