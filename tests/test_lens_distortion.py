"""Plumb-line lens fit, and agreement between the corrected video and CSV."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from vaila import lens_distortion as ld
from vaila.camera_metadata import read_camera_info

SIZE = (1280, 720)
TRUE = ld.Lens(700, 700, 640, 360, k1=-0.24, k2=0.055, width=1280, height=720)


def _distort(points: np.ndarray, lens: ld.Lens = TRUE) -> np.ndarray:
    """Ideal pinhole pixels to distorted pixels."""
    xy = ld._to_norm(points, lens.matrix)
    return ld._to_pixels(ld._distort_norm(xy, lens.dist), lens.matrix)


def _straight_lines() -> list[np.ndarray]:
    ends = [
        ((-60, 40), (1340, 90)),
        ((-40, 660), (1300, 690)),
        ((80, -30), (60, 750)),
        ((1220, -40), (1190, 760)),
        ((100, 120), (900, 640)),
        ((200, 620), (1100, 150)),
    ]
    lines = []
    for a, b in ends:
        line = _distort(np.linspace(a, b, 40))
        lines.append(line[((line >= 0) & (line < SIZE)).all(axis=1)])
    return lines


def test_fit_recovers_the_lens_with_a_different_assumed_focal() -> None:
    result = ld.fit_lines(_straight_lines(), SIZE)  # assumes f = 640, truth is 700
    assert result.lens.focal_source == "assumed"
    assert result.rms_before > 5
    assert result.rms_after < 0.2
    grid = np.stack(np.meshgrid(np.linspace(40, 1240, 12), np.linspace(40, 680, 8)), -1)
    ideal = ld._to_pixels(
        ld._undistort_norm(ld._to_norm(grid.reshape(-1, 2), TRUE.matrix), TRUE.dist), TRUE.matrix
    )
    fitted = ld.undistort_points(grid.reshape(-1, 2), result.lens)
    # Lines fix the image only up to a zoom/shift of the output: compare after that.
    for axis in (0, 1):
        scale, shift = np.polyfit(fitted[:, axis], ideal[:, axis], 1)
        assert np.abs(fitted[:, axis] * scale + shift - ideal[:, axis]).max() < 2.0


def test_one_bent_line_does_not_hit_the_invertibility_wall() -> None:
    result = ld.fit_lines(_straight_lines()[:1], SIZE)
    assert result.rms_after < 0.3
    assert ld.is_invertible(result.lens)


def test_suggest_lines_leaves_arcs_out() -> None:
    angle = np.linspace(0.2, np.pi - 0.2, 50)
    arc = _distort(np.column_stack((640 + 420 * np.cos(angle), 250 + 160 * np.sin(angle))))
    lines = _straight_lines()
    chosen = ld.suggest_lines([*lines, arc], SIZE)
    assert chosen[-1] is False
    assert sum(chosen[:-1]) >= 4


def test_lens_file_round_trip_and_sizes(tmp_path: Path) -> None:
    path = ld.save_lens(tmp_path / "lens.toml", replace(TRUE, focal_source="assumed"))
    lens = ld.load_lens(path)
    assert lens.size == SIZE and lens.k2 == pytest.approx(0.055)
    assert ld.lens_for_size(lens, (640, 360)).fx == pytest.approx(350)
    with pytest.raises(ValueError, match="aspect"):
        ld.lens_for_size(lens, (640, 480))
    old = tmp_path / "old.toml"
    old.write_text("fx=1\nfy=1\ncx=1\ncy=1\nk1=0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="size unknown"):
        ld.lens_for_size(ld.load_lens(old), None)


def test_csv_points_land_on_the_same_pixels_as_the_video(tmp_path: Path) -> None:
    dots = np.array([[90.0, 70.0], [1180.0, 640.0], [640.0, 40.0], [300.0, 500.0]])
    image = np.zeros((720, 1280, 3), np.uint8)
    for x, y in dots:
        cv2.circle(image, (int(x), int(y)), 6, (255, 255, 255), -1)
    corrected = cv2.cvtColor(ld.correct_image(image, TRUE), cv2.COLOR_BGR2GRAY)
    _, _, _, centroids = cv2.connectedComponentsWithStats((corrected > 100).astype(np.uint8))

    source = tmp_path / "points.csv"
    header = ["frame", "p1_x", "p1_y", "p2_x", "p2_y", "p3_x", "p3_y", "p4_x", "p4_y", "note"]
    pd.DataFrame([[0, *dots.ravel().astype(int), "keep me"]], columns=pd.Index(header)).to_csv(
        source, index=False
    )
    assert ld.correct_table(source, tmp_path / "out.csv", TRUE) == 4
    out = pd.read_csv(tmp_path / "out.csv")
    assert out["note"][0] == "keep me"
    xy = out[header[1:9]].to_numpy().reshape(4, 2)
    for point in xy:
        assert np.linalg.norm(centroids[1:] - point, axis=1).min() < 0.8


def test_missing_and_unmarked_points_stay(tmp_path: Path) -> None:
    source = tmp_path / "points.csv"
    source.write_text("frame;p1_x;p1_y\n0;;\n1;0;0\n2;100;100\n", encoding="utf-8")
    assert ld.correct_table(source, tmp_path / "out.csv", TRUE) == 1
    rows = (tmp_path / "out.csv").read_text().splitlines()
    assert rows[1] == "0;;" and rows[2] == "1;0;0" and rows[3] != "2;100;100"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_corrected_video_keeps_frames_rate_and_writes_its_camera(tmp_path: Path) -> None:
    source = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter.fourcc(*"mp4v"), 30000 / 1001, SIZE)
    for index in range(12):
        writer.write(np.full((720, 1280, 3), index * 20, np.uint8))
    writer.release()
    target = tmp_path / "out" / "clip_undistorted.mp4"
    assert ld.correct_video(source, target, TRUE) == 12
    cap = cv2.VideoCapture(str(target))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 12
    assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(30000 / 1001, abs=1e-3)
    cap.release()
    camera = ld.load_lens(target.with_name("clip_undistorted_intrinsics.toml"))
    assert camera.k1 == 0 and camera.size == SIZE
    np.testing.assert_allclose(camera.matrix, ld.output_matrix(TRUE), atol=1e-6)
    with pytest.raises(ValueError, match="overwrite"):
        ld.correct_video(source, source, TRUE)


def test_wrappers_keep_their_interface(tmp_path: Path) -> None:
    from vaila.vaila_datdistort import run_datdistort
    from vaila.vaila_lensdistortvideo import load_distortion_parameters

    lens = ld.save_lens(tmp_path / "lens.toml", TRUE)
    assert load_distortion_parameters(lens)["k1"] == pytest.approx(-0.24)
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.csv").write_text("frame,p1_x,p1_y\n0,10,20\n", encoding="utf-8")
    run_datdistort(
        ["--input", str(data), "--params_file", str(lens), "--output_dir", str(tmp_path / "o")]
    )
    assert (tmp_path / "o" / "a_undistorted.csv").is_file()


def test_superview_preset_round_trips_and_matches_the_camera_fov() -> None:
    lens = ld.preset_lens("gopro_hero10_superview", (1920, 1080))
    grid = np.stack(np.meshgrid(np.linspace(1, 1919, 9), np.linspace(1, 1079, 7)), -1)
    points = grid.reshape(-1, 2)
    np.testing.assert_allclose(ld._from_ideal(ld._to_ideal(points, lens), lens), points, atol=0.05)
    corners = ld._to_ideal(np.array([[0.0, 0.0], [1920.0, 1080.0]]), lens)
    diagonal = sum(np.degrees(np.arctan(np.linalg.norm(c))) for c in corners)
    assert diagonal == pytest.approx(148.02, abs=1.5)  # ZFOV written by a HERO10 in SuperView


def test_preset_csv_matches_the_video_and_writes_a_pinhole_camera(tmp_path: Path) -> None:
    lens = ld.preset_lens("gopro_hero10_superview", SIZE)
    dots = np.array([[90.0, 70.0], [1180.0, 640.0], [640.0, 40.0], [300.0, 500.0]])
    image = np.zeros((720, 1280, 3), np.uint8)
    for x, y in dots:
        cv2.circle(image, (int(x), int(y)), 7, (255, 255, 255), -1)
    corrected = cv2.cvtColor(ld.correct_image(image, lens), cv2.COLOR_BGR2GRAY)
    centroids = cv2.connectedComponentsWithStats((corrected > 100).astype(np.uint8))[3][1:]
    for point in ld.undistort_points(dots, lens):
        if ((point > 5) & (point < np.array(SIZE) - 5)).all():
            assert np.linalg.norm(centroids - point, axis=1).min() < 1.0
    loaded = ld.load_lens(ld.save_lens(tmp_path / "p.toml", lens))
    np.testing.assert_allclose(ld.undistort_points(dots, loaded), ld.undistort_points(dots, lens))
    camera = ld.corrected_lens(lens)
    assert camera.model == "opencv" and camera.stretch == "none" and camera.k1 == 0


def test_presets_load_refuse_wrong_aspect_and_fit_the_focal_scale() -> None:
    assert "gopro_hero9_wide_4x3" in ld.list_presets()
    for name in ld.list_presets():
        wide, tall = name.rsplit("_", 1)[1].split("x") if "x" in name else ("16", "9")
        ld.preset_lens(name, (int(wide) * 120, int(tall) * 120))
    with pytest.raises(ValueError, match="4:3"):
        ld.preset_lens("gopro_hero10_wide_4x3", SIZE)
    preset = ld.preset_lens("gopro_hero10_wide_16x9", SIZE)
    truth = replace(preset, fx=preset.fx * 1.1, fy=preset.fy * 1.1)
    lines = []
    for a, b in (
        ((-0.9, -0.5), (0.9, -0.45)),
        ((-0.8, 0.5), (0.8, 0.4)),
        ((-0.9, -0.5), (-0.8, 0.5)),
    ):
        lines.append(ld._from_ideal(np.linspace(a, b, 30), truth))
    result = ld.fit_lines(lines, SIZE, preset=preset)
    assert result.rms_after < 0.2
    assert result.lens.fx / preset.fx == pytest.approx(1.1, abs=0.03)


def test_gpmf_reader_takes_the_lens_mode_and_no_serial(tmp_path: Path) -> None:
    def item(key: str, kind: str, size: int, data: bytes) -> bytes:
        head = key.encode() + (kind.encode() if kind else b"\0") + bytes([size])
        return head + (len(data) // size).to_bytes(2, "big") + data + b"\0" * (-len(data) % 4)

    def box(kind: bytes, body: bytes) -> bytes:
        return (len(body) + 8).to_bytes(4, "big") + kind + body

    inner = (
        item("MINF", "c", 1, b"HERO10 Black")
        + item("CASN", "c", 1, b"SECRET123")
        + item("VFOV", "c", 1, b"S")
        + item("EISE", "c", 1, b"N")
    )
    gpmf = item("DEVC", "", 1, inner)
    video = tmp_path / "clip.mp4"
    video.write_bytes(box(b"ftyp", b"mp41") + box(b"moov", box(b"udta", box(b"GPMF", gpmf))))
    info = read_camera_info(video)
    assert info["model"] == "HERO10 Black" and info["lens"] == "superview"
    assert info["hypersmooth"] is False and "SECRET123" not in str(info)
    assert ld.suggest_preset(info, (1920, 1080)) == "gopro_hero10_superview"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_batch_continues_after_a_bad_file_and_saves_the_lens(tmp_path: Path) -> None:
    source = tmp_path / "in"
    source.mkdir()
    (source / "a_broken.mp4").write_bytes(b"not a video")
    writer = cv2.VideoWriter(str(source / "b.mp4"), cv2.VideoWriter.fourcc(*"mp4v"), 30, SIZE)
    for _ in range(3):
        writer.write(np.zeros((720, 1280, 3), np.uint8))
    writer.release()
    lens = ld.save_lens(tmp_path / "lens.toml", TRUE)
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="1 of 2 failed"):
        ld.main(["video", "-i", str(source), "-p", str(lens), "-o", str(out), "--zoom", "0.9"])
    assert (out / "b_undistorted.mp4").is_file()
    assert ld.load_lens(out / "b_lens_used.toml").k1 == pytest.approx(TRUE.k1)


def test_distort_points_is_the_inverse_of_undistort_points() -> None:
    points = np.array([[100.0, 80.0], [640.0, 360.0], [1100.0, 600.0]])
    for lens in (TRUE, ld.preset_lens("gopro_hero10_superview", SIZE)):
        back = ld.distort_points(ld.undistort_points(points, lens), lens)
        np.testing.assert_allclose(back, points, atol=0.1)
