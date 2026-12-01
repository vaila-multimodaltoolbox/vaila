"""Regression tests for crop-only video resizing.

Version: 0.4.19
Update Date: 01 December 2026
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from vaila.resize_video import (
    convert_coordinates,
    format_resize_cli_command,
    load_crop_metadata,
    resize_with_opencv,
    run_resize_cli,
)


def _make_video(path: Path, width: int = 32, height: int = 24, frames: int = 4) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"XVID"), 10.0, (width, height))
    assert writer.isOpened()
    for index in range(frames):
        writer.write(np.full((height, width, 3), index * 20, dtype=np.uint8))
    writer.release()


def test_crop_only_clamps_roi_and_writes_expected_dimensions(tmp_path):
    source = tmp_path / "source.avi"
    output = tmp_path / "cropped.avi"
    _make_video(source)
    metadata = resize_with_opencv(str(source), str(output), 1, (4, 5, 40, 30))
    assert metadata is not None
    assert metadata["crop"] == {"x": 4, "y": 5, "width": 28, "height": 19}
    assert metadata["output_width"] == 28
    assert metadata["output_height"] == 20
    capture = cv2.VideoCapture(str(output))
    assert int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) == 28
    assert int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 20
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 4
    capture.release()
    saved = json.loads((tmp_path / "cropped_metadata.json").read_text())
    assert saved["crop_applied"] is True


def test_full_resize_callback_is_safe_for_worker_use(tmp_path):
    source = tmp_path / "source.avi"
    output = tmp_path / "full.avi"
    _make_video(source)
    messages = []
    metadata = resize_with_opencv(str(source), str(output), 1, progress_callback=messages.append)
    assert metadata is not None
    assert any("Resizing" in message for message in messages)
    assert output.exists()


def test_coordinate_conversion_preserves_crop_offset():
    original_x, original_y = convert_coordinates(
        20,
        30,
        {"crop_applied": True, "scale_factor": 2, "crop": {"x": 5, "y": 7}},
    )
    assert (original_x, original_y) == (15.0, 22.0)


def test_cli_applies_same_roi_to_directory(tmp_path):
    input_dir = tmp_path / "videos"
    output_dir = tmp_path / "outputs"
    input_dir.mkdir()
    _make_video(input_dir / "first.avi", width=32, height=24)
    _make_video(input_dir / "second.avi", width=32, height=24)

    result = run_resize_cli(input_dir, output_dir, scale_factor=1, roi=(4, 5, 12, 10))

    assert result == 0
    outputs = sorted(output_dir.glob("*_metadata.json"))
    assert len(outputs) == 2
    for metadata_path in outputs:
        metadata = json.loads(metadata_path.read_text())
        assert metadata["crop"] == {"x": 4, "y": 5, "width": 12, "height": 10}


def test_cli_returns_failure_for_empty_input(tmp_path):
    assert run_resize_cli(tmp_path, tmp_path / "outputs") == 1


def test_load_crop_metadata_reads_modelo_shaped_json(tmp_path):
    metadata_path = tmp_path / "modelo.json"
    metadata_path.write_text(
        json.dumps(
            {
                "original_video": "salto_frame_1092_to_1657.mp4",
                "original_width": 1920,
                "original_height": 1080,
                "scale_factor": 1,
                "crop": {"x": 687, "y": 3, "width": 637, "height": 1072},
                "crop_applied": True,
                "output_width": 638,
                "output_height": 1072,
            }
        ),
        encoding="utf-8",
    )

    loaded = load_crop_metadata(metadata_path)

    assert loaded["roi"] == (687, 3, 637, 1072)
    assert loaded["scale_factor"] == 1
    assert loaded["raw"]["original_video"] == "salto_frame_1092_to_1657.mp4"


def test_load_crop_metadata_rejects_crop_less_json(tmp_path):
    metadata_path = tmp_path / "full_only.json"
    metadata_path.write_text(
        json.dumps({"scale_factor": 2, "crop_applied": False}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="crop"):
        load_crop_metadata(metadata_path)


def test_cli_applies_metadata_json_roi(tmp_path):
    input_dir = tmp_path / "videos"
    output_dir = tmp_path / "outputs"
    input_dir.mkdir()
    _make_video(input_dir / "first.avi", width=32, height=24)
    _make_video(input_dir / "second.avi", width=32, height=24)
    metadata_path = input_dir / "modelo.json"
    metadata_path.write_text(
        json.dumps(
            {
                "scale_factor": 1,
                "crop": {"x": 4, "y": 5, "width": 12, "height": 10},
                "crop_applied": True,
            }
        ),
        encoding="utf-8",
    )

    result = run_resize_cli(input_dir, output_dir, scale_factor=None, metadata=metadata_path)

    assert result == 0
    outputs = sorted(output_dir.glob("*_metadata.json"))
    assert len(outputs) == 2
    for metadata_out in outputs:
        metadata = json.loads(metadata_out.read_text(encoding="utf-8"))
        assert metadata["crop"] == {"x": 4, "y": 5, "width": 12, "height": 10}
        assert metadata["scale_factor"] == 1


def test_cli_explicit_scale_overrides_metadata(tmp_path):
    input_dir = tmp_path / "videos"
    output_dir = tmp_path / "outputs"
    input_dir.mkdir()
    _make_video(input_dir / "clip.avi", width=32, height=24)
    metadata_path = tmp_path / "modelo.json"
    metadata_path.write_text(
        json.dumps(
            {
                "scale_factor": 1,
                "crop": {"x": 2, "y": 2, "width": 8, "height": 6},
                "crop_applied": True,
            }
        ),
        encoding="utf-8",
    )

    result = run_resize_cli(input_dir, output_dir, scale_factor=2, metadata=metadata_path)

    assert result == 0
    metadata = json.loads(next(output_dir.glob("*_metadata.json")).read_text(encoding="utf-8"))
    assert metadata["scale_factor"] == 2
    assert metadata["crop"] == {"x": 2, "y": 2, "width": 8, "height": 6}
    assert metadata["output_width"] == 16
    assert metadata["output_height"] == 12


def test_format_resize_cli_command_emits_metadata():
    command = format_resize_cli_command(
        "/videos",
        "/out",
        1,
        roi=(1, 2, 3, 4),
        metadata="/videos/modelo.json",
    )
    assert "--metadata" in command
    assert "/videos/modelo.json" in command
    assert "--roi" not in command
