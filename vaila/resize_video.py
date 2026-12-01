"""
resize_video.py

Description:
-----------
This script provides tools for improving pose detection in videos:
1. Batch resize videos to higher resolutions (2x-8x)
2. Crop specific regions of interest and resize them
3. Convert MediaPipe, YOLO, and vailá pixel coordinates back to original video coordinates

Version:
--------
0.4.19
Create: 27 April 2025
update: 01 December 2026

Author:
-------
Prof. PhD. Paulo R. P. Santiago

License:
--------
This code is licensed under the GNU General Public License v3.0.

Dependencies:
-------------
- Python 3.12.9
- opencv-python
- tkinter
- pandas (for coordinates conversion)
"""

import argparse
import json
import os
import queue
import shlex
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import Button, Frame, Label, StringVar, filedialog, messagebox

import cv2
import pandas as pd
from rich import print

try:
    from .dialogsuser import ask_output_directory, link_output_to_input
except ImportError:
    from dialogsuser import (  # ty: ignore[unresolved-import]
        ask_output_directory,
        link_output_to_input,
    )


def get_video_info(video_path):
    """Get video information using OpenCV."""
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0

        cap.release()

        return {
            "width": width,
            "height": height,
            "fps": fps,
            "total_frames": total_frames,
            "duration": duration,
        }
    except Exception as e:
        print(f"Error getting video info: {e}")
        raise e


def _codec_dimension(value):
    """Return a positive even dimension accepted consistently by MP4 codecs."""
    return max(2, int(value) + (int(value) % 2))


def resize_with_opencv(input_file, output_file, scale_factor, roi=None, progress_callback=None):
    """
    Resize video using OpenCV, optionally cropping to a region of interest.

    Args:
        input_file (str): Path to input video file
        output_file (str): Path to output video file
        scale_factor (int): Factor by which to scale the video resolution
        roi (tuple, optional): Region of interest as (x, y, width, height)
        progress_callback (function, optional): Function to call with progress updates

    Returns:
        dict: Processing metadata including original and new dimensions, crop info, etc.
    """
    try:
        print(f"Processing video: {input_file}")

        # Open input video
        cap = cv2.VideoCapture(input_file)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {input_file}")

        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Store video metadata
        metadata = {
            "original_video": os.path.basename(input_file),
            "original_width": width,
            "original_height": height,
            "original_fps": fps,
            "original_frames": total_frames,
            "scale_factor": scale_factor,
        }

        # Determine output dimensions
        if roi:
            # If ROI is provided, use it
            x, y, w, h = roi
            x = max(0, min(int(x), width - 1))
            y = max(0, min(int(y), height - 1))
            w = max(1, min(int(w), width - x))
            h = max(1, min(int(h), height - y))
            roi = (x, y, w, h)
            new_width = _codec_dimension(w * scale_factor)
            new_height = _codec_dimension(h * scale_factor)
            message = f"Cropping to {w}x{h} and resizing to {new_width}x{new_height}"

            # Add crop info to metadata
            metadata["crop"] = {"x": x, "y": y, "width": w, "height": h}
            metadata["crop_applied"] = True
        else:
            # Full frame resize
            new_width = _codec_dimension(width * scale_factor)
            new_height = _codec_dimension(height * scale_factor)
            message = f"Resizing from {width}x{height} to {new_width}x{new_height}"
            metadata["crop_applied"] = False

        metadata["output_width"] = new_width
        metadata["output_height"] = new_height
        metadata["output_video"] = os.path.basename(output_file)

        if progress_callback:
            progress_callback(message)
        print(message)

        # Define codec and create VideoWriter object
        fourcc = cv2.VideoWriter.fourcc(*"XVID")  # XVID is more reliable across platforms
        out = cv2.VideoWriter(output_file, fourcc, fps, (new_width, new_height))

        # Process the video frame by frame
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Apply ROI if specified
            if roi:
                x, y, w, h = roi
                # Ensure ROI is within frame boundaries
                # Crop the frame
                frame = frame[y : y + h, x : x + w]

            # Resize the frame
            resized_frame = cv2.resize(
                frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR
            )

            # Write the frame to the output video
            out.write(resized_frame)

            # Update progress every 10 frames
            frame_count += 1
            if frame_count % 10 == 0:
                progress = (frame_count / total_frames) * 100
                status = f"Processing: {progress:.1f}% ({frame_count}/{total_frames})"
                print(status)
                if progress_callback:
                    progress_callback(status)

        # Release resources
        cap.release()
        out.release()

        # Save metadata to a JSON file with the same name as the output video
        metadata_file = os.path.splitext(output_file)[0] + "_metadata.json"
        with open(metadata_file, "w") as f:
            json.dump(metadata, f, indent=4)

        print(f"Metadata saved to: {metadata_file}")
        if progress_callback:
            progress_callback(f"Metadata saved to: {os.path.basename(metadata_file)}")

        print(f"Video processed successfully: {output_file}")
        if progress_callback:
            progress_callback(f"Completed! Output: {output_file}")

        # Return processing metadata
        return metadata

    except Exception as e:
        error_msg = f"Error during video processing: {str(e)}"
        print(error_msg)
        if progress_callback:
            progress_callback(f"Error: {str(e)}")
        return None


def convert_coordinates(x, y, metadata):
    """
    Convert coordinates from processed video back to original video.

    Args:
        x (float): X coordinate in the processed video
        y (float): Y coordinate in the processed video
        metadata (dict): Video processing metadata from JSON file

    Returns:
        tuple: (original_x, original_y) coordinates in the original video
    """
    if not metadata["crop_applied"]:
        # If no crop was applied, just divide by scale factor
        original_x = x / metadata["scale_factor"]
        original_y = y / metadata["scale_factor"]
    else:
        # If crop was applied, first divide by scale factor, then add crop offset
        crop = metadata["crop"]
        original_x = (x / metadata["scale_factor"]) + crop["x"]
        original_y = (y / metadata["scale_factor"]) + crop["y"]

    return original_x, original_y


def convert_coordinates_by_format(df, metadata, format_type, progress_callback=None):
    """Convert coordinates based on the input format type"""
    # Criar uma cópia do DataFrame com colunas float64 para coordenadas
    converted_df = df.copy()

    # Converter todas as colunas de coordenadas para float64 antes de qualquer processamento
    coord_suffixes = ["x", "y", "X", "Y", "_x", "_y"]
    for col in converted_df.columns:
        if any(col.endswith(suffix) for suffix in coord_suffixes):
            try:
                converted_df[col] = converted_df[col].astype("float64")
                if progress_callback:
                    progress_callback(f"Converted column {col} to float64")
            except Exception as e:
                if progress_callback:
                    progress_callback(f"Warning: Could not convert column {col}: {str(e)}")

    # Debug the format type explicitly
    if progress_callback:
        progress_callback(f"USING FORMAT TYPE: '{format_type}'")
        progress_callback(f"First few columns found: {df.columns[:5].tolist()}")

        # Check for YOLO format columns
        yolo_id_cols = [col for col in df.columns if col.startswith("ID_")]
        if yolo_id_cols:
            progress_callback(f"Found YOLO ID columns: {yolo_id_cols}")

        # Check for typical MediaPipe columns
        mediapipe_cols = [col for col in df.columns if col.endswith("_x") or col.endswith("_y")]
        if mediapipe_cols:
            progress_callback(
                f"Found MediaPipe-like columns: {mediapipe_cols[:5]}"
                + (f" (showing 5/{len(mediapipe_cols)})" if len(mediapipe_cols) > 5 else "")
            )

        # Check for potential vailá columns
        vaila_cols = [
            col for col in df.columns if col.lower().endswith("x") or col.lower().endswith("y")
        ]
        vaila_cols = [col for col in vaila_cols if col not in mediapipe_cols]
        if vaila_cols:
            progress_callback(f"Found possible vailá columns: {vaila_cols}")

    # Process based on the explicitly specified format type
    if format_type == "mediapipe":
        if progress_callback:
            progress_callback("Processing using MediaPipe format...")

        coord_columns = [col for col in df.columns if col.endswith("_x") or col.endswith("_y")]
        if progress_callback:
            progress_callback(f"Found {len(coord_columns)} coordinate columns")

        processed = 0
        for col in coord_columns:
            if col.endswith("_x"):
                x_col = col
                y_col = col.replace("_x", "_y")

                if y_col in df.columns:
                    for idx, row in df.iterrows():
                        if pd.notna(row[x_col]) and pd.notna(row[y_col]):
                            orig_x, orig_y = convert_coordinates(row[x_col], row[y_col], metadata)
                            converted_df.at[idx, x_col] = orig_x
                            converted_df.at[idx, y_col] = orig_y
                    processed += 1

                    if processed % 10 == 0 and progress_callback:
                        progress_callback(f"Processed {processed} coordinate pairs")

        if progress_callback:
            progress_callback(f"Total coordinate pairs processed: {processed}")

    elif format_type == "yolo":
        if progress_callback:
            progress_callback("Processing using YOLO format...")

        person_ids = [col.split("_")[1] for col in df.columns if col.startswith("ID_")]
        if progress_callback:
            progress_callback(f"Found {len(person_ids)} person IDs")

        for pid in person_ids:
            x_col = f"X_{pid}"
            y_col = f"Y_{pid}"

            if x_col in df.columns and y_col in df.columns:
                if progress_callback:
                    progress_callback(f"Processing person ID: {pid}")

                for idx, row in df.iterrows():
                    # Only convert non-empty values (NaN or empty string)
                    x_val = row[x_col]
                    y_val = row[y_col]

                    # Handle different possible types of missing values
                    if pd.notna(x_val) and pd.notna(y_val) and x_val != "" and y_val != "":
                        orig_x, orig_y = convert_coordinates(float(x_val), float(y_val), metadata)
                        converted_df.at[idx, x_col] = orig_x
                        converted_df.at[idx, y_col] = orig_y

    elif format_type == "vaila":
        if progress_callback:
            progress_callback("Processing using vailá format...")

        # Find all column names that end with 'x' (case insensitive)
        x_columns = [col for col in df.columns if col.lower().endswith("x")]
        if progress_callback:
            progress_callback(f"Found {len(x_columns)} x-coordinate columns")

        processed = 0
        for x_col in x_columns:
            # Get the base name by removing the 'x' at the end
            base = x_col[:-1]
            # Try both 'y' and 'Y' as possible suffix
            possible_y_cols = [base + "y", base + "Y"]

            # Find the corresponding y column
            y_col = None
            for possible_y in possible_y_cols:
                if possible_y in df.columns:
                    y_col = possible_y
                    break

            if y_col:
                if progress_callback:
                    progress_callback(f"Processing coordinate pair: {x_col} and {y_col}")

                for idx, row in df.iterrows():
                    if pd.notna(row[x_col]) and pd.notna(row[y_col]):
                        try:
                            orig_x, orig_y = convert_coordinates(
                                float(row[x_col]), float(row[y_col]), metadata
                            )
                            converted_df.at[idx, x_col] = orig_x
                            converted_df.at[idx, y_col] = orig_y
                        except (ValueError, TypeError):
                            # Skip if conversion to float fails
                            pass

                processed += 1
                if progress_callback:
                    progress_callback(f"Processed coordinate pair: {x_col}/{y_col}")

        if progress_callback:
            progress_callback(f"Total coordinate pairs processed: {processed}")

    else:
        if progress_callback:
            progress_callback(
                f"Unknown format type: {format_type}, falling back to MediaPipe format"
            )
        # Fall back to MediaPipe processing

    return converted_df


def convert_mediapipe_coordinates(
    pixel_csv_path, metadata_path, output_csv_path, format_type, progress_callback=None
):
    """
    Convert coordinates from processed video back to original video.

    Args:
        pixel_csv_path: Path to input coordinates CSV file
        metadata_path: Path to video processing metadata JSON file
        output_csv_path: Path to save the converted coordinates CSV file
        format_type: str, one of 'mediapipe', 'yolo', or 'vaila'
        progress_callback: Function to call with progress updates
    """
    try:
        # Load metadata
        with open(metadata_path) as f:
            metadata = json.load(f)

        if progress_callback:
            progress_callback(f"Loaded metadata from: {os.path.basename(metadata_path)}")

        # Load CSV file
        df = pd.read_csv(pixel_csv_path)

        if progress_callback:
            progress_callback(f"Loaded data file: {os.path.basename(pixel_csv_path)}")
            progress_callback(f"Found {len(df)} frames")

        # Convert coordinates based on format
        converted_df = convert_coordinates_by_format(df, metadata, format_type, progress_callback)

        # Save converted DataFrame
        converted_df.to_csv(output_csv_path, index=False)

        if progress_callback:
            progress_callback(
                f"Converted coordinates saved to: {os.path.basename(output_csv_path)}"
            )

        return True

    except Exception as e:
        error_msg = f"Error converting coordinates: {str(e)}"
        print(error_msg)
        if progress_callback:
            progress_callback(f"Error: {str(e)}")
        return False


class ROISelector:
    """Class to select a region of interest on a video frame with interactive adjustment"""

    def __init__(self, video_path):
        self.video_path = video_path
        self.roi = None
        self.roi_selected = False
        self.frame = None
        self.scale = 1.0

    def select_roi(self):
        """Open a window to select ROI on the first frame with interactive adjustment"""
        # Open video
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print(f"Error opening video: {self.video_path}")
            return None

        # Read first frame
        ret, self.frame = cap.read()
        if not ret:
            print("Failed to read frame from video")
            cap.release()
            return None

        # Get original dimensions
        height, width = self.frame.shape[:2]

        # Scale down if too large for display
        max_display_width = 1280
        max_display_height = 720
        display_frame = self.frame.copy()

        if width > max_display_width or height > max_display_height:
            # Calculate scale factor
            scale_w = max_display_width / width
            scale_h = max_display_height / height
            self.scale = min(scale_w, scale_h)

            # Resize frame for display
            display_width = int(width * self.scale)
            display_height = int(height * self.scale)
            display_frame = cv2.resize(self.frame, (display_width, display_height))
        else:
            self.scale = 1.0

        # ROI selection variables
        roi_box = [0, 0, 0, 0]  # [x0, y0, x1, y1]
        drawing = False
        roi_selected = False
        frame_copy = display_frame.copy()

        def mouse_callback(event, x, y, flags, param):
            nonlocal drawing, roi_box, roi_selected, frame_copy

            if event == cv2.EVENT_LBUTTONDOWN:
                drawing = True
                roi_box[0], roi_box[1] = x, y
                roi_box[2], roi_box[3] = x, y

            elif event == cv2.EVENT_MOUSEMOVE:
                if drawing:
                    frame_display = frame_copy.copy()
                    roi_box[2], roi_box[3] = x, y

                    # Calculate ROI dimensions
                    roi_width = abs(roi_box[2] - roi_box[0])
                    roi_height = abs(roi_box[3] - roi_box[1])

                    # Draw rectangle
                    cv2.rectangle(
                        frame_display,
                        (roi_box[0], roi_box[1]),
                        (roi_box[2], roi_box[3]),
                        (0, 255, 0),
                        2,
                    )

                    # Show resolution text
                    resolution_text = f"{roi_width}x{roi_height} px"
                    text_x = min(roi_box[0], roi_box[2])
                    text_y = min(roi_box[1], roi_box[3]) - 10

                    # Add black background to text for better visibility
                    (text_width, text_height), _ = cv2.getTextSize(
                        resolution_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
                    )
                    cv2.rectangle(
                        frame_display,
                        (text_x, text_y - text_height),
                        (text_x + text_width, text_y + 5),
                        (0, 0, 0),
                        -1,
                    )

                    # Draw text
                    cv2.putText(
                        frame_display,
                        resolution_text,
                        (text_x, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                    )

                    cv2.imshow(window_name, frame_display)

            elif event == cv2.EVENT_LBUTTONUP:
                drawing = False
                roi_selected = True

                # Update final display
                frame_display = frame_copy.copy()
                roi_width = abs(roi_box[2] - roi_box[0])
                roi_height = abs(roi_box[3] - roi_box[1])

                cv2.rectangle(
                    frame_display,
                    (roi_box[0], roi_box[1]),
                    (roi_box[2], roi_box[3]),
                    (0, 255, 0),
                    2,
                )

                resolution_text = f"{roi_width}x{roi_height} px"
                text_x = min(roi_box[0], roi_box[2])
                text_y = min(roi_box[1], roi_box[3]) - 10

                # Add black background to text
                (text_width, text_height), _ = cv2.getTextSize(
                    resolution_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
                )
                cv2.rectangle(
                    frame_display,
                    (text_x, text_y - text_height),
                    (text_x + text_width, text_y + 5),
                    (0, 0, 0),
                    -1,
                )

                cv2.putText(
                    frame_display,
                    resolution_text,
                    (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

                cv2.imshow(window_name, frame_display)

        # Create window and set mouse callback
        window_name = "Select ROI - Press ENTER to confirm (ESC to cancel)"
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, mouse_callback)
        cv2.imshow(window_name, display_frame)

        # Wait for user input
        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == 13:  # ENTER key
                if roi_selected:  # Only accept if ROI was actually drawn
                    break
            elif key == 27:  # ESC key
                roi_box = [0, 0, 0, 0]
                break

        # Clean up window
        cv2.destroyWindow(window_name)
        cap.release()

        # Convert ROI coordinates back to original scale if needed
        if sum(roi_box) == 0:  # Check if selection was canceled
            print("ROI selection canceled")
            self.roi = None
            self.roi_selected = False
            return None

        # Get coordinates in correct order
        x = int(min(roi_box[0], roi_box[2]) / self.scale)
        y = int(min(roi_box[1], roi_box[3]) / self.scale)
        w = int(abs(roi_box[2] - roi_box[0]) / self.scale)
        h = int(abs(roi_box[3] - roi_box[1]) / self.scale)

        self.roi = (x, y, w, h)
        self.roi_selected = True
        print(f"ROI selected: x={x}, y={y}, w={w}, h={h}")
        return self.roi


def validate_scale_factor(value, status_var):
    try:
        scale = int(value)
        if scale < 1:
            status_var.set("Scale factor must be a positive integer")
            return False
        return scale
    except ValueError:
        status_var.set("Scale factor must be a valid integer")
        return False


VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")


def load_crop_metadata(json_path):
    """Load crop ROI and scale factor from a resize_video metadata JSON.

    Accepts files written by ``resize_with_opencv`` (``*_metadata.json``) or a
    renamed copy such as ``modelo.json``. Crop-less full-resize metadata is
    rejected so callers always get an explicit ROI.
    """
    path = Path(json_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Metadata JSON not found: {path}")

    with open(path, encoding="utf-8") as handle:
        metadata = json.load(handle)

    if not isinstance(metadata, dict):
        raise ValueError("Metadata JSON must be an object")

    crop = metadata.get("crop")
    if not isinstance(crop, dict):
        raise ValueError("Metadata JSON must include a crop object with x, y, width, height")
    if metadata.get("crop_applied") is False:
        raise ValueError(
            "Metadata JSON has crop_applied=false; use --roi or interactive crop instead"
        )

    try:
        x = int(crop["x"])
        y = int(crop["y"])
        width = int(crop["width"])
        height = int(crop["height"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Metadata crop must include integer x, y, width, height") from exc
    if width < 1 or height < 1:
        raise ValueError("Metadata crop width and height must be positive")

    try:
        scale_factor = int(metadata.get("scale_factor", 1))
    except (TypeError, ValueError) as exc:
        raise ValueError("Metadata scale_factor must be a positive integer") from exc
    if scale_factor < 1:
        raise ValueError("Metadata scale_factor must be a positive integer")

    return {"roi": (x, y, width, height), "scale_factor": scale_factor, "raw": metadata}


def format_resize_cli_command(
    input_path, output_dir, scale_factor, roi=None, recursive=False, metadata=None
):
    """Format the headless command corresponding to a GUI resize operation."""
    command = [
        "python",
        "-m",
        "vaila.resize_video",
        "--input",
        str(input_path),
        "--output",
        str(output_dir),
        "--scale",
        str(scale_factor),
    ]
    if metadata is not None:
        command.extend(["--metadata", str(metadata)])
    elif roi is not None:
        command.extend(["--roi", *(str(value) for value in roi)])
    if recursive:
        command.append("--recursive")
    return shlex.join(command)


def iter_video_files(input_path, recursive=False):
    """Return supported videos from a file or directory in stable order."""
    path = Path(input_path).expanduser()
    if path.is_file():
        return [path] if path.suffix.lower() in VIDEO_EXTENSIONS else []
    if not path.is_dir():
        return []
    iterator = path.rglob("*") if recursive else path.iterdir()
    return sorted(
        (item for item in iterator if item.is_file() and item.suffix.lower() in VIDEO_EXTENSIONS),
        key=lambda item: str(item).lower(),
    )


def run_resize_cli(
    input_path, output_dir, scale_factor=1, roi=None, recursive=False, metadata=None
):
    """Resize one video or all supported videos in a directory without Tkinter."""
    normalized_roi = None
    if metadata is not None:
        try:
            loaded = load_crop_metadata(metadata)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"Error: {exc}")
            return 1
        normalized_roi = loaded["roi"]
        if scale_factor is None:
            scale_factor = loaded["scale_factor"]
        print(f"Loaded crop metadata from: {metadata}")
        print(f"  ROI: {normalized_roi}  scale: {loaded['scale_factor']}x")

    try:
        scale = int(scale_factor)
    except (TypeError, ValueError):
        print("Error: scale factor must be a positive integer")
        return 1
    if scale < 1:
        print("Error: scale factor must be a positive integer")
        return 1

    videos = iter_video_files(input_path, recursive=recursive)
    if not videos:
        print(f"Error: no supported videos found in {input_path}")
        return 1

    destination = Path(output_dir).expanduser()
    destination.mkdir(parents=True, exist_ok=True)
    if normalized_roi is None and roi is not None:
        try:
            normalized_roi = tuple(int(value) for value in roi)
        except (TypeError, ValueError):
            print("Error: ROI must contain integer x y width height")
            return 1
        if len(normalized_roi) != 4:
            print("Error: ROI must contain x y width height")
            return 1

    print(
        f"Processing {len(videos)} video(s) with scale {scale}x"
        + (f" and ROI {normalized_roi}" if normalized_roi else "")
    )
    failures = 0
    for index, source in enumerate(videos, 1):
        if normalized_roi:
            x, y, width, height = normalized_roi
            filename = f"{source.stem}_crop_{x}_{y}_{width}_{height}_{scale}x{source.suffix}"
        else:
            filename = f"{source.stem}_{scale}x{source.suffix}"
        target = destination / filename
        print(f"[{index}/{len(videos)}] {source} -> {target}")
        metadata = resize_with_opencv(
            str(source), str(target), scale, normalized_roi, lambda message: print(f"  {message}")
        )
        if metadata is None:
            failures += 1
    if failures:
        print(f"Completed with {failures} failure(s)")
        return 1
    print(f"Completed successfully: {len(videos)} video(s)")
    return 0


def batch_resize_videos(parent=None):
    """Open the resizer GUI, embedded in vailá when ``parent`` is supplied."""
    owns_root = parent is None
    root = tk.Tk() if owns_root else tk.Toplevel(parent)
    root.title("Batch Video Processor")
    root.geometry("600x500")
    if parent is not None:
        root.transient(parent)
        root.lift()
        root.focus_force()
        root.grab_set()
        root.attributes("-topmost", True)
        root.after_idle(lambda: root.attributes("-topmost", False))

        def close_embedded_window():
            root.grab_release()
            root.destroy()

        root.protocol("WM_DELETE_WINDOW", close_embedded_window)

    # Variables to store paths and settings
    input_dir_var = StringVar(value="No directory selected")
    output_dir_var = StringVar(value="No directory selected")
    link_output_to_input(input_dir_var, output_dir_var)
    tk.IntVar(value=2)

    # Frame for directory selection
    dir_frame = Frame(root, padx=10, pady=10)
    dir_frame.pack(fill=tk.X)

    # Input directory selection
    Label(dir_frame, text="Input Directory:").grid(row=0, column=0, sticky=tk.W)
    Label(dir_frame, textvariable=input_dir_var, width=40).grid(row=0, column=1, padx=5)
    Button(dir_frame, text="Browse", command=lambda: select_input_dir(input_dir_var)).grid(
        row=0, column=2, padx=5
    )

    # Output directory selection
    Label(dir_frame, text="Output Directory:").grid(row=1, column=0, sticky=tk.W)
    Label(dir_frame, textvariable=output_dir_var, width=40).grid(row=1, column=1, padx=5)
    Button(dir_frame, text="Browse", command=lambda: select_output_dir(output_dir_var)).grid(
        row=1, column=2, padx=5
    )

    # Scale factor selection
    scale_frame = Frame(root, padx=10, pady=10)
    scale_frame.pack(fill=tk.X)

    Label(scale_frame, text="Enter scale factor (integer):").pack(anchor=tk.W)

    # Caixa de texto para fator de escala personalizado
    scale_entry = tk.Entry(scale_frame, width=5)
    scale_entry.insert(0, "2")  # Valor padrão
    scale_entry.pack(anchor=tk.W, pady=5)

    # Texto explicativo
    Label(
        scale_frame,
        text="Valid values: 2, 3, 4, 5, 6, 7, 8, etc. (Higher values may cause memory issues)",
        font=("Arial", 8, "italic"),
    ).pack(anchor=tk.W)

    # Help text frame
    help_frame = Frame(root, padx=10, pady=5)
    help_frame.pack(fill=tk.X)

    help_text = """Note: For cropped videos, a metadata file is saved that allows
converting MediaPipe coordinates back to the original video dimensions.
Use Load Crop JSON to re-apply a saved modelo.json / *_metadata.json ROI."""

    Label(help_frame, text=help_text, justify=tk.LEFT, wraplength=500).pack(fill=tk.X)

    # Status display
    status_var = StringVar(value="Ready to process videos")
    status_label = Label(root, textvariable=status_var, relief=tk.SUNKEN, anchor=tk.W)
    status_label.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=5)

    # Buttons frame
    buttons_frame = Frame(root, padx=20, pady=10)
    buttons_frame.pack(fill=tk.X)

    def run_full_resize():
        scale = validate_scale_factor(scale_entry.get(), status_var) or 2
        print(
            ">> Equivalent CLI:",
            format_resize_cli_command(input_dir_var.get(), output_dir_var.get(), scale),
        )
        start_batch_processing(
            input_dir_var.get(), output_dir_var.get(), scale, False, status_var, root
        )

    # Process button for full resize
    Button(
        buttons_frame,
        text="Full Resize",
        command=run_full_resize,
        font=("Arial", 11, "bold"),
        width=20,
        height=2,
    ).pack(pady=5)

    # Process button for crop and resize
    Button(
        buttons_frame,
        text="Crop and Resize",
        command=lambda: crop_and_resize_single(
            input_dir_var.get(),
            output_dir_var.get(),
            validate_scale_factor(scale_entry.get(), status_var) or 1,
            status_var,
            root,
        ),
        font=("Arial", 11, "bold"),
        width=20,
        height=2,
    ).pack(pady=5)

    # Select one reference ROI and optionally apply it to every input video.
    Button(
        buttons_frame,
        text="Batch Crop (same ROI)",
        command=lambda: crop_and_resize_single(
            input_dir_var.get(),
            output_dir_var.get(),
            validate_scale_factor(scale_entry.get(), status_var) or 1,
            status_var,
            root,
            ask_batch=True,
        ),
        font=("Arial", 11, "bold"),
        width=25,
        height=2,
    ).pack(pady=5)

    # Re-apply a previously saved crop metadata JSON to the input directory.
    Button(
        buttons_frame,
        text="Load Crop JSON",
        command=lambda: load_crop_json_and_apply(
            input_dir_var,
            output_dir_var,
            scale_entry,
            status_var,
            root,
        ),
        font=("Arial", 11, "bold"),
        width=25,
        height=2,
    ).pack(pady=5)

    # Revert MediaPipe, YOLO or vailá coordinates button
    Button(
        buttons_frame,
        text="Revert Coordinates to Original Video (MediaPipe, YOLO or vailá)",
        command=lambda: revert_coordinates_gui(root, status_var),
        font=("Arial", 11),
        width=50,
        height=3,
    ).pack(pady=5)

    def load_crop_json_and_apply(input_dir_var, output_dir_var, scale_entry, status_var, root):
        """Load a saved crop metadata JSON and batch-apply it to input videos."""
        json_path = filedialog.askopenfilename(
            title="Select Crop Metadata JSON",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if not json_path:
            return

        try:
            loaded = load_crop_metadata(json_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            messagebox.showerror("Error", f"Could not load crop metadata:\n{exc}", parent=root)
            return

        roi = loaded["roi"]
        scale_factor = loaded["scale_factor"]
        x, y, width, height = roi
        scale_entry.delete(0, tk.END)
        scale_entry.insert(0, str(scale_factor))

        input_dir = input_dir_var.get()
        if input_dir == "No directory selected" or not os.path.isdir(input_dir):
            input_dir = str(Path(json_path).parent)
            input_dir_var.set(input_dir)

        output_dir = output_dir_var.get()
        if output_dir == "No directory selected" or not os.path.isdir(output_dir):
            messagebox.showerror("Error", "Please select a valid output directory", parent=root)
            return

        confirm = messagebox.askyesno(
            "Apply crop JSON?",
            (
                f"Loaded: {os.path.basename(json_path)}\n"
                f"ROI: x={x}, y={y}, width={width}, height={height}\n"
                f"Scale: {scale_factor}x\n\n"
                f"Apply to every video in:\n{input_dir}?"
            ),
            parent=root,
        )
        if not confirm:
            status_var.set("Load Crop JSON canceled")
            return

        print(
            ">> Equivalent CLI:",
            format_resize_cli_command(
                input_dir,
                output_dir,
                scale_factor,
                roi=roi,
                metadata=json_path,
            ),
        )
        status_var.set(f"Applying crop JSON ROI ({x},{y},{width},{height}) at {scale_factor}x...")
        start_batch_processing(
            input_dir,
            output_dir,
            scale_factor,
            False,
            status_var,
            root,
            roi=roi,
        )

    def select_input_dir(var):
        directory = filedialog.askdirectory(title="Select Directory with Videos")
        if directory:
            var.set(directory)

    def select_output_dir(var):
        directory = ask_output_directory(input_dir_var.get(), title="Select Output Directory")
        if directory:
            var.set(directory)

    def revert_coordinates_gui(root, status_var):
        """GUI for reverting MediaPipe, YOLO or vailá coordinates to original video space"""
        convert_window = tk.Toplevel(root)
        convert_window.title("Revert Coordinates")
        convert_window.geometry("800x800")

        # Add format selection with improved UI
        format_frame = Frame(convert_window, padx=10, pady=5)
        format_frame.pack(fill=tk.X)

        # Create a labeled frame for format selection
        format_label_frame = tk.LabelFrame(
            format_frame, text="File Format Selection", padx=10, pady=10
        )
        format_label_frame.pack(fill=tk.X, padx=5, pady=5)

        format_description = """
        Select the format of your coordinate file by clicking one of the buttons below:
        • MediaPipe Format: for landmarks with _x and _y columns
        • YOLO Format: for ID_n, X_n, Y_n, RGB_n columns
        • vailá Format: for simple x, y columns
        """
        Label(format_label_frame, text=format_description, justify=tk.LEFT).pack(
            anchor=tk.W, pady=5
        )

        # Variável para armazenar o formato escolhido
        selected_format_type = [
            "mediapipe"
        ]  # Use lista para que possa ser modificada de dentro das funções

        # Um frame para os botões específicos de formato
        format_buttons_frame = Frame(format_label_frame, padx=10, pady=5)
        format_buttons_frame.pack(fill=tk.X)

        # Botões específicos para cada formato
        Button(
            format_buttons_frame,
            text="MediaPipe Format",
            command=lambda: set_format_and_highlight(0, "mediapipe"),
            width=20,
        ).pack(side=tk.LEFT, padx=5)

        Button(
            format_buttons_frame,
            text="YOLO Format",
            command=lambda: set_format_and_highlight(1, "yolo"),
            width=20,
        ).pack(side=tk.LEFT, padx=5)

        Button(
            format_buttons_frame,
            text="vailá Format",
            command=lambda: set_format_and_highlight(2, "vaila"),
            width=20,
        ).pack(side=tk.LEFT, padx=5)

        def set_format_and_highlight(format_num, format_type):
            """Definir o formato e destacar o botão selecionado"""
            selected_format_type[0] = format_type
            update_progress(f"Format selected: {format_type}")

            # Reset all buttons to system default (no custom colors)
            buttons = format_buttons_frame.winfo_children()
            for _i, btn in enumerate(buttons):
                btn["bg"] = ""  # Empty string resets to system default
                btn["fg"] = ""  # Empty string resets to system default

        # Progress text
        progress_frame = Frame(convert_window, padx=10, pady=10)
        progress_frame.pack(fill=tk.BOTH, expand=True)

        progress_text = tk.Text(progress_frame, height=15, width=70)
        progress_text.pack(fill=tk.BOTH, expand=True)

        # Function to update progress text
        def update_progress(message):
            progress_text.insert(tk.END, message + "\n")
            progress_text.see(tk.END)
            convert_window.update()

        # Variables for file paths
        metadata_path_var = StringVar(value="No file selected")
        pixel_csv_path_var = StringVar(value="No file selected")
        output_path_var = StringVar(value="No file selected")

        # Create frame for file selection
        file_frame = Frame(convert_window, padx=10, pady=10)
        file_frame.pack(fill=tk.X)

        # Metadata JSON file selection
        Label(file_frame, text="1. Select Metadata JSON:").grid(row=0, column=0, sticky=tk.W)
        Label(file_frame, textvariable=metadata_path_var, width=40).grid(row=0, column=1, padx=5)
        Button(
            file_frame,
            text="Browse",
            command=lambda: select_metadata_file(metadata_path_var),
        ).grid(row=0, column=2, padx=5)

        # Input CSV file selection (renamed from MediaPipe-specific label)
        Label(file_frame, text="2. Select Coordinates CSV File:").grid(row=1, column=0, sticky=tk.W)
        Label(file_frame, textvariable=pixel_csv_path_var, width=40).grid(row=1, column=1, padx=5)
        Button(
            file_frame,
            text="Browse",
            command=lambda: select_pixel_csv_file(pixel_csv_path_var),
        ).grid(row=1, column=2, padx=5)

        # Output CSV file selection
        Label(file_frame, text="3. Output Reverted CSV:").grid(row=2, column=0, sticky=tk.W)
        Label(file_frame, textvariable=output_path_var, width=40).grid(row=2, column=1, padx=5)
        Button(
            file_frame,
            text="Browse",
            command=lambda: select_output_csv_file(output_path_var),
        ).grid(row=2, column=2, padx=5)

        # Revert button
        Button(
            convert_window,
            text="Revert Coordinates",
            command=lambda: start_conversion_with_explicit_type(
                metadata_path_var.get(),
                pixel_csv_path_var.get(),
                output_path_var.get(),
                update_progress,
                status_var,
                convert_window,
            ),
            font=("Arial", 11, "bold"),
            width=20,
            height=3,
        ).pack(pady=10)

        def select_metadata_file(var):
            file_path = filedialog.askopenfilename(
                title="Select Metadata JSON File",
                filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            )
            if file_path:
                var.set(file_path)
                update_progress(f"Selected metadata file: {os.path.basename(file_path)}")

        def select_pixel_csv_file(var):
            file_path = filedialog.askopenfilename(
                title="Select MediaPipe Pixel CSV File",
                filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            )
            if file_path:
                var.set(file_path)
                update_progress(f"Selected MediaPipe CSV file: {os.path.basename(file_path)}")

        def select_output_csv_file(var):
            file_path = filedialog.asksaveasfilename(
                title="Save Converted Coordinates CSV",
                defaultextension=".csv",
                filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            )
            if file_path:
                var.set(file_path)
                update_progress(f"Output will be saved to: {os.path.basename(file_path)}")

        def start_conversion_with_explicit_type(
            metadata_path,
            pixel_csv_path,
            output_path,
            progress_callback,
            status_var,
            convert_window,
        ):
            """Start the coordinate conversion process with selected format type"""
            if metadata_path == "No file selected":
                messagebox.showerror("Error", "Please select a metadata JSON file")
                return

            if pixel_csv_path == "No file selected":
                messagebox.showerror("Error", "Please select a coordinates CSV file")
                return

            if output_path == "No file selected":
                messagebox.showerror("Error", "Please specify an output CSV file")
                return

            format_type = selected_format_type[0]
            progress_callback(f"Using format: {format_type}")

            def conversion_thread():
                try:
                    progress_callback("=" * 50)
                    progress_callback(f"Starting coordinate conversion with format: {format_type}")
                    status_var.set(f"Converting coordinates using {format_type} format...")

                    # Run the conversion with the selected format type
                    result = convert_mediapipe_coordinates(
                        pixel_csv_path,
                        metadata_path,
                        output_path,
                        format_type,
                        progress_callback,
                    )

                    if result:
                        progress_callback("\nConversion completed successfully!")
                        progress_callback(
                            f"Original coordinates saved to: {os.path.basename(output_path)}"
                        )
                        status_var.set("Coordinate conversion completed")

                        # Show success message
                        convert_window.after(
                            0,
                            lambda: messagebox.showinfo(
                                "Success",
                                f"Coordinates successfully converted with {format_type} format and saved to:\n{output_path}",
                            ),
                        )
                    else:
                        progress_callback("\nConversion failed. See error messages above.")
                        status_var.set("Coordinate conversion failed")

                except Exception as e:
                    error_msg = f"Error during conversion: {str(e)}"
                    progress_callback(error_msg)
                    status_var.set("Error during conversion")

            # Start the conversion in a separate thread
            thread = threading.Thread(target=conversion_thread)
            thread.daemon = True
            thread.start()

    def crop_and_resize_single(
        input_dir, output_dir, scale_factor, status_var, root, *, ask_batch=False
    ):
        """Handle crop and resize operation for a single video"""
        if input_dir == "No directory selected" or not os.path.exists(input_dir):
            messagebox.showerror("Error", "Please select a valid input directory")
            return

        if output_dir == "No directory selected" or not os.path.exists(output_dir):
            messagebox.showerror("Error", "Please select a valid output directory")
            return

        # Get video file from user
        video_file = filedialog.askopenfilename(
            title="Select Video to Crop and Resize",
            initialdir=input_dir,
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv"),
                ("All files", "*.*"),
            ],
        )

        if not video_file:
            return

        # Let user select ROI
        status_var.set("Please select a region of interest (ROI) in the video...")

        roi_selector = ROISelector(video_path=video_file)
        roi = roi_selector.select_roi()

        if roi is None:
            status_var.set("ROI selection canceled")
            return

        apply_to_all = ask_batch or messagebox.askyesno(
            "Apply ROI to all videos?",
            "Use this same ROI and scale factor for every video in the input directory?\n\n"
            "Choose No to process only the selected video.",
            parent=root,
        )
        print(
            ">> Equivalent CLI:",
            format_resize_cli_command(input_dir, output_dir, scale_factor, roi),
        )
        if apply_to_all:
            start_batch_processing(
                input_dir,
                output_dir,
                scale_factor,
                False,
                status_var,
                root,
                roi=roi,
            )
            return

        # Create timestamp directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        batch_output_dir = os.path.join(output_dir, f"cropped_resized_{timestamp}")
        os.makedirs(batch_output_dir, exist_ok=True)

        # Setup output file path
        input_filename = os.path.basename(video_file)
        name, ext = os.path.splitext(input_filename)
        x, y, w, h = roi
        output_filename = f"{name}_crop_{x}_{y}_{w}_{h}_{scale_factor}x{ext}"
        output_path = os.path.join(batch_output_dir, output_filename)

        # Progress window. Worker threads must only process video; Tk widgets and
        # Tk variables are owned by the main thread. Calling Text.insert/update
        # from the worker was the source of intermittent Linux/X11 SIGSEGV (139).
        progress_window = tk.Toplevel(root)
        progress_window.title("Processing Video")
        progress_window.geometry("600x300")

        progress_text = tk.Text(progress_window, height=15, width=70)
        progress_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        progress_queue = queue.Queue()

        def update_progress(message):
            progress_queue.put(("progress", str(message)))

        def drain_progress_queue():
            try:
                while True:
                    kind, message = progress_queue.get_nowait()
                    if kind == "progress":
                        progress_text.insert(tk.END, message + "\n")
                        progress_text.see(tk.END)
                    elif kind == "status":
                        status_var.set(message)
                    elif kind == "close":
                        add_close_button()
            except queue.Empty:
                pass
            if progress_window.winfo_exists():
                root.after(50, drain_progress_queue)

        def set_status(message):
            progress_queue.put(("status", str(message)))

        def add_close_button():
            if progress_window.winfo_exists():
                Button(progress_window, text="Close", command=progress_window.destroy).pack(pady=10)

        def request_close():
            progress_queue.put(("close", ""))

        drain_progress_queue()

        # Start processing in a thread
        def process_thread():
            try:
                update_progress(f"Processing video: {input_filename}")
                update_progress(f"ROI: x={x}, y={y}, width={w}, height={h}")
                update_progress(f"Scale: {scale_factor}x")

                set_status("Processing video with ROI...")

                # Process the video
                metadata = resize_with_opencv(
                    video_file, output_path, scale_factor, roi, update_progress
                )

                if metadata:
                    update_progress(f"Success! Output saved to: {output_path}")
                    metadata_file = os.path.splitext(output_path)[0] + "_metadata.json"
                    update_progress(f"Metadata saved to: {os.path.basename(metadata_file)}")

                    update_progress("\nTo convert MediaPipe coordinates back to original video:")
                    update_progress("Click 'Convert MediaPipe Coordinates' button after processing")

                    set_status("Crop and resize completed successfully")
                else:
                    update_progress("Failed to process video")
                    set_status("Failed to process video")

                request_close()

            except Exception as e:
                error_msg = f"Error: {str(e)}"
                update_progress(error_msg)
                set_status(error_msg)
                request_close()

        # Start thread
        thread = threading.Thread(target=process_thread)
        thread.daemon = True
        thread.start()

    def start_batch_processing(
        input_dir, output_dir, scale_factor, use_roi, status_var, root, *, roi=None
    ):
        """Start batch processing videos"""
        if input_dir == "No directory selected" or not os.path.exists(input_dir):
            messagebox.showerror("Error", "Please select a valid input directory")
            return

        if output_dir == "No directory selected" or not os.path.exists(output_dir):
            messagebox.showerror("Error", "Please select a valid output directory")
            return

        # Create progress window
        progress_window = tk.Toplevel(root)
        progress_window.title("Processing Videos")
        progress_window.geometry("600x400")

        progress_text = tk.Text(progress_window, height=20, width=70)
        progress_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        progress_queue = queue.Queue()

        def update_progress(message):
            progress_queue.put(("progress", str(message)))

        def drain_progress_queue():
            try:
                while True:
                    kind, message = progress_queue.get_nowait()
                    if kind == "progress":
                        progress_text.insert(tk.END, message + "\n")
                        progress_text.see(tk.END)
                    elif kind == "status":
                        status_var.set(message)
                    elif kind == "close":
                        add_close_button()
            except queue.Empty:
                pass
            if progress_window.winfo_exists():
                root.after(50, drain_progress_queue)

        def set_status(message):
            progress_queue.put(("status", str(message)))

        def add_close_button():
            if progress_window.winfo_exists():
                Button(progress_window, text="Close", command=progress_window.destroy).pack(pady=10)

        def request_close():
            progress_queue.put(("close", ""))

        drain_progress_queue()

        # Start processing in a new thread
        def process_thread():
            try:
                # Create timestamp directory
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_prefix = "cropped_resized" if roi else "resized_videos"
                batch_output_dir = os.path.join(output_dir, f"{output_prefix}_{timestamp}")
                os.makedirs(batch_output_dir, exist_ok=True)

                video_files = [str(path) for path in iter_video_files(input_dir)]

                if not video_files:
                    update_progress("No video files found in the selected directory.")
                    return

                update_progress(
                    f"Found {len(video_files)} videos to process with {scale_factor}x scaling"
                )
                set_status(f"Processing {len(video_files)} videos...")

                # Process each video
                for i, video_file in enumerate(video_files, 1):
                    try:
                        input_filename = os.path.basename(video_file)
                        name, ext = os.path.splitext(input_filename)
                        if roi:
                            rx, ry, rw, rh = roi
                            output_filename = (
                                f"{name}_crop_{rx}_{ry}_{rw}_{rh}_{scale_factor}x{ext}"
                            )
                        else:
                            output_filename = f"{name}_{scale_factor}x{ext}"
                        output_path = os.path.join(batch_output_dir, output_filename)

                        update_progress(f"\n[{i}/{len(video_files)}] Processing: {input_filename}")

                        # Process with OpenCV (no ROI for batch mode)
                        metadata = resize_with_opencv(
                            video_file,
                            output_path,
                            scale_factor,
                            roi,
                            lambda msg: update_progress(f"  {msg}"),
                        )

                        if metadata:
                            update_progress(f"  Completed: {output_filename}")
                            metadata_file = os.path.splitext(output_path)[0] + "_metadata.json"
                            update_progress(
                                f"  Metadata saved to: {os.path.basename(metadata_file)}"
                            )
                        else:
                            update_progress(f"  Failed to process: {input_filename}")

                    except Exception as e:
                        update_progress(f"  Error processing {video_file}: {str(e)}")

                update_progress("\nBatch processing complete!")
                set_status("Processing complete!")

                request_close()

            except Exception as e:
                update_progress(f"Error in batch processing: {str(e)}")
                set_status(f"Error: {str(e)}")
                request_close()

        # Start processing thread
        thread = threading.Thread(target=process_thread)
        thread.daemon = True
        thread.start()

    if owns_root:
        root.mainloop()


def run_resize_video(parent=None):
    """Main function to run the video resizer application"""
    print(f"Running script: {os.path.basename(__file__)}")
    print(f"Script directory: {os.path.dirname(os.path.abspath(__file__))}")

    # Start batch processing
    batch_resize_videos(parent=parent)


def main(argv=None):
    """Command-line entry point; omit ``--input`` to open the GUI."""
    parser = argparse.ArgumentParser(
        description="Resize or crop one video, or batch process a directory of videos."
    )
    parser.add_argument("-i", "--input", help="video file or directory containing videos")
    parser.add_argument("-o", "--output", help="output directory")
    parser.add_argument(
        "--scale",
        type=int,
        default=None,
        help="integer scale factor (default: 1, or scale_factor from --metadata)",
    )
    parser.add_argument(
        "--roi",
        nargs=4,
        type=int,
        metavar=("X", "Y", "WIDTH", "HEIGHT"),
        help="crop rectangle in source pixels; applies to every input video",
    )
    parser.add_argument(
        "--metadata",
        help="crop/resize metadata JSON (modelo.json or *_metadata.json); sets ROI and default scale",
    )
    parser.add_argument(
        "--recursive", action="store_true", help="search input subdirectories recursively"
    )
    args = parser.parse_args(argv)
    if args.metadata and args.roi is not None:
        parser.error("use either --metadata or --roi, not both")
    if args.input:
        if not args.output:
            parser.error("--output is required when --input is used")
        scale_factor = args.scale if args.scale is not None else (None if args.metadata else 1)
        return run_resize_cli(
            args.input,
            args.output,
            scale_factor=scale_factor,
            roi=args.roi,
            recursive=args.recursive,
            metadata=args.metadata,
        )
    if args.output or args.roi or args.recursive or args.metadata or args.scale is not None:
        parser.error("--input is required for command-line processing")
    run_resize_video()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
