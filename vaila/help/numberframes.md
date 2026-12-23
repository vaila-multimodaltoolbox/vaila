# numberframes.py

## Module Information

- **Category:** Tools
- **File:** `vaila/numberframes.py`
- **Version:** 0.4.19
- **Updated:** 23 December 2026
- **Author:** Paulo R. P. Santiago
- **Email:** paulosantiago@usp.br
- **GitHub:** https://github.com/vaila-multimodaltoolbox/vaila
- **GUI Interface:** Yes (*vailá* Frame C → Video and Image → **Metadata info**)
- **License:** GNU Lesser General Public License v3.0

## Description

Video metadata (frames, display/average/capture FPS, duration, resolution, codec) in a sortable table, plus container FPS retagging (Adjust real FPS). **Metadata info** has two tools:

1. **Extract metadata**: frame count, display / average / capture FPS, duration, resolution, rotation, codec and container for every video in a folder. The results open in a sortable table and are saved to a timestamped folder.
2. **Adjust real FPS**: retags the container frame rate (stream-copy remux, re-encode fallback) when videos were written with a stamped FPS different from the capture rate (common after joining clips). Cut Video and Make Sync file both read the **container** FPS, so fix the files here first.

## Extract metadata

### GUI

1. Frame C → Video and Image → **Metadata info** → **Extract metadata**
2. Select the folder with the videos (`.mp4 .avi .mov .mkv .m4v .webm`)
3. The **Video metadata** window fills in while videos are probed in the background, so the main *vailá* window stays responsive.

The window shows:

| Column | Meaning |
| --- | --- |
| Frames | Frame count; `~430` means estimated from duration × FPS |
| Display FPS | `r_frame_rate`, e.g. `59.94 (60000/1001)` |
| Avg FPS | `avg_frame_rate` (total frames / duration) |
| Capture FPS | Android `com.android.capture.fps` (slow motion), `-` when absent |
| Duration | `HH:MM:SS.mmm` |
| Resolution / Rot | Rotation-aware size and display rotation |
| Codec / VFR | Video codec; `yes` when display and average FPS disagree |

- Click a column header to sort (click again to reverse).
- Select a row to see every value at full precision in the **Details** pane.
- Yellow rows need checking (variable frame rate, estimated frame count, or capture FPS different from the container FPS). Red rows could not be read.
- Buttons: **Open output folder**, **Copy summary** (tab-separated, pastes into a spreadsheet), **Adjust real FPS...** (for the selected rows, or all rows when none is selected), **Close** (or `Esc`).

### CLI

```bash
uv run vaila/numberframes.py --dir /path/to/videos --cli
uv run vaila/numberframes.py video1.mp4 video2.mov --cli
uv run vaila/numberframes.py --dir /path/to/videos     # opens the results window
```

The terminal prints the equivalent CLI, a colour table, and one line per warning.

### Output

`processed_metadata_YYYYMMDD_HHMMSS/` inside the video folder:

- `video_metadata_basic.txt`: aligned summary table plus a full block per video
- `video_metadata.csv`: one row per video (full-precision numbers, `frame_count_source`, `warnings`, `error`)
- `video_metadata_full.json`: every field plus the raw ffprobe JSON (`_raw_json`)

Each video also gets a **Camera / Lens** line (`camera` in the JSON): GoPro model, lens mode and HyperSmooth, read from the original file by `camera_metadata.py`. Re-encoded files only keep the brand. Serial numbers are not read.

### How values are obtained

- **ffprobe** (the same binary *vailá* uses for ffmpeg, `VAILA_FFPROBE_PATH` override) is the primary source. OpenCV is only used when ffprobe cannot read the file.
- **Frame count source** (`frame_count_source`):
  - `container`: `nb_frames` stored in the file (MP4/MOV)
  - `packets`: counted with `ffprobe -count_packets` when the container has no `nb_frames` (MKV/WebM)
  - `opencv`: OpenCV frame count
  - `estimated`: duration × FPS (shown as `~N`)
- **FPS** is never invented: when the file has no rate, it is reported as `N/A`.
- **Recommended Hz** = capture FPS when present, else average FPS, else display FPS.

## Adjust real FPS

### When to use

Joined or re-muxed clips often keep a **wrong stamped FPS** while every frame is still at the capture rate. Fix the file here so Cut Video and Make Sync file use the capture rate automatically.

### GUI

1. Frame C → Video and Image → **Metadata info** → **Adjust real FPS** (or the button in the metadata window)
2. Enter the real FPS once for the batch (`29.97` or `30000/1001`); invalid values ask again
3. Select the directory of videos
4. A progress dialog runs the batch in the background and reports successes and failures at the end

### CLI

```bash
uv run vaila/numberframes.py --set-fps 29.97 --dir /path/to/videos --cli
uv run vaila/numberframes.py --set-fps 30000/1001 video1.mp4 video2.mp4 --cli
```

### Output

- `processed_fpsfix_YYYYMMDD_HHMMSS/` next to the sources
- Remuxed videos (same file names)
- `fpsfix_summary.csv`: old/new FPS, frames, method (`copy` or `reencode`), errors

Semantics: **keeps every frame**; it does not drop or duplicate frames. Reported duration becomes `nb_frames / real_fps`.

## Main Functions

- `get_precise_video_metadata(path)`: one ffprobe JSON call → fps (or None), frames, size, codec, rotation
- `get_video_info(path)`: summary dict (`frame_count`, `frame_count_source`, `display_fps`, `avg_fps`, `capture_fps`, `recommended_sampling_hz`, `is_vfr`, ...); never raises
- `extract_videos_metadata(paths, base_dir)`: parallel probe + output files
- `count_frames_in_videos(directory_path, video_files, show_gui)`: GUI/CLI entry point
- `format_fps`, `format_duration`, `info_warnings`: shared formatting
- `adjust_video_fps(src, real_fps, out_path)` / `adjust_videos_fps(...)`: Adjust real FPS

```python
from vaila.numberframes import get_video_info

info = get_video_info("video.mp4")
print(info["frame_count"], info["frame_count_source"], info["avg_fps"], info["capture_fps"])
```

## Requirements

- ffmpeg / ffprobe (bundled or on PATH)
- Tkinter (GUI), rich (terminal output)

## Troubleshooting

- **Frame count shows `~`**: the container has no frame index and packet counting failed; the value is duration × FPS.
- **VFR = yes**: phone footage with variable frame rate. Use the average FPS for timing, or convert to constant frame rate before frame-based analysis.
- **Capture FPS differs from container FPS**: slow-motion clip; use **Adjust real FPS** if your analysis needs real time per frame.

## Related Tools

- **cutvideo.py**: cut videos by frame
- **syncvid.py**: synchronize multiple videos
- **resize_video.py**: resize videos while preserving metadata

---

**Last Updated:** 23 December 2026
**Part of *vailá* - Multimodal Toolbox** · [GitHub Repository](https://github.com/vaila-multimodaltoolbox/vaila)
