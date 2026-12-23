# lens_distortion

## Module Information

- **Category:** Tools
- **File:** `vaila/lens_distortion.py`
- **Version:** 0.4.19
- **Updated:** 2026-12-23
- **GUI Interface:** Yes

## What it does

_vailá_ estimates the lens distortion from lines that are straight in the real world, then removes it from videos or from pixel coordinates. No chessboard is needed. Window: **Frame C > Distort > Interactive Distortion Correction**.

## Camera presets (GoPro HERO9, HERO10, HERO11 Black)

Measured fisheye profiles in `vaila/models/camlens` (Wide, Linear, Narrow where available, SuperView). **Use a preset when you know the camera and lens mode**; lines are then only a check and a fine adjustment.

- In the window: an original GoPro file preselects the preset; press **Use preset**. The sliders become **zoom** and **focal scale**, and **FIT** adjusts only the focal scale (and the centre with 4 or more lines).
- Re-encoded or edited videos lose the camera metadata: choose the preset in the list.
- HyperSmooth and digital zoom crop the image: check one straight line and use **FIT**.

```bash
python vaila/lens_distortion.py presets
python vaila/lens_distortion.py detect -i GX010497.MP4
python vaila/lens_distortion.py video -i video.mp4 --preset gopro_hero10_superview
python vaila/lens_distortion.py csv -i points.csv --preset auto --video GX010497.MP4
python vaila/lens_distortion.py fit -i video.mp4 --preset gopro_hero10_superview --lines lines.json -o lens.toml
```

With a preset the focal length is measured (by the profile authors), so `_intrinsics.toml` of the corrected video is a usable estimate for `sam3dinov3 --intrinsics-toml`.

## Field of view and zoom

The corrected frame is a pinhole image, so a wide lens loses the corners. `--zoom` below 1 keeps more of the scene (black borders appear); above 1 crops more. **Use the same value for video and CSV**: the video command writes `<video>_lens_used.toml`; pass that file to `csv -p`. In a batch, a file that fails is listed at the end and the others are still processed.

## Steps in the window (without a preset)

1. **Open video/image**. Optional: **Median background** removes moving people (static camera only).
2. Click 5 or more points along one line that is straight in reality (on the original or the corrected view), then press Enter, right click or **Finish line**. The dashed line is the straight reference. **Reset** returns to the state right after opening the video. Repeat for several lines, **long and near the image borders**, in different directions.
3. **FIT**. Each line shows its error before and after. A line that stays high is curved in reality, or was clicked wrong: delete it and fit again.
4. Check **Show corrected**. Move **k1**/**k2** to fine tune.
5. **Save lens**, then **Correct video**, **Correct folder** or **Correct CSV**.

**Auto-detect lines** proposes long edges (green = used, grey = ignored; Ctrl+click to switch). It is a guess: painted arcs can be taken for bent lines, and on some videos it under-corrects. Check it against one long line that you know is straight.

## CLI

```bash
python vaila/lens_distortion.py                          # window
python vaila/lens_distortion.py fit -i video.mp4 --lines lens_lines.json -o lens.toml
python vaila/lens_distortion.py fit -i video.mp4 --auto -o lens.toml
python vaila/lens_distortion.py video -i video_or_folder -p lens.toml -o out/
python vaila/lens_distortion.py csv -i file_or_folder -p lens.toml --video video.mp4
```

`fit` also writes `<name>_lines.json` and `<name>_preview.jpg` (lines used, corrected frame). Options: `--model k1|k1k2`, `--focal`, `--center`.

## Limits

- Without a preset, the focal length cannot be measured from lines; it is assumed (half the image width). **Do not use such a file as a camera calibration for 3D** (for example `sam3dinov3 --intrinsics-toml`). For that use Chessboard Calib.
- A radial fit from lines cannot describe in-camera processing such as "SuperView": use the preset. If no lens makes all true lines straight, calibrate with a chessboard in the same camera mode.

## Click floor points after correcting

Pixels and video must be in the same space. Either correct the video, run the tracking on the corrected video and click the floor points on it; or click and track on the original video and correct **all** the CSV files with the same lens.

## Outputs

- `<video>_undistorted.mp4`: same frame count, frame rate and audio.
- `<video>_undistorted_intrinsics.toml`: camera of the corrected video (no distortion).
- `<file>_undistorted.csv`: every `<name>_x` / `<name>_y` pair corrected; other columns unchanged; `0,0` and empty points left as they are.
