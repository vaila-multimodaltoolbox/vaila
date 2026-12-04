# cmj_video

## Module information

| Field | Value |
|-------|--------|
| **Category** | Analysis / Vertical jump |
| **File** | `vaila/cmj_video.py` (+ `cmj_calibration.py`, `cmj_ai.py`; engine `vaila/vaila_and_jump.py`) |
| **Version** | 0.4.19 |
| **Updated** | 02 December 2026 |
| **Author** | Paulo Santiago |
| **GUI** | Yes — Frame B → **Vertical Jump** → option 5 *Video + vertical reference* |
| **CLI** | Yes — `python -m vaila.cmj_video {calibrate, run, compare}` and `python -m vaila.cmj_calibration` |
| **Runtime** | Depends on the method you choose: about 30 s per video (MediaPipe, CPU) to about 8 min (Sapiens2, GPU) |

## What it does

This module measures the height of a countermovement jump (CMJ) from the video of a fixed camera, with the scale given by a vertical reference (a striped pole).

The metric scale comes from a **vertical reference**: a striped range pole held upright at the jump spot, filmed once with the same fixed camera.

Why a pole instead of the shank length: the old scale (a shank length typed by the user, 0.40 m by default) is a
guess about one body segment. A pole of known length is measured by the camera in the same image, at the same place,
so the metres-per-pixel factor does not depend on who the athlete is.

You get, for every jump video of a folder:

- the **jump height**: rise of the centre of mass (CoM) from the take-off instant to the apex, scaled by the pole;
- a **check** of that height, never used to change it: the height from the flight time, `g·T²/8`, and its difference in cm;
- a **gravity QC**: the measured *g* of the CoM parabola in flight against the fixed 9.81 m/s²;
- the usual individual report of the jump engine (phases, power, plots, HTML), a team report and one summary table.

The **pose method is yours to choose**. The tool does not recommend one; the methods differ in speed, hardware and in
what they measure (see [Pose methods](#pose-methods)).

## Workflow

1. **Calibration video.** Film a striped pole held vertically at the spot where the athletes will jump, with the same
   fixed camera.
2. **Calibrate** (once per camera set-up). A window opens with the frame slider, mouse-wheel zoom and right-button pan.
   - Click **P1** = the pole tip on the floor, then one or more marks up the pole.
   - With **2 marks** you type the real distance between them, in metres.
   - With **3 or more marks** you type the height of each mark above P1; a robust line fit is used and the
     **residual in mm** is shown.
   - The result is saved as `vaila_cmj_calibration.toml`: metres per pixel, floor row, jump spot, pole angle and the
     crop of the calibration video inside the full frame.
3. **Crop.** Every jump video of the same camera must be in the geometry of the calibration video, so the pole pixels and
   the athlete pixels share one coordinate system (bystanders outside the crop are ignored). Two ways:
   - **Recommended:** crop the jump videos yourself with the *vailá* Resize/Crop tool (`vaila/resize_video.py`), using the
     **same ROI** as the calibration video. A video that already has the size of the calibration video is accepted as it
     is (`identity`, no copy).
   - Or leave the full-frame videos in the folder and let `cmj_video` crop them. The pipeline's own crop reproduces
     `resize_video` exactly: OpenCV `frame[y:y+h, x:x+w]`, then `cv2.resize` with `INTER_LINEAR`, every frame kept, encoded
     with libx264 at crf 10. (An earlier version used the `ffmpeg` crop filter, which rounds x/y to even numbers for
     yuv420 and so was 1–2 px off for odd x/y. The jump height is not affected, but the floor row and the jump spot come
     from the calibration, so the crop must be identical.)
4. **Choose the pose method** (see below) and, optionally, where take-off and landing come from (foot keypoints or the SAM 3
   silhouette).
5. **Run.** Mass, frame rate and stature are read from an athletes sheet (see [Athlete data](#athlete-data)).
6. **Read the results** in `processed_cmj_video_<timestamp>/`.

In the GUI: *Vertical Jump* → choose the folder with the jump videos → option 5 → calibration → options → run.

## Pose methods

You choose one with `--backend` (or in the GUI options window). If you give none, `mediapipe` runs; this is only a
default so the command works, not a recommendation.

| `--backend` | What it is | Hardware | Time per video | Notes |
|-------------|------------|----------|----------------|-------|
| `mediapipe` | MediaPipe pose, **one independent detection per frame** (IMAGE mode, heavy model) | CPU | about 30 s | Own process. Not the video mode: see [Validation](#validation). |
| `yolo26depth` | YOLO26 pose + YOLO26 depth | GPU | about 20 s | The feet fall back to the ankles: **do not use its feet for take-off/landing events** (use `--contacts sam3`, or another method). |
| `sam3d` | SAM 3 tracking + SAM 3D Body; the CoM comes from the 3D body model (De Leva) projected to the image | GPU | about 4 min | Body-model CoM instead of the 2D segment model. |
| `sapiens2` | SAM 3 tracking + Sapiens2, 308 keypoints mapped to the 33 MediaPipe names | GPU, `uv sync --extra sapiens`, then `bash bin/setup_sapiens2.sh` | about 8 min | |
| `yolo3d_mono` | **Monocular 3D** (`vaila/yolo_depth3d.py`, YOLO26 depth), metric units, **no pole** | GPU | not timed here | Labelled "estimate". Needs a real focal length, see below. |

### Monocular 3D needs a real focal length

The monocular method gets its scale from the depth network and the camera focal length, not from the pole. Give the focal
length in one of three ways:

- `--focal-px F`: focal length in pixels of the **full** video;
- `--intrinsics-toml FILE`: an intrinsics TOML from [Chessboard Calib](chessboard_calib.md);
- `--focal-from-pole`: the focal length derived from the pole (hip depth / pole metres per pixel). Then the result is **not
  independent** of the pole.

`--full-size WxH` (for example `1920x1080`) is the size of the **uncropped** video. It places the camera principal point
inside the crop when the jump videos are already cropped. If you omit it, the size comes from the calibration crop, then
from the athletes sheet (`video_largura_px` / `video_altura_px`), then the ROI centre is used. `cmj_ai` writes a pinhole
intrinsics TOML for `yolo_depth3d` from these values.

**Limitations (read before trusting this method):**

- With a guessed focal length (the image diagonal) the heights were **40–47 % low** on the real dataset; with the
  pole-derived focal length they were within about 8 %.
- The principal point barely matters (about 0.1 mm of height).
- **The YOLO26 depth network is not field-of-view invariant.** On the pre-cropped 638x1072 ROI it estimates about **half**
  the depth it gives on the full 1920x1080 frame (hip about 1.5 m against about 3.0 m). With a real focal length (about
  1314 px) the monocular heights on the cropped video therefore come out about **half** of the true value.
- With `--focal-from-pole` the focal length becomes about 660 px and the result is essentially the pole method plus depth
  noise: it is not an independent estimate.
- For a genuinely independent monocular estimate, use the **full-frame video** plus a **real focal length** (an intrinsics
  TOML from Chessboard Calib). Do not run it on the crop.

## Take-off and landing: `--contacts`

| Value | Source |
|-------|--------|
| `keypoints` | foot keypoints (the toe, `foot_index`, is used) |
| `sam3` | the lowest row of the SAM 3 silhouette of the selected person (needs a GPU; reuses the SAM 3 run of `sam3d`/`sapiens2` when present) |

The CoM height does not depend on this choice; the flight-time **check** does.

- **`yolo26depth` + `keypoints`:** COCO-17 has no toe point, so heel and `foot_index` are the **ankle**, which lifts with
  the heel long before toe-off. Take-off comes 4–7 frames early and heights read higher than with every other method.
  The method is still yours to choose: the run is not refused, the CSV column `foot_events_source` says
  `keypoints (ankle: COCO-17 has no toe point; ...)`, the trial status reads `manual_review` (never `plausible`) with a
  note recommending `--contacts sam3`, the CLI prints a warning at the start and the GUI options window shows a hint.
  The floor depth check then reports `depth_row_source = ankle (biased)` when there is no silhouette.
- **`yolo3d_mono` + `keypoints`:** the metric 3D feet carry the depth noise of the model, so take-off/landing are read on
  the **2D MediaPipe feet** of the pose that feeds the monocular 3D (same engine, same refined foot logic, pole scale for
  its 5 mm floor). `foot_events_source` says `keypoints (2D MediaPipe feet of the monocular input)`. The CoM height still
  comes from the metric 3D pose.

## Command line

```bash
# 1) calibration (GUI), or non-interactive
uv run --no-sync python -m vaila.cmj_video calibrate -i calibration_video.mp4
uv run --no-sync python -m vaila.cmj_calibration -i calibration_video.mp4 \
    --points "320,1010;321,760;322,510;323,260" --heights "0,0.25,0.5,0.75" --frame 20

# 2) analyse every jump video of the folder (the calibration TOML sits next to the videos)
uv run --no-sync python -m vaila.cmj_video run -i /path/to/jumps
uv run --no-sync python -m vaila.cmj_video run -i /path/to/jumps --calib vaila_cmj_calibration.toml \
    -o /path/to/out --backend sapiens2 --contacts sam3 --depth-check report --default-mass 30

# 3) expert diagnostic: tabulate methods side by side (it never picks one for you)
uv run --no-sync python -m vaila.cmj_video compare -i /path/to/jumps \
    --backends mediapipe,yolo26depth,sapiens2 --contacts keypoints,sam3 \
    --scales vertical_reference,vertical_reference+depth

# the same through the jump tool: data type 5
uv run --no-sync python vaila/vaila_and_jump.py -d 5 -i /path/to/jumps -c vaila_cmj_calibration.toml -o out
```

### `cmj_video run`

| Flag | Meaning |
|------|---------|
| `-i, --input` | folder with the jump videos (`.mp4`, `.mov`, `.avi`) |
| `--calib` | calibration TOML (default `<folder>/vaila_cmj_calibration.toml`) |
| `-o, --output` | parent of the `processed_cmj_video_*` folder |
| `--default-mass` | body mass in kg when a sheet has none (the heights do not depend on it, the engine requires it for power) |
| `--backend` | `mediapipe`, `yolo26depth`, `sam3d`, `sapiens2`, `yolo3d_mono` |
| `--contacts` | `keypoints` or `sam3` |
| `--depth-check` | `off`, `report` or `apply` (see [Depth plane check](#depth-plane-check)) |
| `--no-cache` | recompute pose, silhouette and depth results |
| `--pose-cache-dir DIR` | import precomputed poses `<DIR>/<key>/<backend>_mp33.csv` and `<DIR>/<key>/silhouette.csv` (the row count must equal the cropped video frame count) |
| `--focal-px PX`, `--intrinsics-toml TOML`, `--focal-from-pole` | focal length for `yolo3d_mono` (see [Monocular 3D needs a real focal length](#monocular-3d-needs-a-real-focal-length)); also accepted by `compare` |
| `--full-size WxH` | size of the uncropped video, for the principal point of `yolo3d_mono` when the jump videos are already cropped |
| `--mp-config PATH` | a markerless 2D TOML replacing the per-frame MediaPipe configuration; this runs the markerless batch in **video mode** (see [Validation](#validation)) |

Poses are cached per method **and** configuration: a pose made with another configuration is never reused.

### `cmj_video compare` (expert diagnostic)

Same input flags, plus `--backends`, `--contacts` and `--scales` as comma lists and `--full-rendering` (keep every
figure of the engine for each combination; slow). It tabulates, per method, the CoM height, the flight-time height,
their difference, the gravity QC and the runtime in `cmj_backend_comparison.csv/.html` and `cmj_backend_summary.csv`.
It only tabulates: **no method is picked for you**. `--scales shank` is there for comparison only.

### `cmj_calibration` (non-interactive)

| Flag | Meaning |
|------|---------|
| `-i, --input` | calibration video |
| `-o, --output` | output TOML (default next to the video) |
| `--points "x1,y1;x2,y2[;...]"` | marks in video pixels |
| `--distance` | real distance P1→P2 in metres (2 marks) |
| `--heights "0,0.5,1.0"` | height of each mark above P1 (3 or more marks) |
| `--frame` | frame index (default: the middle frame) |
| `--no-floor` | P1 is not the pole tip on the floor |
| `--fps` | override the frame rate stored in the TOML |
| `--show TOML` | print a saved calibration and exit |

## Athlete data

Mass, frame rate and stature are read from the video folder, from the first of these that has the athlete:
`fichas_atletas.csv` / `athletes.csv`, `fichas_atletas.json`, or `<video stem>.json`.

- **Matching, in this order:** (a) the exact video stem; (b) the stem without *vailá* suffixes (`_crop_X_Y_W_H_Sx`, `_roi`);
  (c) the unique sheet key that is a prefix of the stem. If several keys are prefixes, the match is ambiguous: no match and a
  warning. The match is also found by `video_mp4` or `sample_id`.
- The matched key (`athlete_key`) and where the mass came from (`mass_source`: `sheet:exact|stripped|prefix`, `default` or
  `none`) are stored; the sheet key is the athlete name in the reports.
- **Only** these fields are read: `mass_kg` (or `massa_corporal_kg`), `fps` (or `video_fps`), stature, the video size
  (`video_largura_px` / `video_altura_px`, used only for the camera principal point of the monocular method) and the
  calibration video name. No other field of the sheets is read or copied to any output.

Without a mass, pass `--default-mass`.

## Checks (never used to change the result)

- **Flight-time height** `g·T²/8`, from the foot events (keypoints, or the SAM 3 silhouette when you choose `--contacts sam3`).
  The report shows it next to the CoM height with the difference in cm.
- **Gravity QC.** The CoM parabola during flight gives a measured *g*. It is compared with the **fixed** 9.81 m/s².
  This is QC only: *g* is never changed and the scale is never refitted from it.
- Pole calibration residual (mm) and pole angle, in the calibration TOML.

### Depth plane check

`--depth-check report` records the ratio of the floor depths (YOLO26 depth) at the athlete's heel row and at the pole base
row, in the same frame, so the model's absolute scale cancels. It is only written to the report.
`--depth-check apply` is an **explicit opt-in** that multiplies the pole scale (m/px) by that ratio. It is never the default.

## Outputs

`processed_cmj_video_<timestamp>/`:

- `cmj_video_report.html`: one row per athlete (height, flight-time check, difference in cm, gravity QC);
- `cmj_video_results.csv`: the same rows as a table;
- the team report of the folder (same as the *Team Batch* mode);
- one folder per trial with the individual jump report and plots;
- `cmj_video_settings.toml`: every choice of the run;
- a copy of the calibration TOML;
- with `compare`: `cmj_backend_comparison.csv/.html` and `cmj_backend_summary.csv`.

## Validation

Verified on a real dataset (4 children, 119.88 fps, fixed frontal camera, pole 1.697 m):

- With the pole scale, the CoM height and the flight-time height agreed within **1.3 cm** (MediaPipe per frame) and
  about **0.5 cm** (Sapiens2, SAM 3D Body). The measured *g* was **91–101 %** of 9.81 m/s².
- The old shank-length scale (0.40 m) gave a median |*g*<sub>measured</sub>/9.81 − 1| between **0.28 and 0.40**
  (28–40 % off) depending on the method, against **0.02–0.05** with the pole. These trials are flagged by the gravity QC.
- **Take-off and landing events.** The toe keypoints (`foot_index`) and the SAM 3 silhouette agree within ±2 frames.
  Heel and ankle keypoints give flights **70–100 ms too long**.
- **MediaPipe video mode attenuates the flight.** The temporal smoothing of the video mode flattened the flight parabola
  (*g* about 79 % of 9.81). This is why the CMJ uses one independent detection per frame (IMAGE mode).
- **Known limitation of the Markerless 2D tool.** The options `apply_filtering`, `static_image_mode` and the
  `[scientific_robustness]` table are stored by the GUI and the TOML but are **not read** by `process_video`, which always
  runs in video mode. That is why `--mp-config` (markerless batch) does not remove the attenuation.
- **Not yet established:** accuracy against a force platform or a jump mat; other cameras, athletes and heights; the
  monocular 3D method with a real focal length on more than this dataset.

## See also

- [vaila_and_jump](vaila_and_jump.md): the jump engine, modes 1–4, `[jump_context] scale_method` and `[jump_phase] foot_event_refine`.
- [vaila_and_jump_help](vaila_and_jump_help.md): the user guide of the jump tool.
- [yolo_depth3d](yolo_depth3d.md): monocular 3D from video.
- [chessboard_calib](chessboard_calib.md): camera intrinsics for the monocular method.
- [CMJ PODS dictionary](../../docs/cmj_pods.md).

Version: 0.4.19

Updated: 02 December 2026
Author: Paulo Santiago
License: AGPL-3.0
