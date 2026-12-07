# User Guide - Pixel Coordinate Tool (getpixelvideo.py)

## Introduction

The Pixel Coordinate Tool (`getpixelvideo.py`) is a comprehensive video annotation tool that allows you to mark and save pixel coordinates in video frames. Developed by Prof. Dr. Paulo R. P. Santiago, this tool offers advanced features including zoom for precise annotations, dynamic window resizing, frame navigation, multi-format CSV support, and advanced data visualization capabilities.

**Version:** 0.4.19
**Date:** 22 July 2025
**Updated:** 07 December 2026
**Authors:** Prof. Dr. Paulo R. P. Santiago, Rafael L. M. Monteiro  
**Project:** *vailá* - Multimodal Toolbox

## Key Features

### FreeKiki Kiki49 human review

Open a video with `--freekiki` for manual review, or add `--freekiki-workspace WS`
to save sessions under `WS/incoming/` and enable prediction from the active
FreeKiki model. `--freekiki-session SESSION.json` reopens markers and review
states. `--freekiki-predictions DIR` loads `field_kps_raw.csv` from `freekiki
detect` (one output folder, or a whole `processed_freekiki_batch_*` folder: each
video takes its newest matching output); `--freekiki-videos DIR` visits videos in sorted order. `--dir` still
means a still-image sequence (png, jpg, jpeg, bmp, tif, tiff, webp).

The **FreeKiki Kiki49** template has exactly 49 slots (`00` through `48`),
named by `soccerfield_kiki.csv`. Turn on **INSERT** (`Ctrl+I`) to click or drag
points. Predicted points have square outlines; the context panel shows the
selected point's name and textual status. Use `Tab` and `Ctrl+G` to choose a
point, `Ctrl+F` to jump to a zero-based frame such as `17608`, and Page Up/Down
to move among draft frames. F2 **Predict Kiki49**, F3 **Mark Reviewed**, F4
**Save Session**, and F9 **Export Reviewed** are exclusive to this mode. A
correction to a reviewed frame makes it a draft until F3 confirms all 49
visibilities again. Escape saves the session. The export contains only reviewed
frames in `images/`, `labels/`, `reviewed_frames.csv`, and `human_vs_ai.csv`;
it does not create train/val/test splits. See the FreeKiki help page for ingest.

- **VISUAL / INSERT editor modes (v0.4.2):** Opens in **VISUAL** (safe browse — no marker edits). **Ctrl+I** or the **VISUAL/INSERT** toolbar button switches to **INSERT** for normal marking. **Ctrl+Z** undoes discrete marker edits (INSERT). **Restore** reverts to session open or the last successful **Save**; discarded when you quit.

- **Centered letterbox viewport:** When the fitted video is smaller than the window (common for portrait clips), the frame is centered so you can mark points in the black margins on *all* sides — left and top included, not only right/bottom. Still frames that differ in size from the session canvas are fit with black bars (never stretched). The video file name, its FPS, the version and the date appear only in the OS window title (`vailá getpixelvideo — clip.mp4 · 29.97 fps — Update: … Version: …`), not overlaid on the video.

- **Frame numbers in videos with dropped frames (v0.4.15):** Network cameras sometimes drop frames, leaving gaps in the timestamps. A frame's number is its timestamp (round(t × fps), first frame 0), the same paused, stepping, or playing; before, OpenCV numbered paused frames by timestamp and playing frames one by one, so points drifted by the number of dropped frames after a gap. A dropped number shows the previous image. When an MP4 reports a lower average rate only because of the drops, the nominal rate is used. Tools that count frames while reading (Markerless 2D, Video to PNG) still number frames after a drop differently; make a constant-frame-rate copy (`ffmpeg -i in.mp4 -fps_mode cfr -r 30 -c:v libx264 -crf 12 out.mp4`) when their CSVs must match.

- **AI Tracker (NCC + Spatial Motion Prior + Online Discriminator & multi-backbone deep features) & RTS Smoother (`AI Track` button / hotkey `T`):** Normalized Cross-Correlation with sub-pixel parabolic peak refinement, 2D Gaussian spatial motion prior (with velocity prediction) to prevent distractor jumps, adaptive running template EMA blending, online appearance model that **keeps learning across manual corrections** (no wipe on re-anchor), low-confidence rejection, and optional Deep Visual Feature embeddings (PyTorch ResNet50, default, or opt-in ResNet152 / MobileNetV3-Small / EfficientNet-B0 / CUDA). Backbone weights live only under `vaila/models/ai_tracker/` (`resnet50_imagenet.pth`, `resnet152_imagenet.pth`, `mobilenet_v3_small_imagenet.pth`, `efficientnet_b0_imagenet.pth`, or a custom path). If missing, the GUI prompts to **browse** an existing `.pth`/`.pt` or **download** a clean official ImageNet checkpoint into that folder (Torch hub cache is never the permanent home; a one-time migration copies hub files into `ai_tracker/` when found). When enabled, the frozen *primary* backbone's embedding is also concatenated into the online discriminator's feature vector, so it participates in every per-click retrain without ever being backpropagated through. An optional, **off-by-default cascade fallback** (`fallback_variant` in the TOML profile, e.g. `efficientnet_b0`) re-scores a low-confidence frame with a second backbone and adopts it only if it scores higher — never affects the discriminator's feature width, only per-frame verification. Features:
  - **Accessible button:** Short label `AI Track` illuminates in **bright green** immediately when enabled (armed/tracking) and red when off. Optional **Deep** checkbox sits to the right of `AI Track` (deep features are an option of the tracker, not a separate mode).
  - **Marker Lock (`Lock (B)` button / `B`):** High-visibility blue **Lock (B)** / amber **LOCKED Mn (B)** next to **Go KP**. Pins the selected marker so TAB, Go KP, sequential advance, and R-delete cannot switch away. Locked markers also show a cyan ring on the video. Turning **AI Track** ON auto-locks the target marker; turning AI Track or Deep **OFF does not unlock** — only **B** or the **Lock** button unlocks.
  - **Gap Fill button:** Next to **Del Range** — fills *interior* gaps (between anchors) on one marker with **Kalman/RTS** prediction (default; same RTS family as AI Track batch / `interp_smooth_split`) or **linear** interpolation. Optional max-gap limit; never overwrites existing anchors.
  - **Online Learning from Anchors:** Every user placement retrains the discriminator without clearing prior anchors.
  - **Multi-Shape Centroid Tracking (`Shp:Pt` / `Shp:Cir` / `Shp:Box`):** Point click, or **drag** on Cir/Box to set patch size; marker is placed at the region centroid. Region stats (mean/std/hist/area) feed the online model.
  - **Keyboard nav:** Hold ←/→ for continuous ±1 frame; hold ↑/↓ for ±`nav_jump` (default 60, editable in **Cfg**).
  - **TOML Configuration (`Cfg` / Ctrl+T) & Weights (`Ctrl+W` / `Weights (W)` in Cfg):** Save/load params including `tracking_shape`, `deep_weights_path`, `resnet_variant` (backbone: `resnet50`/`resnet152`/`mobilenet_v3_small`/`efficientnet_b0` — editable directly in the profile TOML), and `[navigation] nav_jump_frames`. Switch backbone models on the fly between local `ai_tracker/` checkpoints, custom file selection, or browse/download when a variant is missing.
  - **Full Batch Tracking & RTS Smoothing:** Shift+Click / Shift+T runs bidirectional gap infilling with multi-anchor seeding + RTS smoothing.
- **BBox to Coordinates Export:** Convert loaded tracking bounding boxes or SAM3 contours (`sam_contours.json`) into 5 distinct coordinates CSV files (corresponding to `center`, `bottom`, `top`, `left`, and `right` anchors) in the standard vailá format (`frame,p0_x,p0_y,...`). Available via the GUI **BBox→Coords** button or CLI option `--export-bbox-coords PATH`.
- **Geo Homog (planar homography tracker):** Interactive wizard (TOML profile + marker→geom map + optional W×H, or 4-corner rectangle + dimensions). Writes session files, **pauses so you can edit** TOML/CSV (use **imagination!** terminal), then runs per-frame DLT2D and **reprojects the full metric TOML geometry** (measured markers calibrate only). Reloads imputed markers, draws live wireframe (**Shift+G**), optional save to new `*_geom_dlt_markers.csv`, `debug_projected_wireframe.mp4`, and `geometry_animation.html`. Same module is also available as Frame C → **Video and Image → Planar Geo**. See [planar_geometry_tracker.md](planar_geometry_tracker.md).

- **Template Marker Mode (`Tpl:`):** Click opens a column dialog (one option per line):
  - **Free** — variable-length markers
  - **Soccer-Kiki** — pitch guide + TOML config (`K` while this mode is active; button shows `Soccer-Kiki`, not FIFA)
  - Pose / hand presets from `vaila/skeletons/`: MediaPipe 33, YOLO COCO-17, OpenPose 25, Halpe 26, FIFA Body-15, SAM3+DINOv3 70, Sapiens2 308, Hand 21, Hands 42, Holistic 75, COCO WholeBody 133
  - Outside Soccer-Kiki, **`K`** opens the same Tpl picker
- **Multi-format Support:** Load and visualize MediaPipe, YOLO tracking, vailá standard formats, and markerless 2D named-landmark CSVs (`frame_index,nose_x,nose_y,nose_z,...`)
- **Advanced Visualization:** Stick figures for MediaPipe/YOLO (and other catalog connections when Guide is on); name-list reference for large presets (Sapiens308, …); bounding boxes for YOLO/SAM tracking with colored-ID, ID-only, or ID+confidence overlay modes
- **Flexible Marking:** Multiple marker modes for different annotation needs
- **Del Range:** Button to delete one or more marker/keypoint numbers across an inclusive frame range; use commas (`0,3,7`) and sequential ranges (`1:10`)
- **Swap Range:** Button to swap marker/keypoint pairs over a frame range; first marker line maps pairwise to the second (`26,28` with `27,29`, or `1:10` with `11:20`)
- **Labeling Mode:** Create bounding box annotations for Machine Learning datasets
- **Dataset Export:** Export structured datasets (train/val/test) with images and JSON annotations; loaded tracking bboxes can be saved directly as a YOLO detection dataset
- **YOLO-pose dataset (F9):** Export clicked markers as an Ultralytics pose dataset (`data.yaml` with `kpt_shape`, train/val/test splits); append across videos with F7 + F8; may write `keypoints.json` when keypoint names are known; terminal output prints the exact `data.yaml` path and a `vaila.yolotrain --dry-run` validation command
- **Save ML (button / Ctrl+E):** Choose **pose** or **detect**, pick `train/val/test` split, export PNG images + labels, build `all_labels/`, and write `ai_tracker_train.json` for offline Track AI training
- **Rename (button / Ctrl+N):** Map marker slots `p0/p1…` to COCO-80 or custom names (pose keypoints or detect classes) before Save ML
- **FIFA Labeling Mode:** Configure via **TOML** (Soccer-Kiki / `K` key — no separate Tk config dialog). Default **31** pitch keypoints (`idx 0 = top_left_corner`); fixed `N`, optional `start` skip, header base `0/1`; sparse CSV with **integer** pixels and empty cells for unmarked KPs. Optional `--fifa-dataset DIR` to append into an existing unified / pose tree.
- **Guide (`G`):** **Visual only** overlay for active template:
  - **Soccer-Kiki / soccerfield:** loads `vaila/models/soccerfield_kiki.csv` (49 landmarks) so you can walk and mark those named points; optional reference map (`V`). Saving the 49 points writes `<video>_kiki49.csv`; `<video>_markers.csv` stays the ball track (one point).
  - **MediaPipe / YOLO:** stick-figure pose guide
  - **Other Tpl presets:** name-list reference (scrolls with selected keypoint) + skeleton lines from the JSON when markers are present
  Marking behaviour is the same as with the guide off (TAB, **Ctrl+G** / Go KP, left/right click).
- **Quick Measure (`Q` / toolbar `MEASURE`):** calibration first (Line / Plane / REF3D mode1–3 with plane drop + CSV or guided clicks), then free measuring; digit keys classify Distance/Area/Angle/Velocity/Acceleration/**Level** and `S` saves the calibrated points/results CSVs (see `quickmeasure` help). A checkbox beside **MEASURE** toggles on-image value badges; **Clear** wipes drawn feedback; `Ctrl+Z`/`Ctrl+Y` undo/redo measures.
- **Zoom & Navigation:** Full zoom capabilities with frame-by-frame navigation
- **Persistence Mode:** View marker trails across multiple frames
- **Auto-detection:** Automatically detect CSV format or manual selection
- **Comprehensive Documentation:** HTML help file with detailed instructions

## Requirements

- **Python 3.12+**
- **OpenCV (cv2):** Video processing
- **pygame-ce:** GUI and visualization (`import pygame`)
- **Pandas:** CSV data handling
- **NumPy:** Numerical operations
- **Tkinter:** File dialogs (usually included with Python)

### Installation

From the vailá repository (recommended):

```bash
uv sync
uv run vaila/getpixelvideo.py
```

Optional one-off run without syncing the whole repo: `uv run --with opencv-python --with pygame-ce --with pandas --with numpy vaila/getpixelvideo.py` (prefer `uv sync` from the vailá clone).

## Getting Started

1. **Run the script:** `uv run vaila/getpixelvideo.py` (or `python vaila/getpixelvideo.py` if your environment is already set up)
2. **Select media:** One file picker — choose a video, a single still image (png, jpg, jpeg, bmp, tif, tiff, webp), or any frame from a folder of those images (type is auto-detected). When you pick a frame inside a multi-image folder, that frame is the starting position (not the alphabetically first file). JPEG, TIFF, and WebP with an EXIF orientation tag open in the gallery orientation.
3. **Load existing data:** Use 'Load' button in interface (optional)
4. **Select format:** If loading data, choose CSV format:
   - **Auto-detect (recommended):** Automatically detects the format
   - **MediaPipe format:** For landmark data with stick figure visualization
   - **YOLO tracking format:** For tracking data with bounding box visualization
   - **vailá standard format:** For standard coordinate data
   - **markerless_2d_analysis named landmarks:** CSVs like `frame_index,nose_x,nose_y,nose_z,...`; x/y columns are loaded in file order and z columns are ignored
5. **Navigate & annotate:** Use the interface to navigate, zoom, and edit markers (**TAB** / **SHIFT+TAB**, **Ctrl+G** to jump to a keypoint index; **Del Range** deletes one marker/keypoint, comma-separated list, or `A:B` range; **Swap Range** swaps paired marker lists/ranges across a frame interval)
6. **Save results:** Save the annotated data in CSV format

## CLI quick reference

```bash
uv run vaila/getpixelvideo.py --help
uv run vaila/getpixelvideo.py -f VIDEO.mp4
uv run vaila/getpixelvideo.py -f /path/to/image_folder    # or a single .png / .jpg / .jpeg
uv run vaila/getpixelvideo.py -d /path/to/image_folder    # same as --sequence; subfolder with stills is auto-picked
uv run vaila/getpixelvideo.py --sequence /path/to/frames
uv run vaila/getpixelvideo.py -f VIDEO.mp4 --fifa-dataset /path/to/unified
uv run vaila/getpixelvideo.py -f VIDEO.mp4 --dataset /path/to/vaila_dataset
uv run vaila/getpixelvideo.py -f POS2.mp4 --one-line POS1_markers_1_line.csv   # add points to a saved 1-line row
```

Flags include `--fifa`, `--fifa-dataset [DIR]`, `--dataset DIR`, `--one-line CSV` (see module docstring in `vaila/getpixelvideo.py` for the full list).

## Interface

The tool interface consists of:

- **Video viewing area** (upper section) with zoom and pan capabilities
- **Control panel** (bottom section) with:
  - Current frame information
  - Slider for navigating between frames
  - Buttons for main functions (Load, Save, Help, Del Range, Swap Range, 1 Line, Persistence, Sequential)
  - Format-specific visualization controls

## Supported File Formats

### MediaPipe Format

Used for pose estimation and landmark detection data.

**Format:** `frame, landmark_0_x, landmark_0_y, landmark_0_z, landmark_1_x, landmark_1_y, landmark_1_z, ...`

**Example:**

```csv
frame,landmark_0_x,landmark_0_y,landmark_0_z,landmark_1_x,landmark_1_y,landmark_1_z
0,100.5,200.3,0.0,150.2,250.1,0.0
1,105.2,205.1,0.0,155.3,255.2,0.0
```

**Visualization:** Stick figures with landmarks connected by lines

### YOLO Tracking Format

Used for object tracking and detection data.

**Format:** `Frame, Tracker ID, Label, X_min, Y_min, X_max, Y_max, Confidence, Color_R, Color_G, Color_B`

**Example:**

```csv
Frame,Tracker ID,Label,X_min,Y_min,X_max,Y_max,Confidence,Color_R,Color_G,Color_B
0,1,person,100,200,200,300,0.9,255,0,0
0,2,person,300,400,400,500,0.8,0,255,0
```

**Visualization:** Bounding boxes colored by ID, with selectable text mode: colored boxes only, ID only, or ID + confidence.

**Save:** After loading bbox tracking CSVs such as SAM3 `sam_tracks.csv`, the **Save** button exports those bboxes as a YOLO detection dataset when Labeling mode is not active.

**SAM3 boxes → player DETECTION dataset (recommended flow):**
1. Open the video, then **Load Track CSV** and pick `sam_tracks.csv` or `sam_bbox_tracks.csv`.
2. "BBox display" prompt: pick any (e.g. `3` = ID+confidence) — visual only.
3. "Convert boxes to markers?" prompt: **press Enter to SKIP** — this KEEPS the
   boxes. This is the correct choice for per-player tracking. Choosing an anchor
   (1–5) turns each player into a keypoint of ONE object (a POSE dataset that
   cannot detect players individually, and `yolotrain` will block it).
4. **Save** → writes a YOLO **detection** dataset (`data.yaml`, `classes.txt`,
   `train/val/test`, one box per player per frame).

### Sapiens2 Pose (v0.3.75)

From `vaila/vaila_sapiens.py` outputs under `processed_sapiens_*/<stem>/`:

| Goal | getpixelvideo action | File |
|------|---------------------|------|
| Full 308-kp skeleton | **Load** (regular marker button) | `<stem>_id_NN_sapiens_pose.csv` or `<stem>_getpixelvideo_pose.csv` |
| Full skeleton from long CSV | **Load Tracking CSV** → enter `person_id` | `<stem>_sapiens_vaila.csv` |
| Multi-person bboxes | **Load Tracking CSV** → Enter at anchor (keep boxes) | `sapiens_bbox_tracks.csv` |
| REC2D/REC3D foot point | **Load** | `<stem>_markers.csv` |

**Temporal split (default since v0.3.65):** detection and pose exports now split
frames into **chronological** train/val/test blocks (first frames → train,
middle → val, last → test) instead of a random shuffle. On video, consecutive
frames are near-duplicates, so a random split leaks them across train and val
and inflates mAP. The terminal prints `split=temporal` (or `split=random`).

**Equivalent CLI (no GUI):**
```bash
uv run python -m vaila.sam_to_yolo build \
  --sam-tracks /ABS/path/sam_tracks.csv \
  --video /ABS/path/video.mp4 \
  --class-name person          # --split-mode temporal is the default
```

### vailá Standard Format

Standard coordinate format used by vailá toolbox.

**Format:** `frame, p0_x, p0_y, p1_x, p1_y, p2_x, p2_y, ...`

**Example:**

```csv
frame,p1_x,p1_y,p2_x,p2_y
0,100.5,200.3,150.2,250.1
1,105.2,205.1,155.3,255.2
```

**Visualization:** Point markers with IDs

## Marking Modes

### Normal Mode (default)

- Each click selects and updates the currently selected marker
- Navigate between markers using TAB
- Each marker maintains its ID across all frames
- Use **Del Range** to hide/delete one marker ID, multiple comma-separated IDs, or a sequential `A:B` marker range over an inclusive frame range without touching other markers
- Use **Swap Range** to exchange paired marker IDs over an inclusive frame range. The first marker line maps pairwise to the second: `26,28` with `27,29` swaps `26<->27` and `28<->29`; `1:10` with `11:20` swaps each expanded position.
- **Use case:** Tracking specific points across frames
- **Activation:** Default mode at startup

### 1 Line Mode (C key)

One CSV row of points `p0 … pN`, in the order you click them, on any frames. It is
the pixel file of a DLT2D / DLT3D calibration (`dlt2d.py`, `dlt3d.py`): the same
`pN` of the `.ref2d` / `.ref3d` file is the same point.

- **Activation:** press **C**, or the toolbar **Mode** button until it reads
  `Mode: 1-line`. Editing needs **INSERT** (`Ctrl+I`).
- **Left click** adds the next point. The status line shows what the next click
  writes (`click = p4`).
- **Right click** (or **R**) removes the **last** point; click again to redo it.
  Right click again removes the one before, and so on. `Ctrl+Z` undoes.
- **TAB** / **SHIFT+TAB** select a point of the row, on any frame. With a point
  selected, a left click **re-places** it (it keeps its number) and a right click
  removes it, leaving its slot empty for the next click. One more **TAB** after the
  last point returns to "next click adds a point".
- **A** adds an empty point: a point of the reference file that is not visible in
  the video keeps its number (blank in the CSV).
- Every point is drawn on every frame: **green** when it was clicked in the frame on
  screen, a **cyan ring** when it is from another frame or another video.

#### One calibration row from several videos

With a fixed camera and a calibration object moved between recordings (a pole at
each corner, a frame moved along a walkway), each position can be its own video:

1. Open the first video, press **C**, click its points.
2. Press **F8** and choose the next video. With `Mode: 1-line` on, the points go
   with you (cyan rings) and the next click continues the numbering.
3. Repeat for every video, then **Save** (or **ESC**) in the last one.

The file is saved next to the video open at that moment, as
`{video_name}_markers_1_line.csv`, with a `{video_name}_markers_1_line.toml` beside
it that lists the video and frame of every point. To start a new row in the next
video instead, leave 1-line mode (**C**) before **F8**. To continue a saved row
later: **Load** its CSV, or `--one-line CSV` on the command line.

### REF3D: build the DLT3D calibration (button **REF3D**, Shift+R)

Builds the 3D control points (`.ref3d`) from the measures of the calibration object,
shows each point while you click it, and saves the pixels, the `.ref3d` and the
`.dlt3d` together. The `.dlt3d` is final: same format and equations as **Make DLT3D**
(`dlt3d.py`), solved from your exact clicks (the CSV keeps whole pixels, so a later
Make DLT3D differs by under 1 px), so go straight to **Rec3D**.
Also option **4** of **CALIB**. Details:
[ref3d_builder.md](ref3d_builder.md). **Illustrated step-by-step guide** (axes,
templates with the order of the points, screen, camera check):
[ref3d_guide.md](ref3d_guide.md); with REF3D on, **F1** or the **Guide** button of the
panel opens it in the browser.

![REF3D calibration in six steps](images/ref3d/workflow_en.svg)

1. **Ctrl+I** (INSERT), then **REF3D**. Load the measures from a template file, or type
   them (Enter keeps the value shown):
   - **Template file** (the quick way): **N** writes `ref3d_template.toml` in the folder
     of the video (pole, box and triad sections, with comments) and opens it in the text
     editor; set `kind`, fill in, save. Optional `[videos]` maps each clip to its floor
     corner so clicks go to that corner's points. Then REF3D + **Enter** loads it
     (**T** is the default). See
     [the template](ref3d_guide.md#the-measures-go-in-a-template-file).
   - **1 Box**: X x Y x Z, plus marks along each axis (points of the edges).
   - **2 Pole**: heights of the marks (`0, 0.5, 1`) and where it stands:
     `rect X x Y` (the 4 corners, order 0,0 / X,0 / 0,Y / X,Y) or `x,y; x,y; ...`.
   - **3 Triad**: marks of the X (side), Y (forward) and Z (up) arms, and where its
     origin stands (like the pole). Order: origin, X marks, Y marks, Z marks.
   - **L**: load an existing `.ref3d`.
2. Click the points in the order shown (or the corner named for this video in
   `[videos]`): the panel on the right lists them, draws the object in 3D with the next
   point blinking, and the status line says `click = p5 pos3 · mark 1 m (0, 5, 1)`.
   Right click removes the last point, **A** leaves a point that is not visible empty,
   TAB or a click on a row of the panel selects a point to re-place. **Hide panel**
   (top right of the panel) leaves only a small tab with the count and the camera
   verdict; click it to show the panel again. The sketch is right-handed: X to the
   right, Y away, Z up (X × Y = Z).
3. From 6 points off one plane, the DLT3D is solved at every click: a ring shows where
   each 3D point falls (green = the click agrees, red = far away; pink `pN?` = points
   still to click), and the panel shows the error and **fx / fy**. A real camera has
   fx ≈ fy; **NOT A REAL CAMERA** means a measure of the object (or a click) is wrong.
   The error alone does not show it: the 11 parameters absorb a wrong measure.
4. When the object is in another video, **F8** / **Add video**: the points go with you
   (or open that clip with a `[videos]` entry and click only its corner).
5. **Save** (or ESC) writes next to the video on screen:
   `<video>_markers_1_line.csv` (+ `.toml`), `<video>_markers_1_line.ref3d`,
   `<video>_markers_1_line.template.toml` and `<video>_markers_1_line.dlt3d`. Files
   that already exist are copied to `.vaila_markers_history/` first. With a real
   camera the banner says "ready for Rec3D": no need to run **Make DLT3D**.

### Sequential Mode (S or O key)

- Only in **Normal** mode (not 1 Line / Labeling / etc.)
- **First click** fills the **currently selected** keypoint slot (choose with **TAB** / **SHIFT+TAB** or **Ctrl+G** / Go KP) if that slot is still empty — including **keypoint 0**
- **Next clicks** advance to `selected + 1`, etc.
- **Use case:** Fast sparse FIFA-style labeling while jumping between indices
- **Activation:** Press **S** or **O** to toggle

### Labeling Mode (L key)

- Draws bounding boxes on video frames
- Creates datasets for object detection training (YOLO/COCO format)
- **Use case:** Creating Machine Learning datasets
- **Activation:** Press L key or click "Labeling" button
- **Behavior:**
  - Click and drag to draw bounding boxes
  - Press **Z** to remove the last box in the current frame
  - Press N to rename the current object label
  - F5: Save project & export dataset (creates `dataset_YYYYMMDD_HHMMSS/` or appends if dataset loaded via F7)
  - F6: Load labeling project (JSON)
  - F7: Load dataset folder (next F5 appends; multi-video)
  - F8: Open another video without closing the app (keeps dataset)
  - Save button or F5 exports structured dataset (train/val/test)
- **Export:** Generates folder structure with images and JSON annotations

### Pose dataset export (YOLO-pose) — **F9**

Use this when you want a **keypoint / pose** training set (e.g. football pitch with 32 points), not only bounding-box detection.

- **When:** Any time you have markers on at least one frame (normal marker workflow; Labeling mode does **not** need to be on).
- **F9:** Writes `vaila_dataset_YYYYMMDD_HHMMSS/` next to the video with `train|val|test/{images,labels}/`, `classes.txt`, `data.yaml` including `kpt_shape: [Nkp, 3]` and `flip_idx`, and also `<video_stem>_markers.csv` (readable vailá format) for easy loading.
- **Multi-video / append:** Press **F7** (Dataset) and select an existing dataset’s `data.yaml`, then **F8** to open the next video from another folder; annotate and press **F9** again — new frames are prefixed with `<video_stem>_` so nothing collides. If the existing `data.yaml` already defines `kpt_shape` (e.g. 32), that **Nkp** is preserved.
- **CLI:** `uv run vaila/getpixelvideo.py -f VIDEO.mp4 --dataset /path/to/existing_vaila_dataset` sets the append target before launch (same as F7).
- **Class name:** The pose instance uses the same class string as bbox labeling (`current_label`; rename with **N** while in Labeling mode), default `object`.
- **BBox per frame:** If the frame has at least one bbox drawn in Labeling mode, the **first** box is used; otherwise a tight box around visible keypoints (with padding) is computed.
- **Project JSON:** `<video_stem>_pose_project.json` in the dataset folder stores raw marker coordinates for later editing.

### FIFA Labeling Mode — append to a unified / FIFA pose tree

Use this when you want **FIFA pitch keypoints** in the sparse CSV workflow and **F9** exports that match the `unified/` layout from `vaila.fifa_dataset_builder` (see `docs/fifa_workflow.md` for the full YOLO retrain story).

**What you get:**

- **Configuration in TOML** next to the video (template fields `n_keypoints`, `start_keypoint`, `base_index`). Press **`K`** or click **`FIFA`** to load or create that file — there is no separate Tk “FIFA config” dialog.
- **Default in vailá:** **31** FIFA field keypoints (`idx 0 = top_left_corner` …). If you append to an older tree whose `data.yaml` still has `kpt_shape: [32, 3]`, that **N** is preserved on export; new standalone FIFA exports use the TOML / default **31** unless you change `n_keypoints`.
- **Guide (`G`)** does **not** drive clicking: it is **overlay** only (FIFA field or pose skeleton). `V` toggles the upper-right guide map. Marking is the same as with the guide off (**TAB**, **Ctrl+G** / Go KP, left click to place on the selected slot).
- **F9** writes into the dataset layout (when the loaded `data.yaml` matches a FIFA-style tree), for example:

  ```
  <dataset_dir>/
      data.yaml         # path: <abs>, train/val/test paths, kpt_shape, flip_idx, names
      images/{train,val,test}/<videoname>_frame_NNNNNN.jpg   # F9 export
      images/{train,val,test}/<videoname>_frame_NNNNNN.png   # Save ML (Ctrl+E)
      labels/{train,val,test}/<videoname>_frame_NNNNNN.txt
  ```

- Class **`football_pitch`** is used for FIFA-style exports (no need to rename with `N` in bbox labeling).
- `flip_idx` comes from `vaila/models/soccerfield_ref3d_fifa_dataset.csv` when applicable; when appending, existing `data.yaml` metadata is reused.

**Activation:**

1. **CLI (recommended for batch):**

   ```bash
   uv run vaila/getpixelvideo.py \
       -f /path/to/new_video.mp4 \
       --fifa-dataset /path/to/your_dataset/unified
   ```

   Use **`--fifa`** to enable FIFA mode without a pre-existing dataset (first **F9** creates a fresh `vaila_dataset_YYYYMMDD_HHMMSS/` in the FIFA layout beside the video).

2. **GUI:** click **`FIFA`** (or **`K`**) and edit/save the TOML when prompted. Optionally use **`F7` (Dataset)** to point at an existing `unified/` folder so the next **F9** appends there.

3. **`G`** toggles **Guide** (visual reference only). It does **not** replace FIFA mode or TOML setup.

**Workflow (single new video):**

1. Launch with `--fifa-dataset …/unified` or enable FIFA in-session and set the dataset with **F7** if needed.
2. Select the keypoint slot with **TAB** / **SHIFT+TAB** or **Ctrl+G** (Go KP). Place points with **left click**; **right click** clears the **selected** slot (same idea as **R**). **D** clears **all** markers on the **current frame**.
3. Navigate frames (`Space`, arrows, bottom slider, **marker timeline strip**, **SHIFT+←/→**). Prefer frames with **clear pitch geometry**.
4. **F9** appends images/labels under `unified/` with prefix `<video_stem>_`. **Ctrl+E** / Save ML runs the PNG split export + `all_labels/`.

**Batch example:**

```bash
for v in /path/to/new_videos/*.mp4; do
    uv run vaila/getpixelvideo.py -f "$v" --fifa-dataset /path/to/your_dataset/unified
done
```

Or stay in one session: after **F9**, press **F8** to open the next video while keeping the dataset target.

**Train YOLO (example):**

```bash
uv run yolo pose train \
    data=/ABS/PATH/to/unified/data.yaml \
    model=yolo11x-pose.pt imgsz=1280 mosaic=0 erasing=0 epochs=80
```

**Notes:**

- Reference data ships as `vaila/models/soccerfield_ref3d_fifa_dataset.csv` (and related files); if pitch geometry cannot load, a status message explains it.
- Both dataset layouts (`<dir>/{split}/{images,labels}` and `<dir>/{images,labels}/{split}`) are auto-detected when appending.
- A small **example** TOML for tests lives under `tests/sport_fields/` (e.g. `fifa_template.toml`); copy the idea beside your own videos.

### AI Track Mode (T key / AI Track button) — v0.3.139

Semi-automatic point tracking powered by Normalized Cross-Correlation (NCC), sub-pixel parabolic peak refinement, 2D Gaussian motion priors, Kalman-filter velocity prediction, and an online appearance discriminator with optional ResNet50/ResNet152/MobileNetV3-Small/EfficientNet-B0 deep visual embeddings and an opt-in confidence-based fallback cascade between two of them.

1. **JIT Online Learning & Multi-Session Checkpoint Persistence:**
   - **How it learns:** Each time you place a marker, adjust an anchor, or correct a drifted position, `update_from_correction()` and `retrain_online_model()` update the appearance model on-the-fly (Just-In-Time training).
   - **Where the model is saved:** Checkpoints are stored as compressed NumPy archives (`.npz`) in the AI Track models folder you choose (one file per feature space; see **AI Track network (Net)** below):
     ```text
     <folder>/ai_tracker/discriminators/discriminator_<profile>__<key>.npz
     ```
     (`<key>` is `classic`, or `<backbone>-<sha8>` with Deep. Without a chosen folder the old `vaila/models/ai_tracker/` is used.)

   - **Transfer Learning (Cross-Session):** When opening `getpixelvideo.py` and enabling AI Track, the prior checkpoint is loaded automatically. Online retraining computes a sample-count-weighted average between prior knowledge and new session frames (`_live_n_samples`), accumulating learning without catastrophic forgetting.
   - **Local & Git-Ignored:** The directory `vaila/models/ai_tracker/` is configured in `.gitignore` so personal model checkpoints and large neural weights remain strictly on the user's machine and are never pushed to Git. It is also the **sole canonical local weights directory** — there is no fallback scan of a general `vaila/models/` location.
   - **Deep NN Features (ResNet50, default, or opt-in ResNet152 / MobileNetV3-Small / EfficientNet-B0):** The `Track AI Deep NN` toggle extracts semantic embeddings (2048-d ResNet50/ResNet152, 576-d MobileNetV3-Small, 1280-d EfficientNet-B0) to distinguish targets from distractors during fast pan or occlusions, and (when enabled) concatenates the *primary* variant's embedding into the retrained online discriminator's feature vector (808-d → 808+feature_dim). Weights live under `vaila/models/ai_tracker/` and are selected via `Ctrl+W` or the `Weights (W)` button in the `Cfg` dialog: each press cycles ResNet50 → ResNet152 → MobileNetV3-Small → EfficientNet-B0 → custom file browser → back to ResNet50. A variant with a local checkpoint loads it; a missing variant prompts **1 = browse** or **2 = download clean official ImageNet weights into `ai_tracker/`** (never silent dump to `~/.cache/torch`). The current backbone + path is shown in the on-screen toast. ResNet152 is deeper/slower (~3x FLOPs); MobileNetV3-Small and EfficientNet-B0 are lighter CPU-friendly alternatives. ResNet50 stays the default.
   - **Opt-in cascade fallback (`fallback_variant` / `fallback_threshold`, TOML-only):** disabled by default (`fallback_variant=""`). When set to a second backbone name in the profile TOML, any frame whose combined score falls below `fallback_threshold` (default `0.48`) is re-scored with that second backbone using the same NCC/discriminator fusion, and the higher-scoring result wins. Adds one extra embedding extraction only on already-low-confidence frames; the discriminator's feature width is unaffected regardless of which backbone wins a given frame. No dedicated GUI widget yet — edit the AI Track profile TOML directly to enable it.

2. **Controls & Interactions:**
   - **Left-Click:** On the `AI Track` button, toggles live tracking ON/OFF. The button immediately turns **bright green** when active. Enabling AI Track **auto-locks** the selected marker (amber **Lock** / `B`); unlock only with **B** or **Lock** (turning Track AI or Deep OFF does **not** unlock). When ON, press **Space** to play and track live, or use hold-to-repeat arrow keys (`←`/`→` for single frames, `↑`/`↓` for jump steps).
   - **Deep checkbox (right of AI Track):** Optional deep-backbone features for the same AI Track engine. Not a standalone tracker — check to use ResNet/etc.; leave unchecked for NCC/CPU-only.
   - **Lock / B:** Pin the marker under edit so TAB and the tracker cannot jump to another id while you correct tracking.
   - **Cfg / Ctrl+T:** Opens the Track AI configuration dialog to adjust search windows, patch size, shape (`point`, `circle`, `box`), learning rate, jump step size, and select backbone weights (`Weights (W)`). Toolbar buttons respond only to left-click / primary tap.
   - **Backbone Selection (`Ctrl+W` / `Alt+W`):** Direct shortcut to select or cycle ResNet50/ResNet152/MobileNetV3-Small/EfficientNet-B0 weights under `vaila/models/ai_tracker/` without losing current session state — missing backbones prompt browse or download into that folder; or set `resnet_variant` / `deep_weights_path` in the Cfg profile TOML.
   - **Shape Toggle (`Shp:Pt` / `Shp:Cir` / `Shp:Box`):** Switches region feature extraction (mean, std, histogram, area fraction) for circle/box tracking.
   - **Manual Ground-Truth Preservation:** AI Track never overwrites frames that already have user-placed coordinates; passing over an existing marked frame treats it as a ground-truth anchor and retrains the model.
   - **Trajectory-plausibility guard ahead of manually-measured frames:** while live-tracking toward a frame the user already measured for the same marker, each new candidate is checked against the straight-line path from the last tracked point to that upcoming manual anchor; a candidate that strays too far off that path (the lateral-false-match failure mode, e.g. fast acceleration + motion blur) is rejected instead of accepted, same as any other low-confidence frame — it does not overwrite the manual anchor and does not run off toward a spurious match. Eight consecutive rejections trigger the existing "AI Track lost — click marker to re-anchor" pause.
   - **Scene-change distrust:** a large global appearance shift between consecutive frames (e.g. background polarity flip, white↔black) that would otherwise let a spuriously-scored candidate slip through a still-marginal match is detected and, when the accept is only marginally above the similarity threshold (not a confident match), the frame is rejected rather than accepted — losing track safely and prompting re-anchor instead of a confident wrong accept. Confidently-scored matches are never second-guessed by this check.

### AI Track network (Net) — v0.4.19

The AI Track network is what the tracker learns from your clicks: small discriminators (`.npz`) and, after a retrain, a fine-tuned backbone (`.pth`). It is kept in a folder you choose, outside *vailá*, so reinstalling *vailá* does not lose it. The full guide, with every command, is [ai_tracker_models](ai_tracker_models.md).

- **Folder.** `--ai-models DIR`, else the variable `VAILA_AI_MODELS_HOME`, else `~/.vaila/ai_models.json`, else the old `vaila/models/ai_tracker/` (no backup outside *vailá*). The first time AI Track saves and no folder is chosen, a dialog asks once (suggestion `~/vaila_ai_models`). Cancel keeps the old place and asks again in the next session. Inside the folder: `ai_tracker/discriminators/`, `backbones/`, `samples/`, `history/` (up to 10 previous versions of each file), `logs/` and `manifest.json`. Old checkpoints are copied into it, never moved.
- **One network per feature space.** Deep off (`classic`, 808 values) and Deep on (`<backbone>-<sha8>`) have their own files. Before this change a session with Deep off could overwrite the Deep checkpoint.
- **When it is saved.** When AI Track is turned off, on Save (`Ctrl+S`), when the window closes or the video changes, and before the Net window opens, even with AI Track still on. A session where you placed no point by hand writes nothing.
- **Samples.** Only the points you click while AI Track is on are kept (a patch and a context crop around each one) for retraining. They are crops of people from your video: they stay in your folder and are never uploaded.
- **Net button** (toolbar, right after **AI Track** and **Deep**). Opens the *AI Track network* window (`uv run --no-sync python -m vaila.ai_tracker_hub gui`). Buttons: **Change folder...**, **Open folder**, **Download from Hugging Face**, **Use a local folder...**, **Retrain (GPU)**, **Send to Hugging Face...**, **Restore previous version...**, **Refresh**. Each action prints the equivalent terminal command (`>>`).
- **Retrain.** Fine-tunes the last stage of the backbone on your samples and rebuilds the discriminators with the live tracker features (`python -m vaila.ai_tracker_train --from-samples <folder>/ai_tracker --mode both --device auto`). The held-out videos decide: the new backbone is activated only if the held-out AUC does not drop. The GPU is used only with at least 3 GiB free. See [ai_tracker_train](ai_tracker_train.md).
- **Hugging Face.** Download needs no login (public repository, default `paulosantiago/vaila-ai-tracker`, or `--repo` / `VAILA_AI_MODELS_REPO`); every file is checked by sha256 before it is installed, and the file it replaces goes to `history/`. Sending needs `uv run --no-sync hf auth login` (or `HF_TOKEN`), lists the files and asks you to confirm. Only `manifest.json`, a model card, the discriminators and the active fine-tuned backbones are sent; never `samples/`, `history/`, `logs/` nor the official ImageNet weights. Files are replaced in place, and the Hugging Face history keeps the old versions (`--revision`). The real upload has not been tried yet.

### Quick Measure mode (Q key / QMeas button) — v0.3.127

Kinovea-style quick on-image measurements, implemented in the companion module `vaila/quickmeasure.py` (see [quickmeasure.md](quickmeasure.md)) and wired into `getpixelvideo.py` as a thin integration layer.

1. Press **Q** or click toolbar **QMeas** to toggle Quick Measure mode (disables Labeling/1 Line/Sequential mode while active).
2. **Calibration comes first.** Choose **1** Line, **2** Plane, **3** REF3D (`.ref3d` mode1/2/3 + drop X/Y/Z + pixel CSV or guided clicks with scheme overlay), or **0** Skip (pixels). Then type the unit (default `m`). Line and Plane show a persistent guide, named points, a live edge preview, and `LENGTH`/`WIDTH`/`HEIGHT` labels. After the last point, review the complete geometry and press **Enter** to type the real measures; right-click still undoes the last point.
3. **Live measure modes (digit keys on the video):** **1** distance (2 clicks), **2** area (≥3 clicks + Enter), **3** angle (3 clicks), **4** velocity (2 frames, needs FPS), **5** acceleration (3 frames, needs FPS), **6** level (H+V laser guide + axis-snapped tape), **7** height, **8** plane of the line, **9** event, **0** ball spin, **,** arc / curve, **.** height line (the last six need a `camera3d` calibration: see [Kick Measure](#kick-measure-open-a-kick_analysis-folder-and-measure-in-metres) below). Each completed set draws its value on the image. Toolbar **Clear** / Backspace wipe feedback; `Ctrl+Z` / `Ctrl+Y` undo/redo.
4. FPS is detected automatically. Override it when needed with **I** or the **FPS … Hz** toolbar button; enter a positive decimal or fraction such as `60000/1001`. The manual value is used by velocity/acceleration. Right-click undoes the last draft point.
5. **Enter** closes an area polygon, or opens the submenu (**S** save, **C**/**R** calibration, **X** clear).
6. The first calibration/result save creates one `processed_quickmeasure_<timestamp>/` next to the video. **S** updates that same session directory with all points, calibration, `.dlt2d`, optional dropped-plane `.ref2d`, combined + per-type results CSVs, `README_quickmeasure.txt`, and a didactic `quickmeasure_report.html`; it also prints the equivalent CLI. Results are rectangular matrices: one measurement per row and separate `point_N_*` columns for every frame, ID, pixel coordinate, and calibrated coordinate—never space-delimited lists in a cell.

**Calibration models:**

| Mode | Input | Notes |
|------|--------|-------|
| Line | `1 START → 2 END`, Enter, then length | Segment is labeled `LENGTH`; isotropic scale; origin at first click. |
| Plane | `1 ORIGIN → 2 WIDTH → 3 OPPOSITE → 4 CLOSE`, Enter, then width/height | Edges are labeled `WIDTH` or `HEIGHT`; DLT2D homography. |
| REF3D | `.ref3d` + drop axis + CSV or guide | Planar DLT2D via `rec2d`; duplicates after axis drop are deduped. |

**Point-set convention** (fixed, not user-configurable, so results are reproducible from clicks alone):

| Measurement | Uses |
|-------------|------|
| Distance / Velocity | Last 2 clicked points |
| Area | All clicked points, in click order (shoelace polygon) |
| Angle | 3 points (vertex middle) or 4 points (two lines) |
| Acceleration | Last 3 clicked points |

Velocity/Acceleration require the points to be on different frames and use the video's own fps. Single-video sessions only support **DLT2D** (one image plane); stereo **DLT3D** triangulation from two synchronized videos remains a batch/CLI workflow via `rec3d_one_dlt3d.py`.

### Calibration frame by frame (`*_frames.dlt3d` / `*_frames.dlt2d`)

The SAM 3 output folder of a camera (`processed_sam3dinov3_*/<stem>/`) keeps `<stem>_frames.dlt3d` (the camera of **every** video frame, `frame,L1..L11`), `<stem>_frames.dlt2d` (the pitch-plane homography of every frame, `frame,L1..L8`), `<stem>_frames_cameras.csv` (`frame,source,...`, source = `dlt3d` / `solved` / `tracked` / `approximate`) and a `.json` summary. Loaded in getpixelvideo, the video is calibrated in metres of the pitch in **any** frame (keys **1**-**6**, heights with **7**), so you can also measure by hand there.

- **Automatic** (only when the session has no calibration yet; terminal message + the command that repeats it): `--kick-run`; **Load Tracking CSV** of a file in the SAM 3 folder; opening a video when `<video folder>/kick_analysis_*/work/<stem>/sam3dinov3/processed_sam3dinov3_*/<stem>/<stem>_frames.dlt3d` exists (newest run first) or the file sits next to the video.
- **Manual**: **CALIB** (Shift+Q), answer **L**, pick the `*_frames.dlt3d` (camera3d) or `*_frames.dlt2d`; or `uv run --no-sync vaila/getpixelvideo.py -f VIDEO --calib-frames FILE`. A `.dlt3d` must have one row per video frame, otherwise the load stops with a clear error.
- A line at the bottom-left names the file; on frames whose camera is `approximate` (copied from another frame) it turns into an orange warning (EN/PT): measure with care there.

### Kick Measure: open a `kick_analysis` folder and measure in metres

Open a FreeKiki `kick_analysis_*` folder and measure on its video, in **any** frame, in metres of the pitch, with the result on the screen at once. Open it with **Tpl:** and answer **K**, with the FreeKiki button **Measure kick**, or from a terminal:

```bash
uv run --no-sync vaila/getpixelvideo.py --kick-run DIR -f VIDEO      # -f is optional
uv run --no-sync vaila/freekiki.py kick-measure DIR [--camera reference|other]
```

The camera of every frame (the DLT3D of the pipeline, or a camera solved with a fixed optical centre, or one *tracked* from the image motion, or an *approximate* copy of the nearest frame) becomes one `camera3d` calibration, so keys **1**-**6** already give real metres. The hover shows `Real: (x, y) m` (`[approx. camera]` on an approximate frame).

**Measures follow the pitch when the camera moves.** With this `camera3d` calibration, the points of a measure are drawn where that spot of the pitch is in the frame you are looking at, not at the pixel where you clicked: a start point clicked on frame 0 stays on the same spot of the grass on frame 92, and the line follows the pitch. A spot that left the image gets a marker on the border with a small arrow towards it and the label `P1 · q0` (point number and the frame of the click, from 0 as in the CSV; the HUD `Frame: 1/93` counts from 1). It applies to distance, area, angle, velocity, acceleration, arc and height; `level`, plane of the line, height line, event and spin stay at the clicked pixel. The values and the CSVs do not change (each point already used the camera of its own frame), and the other calibrations (line, plane, REF3D, DLT2D) draw as before. See [Quick Measure](quickmeasure.md#measures-anchored-on-the-pitch-moving-camera).

**Loading shows only the calibration**: the pitch lines re-projected on the video, green for a DLT3D frame, yellow for a solved one, cyan for a tracked one, orange for an approximate one. Everything else is switched on in the **step panel** docked on the right (collapse it with ▶, reopen it from the tab at the right edge; **Kick SAM** opens a folder with the video already open):

1. **Calib**: frames per calibration source, the source of this frame, **Field lines** on/off.
2. **Layers**: **Boxes**, **Pose 2D**, **Ball**, **Labels**; role chips (all / kicker / keeper / team A / team B / referee / selected); the people list with checkboxes (a click on a player in the video selects it). **Ball → marker p0 (edit / AI Track)** puts the ball track into p0 only when you press it.
3. **Metrics**: pick a person and a metric (speed on the pitch, distance to the ball or to another person, height of a body point, jump height, speed of a body point), **+ Add metric**; the value now / max shows on the panel and above the player. The speed unit has 3 states (**m/s and km/h together**, **m/s**, **km/h**; default: both): the **Spd** toolbar button and the step-3 buttons are one control. It sets how speeds are shown on the panel, video labels and mode-8 HUD — CSVs stay in m/s. **Measure by hand** starts the Quick Measure modes below.
4. **Export**: mkvis3d C3D, Blender BVH + script, metrics CSV or all, into `<kick_analysis>/processed_kickmeasure_<date_time>/`; the terminal prints the equivalent `python -m vaila.kick_measure ... --export-scene ...` command.

Keys, in MEASURE (`Q`):

| Key | Measure |
|-----|---------|
| **7** | Height: 2 clicks in one frame, base on the grass then top |
| **8** | Plane of the line: 2 clicks on the grass (kick, arrival), then one click per ball position: distance along the line `s`, height `z`, speed and acceleration |
| **9** | Event: 2 clicks, each in its own frame: duration, mean speed, frame rate |
| **0** | Spin: click the same mark of the ball in each frame it shows up: turns, rps, rpm |
| **,** | Arc / curve: 3 or more clicks: length, radius, angle, sagitta |
| **.** | Height line: 1 click in the plane of **8**: a guide at that height over the video |

One camera sees the ball along a ray, so each height assumes a plane (the vertical plane through the base in **7**, the plane of the line in **8**) and shows its ± (2 m of lateral error in **8**). Full description of the step panel, the metrics, the export, the limits and the files written: [kick_measure.md](kick_measure.md) ([Português](kick_measure_pt.md)).

## Keyboard Commands

> **Quick hotkeys:** open the HTML help and click
> **“All short keys / hotkeys”** under Controls (`#hotkeys-quick`) for a
> compact expandable listing. Details below stay the long-form reference.

### Video Navigation

| Key             | Action                       |
| --------------- | ---------------------------- |
| **Space**       | Play/Pause                   |
| **→**           | Next frame (when paused)     |
| **←**           | Previous frame (when paused) |
| **↑**           | Fast forward (when paused)   |
| **↓**           | Rewind (when paused)         |
| **Drag bottom scrub slider** | Jump to specific frame |
| **SHIFT+→** / **SHIFT+←** | Jump to next/previous frame that has visible markers (wraps) |
| **Marker timeline strip** (above scrub bar) | **Click** or **drag**: jump to that position; **green** = spans where the **currently selected marker** (TAB) has a coordinate; **blue** = spans where a **different** marker slot has one, so a second/third tracked marker's coverage stays visible instead of hiding behind the first slot's green fill; **gold** line = current frame; inside a column with markers, snaps to one of those frames (middle of group), otherwise same proportional mapping as the slider. Switching the selected marker (**TAB**/**SHIFT+TAB**) recolors the strip for that slot; the top-right `M<n>:X · other:Y` counter shows the selected marker's own frame count vs. the rest |

### Zoom & Pan

| Key              | Action          |
| ---------------- | --------------- |
| **+**            | Zoom in         |
| **-**            | Zoom out        |
| **Mouse Wheel**  | Zoom in/out     |
| **Middle Click** | Enable pan/move |

### Marker Management

| Key             | Action                           |
| --------------- | -------------------------------- |
| **Ctrl+I** / **VISUAL·INSERT** | Toggle VISUAL (safe browse, default) ↔ INSERT (edit markers) |
| **Ctrl+Z**      | Undo last marker/bbox edit (INSERT only) |
| **Restore**     | Revert to session open or last successful Save |
| **Left Click**  | Add/update marker at **selected** slot (INSERT) |
| **Right Click** | Remove **selected** marker in current frame (then select previous). In **1 Line** mode: remove the selected point, else the **last** point |
| **TAB**         | Next marker in current frame (1 Line mode: next point of the row, any frame) |
| **SHIFT+TAB**   | Previous marker in current frame |
| **Ctrl+G**      | Go KP — jump to a keypoint index by number |
| **DELETE**      | Delete selected marker (same as **R**) |
| **A**           | Add new empty marker to file (INSERT) |
| **R**           | Remove **selected** marker in current frame (same as right click) |
| **D**           | Delete **ALL** markers on the **current frame** (INSERT). In 1 Line mode: the points clicked in this frame |
| **B** / **Lock (B)** | Lock/unlock selected marker — blue **Lock (B)** / amber **LOCKED Mn (B)**; cyan ring on the point while locked. Blocks TAB / Go KP / sequential advance; **R** keeps the same id; **AI Track** stays pinned. Auto-locks when AI Track turns ON; Track AI / Deep OFF do **not** unlock. |
| **Gap Fill**    | Fill interior gaps on one marker (Kalman/RTS prediction or linear). Dialog: frame range, marker, method, max gap. Same family as `interp_smooth_split` / AI Track RTS. |
| **Geo Homog**   | Interactive wizard then runs `vaila/planar_geometry_tracker.py`. Mode **1** = TOML + `marker:geom` map + optional `W,H`; mode **2** = 4 corners + width/height. **Edit pause** for session TOML/CSV, then per-frame DLT2D full-geometry reprojection. Reloads imputed points, live wireframe (**Shift+G**), optional save to new `*_geom_dlt_markers.csv`, `debug_projected_wireframe.mp4`, and `geometry_animation.html`. See [planar_geometry_tracker.md](planar_geometry_tracker.md). |

### Playback Speed

| Key   | Action                                               |
| ----- | ---------------------------------------------------- |
| **]** | Increase playback speed (doubles: 1× → 2× → 4× → … max 16×) |
| **[** | Decrease playback speed (halves: 1× → 0.5× → 0.25× … min 0.0625×) |

Current speed is shown in the top-right corner of the window. Speed resets to 1× when you reopen a video.

### Mode Controls

| Key             | Action                                            |
| --------------- | ------------------------------------------------- |
| **C**           | Toggle "1 Line" mode (one row of points for DLT calibration) |
| **M** / **MousePlay** | Toggle Mouse-Play tracking — marks at mouse cursor continuously during video playback |
| **O** or **S**  | Toggle Sequential mode (Normal mode only)        |
| **P**           | Toggle Persistence mode                           |
| **I** / **FPS … Hz** button | Set video FPS manually in Hz (decimal or fraction); updates timestamps and Quick Measure time-based metrics |
| **Spd** button (next to FPS) | Speed unit: m/s and km/h together → m/s → km/h (start with `--speed-unit`) |
| **L**           | Toggle Labeling mode (Bounding Boxes)             |
| **G**           | Toggle Guide (**visual** overlay for template; `V` toggles map) |
| **Shift+G**     | Toggle Geo Homog wireframe overlay (after a Geo Homog run) |
| **FIFA** / **K** | Load or create **FIFA TOML** beside the video (`n_keypoints`, `start`, `base`) |
| **Z**           | Remove last bounding box (Labeling mode)          |
| **N**           | Rename object label (Labeling Mode Only)          |
| **F5**          | Save Labeling Project & export dataset (Labeling Mode Only) |
| **F6**          | Load Labeling Project (JSON) (Labeling Mode Only) |
| **F7**          | Load dataset folder – next Save appends (Labeling Mode Only) |
| **F8** / **Open** | Open another video (keeps dataset; no need to close app). With 1 Line mode on, the button reads **Add video** and the points go with you |
| **Shift+R** / **REF3D** | REF3D builder: `.ref3d` from the object's measures, click its points, Save writes `.ref3d` + `.dlt3d` |
| **F9**          | Export YOLO-pose dataset from clicked markers (see Pose dataset section) |
| **Ctrl+N** / **Rename** | Rename marker slots to COCO/custom (pose kpts or detect classes) |
| **Ctrl+E**      | Save ML: pose|detect + split + PNG dataset + `all_labels/` |
| **W**           | Open Swap Markers dialog (multi-rule range swap)  |
| **1**           | Decrease persistence frames                       |
| **2**           | Increase persistence frames                      |
| **3**           | Toggle full persistence                           |
| **Q** / **QMeas** | Toggle Quick Measure mode — calibration first, then free measuring (toolbar button = same as Q) |
| **7** / **8** / **9** / **0** / **,** / **.** | In MEASURE with a Kick Measure folder (`--kick-run`): height / plane of the line / event / spin / arc / height line (see [kick_measure.md](kick_measure.md)) |
| **T** / **AI Track** | Toggle live AI tracking (Shift+Click / Shift+T runs batch tracking & RTS smoothing) |
| **Track AI Deep NN** | Toggle backbone semantic embedding verification (extracts 2048-D/576-D/1280-D features) |
| **Ctrl+W** / **Alt+W** | Select or cycle Track AI backbone weights under `vaila/models/ai_tracker/` (browse or download if missing) |
| **Track AI Shape** | Cycle tracking shape (`Point` / `Circle` / `Box`) with region descriptor |
| **Track AI Cfg** / **Ctrl+T** | Open AI Track TOML configuration card (windows, sigma, lr, jump frames, weights) |

### File Operations (buttons and keys)

| Key   | Action                                            |
| ----- | ------------------------------------------------- |
| **H** | Show help dialog                                  |
| **?** | Open **HTML** help in the default browser (`vaila/help/getpixelvideo.html`) |
| **Save / Load** | Bottom panel buttons (no dedicated save hotkey) |

### Other

| Key     | Action        |
| ------- | ------------- |
| **ESC** | Save and exit |

## Data Visualization

### MediaPipe Visualization

When loading MediaPipe data, the tool displays stick figures:

- **Landmarks:** Red dots for each detected point
- **Connections:** Green lines connecting related landmarks
- **Pose Structure:** Full body pose with head, arms, torso, and legs

### YOLO Tracking Visualization

When loading YOLO tracking data, the tool displays bounding boxes:

- **Bounding Boxes:** Colored rectangles around detected objects
- **Labels:** Object class and tracker ID displayed
- **Colors:** Unique colors for different tracker IDs
- **Confidence:** Detection confidence values shown

### vailá Standard Visualization

Standard point marker visualization:

- **Markers:** Green circles for each point
- **Numbers:** Marker IDs displayed next to points
- **Selection:** Compact orange outline ring for selected marker (no filled disc); tighter green core so the click pixel stays visible

## Persistence Mode

Persistence mode shows markers from previous frames, creating a visual "trail":

- **P:** Enables/disables persistence
- **1:** Decreases the number of displayed frames
- **2:** Increases the number of displayed frames
- **3:** Toggles between persistence modes (disabled → full → limited)

**Features:**

- Fading trails show marker movement
- Configurable number of frames to display
- Visual feedback for marker trajectories

## Saving and Loading

### Saving Options

#### Standard Save (Save button)

- **Format:** `frame, p0_x, p0_y, p1_x, p1_y, ...` (or sparse FIFA header when FIFA mode is on)
- **File:** `{video_name}_markers.csv`
- **Location:** Same directory as video file

In **FIFA mode**, the CSV header follows the **TOML** (`n_keypoints`, `start_keypoint`, `base_index`). Coordinates are written as **integers**; unmarked slots stay empty.

**Example (FIFA, `n_keypoints=8`, `start_keypoint=5`, `base_index=0`):**

```csv
frame,p5_x,p5_y,p6_x,p6_y,p7_x,p7_y,p8_x,p8_y,p9_x,p9_y,p10_x,p10_y,p11_x,p11_y,p12_x,p12_y
120,,,,1020,410,1005,398,,,,,,,,,
121,,,,1018,409,1003,397,,,,,,,,,
```

**Example (same idea, `base_index=1`):**

```csv
frame,p6_x,p6_y,p7_x,p7_y,p8_x,p8_y,p9_x,p9_y,p10_x,p10_y,p11_x,p11_y,p12_x,p12_y,p13_x,p13_y
120,,,,1020,410,1005,398,,,,,,,,,
```

#### 1 Line Save

- **Format:** one row, `frame, p0_x, p0_y, p1_x, p1_y, ...`, whole pixels; an empty
  point is left blank. `frame` is the frame of the first point (0-based).
- **File:** `{video_name}_markers_1_line.csv`, next to the video open when you save.
- **Companion:** `{video_name}_markers_1_line.toml` lists, for every point, the video
  and frame it was clicked in and its exact x/y. **Load** uses it to bring the points
  back as they were; if the CSV was edited by hand afterwards, the CSV wins.
- **Use:** pixel file for `dlt2d.py` / `dlt3d.py`; also paths and contours.

#### Sequential Save

- **Format:** `frame, p0_x, p0_y, p1_x, p1_y, ...`
- **File:** `{video_name}_markers_sequential.csv`
- **Use:** For multiple point annotations

#### Labeling Save (Bounding Box Mode)

- **Format:** Structured dataset with images and JSON annotations
- **Directory:** New dataset: `dataset_YYYYMMDD_HHMMSS/` (same folder as video). To reuse one dataset for multiple videos: F7 → select existing `data.yaml` → next F5 appends.
- **Structure:** train/val/test with images/ and labels/
- **Use:** For creating Machine Learning datasets (object detection)
- **Activation:** Save when Labeling mode is active (F5). Use F8 to open another video without closing the app.

#### Pose dataset save (YOLO-pose) — **F9**

- **Format:** Ultralytics YOLO-pose labels (`.txt` per image: `cls cx cy w h` + `kp_x kp_y v` × Nkp)
- **Directory:** New: `vaila_dataset_YYYYMMDD_HHMMSS/` beside the video; append: set target with **F7** or `--dataset` before **F9**
- **Structure:** Same split layout as detection export (`train/val/test`, `images/`, `labels/`), plus `data.yaml` with `kpt_shape` and `names`
- **Use:** Retraining pose networks (e.g. soccer field keypoints)
- **Activation:** Press **F9** when at least one frame has markers

#### Save ML dataset (pose|detect + PNG split + all_labels) — **Button or Ctrl+E**

1. Prompt: `1=pose` (markers → keypoints) or `2=detect` (each marker → class box; labels from **Rename**).
2. Prompt: split ratios (`1=70/15/15`, …).
3. Writes Ultralytics `data.yaml` + `classes.txt` (and `ai_tracker_train.json`).
4. Same folder trains via Markerless 2D → **Train YOLOv26** or **Train AI Tracker**.

#### Rename marker slots — **Button or Ctrl+N**

Map `p0`, `p1`, … to COCO-80 names (`person`, `sports ball`, …) or custom tags before Save ML. Option 5 sets the pose object class (`current_label`).

#### Save ML dataset (legacy note)

Older docs referred only to pose PNG exports; detect mode and Rename were added in 0.4.4.

- Runs pose export with `train/val/test` split (same base flow as F9) and saves frame images as `.png`.
- Before export, choose one preset or type custom percentages:
  - **1 / Clássica:** `70% train`, `15% val`, `15% test`
  - **2 / Foco em treino:** `80% train`, `10% val`, `10% test`
  - **3 / Big Data:** `98% train`, `1% val`, `1% test`
  - **Custom:** type `train,val,test`, for example `75,15,10`.
- Also writes `all_labels/` inside the dataset with split-prefixed `.txt` copies (`train_...`, `val_...`, `test_...`) for quick didactic inspection.
- Works in normal and FIFA workflows.

### Loading Coordinates

- Click the **Load** button at any time
- **Auto-detection:** Automatically detects CSV format
- **Manual selection:** Choose format manually if needed

## Advanced Features

### Auto-detection

The tool automatically detects CSV format based on column structure:

- **MediaPipe:** Detects 'landmark' in column names
- **YOLO:** Detects 'Frame', 'Tracker ID', 'X_min' columns
- **vailá:** Detects 'frame' and 'p' pattern in columns

### Backup and Recovery

Built-in backup system for data safety:

- **Auto-backup:** Timestamped copies are written automatically before major edits (see `make_backup()` in the module)
- **Hidden history:** `.vaila_markers_history/<video_stem>/`
- **Retention:** Keeps the latest **100** backups per video stem
- **Reload coordinates:** Use the **Load** button and pick your CSV again (there is no dedicated “reload” hotkey — **L** toggles **Labeling** mode)

### Documentation Access

- **Quick Help:** Press **H** for the in-app overlay
- **HTML guide:** Press **?** (Help Web) to open `vaila/help/getpixelvideo.html` in your browser
- **Canonical docs:** `vaila/help/getpixelvideo.md` (Markdown) and `vaila/help/getpixelvideo.html` (browser)

## Tips and Best Practices

1. **Sequential mode (S/O):** first click fills the **selected** slot if it is empty (including kp **0**), then advances — pair with **TAB** / **Ctrl+G**
2. **1 Line mode** traces contours or paths in a single frame
3. **Automatic backups** run before marker removals and similar operations
4. **Use zoom** for precise placement on broadcast footage
5. **The A key** adds trailing empty slots when you need more indices than the video suggests
6. **Persistence mode** helps visualize motion across frames
7. **Auto-detection** works best with CSV files that match the documented column patterns
8. **FIFA:** keep the TOML beside each video under version control; treat `.vaila_markers_history/` as a local safety net, not the primary archive

## Troubleshooting

### Common Issues

#### Video Not Loading

- Check if video file is corrupted
- Ensure video format is supported (MP4, AVI, MOV, MKV)
- Verify file path doesn't contain special characters

#### CSV Format Not Detected

- Check CSV file structure matches expected format
- Use manual format selection if auto-detection fails
- Verify CSV file is not corrupted

#### Performance Issues

- Reduce video resolution for better performance
- Close other applications to free memory
- Use smaller zoom levels for large videos

#### Visualization Problems

- Ensure CSV data is in the correct format
- Check if coordinate values are within video dimensions
- Verify landmark connections for MediaPipe data

### Error Messages

| Error                       | Solution                               |
| --------------------------- | -------------------------------------- |
| "Error opening video file"  | Check video format and file integrity  |
| "No keypoint file selected" | Select a valid CSV file or start fresh |
| "Unknown format"            | Use manual format selection            |
| "Error loading coordinates" | Check CSV file format and structure    |

## Support and Documentation

- **In-app Help:** Press **H** for the overlay; **?** opens the HTML guide in a browser
- **Canonical docs:** `vaila/help/getpixelvideo.md` · `vaila/help/getpixelvideo.html`
- **Project repository:** https://github.com/vaila-multimodaltoolbox/vaila

## Version History

### Version 0.4.19 (7 December 2026) — Speed in m/s and km/h together, with a button

- New toolbar button **Spd** (top row, right after **FPS**; always there, with or without a Kick run). Each click goes **m/s · km/h → m/s → km/h → m/s · km/h** (default: both). The footer says the new state and the terminal prints `>> vaila/getpixelvideo: speed unit -> ...`.
- Speed values (Quick Measure velocity / acceleration badges, Kick metrics on the panel and above the players, ball speed, the mode-8 HUD) show **both units** (`11.2 m/s (40.3 km/h)`) or the one chosen. The Kick panel step-3 unit buttons (now three) and the toolbar button are the same state.
- `--speed-unit {both,m/s,km/h}` opens in that state; it survives **F8** (opening another video).
- Stored values, the results CSV and every export stay in **m/s**.

### Version 0.4.19 (6 December 2026) — Kick Measure: ball speed, own DLT, 3D export

- Kick panel: the ball is an **actor** (the **BALL** row above the people list, or a click on the ball in the video). Speed, **Position on the pitch** (x, y m) and distance to a person work for it, with a position on **every** frame (the flight frames that `ball_3d.csv` leaves empty come from the pixel track, marked `~`). While the ball is the active actor, a click on the video places it (marker p0) and the metrics and the export follow.

- Kick panel step 3: metric **Ball speed** (no person needed, written next to the ball) and **Ball track → plane**, which puts the whole ball track into the plane of the line of mode `8` (s, z, 3D speed, acceleration with no click per frame).
- Kick panel step 1: **Load DLT2D / DLT3D...** loads a fixed-camera `.dlt3d` / `.dlt2d` (one row) or a per-frame file for the free measures; **Back to the run camera** undoes it.
- Export: when the run has no `<stem>_3d_*` folder, the newest one next to the video is used or you pick it; a failed export no longer leaves an empty `processed_kickmeasure_*` folder.

### Version 0.4.19 (4 December 2026) — Frame bar reaches the last frame; file name and FPS in the title

- The window title now starts with the **video file name and its FPS**: `vailá getpixelvideo — clip.mp4 · 29.97 fps — Update: … Version: …`. The folder is not shown; an image-sequence folder shows its own name. The title follows the FPS you set with **I** and survives resizing.
- The frame bar (scrub slider) maps frame 0 to its left end and the **last frame to its right end**. Before, the last frame was drawn at `(N − 1) / N` of the bar, so the thumb stopped one frame short of the end (a 44-frame clip on a 2352 px bar stopped 54 px short). The thumb, the click, the drag and the marker strip above the bar share the new map. Play and the frame numbering are unchanged.

### Version 0.4.19 (23 November 2026) — Kick Measure

- `--kick-run DIR`, **Tpl: → K** and **Kick SAM** open a FreeKiki `kick_analysis_*` folder: one `camera3d` calibration per frame, and only the pitch lines are drawn; a step panel (Calib, Layers, Metrics, Export) switches on boxes, pose, ball and labels, measures per person and exports to mkvis3d and Blender. Hover `Real: (x, y) m`.
- MEASURE keys **7** height, **8** plane of the line (with `s`, `z`, speed and acceleration in the HUD), **9** event time, **0** ball spin, **,** arc / curve, **.** height line. See [kick_measure.md](kick_measure.md).
- The **H** help lists the new keys in English and Portuguese.

### Version 0.4.19 (16 November 2026) — REF3D template `[videos]` and clearer defaults

- REF3D blank template (**N**) explains every key in comments; default pole is
  `marks = [0, 0.25, 0.5, 0.75, 1]` on `rect = [1.4, 5]`.
- Optional `[videos]` table: `"file.mp4" = [x, y]` (a floor position of the pole/triad).
  With REF3D + **T**, clicks in that video go to that corner's points, not to p0.
- Illustrated guide and REF3D builder help document the table and the two multi-video
  workflows (`[videos]` vs list order + F8).
- REF3D **Save** already wrote the `.dlt3d`; the banner and the terminal now say it is
  final ("ready for Rec3D"; same format and equations as **Make DLT3D**), so that step is
  not repeated.

### Version 0.4.18 (15 November 2026) — 1 Line mode: right click, and one row from several videos

- **UI:** with 1 Line mode on and points to carry, the F8 toolbar button reads
  **Add video** (was **Next video**).
- **Bug fix:** in 1 Line mode a right click did not remove the last point. It removed
  the first point of the frame instead, kept drawing it, and left its column blank in
  the CSV. Right click now removes the last point (or the one selected with TAB) and
  the next click takes that number again.
- **Bug fix:** saving in 1 Line mode with no points closed the window with an error.
- **New:** with 1 Line mode on, **F8** / **Add video** takes the points to another
  video, so one calibration row can be clicked over several videos; `--one-line CSV`
  opens a video with the points of a saved row. Points from other frames or videos
  show as cyan rings. Saving also writes a `.toml` with the video and frame of every
  point.
- TAB walks every point of the row; a click with a point selected re-places it.
- The help page named the wrong file for the 1 Line save.
- **New: REF3D builder** (button **REF3D**, Shift+R, CALIB option 4): box, pole or
  triad template from your measures, a side panel with the points and a 3D sketch,
  the DLT3D solved at each click with the projection of every point and the fx / fy
  check, and Save writing `.ref3d`, pixels and `.dlt3d` together
  (`vaila/ref3d_builder.py`, also a command line).
- **New:** toolbar button **Open** (F8) to open another video; **H** help redone:
  "what to do now" steps for the current mode, key / button / description in columns,
  English and Portuguese (**L**), digit keys jump to a section; every toolbar button
  shows what it does and its key when the mouse is over it.
- **Bug fix:** Ctrl+M did not open the AI Track model dialog (M took it first).
- REF3D panel: **Hide panel** / **Show panel** button; the 3D sketch now draws a
  right-handed system (X × Y = Z; it had X and Y swapped).
- Illustrated REF3D calibration guide (`ref3d_guide.html`, EN and PT) with schematic
  drawings; **F1** with REF3D on, or the **Guide** button of the panel, opens it.
- REF3D measures in a template file: **N** writes `ref3d_template.toml` next to the video
  and opens it in the editor, **T** (Enter) loads it; CLI `--new-template` /
  `--template-file`.

### Version 0.4.15 (06 November 2026) — Frame numbers in videos with dropped frames

- Paused, stepping, and playing use the same timestamp frame number; seeks right after a gap land on the right frame.
- A paused frame is decoded once and redrawn from memory.

### Version 0.4.10 (19 October 2026) — MEASURE Level+Tape, Clear, Undo/Redo

- Digit **6** Level: green image-space H+V laser guide at the origin click; second click snaps to the nearer axis and reports calibrated length (tape).
- Toolbar **Clear** / Backspace wipe MEASURE draft, points, and drawn results (calibration kept).
- `Ctrl+Z` / `Ctrl+Y` undo/redo measure actions while MEASURE is on (INSERT marker undo unchanged when MEASURE is off).

### Version 0.4.8 (07 October 2026) — Still images for measurement

- Open a single still or a sequence of png, jpg, jpeg, bmp, tif, tiff, or webp
  (file picker, F8, `-f`, `-d`, `--sequence`). CALIB and MEASURE use the same
  one-frame path as PNG.
- JPEG, TIFF, and WebP with an EXIF orientation tag open in the gallery orientation.

### Version 0.4.7 (05 October 2026) — Guided Line and Plane calibration

- CALIB modes **1 Line** and **2 Plane** now show named points, a live next-edge
  preview, and persistent instructions directly over the video.
- Completed calibration edges identify `LENGTH`, `WIDTH`, and `HEIGHT`, so the
  values requested by the dialogs map visibly to the drawing.
- The completed geometry remains editable until **Enter** confirms it; right-click
  undoes the last point, and cancelled or invalid measurements keep the draft.

### Version 0.4.6 (30 September 2026) — FreeKiki correction from Load; AV1 videos open through an H.264 copy

**FreeKiki correction from Load**

- **Tpl: → L = FreeKiki Load**, the **Load run folder** button of the FreeKiki panel, or `--freekiki-run DIR`,
  opens a freekiki detect run.
- The FreeKiki panel and point list (bottom-left) are semi-transparent, so the pitch behind stays visible.
  - Point at the run or batch folder only: open it in the browser and press **Enter** (or type its path). A batch
    asks which video.
  - It opens the original video (found from the run's README, or next to the run if moved) in correction mode.
- **Load** on the run's `field_kps_getpixelvideo.csv` does the same for the video already open.
- The predicted 49 points appear as editable drafts, in INSERT mode.
- **Right-click** picks a point or ghost; **left-click** places it.
- **Del** / **Del Range** mark a point that is inside the picture but not visible.
- **Compact review toolbar:** 5 compact buttons in the bottom panel: **Load run**, **Frame OK (F3)**, **Ghost (F10)**, **Next (PgDn)**, and **Save (F9)**.
- **F9 Save (or panel Save button):** prompts to choose **Full** (1) or **Lite** (2):
  - **Full mode (1):** writes all frames (human corrections + uncorrected AI predictions) to train on full footage (default folder `freekiki_full_<video>`).
  - **Lite mode (2):** writes only human-completed frames (default folder `freekiki_corrections_<video>`).
- Add that folder in FreeKiki → Train → **Corrections** (`--add-dataset`).

**AV1 videos**

- OpenCV's bundled FFmpeg has no software AV1 decoder, so AV1 videos (e.g.
  YouTube downloads) opened but every frame read failed
  (`[av1] Your platform doesn't support hardware accelerated AV1 decoding`).
- On open, getpixelvideo checks that the first frame decodes. If it does
  not, a dialog offers an H.264 copy beside the source
  (`<name>_h264.mp4`, made with the system FFmpeg). It keeps every frame and
  timestamp, copies the audio and leaves the original unchanged.
- The copy is opened and used for the marker CSVs. An existing readable copy
  is reused without asking.

### Version 0.4.5 (23 September 2026) — AI Track occlusion fallback; AI-Track checkpoints survive reinstall

- **Occlusion ride-through:** when a passing occluder, motion blur, or a fast background change makes AI Track reject a frame's candidate match, the tracker now reports a Kalman-predicted position instead of leaving a gap — but only through a short streak (≤5 consecutive rejects) and only while the prediction's covariance stays tight (trace ≤ 400 px²). Past that, tracking freezes and falls back to the existing "AI Track lost — click marker to re-anchor" flow. The fallback point is never blended into the adaptive template and never counts as a confident match.
- **Installer fix:** `vaila/models/ai_tracker/` (trained backbone weights and any retrained discriminator state) now survives a profile-mode reinstall on Linux, macOS, and Windows — backed up before the wipe, restored after the copy, the same protective intent as the existing `.venv` exclusion.

### Version 0.4.4 (18 September 2026, patched 22 September 2026) — AI Track weights under `vaila/models/ai_tracker/`; Lock selection fix

- Backbone weights no longer silent-download into `~/.cache/torch/hub/checkpoints/`. Canonical home is `vaila/models/ai_tracker/{variant}_imagenet.pth`. Missing weights prompt **browse** or **download clean official ImageNet** into that folder; hub-cache hits are migrated once into `ai_tracker/`.
- **Bug fix (21 September 2026):** right-click delete no longer bumps the selected marker off an unmeasured, out-of-range index while **Lock (B)** is active. A locked selection now stays pinned to the marker you locked, even if that marker has no point yet in the current frame.
- **Bug fix (22 September 2026):** the lock invariant is now re-asserted once per frame tick in the main loop, not only inside the right-click delete handler — plain frame navigation (e.g. jumping back to a frame where the locked marker has no data yet) can no longer desync the selection away from the locked marker.
- **Bug fix (22 September 2026):** in one-line marker mode, adding a new marker (`a` key) could get silently reverted to an earlier marker on the very next frame tick — even before Lock was clicked — because the lock-invariant clamp compared the new marker's global list index against the *count* of markers in the current frame instead of checking whether that marker was actually present there. Fixed with a dedicated membership-based clamp (`clamp_selected_marker_index_sparse`) for one-line mode.

### Version 0.4.3 (16 September 2026) — Geo Homog wizard + topology/DLT impute + CALIB dialog layout + Tpl catalog

- **Geo Homog prompts:** mode TOML profile (tatame / soccer / browse + marker→geom map + optional W×H resize) or generic rectangle (4 corner IDs + width/height). Session files go to `processed_geom_<timestamp>/` with an **edit pause** before the tracker runs.
- **Imputation:** measured pixels locked; missing points from topology midpoints / line intersections, then per-frame DLT2D on visible points only (no RANSAC/PCHIP rewrite of existing markers).
- **Always writes** `debug_projected_wireframe.mp4` from the GUI (`--debug-viz`); live overlay from resolved marker pixels (**Shift+G**); optional save to `*_markers.csv`.
- **CALIB dialogs:** option lists (mode + scope) drawn as one option per line so they fit the pygame window.
- **Tpl catalog:** `Tpl:` opens a column dialog listing Free, Soccer-Kiki, and all pose/hand presets from `vaila/skeletons/` (SAM3D70, Sapiens308, OpenPose, Halpe, …). Pitch-guide button caption is `Soccer-Kiki` (no FIFA).

### Version 0.4.2 (15 September 2026) — VISUAL / INSERT + Undo / Restore

- **VISUAL** (default on open): browse, Load, Save, navigate — marker clicks and edit keys blocked (`VISUAL — Ctrl+I to edit`).
- **INSERT**: `Ctrl+I` or the **VISUAL/INSERT** toolbar button enables normal marking.
- **Ctrl+Z**: in-memory undo stack (depth 50) for discrete marker/bbox edits.
- **Restore**: revert to session-open snapshot, refreshed after each successful Save; discarded on quit.

### Version 0.4.1 (15 September 2026) — Compact active marker + Geo Homog / AI Track

- **Smaller active marker overlay:** selected slot uses a thin orange outline (r≈5) and a tighter green core (r=2) instead of a filled orange disc (r=7); Lock cyan/white rings shrunk (≈7/9 vs 11/14) so the click pixel and nearby image detail stay visible.
- **New Geo Homog button** (toolbar): launches the standalone `vaila/planar_geometry_tracker.py` module on the current marker CSV against a chosen target-geometry TOML profile — planar homography per frame (RANSAC), occluded-marker imputation, unclipped FOV extrapolation, wireframe projection. See [planar_geometry_tracker.md](planar_geometry_tracker.md).
- **AI Track: trajectory-plausibility guard ahead of manually-measured frames.** Live tracking toward a frame already measured manually for the same marker now checks each new candidate against the straight-line path to that upcoming anchor and rejects one that strays too far off it — fixes the lateral-false-match failure mode (fast acceleration + motion blur + a large background change) that could previously run tracking off-target through an unmeasured gap.
- **AI Track (`ai_tracker.py`): scene-change distrust.** A large global appearance shift between frames (e.g. background polarity flip) no longer lets a marginally-scored candidate slip through; only a confidently-scored match is trusted during such a shift. Confident matches on ordinary frames are unaffected.
- Status toast on AI Track ON no longer names the marker index (`m{n}`); the on-screen legend no longer says "(tracking/armed)" — button color (green = active, red = off) already conveyed the state.

### Version 0.4.0 (14 September 2026) — Window title + centered letterbox

- Synced window-title build stamp with global *vailá* `0.4.0` (was stale `0.3.137`).
- Restored window caption after the pygame file dialog (no longer stuck on `Select File`).
- Letterbox-centers fitted media so markers can be placed outside the frame on the left/top as well as right/bottom.
- Removed the Version HUD overlay inside the video area; version/date live only in the window title.
- Toolbar / control-panel buttons respond only to left-click (primary tap); middle/right no longer fire UI actions (FIFA TOML via `K`, Guide map via `V`, Track AI Cfg via `Cfg` / Ctrl+T).
- Marker **Lock** is no longer cleared when AI Track or Deep turns OFF — unlock only with **B** or the **Lock** button (reverts the 0.3.143 auto-release on Track AI OFF).
- **Deep** is no longer a standalone `Deep: ON/OFF` button; it is a checkbox glued to the right of **AI Track**.
- Green `M<n>:X · other:Y · click strip` count moved from the bottom info row (over Go KP / Lock / …) to the **top-right** of the control panel.

### Version 0.3.143 (14 September 2026) — Marker lock auto-release on Track AI OFF

- **Fixed: batch "block" (Shift+T / Shift-click Track AI) always targeted marker 0 after any prior live AI Track session.** Turning **AI Track** ON auto-locks the target marker (since 0.3.141); turning it OFF never released that lock, so `selected_marker_idx` stayed pinned to whichever marker was tracked first (usually marker 0) — TAB, **Go KP**, and clicking another marker were all silently blocked ("LOCKED — unlock with B or Lock button"), and every subsequent batch/RTS run kept re-targeting that same stuck marker no matter which one the user selected. Track AI OFF now clears the auto-lock automatically, so the next block runs on whichever marker is actually selected. Manual locking (**B** key / **Lock** button) is unaffected — it still pins deliberately until you unlock it yourself.

### Version 0.3.142 (14 September 2026) — Evident Lock + Gap Fill

- **Lock (B) is high-visibility:** blue **Lock (B)** when unlocked, amber **LOCKED Mn (B)** when locked, with a cyan ring on the selected marker in the video.
- **New Gap Fill button** (next to Del Range): fills interior marker gaps with **Kalman/RTS** (default) or **linear** interpolation — reuses `RTSSmoother` / the same prediction family as AI Track batch and `interp_smooth_split`. Existing anchors are never overwritten; `max_gap` skips huge holes.

### Version 0.3.141 (14 September 2026) — Marker Lock button + AI Track pin

- **Discoverable `Lock` button** next to **Go KP** (same as **B** key). Pins the selected marker so edits and tracking stay on one slot.
- **Stronger lock:** while locked, **TAB** / **SHIFT+TAB**, **Go KP** / **Ctrl+G**, and sequential-mode advance no longer change selection; **AI Track** will not retarget another marker mid-run.
- **AI Track auto-lock:** enabling live AI Track locks the target marker automatically (unlock with **B** or **Lock**). Status line shows `Marker: N [LOCKED]` in amber.

### Version 0.3.140 (14 September 2026) — AI Track responsiveness fix

- **AI Track buttons no longer trigger the OS "App Not Responding" dialog.** Activating Track AI, switching backbone weights (Ctrl+W / Alt+W), or turning on Deep NN mid-session can build a torch model and, on first use of a variant, download its pretrained weights — this can take a few seconds up to over a minute. That work now runs on a background thread while the window keeps pumping events and shows an animated "Loading..." status banner, so the window manager sees the app as alive the whole time instead of flagging it as frozen. Nothing about tracking behavior changed — same init logic, just no longer blocking the event loop while it runs.

### Version 0.3.140 (14 September 2026)

- **New `B` key: lock/unlock the selected marker.** Fixes a frame-by-frame cleanup annoyance: deleting a marker with **R** always moved the selection back one slot (e.g. deleting marker id 1 left marker id 0 selected), so stepping to the next frame and pressing **R** again deleted the wrong marker instead of continuing to clean up the same id. With the selection locked (**B**), **R** still deletes the marker in the current frame but leaves `selected_marker_idx` untouched, so repeated frame-step + **R** keeps removing the *same* marker id across consecutive frames until unlocked.

### Version 0.3.140 (13 September 2026)

- **Marker timeline strip now per-marker.** Green fill = frames where the *currently selected* marker slot has a coordinate; blue = frames where a *different* marker slot has one. Previously the strip only tracked "any marker present", so a second/third tracked marker's frames stayed invisible behind the first marker's green fill. Switching marker (`TAB`/`SHIFT+TAB`) recolors the strip for the newly selected slot; the counter reads `M<n>:X · other:Y` when multiple markers have coverage.
- **In-app help (`H` key) updated:** documents all four selectable AI Track backbones (`Ctrl+W`/`Alt+W`, or `resnet_variant` set directly in the Cfg profile TOML) and the new per-marker timeline coloring — previously only mentioned ResNet-50.
- **`Ctrl+W`/`Alt+W` now cycles every backbone, not just ones already downloaded.** Previously, cycling only visited local checkpoint files in `vaila/models/ai_tracker/` — on a machine with only `resnet50_imagenet.pth` present, the button could never reach ResNet152/MobileNetV3-Small/EfficientNet-B0 at all (it silently fell back to `resnet50`). Each of the four backbones now gets one cycle stop even with no local file: selecting one with nothing downloaded yet loads it via Torch Hub's default pretrained weights automatically (first use only; cached afterward). Order: ResNet50 → ResNet152 → MobileNetV3-Small → EfficientNet-B0 → custom file browser → repeat.

### Version 0.3.139 (13 September 2026)

- **AI Track: multi-backbone cascade.** `resnet_variant` now also accepts `mobilenet_v3_small` and `efficientnet_b0` (lighter, CPU-friendly alternatives to ResNet50/ResNet152), discovered via the same local-checkpoint filename convention and cycled by the `Weights (W)` button. Default primary backbone stays `resnet50` — no behavior change for existing profiles.
- **Opt-in confidence-based fallback:** new TOML-only `fallback_variant`/`fallback_threshold` fields on the AI Track profile. When `fallback_variant` names a second backbone, frames scoring below `fallback_threshold` are re-scored with it and the higher-scoring result is adopted. Disabled by default (`fallback_variant=""`); only the *primary* backbone's embedding ever feeds the online discriminator, so enabling a fallback never changes checkpoint compatibility.

### Version 0.3.127 (07 September 2026)

- **Manual video FPS:** automatic metadata detection remains the default; **I** and the new **FPS … Hz** toolbar button open the same manual override dialog. Decimal and fractional frequencies are accepted, and the result is synchronized with Quick Measure velocity/acceleration.
- **Full-width Mode Controls:** the HTML help card now spans the complete controls grid for readable key/action descriptions.
- **Matrix-friendly Quick Measure results:** each result occupies one row, with each point ID, frame, pixel coordinate, and calibrated coordinate in a separate `point_N_*` column. Packed space/comma fields were removed.

### Version 0.3.124 (06 September 2026)

- **Quick Measure calibration first (Kinovea-style).** `Q` / **QMeas** now begins with a calibration built from clicks: *Line* (2 clicks on a segment of known length + the typed length) or *Plane* (4 clicks around a known rectangle + typed width/height, solved as an 8-parameter DLT2D homography); `0` skips it and keeps pixels. Free measuring starts only after the calibration is accepted, and the status bar reports each click in calibrated units.
- **Calibrated point CSVs.** `S` in the Quick Measure submenu writes `processed_quickmeasure_<timestamp>/` next to the video with the points CSV (`point_id, frame, x_px, y_px, x_real, y_real, unit, calibration_kind`), a calibration CSV (mode, unit, typed measures, calibration clicks, DLT2D parameters) and a results CSV.
- **Recompute without the video.** `uv run python -m vaila.quickmeasure --points-csv POINTS.csv --measure distance|area|velocity|acceleration [--fps N] [--point-ids 1,2] [--out results.csv]` derives measurements from the saved calibrated points file; the GUI prints the equivalent `>>` command on save.
- **QMeas toolbar button** (0.3.123) and soccerfield Guide loading `soccerfield_kiki.csv` remain unchanged.

### Version 0.3.62 (24 June 2026)

- **Detection vs pose guidance + guard.** The in-app help now has a "DETECTION vs POSE" section explaining that the F9 pose export builds ONE object per frame (your markers become its keypoints) and is NOT how you detect N separate people. To detect/track N people/objects, keep the boxes and export a detection dataset, or convert a SAM3 export directly with `python -m vaila.sam_to_yolo`. When you press F9 right after converting SAM3 bboxes to markers, getpixelvideo now prints a terminal WARNING pointing to `vaila.sam_to_yolo`.

### Version 0.3.56 (23 June 2026)

- YOLO detection and pose dataset exports now print the exact `data.yaml` path and a `uv run python -m vaila.yolotrain --dry-run` command after writing the YAML. The F9 pose export success message also includes the YAML path so the trainer GUI/CLI handoff is explicit.

### Version 0.3.55 (15 June 2026)

- **Save no longer freezes the GUI after loading SAM3/YOLO bboxes.** When the
  smart loader converts bboxes into markers (anchor center / bottom / top /
  left / right), the **Save** button now writes a regular vailá
  ``*_markers.csv`` via the vectorised ``save_coordinates`` instead of
  re-routing through ``export_labeling_dataset`` (which extracts every
  annotated frame to disk and froze the pygame loop for tens of minutes on
  long broadcast clips).
- ``save_coordinates`` is now **vectorised**: NumPy bulk assignment replaces
  the per-cell ``df.at[]`` loop. A 16 693-frame clip with 62 SAM3 obj_ids
  (~248 K bboxes) now writes in ~0.5 s instead of minutes.
- New "Saving…" banner is painted **before** any long save begins, so the
  GUI clearly signals work-in-progress and users no longer assume it's hung.
- **Terminal progress feedback** for the slow ML dataset writers
  (``export_labeling_dataset``, ``export_pose_dataset``,
  ``_export_all_labels_view``): each writer prints a `>> vaila/getpixelvideo`
  banner with the destination, frame count and split breakdown, then shows a
  `tqdm` progress bar per split (train / val / test) so the user can see
  frames-per-second and an ETA. While the pygame window appears frozen
  (Python is blocked writing thousands of files), the terminal makes it
  obvious that work is in progress. Square-bracket prefixes are avoided in
  the banner because `absl` logging (installed by mediapipe / opencv) eats
  `[...]` tags from stdout.
- Bbox dataset export (YOLO) still available when bboxes are kept as overlay
  only (anchor prompt answered with Enter).

### Version 0.3.54 (15 June 2026)

- SAM3/YOLO tracking bbox loader adds overlay choices: colored boxes only, ID only, or ID + confidence.
- Save button exports loaded tracking bboxes as a YOLO detection dataset when Labeling mode is not active.
- SAM IDs stay as tracking IDs instead of duplicating in labels or becoming one detection class per ID.

### Version 0.3.46 (10 June 2026)

- **Help updated:** added `[` / `]` playback speed keys to all documentation; corrected `R`/`D` key descriptions (both remove the **selected** marker in the current frame); added `W` (Swap dialog) to Mode Controls table.

### Version 0.6.0 (April 2026)

- **FIFA labeling:** TOML-driven `n_keypoints` / `start_keypoint` / `base_index` (**K** or **FIFA** button); default **31** FIFA field KPs in vailá; sparse integer CSV; `--fifa-dataset` / `--fifa` CLI
- **`FIFA`** button in the control cluster; **F7** accepts vailá and FIFA dataset layouts
- Reference geometry: `vaila/models/soccerfield_ref3d_fifa_dataset.csv` (and related dataset metadata)
- **Guide (`G`):** visual overlay (FIFA field or pose skeleton); **`V`** toggles the reference map
- **Sequential mode:** fills the **selected** empty slot first (including index **0**), then advances
- **Ctrl+G** (Go KP), **Ctrl+E** / Save ML, `.vaila_markers_history/` backups (100 newest per video)

### Version 0.5.0 (April 2026)

- **F9 — YOLO-pose dataset export** from clicked markers (train/val/test, `data.yaml` with `kpt_shape` and `flip_idx`)
- Multi-video append via existing **F7** dataset folder + **F8** new video; optional **`--dataset`** on CLI
- Writes `<video_stem>_pose_project.json` alongside exports for reproducibility
- In-app help (H) updated with Pose dataset + F9

### Version 0.3.0 (January 2026)

- Added Labeling Mode (Bounding Boxes) for creating Machine Learning datasets
- Implemented structured dataset export (train/val/test)
- Dataset naming: new exports use `dataset_YYYYMMDD_HHMMSS/`; load existing via F7 to append (multi-video)
- Added F8: Open another video without closing the app (keeps dataset; auto-loads project when present)
- Added "Labeling" button to interface
- Enhanced help dialog with detailed labeling mode instructions
- **Improvements:**
  - F5/F6: Save/Load Labeling Project (JSON). F7: Load dataset folder (next Save appends). F8: Open another video.
  - Added ability to Rename object labels (N key)
  - Added Scrolling to Help Dialog
  - Improved Linux compatibility (pygame file browser for Dataset/Open video; no Tkinter for dialogs on Linux)

### Version 0.0.8 (27 July 2025)

- Added support for multiple CSV formats (MediaPipe, YOLO tracking, vailá standard)
- Implemented auto-detection of CSV format
- Added visualization for MediaPipe stick figures and YOLO bounding boxes
- Created comprehensive HTML documentation
- Added quick access to full documentation via 'D' key
- Improved help dialog with format information
- Enhanced error handling and user feedback

### Previous Versions

- Version 0.0.7: Basic functionality with zoom and marker modes
- Version 0.0.6: Initial implementation with video navigation


FreeKiki correction: Delete marks only the selected keypoint in the current frame as not visible (Undo supported). Save the session with F4 or close normally. Reopen the original video and Load the original detect CSV/folder, or the corrected dataset/session.json: saved corrections, hidden points, review states and the last frame/keypoint are restored automatically. F9 exports reviewed frames; F4 also preserves unfinished drafts.

### Moving-camera DLT2D calibration

In **CALIB → L**, a DLT2D file with one data row per video frame automatically
loads per-frame calibration. Rows map by position: the first data row calibrates
the first video frame, regardless of the identifiers in the `frame` column.
The file must contain a frame column and eight finite numeric coefficients
(`L1…L8` or the usual vailá parameter headers). A single row keeps the fixed
calibration scope dialog. Other row counts are rejected without replacing the
current calibration. Cursor coordinates and measurements use each frame's
calibration; the sequence is saved once after loading. Exported DLT2D frame
identifiers retain the existing convention (1-based per-frame, 0 for default).
Video and calibration must already be synchronized and describe the same plane.
