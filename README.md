# _vailá_ - Multimodal Toolbox

**App version (GUI/CLI banner):** 0.4.19 (see `vaila.py`). **Package version:** 0.4.19 (`[project].version` in `pyproject.toml`). **Python:** 3.12.x (pinned in-repo for `uv`).

**Last updated:** 2026-12-23

<p align="center">
  <img src="docs/images/vaila.png" alt="vailá Logo" width="300"/>
</p>

<p align="center">
  <a href="https://github.com/vaila-multimodaltoolbox/vaila/actions/workflows/tests.yml"><img src="https://github.com/vaila-multimodaltoolbox/vaila/actions/workflows/tests.yml/badge.svg" alt="Tests"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-AGPL_v3-blue.svg" alt="License: AGPL v3"/></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.12-blue.svg" alt="Python 3.12"/></a>
  <a href="https://arxiv.org/abs/2410.07238"><img src="https://img.shields.io/badge/arXiv-2410.07238-b31b1b.svg" alt="arXiv 2410.07238"/></a>
  <!-- Zenodo DOI badge: add after the v0.4.18 release is archived by Zenodo. -->
</p>

_vailá_ (Versatile Anarcho Integrated Liberation Ánalysis) is an open-source Python toolbox for
biomechanics. It connects video preparation and synchronization, markerless and manual tracking,
camera calibration and 2D/3D reconstruction, and the processing of force-plate, EMG, IMU,
motion-capture and GNSS recordings. A Tkinter launcher opens each module, and most modules also
run from the command line. Intermediate results are plain CSV, C3D and calibration files, so each
stage can be inspected, corrected and run again.

### Key features

- **Video:** cutting, compression, stabilization, distortion correction and synchronization by
  events, with CSV maps that separate original from interpolated frames.
- **Tracking and review:** optional MediaPipe, YOLO, SAM 3 and Sapiens2 backends; GetPixelVideo
  loads their outputs for point-by-point review, correction and gap filling.
- **Calibration and reconstruction:** DLT2D/DLT3D with fixed or per-frame parameters (moving
  cameras), soccer-field calibration, triangulation from the cameras that see each marker, and
  CSV/C3D/BVH export.
- **Sensors:** force plate (centre of pressure, ground reaction force), EMG, IMU, marker clusters,
  GNSS/GPS and heart rate/ECG.
- **Task analyses:** Timed Up and Go (`tugturn`), sit-to-stand (`sit2stand`), vertical jump,
  markerless walkway gait and treadmill load cells.
- **GUI and CLI:** applicable GUI dialogs print the equivalent command so a run can be repeated
  without the window.

### Quick start

```bash
git clone https://github.com/vaila-multimodaltoolbox/vaila.git
cd vaila
uv sync            # CPU and macOS; NVIDIA GPU: uv sync --no-group cpu --group cuda
bash bin/install_vaila_command.sh   # once; Windows: pwsh bin/install_vaila_command.ps1
vaila
```

The installers in [Install Now](#-install-now-one-line) do the same and also create shortcuts.
`vaila` runs the Python of `.venv` directly, so it never re-syncs the environment. For the
`uv run` examples below, NVIDIA machines need `--no-sync` (or `export UV_NO_SYNC=1`) to keep the CUDA wheels.

### Reproduce the examples

Sample data ship in `tests/`. Each command writes to a new folder and leaves `tests/` unchanged.

DLT3D calibration of eight cameras and 3D reconstruction of a static reference object:

```bash
cp -r tests/DLT3D_and_Rec3d /tmp/vaila_dlt && D=/tmp/vaila_dlt
for c in "$D"/pixelcorrds/c0*_markers_1_line.csv; do
  uv run python -m vaila.dlt3d --pixel "$c" --real "$D"/ref3d_realworld/ref3d_realworld_format1.ref3d
done
uv run python -m vaila.rec3d_one_dlt3d --dlt3d "$D"/pixelcorrds/*.dlt3d \
  --pixels "$D"/pixelcorrds/*.csv --fps 100 --output "$D"/out
```

Timed Up and Go from 3D markerless coordinates (phases, gait events, coordination, HTML report):

```bash
uv run python -m vaila.tugturn -i tests/tugturn/s26_m1_t1.csv \
  -c tests/tugturn/s26_m1_t1.toml -o /tmp/vaila_tugturn
```

Sit-to-stand from force-platform data (phases, tables and plots):

```bash
uv run python -m vaila.sit2stand tests/Force_Plate/sit2stand/config_sit2stand.toml \
  tests/Force_Plate/sit2stand /tmp/vaila_sit2stand
```

On a desktop CPU these take about 1 s, 20 s and 2 s. To cite _vailá_, see
[Citing _vailá_](#citing-vailá) or GitHub's **Cite this repository** button (`CITATION.cff`).

<div align="center">
  <table>
    <tr>
      <th>Operating System</th>
      <th>Installation Method</th>
      <th>Status</th>
    </tr>
    <tr>
      <td><strong>🪟 Windows</strong></td>
      <td>uv (Recommended)</td>
      <td>✅ Ready</td>
    </tr>
    <tr>
      <td><strong>🐧 Linux</strong></td>
      <td>uv (Recommended)</td>
      <td>✅ Ready</td>
    </tr>
    <tr>
      <td><strong>🍎 macOS</strong></td>
      <td>uv (Recommended)</td>
      <td>✅ Ready</td>
    </tr>
  </table>
</div>

## ⚡ Install Now (One-Line)

Install _vaila_ with a single command!

Linux and macOS use the **same command shape** — only the script name changes
(`install_vaila_linux.sh` vs `install_vaila_mac.sh`). Pick `curl` **or** `wget`,
whichever your machine has:

**🐧 Linux:**

```bash
# with curl
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/vaila-multimodaltoolbox/vaila/main/install_vaila_linux.sh)"

# with wget
/bin/bash -c "$(wget -qO- https://raw.githubusercontent.com/vaila-multimodaltoolbox/vaila/main/install_vaila_linux.sh)"
```

**🍎 macOS:**

```bash
# with curl (preinstalled on macOS)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/vaila-multimodaltoolbox/vaila/main/install_vaila_mac.sh)"

# with wget (macOS has no wget by default: brew install wget)
/bin/bash -c "$(wget -qO- https://raw.githubusercontent.com/vaila-multimodaltoolbox/vaila/main/install_vaila_mac.sh)"
```

> Use the `/bin/bash -c "$(...)"` form, **not** `... | bash`. When the script is
> piped into `bash` it also *owns* stdin, so the installer's interactive questions
> (install location, profile, GPU/SAM 3/Sapiens2 choices) read EOF and silently
> fall back to the defaults. With `"$(...)"` the terminal stays connected and the
> prompts work.

> Run from an empty folder, the one-liner clones *vailá* into a temporary
> directory and then installs it as `./vaila` inside the directory you launched
> it from, so nothing is written next to your own files. Choosing `[2] User
> Profile` installs to `~/vaila` instead.

**Already cloned the repo?** Prefer the local script (keeps `uv.lock` / `git pull` clean) — again identical on both systems:

```bash
cd path/to/vaila

# Linux
chmod +x install_vaila_linux.sh
./install_vaila_linux.sh

# macOS
chmod +x install_vaila_mac.sh
./install_vaila_mac.sh

# Linux only: Complete AI Workstation (CUDA + SAM 3 + Sapiens2 + SAM 3D Body + HF) in one step
./install_vaila_linux.sh --full
```

**🪟 Windows:**

> **Bare/"naked" Windows (no PowerShell 7, git, or Node.js yet)?** No problem — the
> commands below only need the built-in `powershell.exe` (Windows PowerShell 5.1,
> present on every Windows 10/11 install). `install_vaila_win.ps1` auto-installs
> PowerShell 7 (pwsh), git, and Node.js LTS via `winget` as its first step before
> doing anything else.

Preferred (downloads to a temp file, then runs with `-File` so paths work):

```powershell
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor 3072
$i = Join-Path $env:TEMP 'install_vaila_win.ps1'
Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/vaila-multimodaltoolbox/vaila/main/install_vaila_win.ps1' -OutFile $i -UseBasicParsing
Unblock-File -Path $i -ErrorAction SilentlyContinue
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$i"
```

Or short form (`irm | iex` also works; portable installs to `.\vaila` under your current folder if you are not already inside a clone):

```powershell
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor 3072; irm https://raw.githubusercontent.com/vaila-multimodaltoolbox/vaila/main/install_vaila_win.ps1 | iex
```

If you **already cloned** the repo, prefer running the local script (keeps `uv.lock` / `git pull` clean):

```powershell
cd path\to\vaila
.\install_vaila_win.ps1

# Or install the Complete AI Workstation (CUDA + SAM 3 + Sapiens2 + SAM 3D Body + HF) in one step:
.\install_vaila_win.ps1 -Full
```

> **Staying up to date:** in a **git clone**, the GUI runs `git fetch origin main`
> and compares your local `HEAD` with `origin/main` (any new commit counts —
> not only pyproject version bumps). Use **Check for Updates** to fetch on demand
> and **Update Now** to run `git pull --ff-only origin main`. Automatic checks
> on startup are cached ~20 h. Install trees without `.git` fall back to comparing
> `pyproject.toml` with GitHub's `main` and show the one-line install command.
>
> **From the terminal, like `claude update`:**
>
> ```bash
> vaila update --check   # only report: exit 0 = up to date, 1 = update available, 2 = error
> vaila update           # git pull --ff-only, then uv sync if pyproject.toml / uv.lock changed
> ```
>
> It refuses to run on a branch other than `main` or with uncommitted changes to tracked
> files, and keeps your PyTorch backend (NVIDIA machines get `uv sync --no-group cpu --group cuda`;
> `VAILA_FORCE_CPU=1` opts out). Installs without `.git` re-run the Linux installer in place
> (asks first, `-y` skips the question); on macOS and Windows the install command is printed.
> The installers put a `vaila` launcher in `~/.local/bin` (Linux/macOS) or on the user
> PATH (Windows, not yet tested), so the command works from any folder. It replaces
> `bin/sync_repo.sh` for the common case.

## What's new

**Anthropometry from photos** (Frame B, row 7, button **Anthropometry**; `vaila/anthropometry_photos.py`,
GUI and CLI). Three or four photos of a standing person (frontal, lateral left and/or right,
posterior) plus height, mass, age and sex give girths (neck, chest, three waists, hip, thigh, calf,
arm, forearm, wrist), breadths, depths, segment lengths, body volume and a body-fat estimate (%BF,
fat mass, fat-free mass, BMI, ABSI, BRI) with a 95 % interval. YOLO26-seg/pose give the silhouette
and keypoints, YOLO26 Depth the view rotation and a stature cross-check, and SAM 3D Body (optional,
`fifa` extra) a body mesh fused over the photos and cut by planes (arXiv:2112.11992), each girth
corrected to the silhouette width and depth. Body fat uses versioned, cited equations (Navy/DoD,
RFM, Lean 1996; BMI-based Deurenberg as fallback). Every photo goes through a quality check
(framing, posture, arms, rotation) and every value carries an uncertainty, a confidence and flags;
`--reference` compares the results with tape measures. Each run also writes a plain-language
teaching report in Portuguese and English (reference ranges with the uncertainty drawn on them,
every measure and equation explained, tips for the next capture) and an interactive offline 3D
mannequin with the numbered tape paths (`--rebuild-report DIR` rebuilds them). The mannequin is
the subject's own: stretched to the measured girths and painted with the photos (a fit to the
silhouettes is kept only if it does not swell the body, so loose clothing is rejected); clicking a
body part shows a DEXA-style regional analysis (arms, legs, trunk, head, android, gynoid) whose
fat split is a model built on NHANES 2011-2018 DXA data. Not a clinical
diagnosis — see `vaila/help/anthropometry_photos.html` for the capture protocol and the limits.

**Dependencies.** The GUI library is now **pygame-ce** (`pygame-ce` 2.5.8, the maintained fork; the
module is still `import pygame`), so the `pkg_resources` deprecation warning at startup is gone and
the Ctrl+V paste in the file browser uses the non-deprecated clipboard call. **mediapipe 1.2.3**
has no `mp.solutions`: Markerless 3D's 2D extraction and the live webcam engine now run on the Tasks
`PoseLandmarker` (new `vaila/mp_pose_tasks.py`; same 33 landmarks and CSV). **ultralytics 8.4.215**
changed the default `iou` of predict and track from 0.7 to 0.5 (fewer overlapping boxes); pass
`iou=0.7` to reproduce older results. On CUDA machines swap packages without a bare `uv sync`:
`uv pip uninstall pygame` and `uv pip install pygame-ce`, or run `bash bin/setup_pyproject.sh`.

**Dependency refresh (2026-11-17).** `uv.lock` moved about 85 packages to their latest compatible
release, among them `trackers` 2.7.0 (was pinned at 2.4.0), `pytest` 9.2, `ruff` 0.17.5, `dash` 4.5,
`folium` 1.0, `watchdog` 7, `neurokit2` 0.3, `transformers` 5.23 and `yt-dlp`; `pillow` was already
at 13. Kept back on purpose, each by a package that caps it: `numpy` 2.3 and `huggingface-hub` 1.x
(`sam3` needs `numpy<2.4` and `huggingface-hub<2`, in 0.1.3 and in 0.1.4), `pandas` 2 (`boxmot`
needs `<3`), `scipy` 1.16 (`ydata-profiling` needs `<1.17`), `trimesh` 4 (`mhr` needs `<5`),
`boxmot` 25 (26 pins `opencv-python==4.11.0.86`, which would downgrade the OpenCV in use) and `ty`
0.0.89 (0.0.105 renamed lint rules, so 459 `# ty: ignore[...]` comments stop matching). The one
lock still serves CPU, CUDA and macOS; on a CUDA machine update the environment package by package
(`uv pip install --no-config ...`), never with a bare `uv sync`.

GetPixelVideo **REF3D** (Shift+R, or CALIB option 4) builds the 3D points of a DLT3D calibration
from the measures of a box, a pole with marks or a triad, shows which point to click next, and
saves the pixels, the `.ref3d` and a checked `.dlt3d` together; the panel warns **NOT A REAL
CAMERA** when fx and fy disagree (a wrong measure). The measures live in `ref3d_template.toml`
next to the videos: **N** writes a commented file to fill in (default pole marks
`0, 0.25, 0.5, 0.75, 1` m on `rect = [1.4, 5]`), **T** (Enter) loads it. Optional `[videos]` maps
each calibration clip to its floor position so clicks go to that corner's points, not to p0.
CLI: `python -m vaila.ref3d_builder --new-template FILE` / `--template-file FILE -o calib.ref3d`.
The `.dlt3d` written by Save is final: same format and equations as **Make DLT3D** (`dlt3d.py`),
solved from the exact clicks (the CSV keeps whole pixels, so Make DLT3D differs by under 1 px), so
with a real camera the banner says "ready for Rec3D" and that step is not repeated. An [illustrated guide](vaila/help/ref3d_guide.html) ([PT](vaila/help/ref3d_guide_pt.html)) opens
with F1 or the panel's **Guide** button. 1-line points can span several videos (F8 / **Add
video**), and **H** shows a bilingual help of the current mode. Chessboard Calib now finds small
boards (full search when the fast check fails) and explains why intrinsics failed.

FreeKiki `openplay-report` also accepts a two-camera dribble manifest:
`--manifest MANIFEST.json --output RESULTS --kind dribble --lang pt --animation`.
It writes a natural-speed SAM 3D Body overlay, a 60-second subtitled TV explanation,
HTML/PDF and CSV/JSON series on the original clock. Preparation and a fresh CUDA
body run use `--prepare-originals --rerun-sam`; received files remain read only.
See [the manifest workflow](docs/freekiki_dribble_tv.md).

Syncvid **Equalize by events (RIFE)** opens a CUDA frame-interpolation tool on the
reference camera's grid by default. **Output FPS** (including 60, 120 and exact
fractions) and **Output frame count** define a common grid for both cameras.
Click **Preview** to review durations, contact timing and original/generated counts,
then **Run**. Enter start/contact/end for every camera (two, three or more); for example,
`c1: 1,9,19` and reference `c2: 1,9,22` produce 22 frames each with contact at frame 9.
The window lists the cameras as a scrollable table (vertical and horizontal), and the terminal
prints the standard `>> vaila/video_event_equalizer: Equivalent CLI` banner to repeat the run
without the window.
Any camera can be the **Main** (reference), and **Frame count from** picks the main camera's
span, the shortest camera (reduce) or the longest one (increase); CLI `--mode reference|reduce|increase`.
When only the sync start and end are known, the contact may repeat one of them (`1,1,39`).
All three anchors remain original images; higher FPS adds visual estimates, and
independent FPS/count choices change playback speed. CLI: `--output-fps` and
`--output-frame-count`. CSV maps distinguish original and generated images. See the
[RIFE setup and workflow](vaila/help/syncvid.md#equalize-by-events-rife).
RIFE is **optional and no longer installed by default** (about 50 MB). Install the pinned
RIFE 4.25 code/model, with a CUDA inference check, into a folder you choose:
`bash bin/setup_rife.sh --home /big/disk/rife` (Windows: `pwsh bin/setup_rife.ps1 --home D:\rife`),
or add `--rife` / `--rife-home=DIR` to the Linux installer and `setup_pyproject.sh`
(`-Rife` / `-RifeHome DIR` on Windows). Select the folder with `--rife-home DIR` or
`VAILA_RIFE_HOME`, and copy an installed one to another disk or computer, offline, with
`bash bin/setup_rife.sh --export DIR`. Without `--home` the legacy folders
`vaila/models/rife/train_log/` and `.local/third_party/Practical-RIFE/` are used.

FreeKiki analyses a shot in **open play** (`--set-piece open_play`, also found automatically when
the ball rolls into the kick or already flies in the first frame): the contact is the break of the
rolling ball's ground track (or `--contact-frame N` by hand), the flight starts there, and the report
has no wall but the ball that came in. **Open run and correct...** (CLI `kick-correct`) opens a
finished `kick_analysis_<time>` folder to correct the ball or the field keypoints in getpixelvideo;
`kick-analysis --resume <run>` then runs only what changed (a new ball does not redo detection nor
SAM 3D Body). See the [FreeKiki help](vaila/help/freekiki.md).

GetPixelVideo **Measure kick** (`--kick-run DIR`, **Tpl: K**, the FreeKiki button **Measure kick** or
`freekiki.py kick-measure DIR`) opens a `kick_analysis_<time>` folder and measures on its video in metres
of the pitch, in any frame, not only in the frames the pipeline calibrated: a frame without a DLT3D gets a
camera solved with a fixed optical centre from the raw field keypoints, and a frame with too few points is
tracked from the image motion (only a frame the tracker cannot follow is flagged approximate). In MEASURE (`Q`) the keys `1`-`6` give real metres, and the new keys are `7` height
(base and top), `8` plane of the line (distance along the line, height, speed and acceleration of each ball
click), `9` event time, `0` ball spin (rps and rpm), `,` arc / curve and `.` height line. One camera sees the
ball along a ray, so each height names its plane and shows its uncertainty. See the
[Kick Measure help](vaila/help/kick_measure.md).

Loading now shows only the calibration (the pitch lines on the video); a **step panel** docked on the right
(Calib, Layers, Metrics, Export) switches on boxes, 2D pose, ball and labels, picks the people, adds metrics
per person (speed, distance to the ball or to another person, height or speed of a body point, jump height)
and exports the scene: a C3D for **mkvis3d**, a BVH per person plus a `bpy` script for **Blender**, and a
metrics CSV, into `processed_kickmeasure_<time>/` of the run. Português: [kick_measure_pt](vaila/help/kick_measure_pt.md).

FreeKiki **Label people before 3D** (roster): the automatic team split by torso colour fails with red-black
against white kits, yellow referees or a keeper in a team colour. Keep the box ticked in *Kick analysis* (or
`freekiki.py kick-analysis --videos DIR --stop-after sam`): the run stops after SAM and writes
`roster/<video>/roster_ids.png` with the crops of every SAM id. Label them with `freekiki.py kick-roster <run> --gui`
(or **Open run and correct... > Label people (roster)**, or by editing `roster.csv`: teams `A`, `B`, `REF`, `OUT`;
roles `player`, `keeper`, `kicker`, `referee_main`, `referee_aux`), then `kick-analysis --resume <run>`: the people
kept on the pitch, the kicker and keeper ids, the `team_A` / `team_B` / referees folders and the getpixelvideo Kick
panel filters follow your labels, and nobody you leave blank is given a team by colour. Only the reference camera's
roster is applied. See the [FreeKiki help](vaila/help/freekiki.md#label-the-people-before-the-3d-stage-roster).

FreeKiki **per-frame cameras** (stage `cameras:<video>`, right after SAM; also with `--stop-after sam`, or
`freekiki.py kick-cameras <run>` and the button **Calibration per frame**): every video frame gets its camera,
the FreeKiki DLT3D where it exists, a fixed-centre solve, or a new frame-to-frame tracking of the crowd and
boards (`tracked`), and the files `<video>_frames.dlt3d`, `.dlt2d`, `_frames_cameras.csv` and `.json` are always
written next to the SAM 3 outputs, so getpixelvideo opens the video already calibrated (HUD *Calibrated per
frame*). Hold-out on Fla x CAP: median 4.5 px on the field points at 10 frames from a known camera (reference
noise about 3.7 px), 0.21 m on the ground. The ball flight and the 3D poses use these cameras, the contact of
a ball that was not at rest is read from the feet (source `feet`), the attacked goal follows the flight, and
the statures come from a posture-robust 2D chain instead of the vertical span (Rossi 1.98 m, was 1.49 m). See
the [Kick Measure help](vaila/help/kick_measure.md) and the [FreeKiki help](vaila/help/freekiki.md#calibration-of-every-frame-cameras-stage-kick-cameras).

GetPixelVideo **AI Track network** (button **Net**, right after **Deep**): what AI Track learns from your
clicks now lives in a folder you choose (`--ai-models DIR`, `VAILA_AI_MODELS_HOME` or a one-time dialog;
suggestion `~/vaila_ai_models`), outside the install, with one discriminator per feature space (Deep on or
off no longer overwrite each other), the points you click while AI Track is on kept as samples, and up to
10 previous versions of every file. The Net window changes the folder, retrains the backbone from your
samples (`python -m vaila.ai_tracker_train --from-samples`; the new backbone is activated only if the
held-out AUC does not drop), restores a version, and downloads from or sends to a public Hugging Face
repository (`python -m vaila.ai_tracker_hub`; `push` needs `hf auth login`, asks to confirm and never sends the
samples, which are crops of people). The real upload has not been tried yet. See the
[AI Track models guide](vaila/help/ai_tracker_models.md) and the [Train AI Tracker help](vaila/help/ai_tracker_train.md).

Quick Measure on a moving camera: with a per-frame `camera3d` calibration (`--kick-run`, `*_frames.dlt3d`) the
points of a distance, area, angle, velocity, acceleration, arc or height are now drawn where that spot of the pitch
is in the current frame (a point clicked on frame 0 follows the grass), clipped to the image, with a border arrow
`P1 · q0` for a spot that left the image. Values and CSVs are unchanged; other calibrations draw as before.
See [Quick Measure help](vaila/help/quickmeasure.md#measures-anchored-on-the-pitch-moving-camera).

Syncvid **Manual cuts side by side (M)** opens independent camera previews. Click a pane,
set inclusive **Start/End** with **I/O** or the row fields, and toggle frame removals with **D**.
Live remaining-frame counts help match lengths by hand. **Save all / Save current video**
export new trimmed videos at each source FPS, without synchronization or interpolation.
See the [manual-cut workflow](vaila/help/syncvid.md#manual-cuts-side-by-side).

Syncvid **Sync by events + interpolation** preserves every selected original and inserts
bidirectional Farnebäck estimates on the minimum exact rational grid. Select **Events: interpolate**
and set **Max output FPS** (default 240; CLI `--max-output-fps 480` to authorize higher rates).
The limit does not force the output FPS. The preview shows the calculated rate, final count and
original/interpolated counts for every camera; checkpoints save the limit.
The `63/71/81 ↔ 54/58/62` example at a `30000/1001` reference clock yields 37 frames
at `60000/1001`, with common events at output frames 1, 17 and 37. Interpolated ball,
feet and occlusions can show artifacts. See the [interpolation workflow](vaila/help/syncvid.md#sync-by-events--interpolation).

Syncvid **Sync by events** calibrates physical time after repeat review, using editable event pairs
and exact rational clocks. Cut Video exports a shared time grid, temporal-error maps and retained
PNG observations with their physical times. See the [event workflow](vaila/help/syncvid.md#sync-by-events-physical-time-calibration).

Syncvid repeat detection combines motion thresholds with alternating vertical field shifts, sharing
decisions between GUI and CLI. CSV audits separate automatic reasons from reviewed export marks.
See [Syncvid help](vaila/help/syncvid.md#remove-repeated-frames).

FreeKiki Kiki49 review: `uv run --no-sync vaila/getpixelvideo.py -f VIDEO.mp4 --freekiki-workspace WS` opens a 49-point review session. After **Mark Reviewed** and **Export Reviewed**, preview with `uv run --no-sync vaila/freekiki.py ingest -w WS --src SESSION_DIR --match-id MATCH_ID`; add `--commit` to append validated frames to train. GetPixelCoord also opens a single still or a sequence of png, jpg, jpeg, bmp, tif, tiff, or webp for CALIB/MEASURE. See [GetPixelVideo help](vaila/help/getpixelvideo.md) and [FreeKiki help](vaila/help/freekiki.md).

Vertical Jump now adds a CMJ **PODS** profile: explicit onset-to-takeoff timing, mRSI,
momentum sources, braking/propulsive force estimates, phase QC and Team Batch comparisons.
These markerless estimates are not force-platform measurements. See the
[complete metric/event dictionary and validation notes](docs/cmj_pods.md).

Vertical Jump option 5 (*Video + vertical reference*) measures the CMJ from the videos of a fixed camera, with the scale given by a striped pole in a calibration video instead of the shank length; you choose the pose method and the flight-time height is only a check. See [cmj_video help](vaila/help/cmj_video.md).

File Manager now shares previewed operations between GUI and CLI; YouTube Downloader uses one reviewed URL list with MP4/MP3 selection, progress and cooperative cancellation. See [File Manager help](vaila/help/filemanager.md), [Downloader help](vaila/help/vaila_ytdown.md) and the project [/debug skill](.agents/skills/debug/SKILL.md).

## Introduction

The analysis of human movement is fundamental in both health and sports biomechanics, providing valuable insights into various aspects of physical performance, rehabilitation, and injury prevention. However, existing software often restricts user control and customization, acting as a "black box." With _vailá_, users have the freedom to explore, customize, and create their own tools in a truly open-source and collaborative environment.

## Table of Contents

- [Quick start](#quick-start) and [Reproduce the examples](#reproduce-the-examples)
- [What's new](#whats-new)
- [Introduction](#introduction)
- [Description](#description)
- [_vailá_ Structure and Interface](#vailá-structure-and-interface)
- [Installation and Setup](#installation-and-setup)
- [Running _vailá_ — GUI and CLI](#running-vailá--gui-and-cli)
- [Uninstallation Instructions](#uninstallation-instructions)
- [Documentation](#documentation)
- [Citing _vailá_](#citing-vailá)
- [Contribution](#contribution)
- [Releases and versioning](#releases-and-versioning)
- [License](#license)

---

_vailá_ (Versatile Anarcho Integrated Liberation Ánalysis) is an open-source multimodal toolbox that leverages data from multiple biomechanical systems to enhance human movement analysis.

The toolbox is designed to integrate and analyze data from diverse measurement systems commonly used in biomechanics research, including motion capture systems (such as Vicon and OptiTrack), inertial measurement units (IMU), markerless tracking solutions (OpenPose and MediaPipe), force plates (AMTI and Bertec), instrumented treadmill load cells, electromyography (EMG), GNSS/GPS systems, physiological sensors (heart rate, ECG, MEG, EEG), video analysis tools, and ultrasound systems. This comprehensive integration enables researchers to perform advanced multimodal analysis by combining data from different sources, providing a more complete understanding of human movement patterns and biomechanical parameters.

## Description

This multimodal toolbox integrates data from various motion capture systems to facilitate advanced biomechanical analysis by combining multiple data sources. The primary objective is to improve understanding and evaluation of movement patterns across different contexts.

## _vailá_ Manifest

### English Version

Join us in the liberation from paid software with the "vailá - Versatile Anarcho Integrated Liberation Ánalysis in Multimodal Toolbox."

In front of you stands a versatile tool designed to challenge the boundaries of commercial systems. This software is a symbol of innovation and freedom, determined to eliminate barriers that protect the monopoly of expensive software, ensuring the dissemination of knowledge and accessibility.

With _vailá_, you are invited to explore, experiment, and create without constraints. "vailá" means "go there and do it!" — encouraging you to harness its power to perform analysis with data from multiple systems.

### Versão em Português

Junte-se a nós na libertação do software pago com o "vailá: Análise Versátil da Libertação Anarquista Integrada na Caixa de Ferramentas Multimodal".

Diante de você está uma ferramenta versátil, projetada para desafiar as fronteiras dos sistemas comerciais. Este software é um símbolo de inovação e liberdade, determinado a eliminar as barreiras que protegem o monopólio do software caro, garantindo a disseminação do conhecimento e a acessibilidade.

Com _vailá_, você é convidado a explorar, experimentar e criar sem restrições. "vailá" significa "vai lá e faça!" — encorajando você a aproveitar seu poder para realizar análises com dados de múltiplos sistemas.

---

## _vailá_ Structure and Interface

_vailá_ provides a comprehensive multimodal analysis framework organized into three main sections (Frames A, B, and C) that handle different aspects of biomechanical data processing:

```bash
vailá - 17.Dec.2026 v0.4.19 (Python 3.12.16)
                                             o
                                _,  o |\  _,/
                          |  |_/ |  | |/ / |
                           \/  \/|_/|/|_/\/|_/
##########################################################################
Mocap fullbody_c3d           Markerless_3D      Markerless_2D_MP and YOLO
                  \                |                /
                   v               v               v
   CUBE2D  --> +---------------------------------------+ <-- Vector Coding
   IMU_csv --> |                                       | <-- Cluster_csv
Open Field --> |       vailá - multimodal toolbox      | <-- Force Plate
 StartBlock -->|                                       | <-- GRF Analysis
 etc, etc. --> +---------------------------------------+ <-- etc, etc, etc.
                                 |
                                 V
        +---------------------------------------------------+
        | Processed Data, Figures and Reports etc, etc, etc.|
        +---------------------------------------------------+

============================ File Manager (Frame A) ========================
A_r1_c1 - Rename          A_r1_c2 - Import           A_r1_c3 - Export
A_r1_c4 - Copy            A_r1_c5 - Move             A_r1_c6 - Remove
A_r1_c7 - Tree            A_r1_c8 - Find             A_r1_c9 - Transfer

========================== Multimodal Analysis (Frame B) ===================
B1_r1_c1 - IMU                    B1_r1_c2 - Motion Capture Cluster
B1_r1_c3 - Motion Capture Full Body
B1_r1_c4 - Markerless 2D (coringa: MediaPipe (CPU/GPU), Advanced, YOLOv26, Yolo+Markerless_MP,
            YOLOv26 Tracker/Pose/Seg/Train, SAM 3, Sapiens2, SAM3+Sapiens2 [+Visualize ID],
            Markerless Hands, MP Angles, Face Mesh, Crop Face, Markerless Live)
B1_r1_c5 - Markerless 3D (coringa: SAM3+DINOv3 3D [+Visualize ID], SAM4Dcap Twin -> OpenSim, YOLO26 Depth 3D)

B2_r2_c1 - Vector Coding  B2_r2_c2 - EMG             B2_r2_c3 - Force Plate
B2_r2_c4 - GNSS/GPS       B2_r2_c5 - MEG/EEG

B3_r3_c1 - HR/ECG         B3_r3_c2 - vailá
B3_r3_c3 - Vertical Jump
B3_r3_c4 - Cube2D         B3_r3_c5 - Animal Open Field

B4_r4_c1 - vailá          B4_r4_c2 - ML Walkway      B4_r4_c3 - vailá
B4_r4_c4 - vailá          B4_r4_c5 - vailá

B5_r5_c1 - Ultrasound     B5_r5_c2 - Brainstorm      B5_r5_c3 - vailá
B5_r5_c4 - Start Block    B5_r5_c5 - vailá

B5_r6_c1 - Sprint         B5_r6_c2 - vailá           B5_r6_c3 - tugturn
B5_r6_c4 - Soccer Tools (coringa: Field KPs AI, Soccer-Field Calib,
            FIFA cams→DLT, FIFA Dataset Builder, VEK ElasticKick,
            FIFA: merge manual labels, Scout, Pynalty, FreeKiki)
B5_r6_c5 - Deadlift

B6_r7_c1 - vailá          B6_r7_c2 - vailá           B6_r7_c3 - Treadmill LC
B6_r7_c4 - Anthropometry  B6_r7_c5 - vailá

============================== Tools Available (Frame C) ===================
-> C_A: Data Files
C_A_r1_c1 - Edit CSV/C3D  C_A_r1_c2 - C3D <--> CSV   C_A_r1_c3 - Smooth & Filter
C_A_r2_c1 - DLT/REC 2D-3D (coringa: Make DLT2D/DLT3D, Rec2D/Rec3D 1DLT + MultiDLT)
C_A_r2_c2 - C3D Metadata  C_A_r2_c3 - vailá
C_A_r3_c1 - Chessboard Calib (multi-camera chessboard -> .dlt3d)
C_A_r3_c2 - vailá         C_A_r3_c3 - vailá
C_A_r4_c1 - ReID Marker   C_A_r4_c2 - Sapiens2_3D  C_A_r4_c3 - vailá
C_A_r5_c1 - vailá         C_A_r5_c2 - vailá          C_A_r5_c3 - vailá

-> C_B: Video and Image
C_B_r1_c1 - Video<-->PNG  C_B_r1_c2 - Planar Geo     C_B_r1_c3 - Draw Box
C_B_r2_c1 - Compress Video C_B_r2_c2 - Video Stabilizer C_B_r2_c3 - Make Sync file
C_B_r3_c1 - GetPixelCoord C_B_r3_c2 - Metadata info  C_B_r3_c3 - Merge|Split Video
C_B_r4_c1 - Distort Video/data C_B_r4_c2 - Cut Video  C_B_r4_c3 - Resize Video
C_B_r5_c1 - YT Downloader C_B_r5_c2 - Insert Audio   C_B_r5_c3 - rm Dup PNG

-> C_C: Visualization
C_C_r1_c1 - Show C3D      C_C_r1_c2 - Show CSV 3D    C_C_r2_c1 - Plot 2D
C_C_r2_c2 - Plot 3D       C_C_r3_c1 - Draw Sports    C_C_r3_c2 - Stroboscopic
C_C_r4_c1 - Animation Blender                        C_C_r4_c2 - vailá
C_C_r5_c1 - vailá         C_C_r5_c2 - vailá          C_C_r5_c3 - vailá

Type 'h' for help or 'exit' to quit.

Use the button 'imagination!' to open a terminal with the vailá virtual environment active.
```

<p align="center">
  <img src="docs/images/vaila_start_gui.png" alt="vailá Start GUI" width="600"/>
</p>

An overview of the project file structure:

```bash
vaila
├── AGENTS.md                     # Hybrid CPU vs CUDA workstation, SAM/FIFA notes
├── CLAUDE.md                     # AI assistant tooling (Ruff, ty, uv)
├── docs/ai-agents/preto-loop.md  # Preto Loop distribution for Codex/Cursor/Claude/Antigravity
├── skills/preto-loop/             # Portable biomechanics/data-science loop skill
├── CONTRIBUTING.md               # PR workflow, versioning, models policy
├── vaila.py                      # Main Tkinter GUI entry point
├── pyproject.toml                # Single portable manifest (cpu/cuda groups; Hatchling + uv)
├── uv.lock                       # Universal lock (CPU + CUDA + macOS in one file)
├── bin/                          # setup_pyproject.sh/.ps1, sync_repo.sh/.ps1
├── install_vaila_linux.sh        # Linux installer (uv-only)
├── install_vaila_mac.sh          # macOS installer (uv-only)
├── install_vaila_win.ps1         # Windows installer (uv-only)
├── uninstall_vaila_linux.sh
├── uninstall_vaila_mac.sh
├── uninstall_vaila_win.ps1
├── create_dmg_installer.sh       # macOS .dmg builder (optional)
├── vaila_installer.iss           # Windows Inno Setup spec
├── vaila/                        # Python package (~100+ analysis modules)
│   ├── help/                     # Per-module HTML/Markdown help (e.g. vaila_sam.html)
│   ├── models/                   # Reference CSV/JSON; large weights are gitignored
│   ├── vaila_sam.py              # SAM 3 video CLI/GUI + FIFA subcommands
│   ├── fifa_skeletal_pipeline.py # FIFA Skeletal Tracking Light orchestration
│   └── ...                       # See vaila/help/index.md for the full map
├── sam_3d_body/                  # Vendored SAM 3D Body (optional fifa extra)
├── tests/                        # pytest suite
└── docs/                         # MkDocs site, button docs, images
```

**Developer quick reference:** [AGENTS.md](AGENTS.md) (build commands, `uv run`, optional extras `sam` / `gpu` / `fifa`, SAM 3 CUDA limits).

---

## Installation and Setup

For a more detailed, platform-by-platform walkthrough (including troubleshooting), see **[docs/install.md](docs/install.md)** (also available as **[docs/install.html](docs/install.html)**).

### ⚡ Engine: Powered by _uv_

_vailá_ uses **[uv](https://github.com/astral-sh/uv)**, an extremely fast Python package installer and resolver, written in Rust. **uv is the single, official installation method for all platforms** (Windows, Linux, macOS).

**Why uv:**

- **Speed:** Resolves and installs dependencies in seconds.
- **Simplicity:** No separate Python distribution required — uv manages Python 3.12 for you.
- **Reliability:** Uses a strictly locked dependency file (`uv.lock`) ensuring that what runs on our machine runs on yours.
- **Modern:** Built with Rust, following Python packaging standards (`pyproject.toml`).
- **Dynamic Hardware Optimization:** Automatically detects hardware (NVIDIA GPU, Apple Silicon) and installs the matching PyTorch build — from the **same** `pyproject.toml` / `uv.lock` on every machine.
- **Cross-Platform:** **Windows** / **Linux** (CUDA 13.0 + TensorRT when driver ≥ 580; legacy CUDA 12.9 via group `cuda129` for older drivers), and **macOS** (Metal/MPS for the general PyTorch stack). **Exception:** [SAM 3 video](vaila/help/vaila_sam.md) (`vaila_sam.py`), Sapiens2 and SAM 3D Body require **NVIDIA CUDA** at runtime — they do not use MPS and have no CPU-only path (see [GPU support at a glance](#gpu-support-at-a-glance)).

#### 🎯 Smart Configuration System

_vailá_ ships **one portable `pyproject.toml` and one `uv.lock` for every computer and OS**. There are no platform template files to copy: the PyTorch backend is a **uv dependency group** chosen when you sync.

| Hardware | Command | What you get |
|----------|---------|--------------|
| Linux / Windows + NVIDIA (driver ≥ 580) | `uv sync --no-group cpu --group cuda` | PyTorch CUDA 13.0 wheels + TensorRT + `nvidia-ml-py` (Blackwell sm_120) |
| Linux / Windows + NVIDIA (driver &lt; 580) | `uv sync --no-group cpu --group cuda129` | PyTorch CUDA 12.9 legacy wheels (no sm_120 → YOLO/NMS fails on RTX 50xx) |
| CPU-only laptop | `uv sync` | PyTorch CPU wheels |
| macOS Apple Silicon | `uv sync` | PyTorch PyPI wheel = Metal/MPS build |

> **On a CUDA machine, never run a bare `uv run` or `uv sync --upgrade`.** Both
> select the default groups (`dev` + `cpu`) and replace CUDA wheels with CPU ones
> (`torch.cuda.is_available()` becomes `False`). Use `uv run --no-sync ...`,
> `export UV_NO_SYNC=1`, or `bash bin/run_vaila.sh`. Explicit `uv sync --no-group cpu
> --group cuda` is unaffected; the installers and `bin/setup_*` scripts already export
> `UV_NO_SYNC=1` after their sync.

The installers and the **GPU Test** button also detect your GPU and save a per-machine profile (`~/.vaila/gpu_profile.json`: GPU, VRAM, driver, torch, and the SAM 3 chunk sizes the machine proved it can run; no host name, user name or paths). *vailá* uses it to pick the SAM 3 chunk size and keeps learning from each run. Skip the step with `VAILA_SKIP_GPU_PROFILE=1` before installing, turn it off at run time with `VAILA_GPU_PROFILE=off` or `--no-gpu-profile`, and see [`vaila/help/gpu_profile.md`](vaila/help/gpu_profile.md). Only the RTX 4090 has been measured so far; other GPUs start from conservative defaults for their VRAM class and learn from each run. The PowerShell and macOS installer steps have not been run.

`[dependency-groups]` declares `cpu`, `cuda` and `cuda129`, and `[tool.uv] conflicts` marks them mutually exclusive, so `uv.lock` stores **all** resolutions at once. A CUDA workstation and a CPU laptop therefore commit **byte-identical** `pyproject.toml` / `uv.lock` — `git pull`, `git commit` and `git push` never need a `git restore` first.

**Developers / second machine:** the **unified interactive bootstrap** auto-detects OS + NVIDIA + arch and runs the right `uv sync` (it never rewrites tracked files):

```bash
bash bin/setup_pyproject.sh                                       # Linux / macOS / WSL / Git Bash (interactive)
pwsh bin/setup_pyproject.ps1                                      # Windows PowerShell (interactive)
bash bin/setup_pyproject.sh --target=cuda --full --yes       # NVIDIA CUDA + all AI extras (sam,sapiens,fifa,upscaler)
pwsh bin/setup_pyproject.ps1 -Target cuda -Full -Yes          # Windows CUDA + all AI extras
bash bin/setup_pyproject.sh --target=cuda --full --upgrade --yes  # Upgrade lock + preserve CUDA/extras
pwsh bin/setup_pyproject.ps1 -Target cuda -Full -Upgrade -Yes     # Same on Windows
```

Flags: `--target=auto|cpu|cuda|cuda129`, `--full`, `--extras=a,b,c`, `--non-interactive`, `--yes`, `--lock`, `--upgrade`, `--no-sync`, `--help` (legacy `linux-cuda` / `win-cuda` / `macos` target names still accepted). With NVIDIA, `auto`/`cuda` picks cu130 when the driver is ≥ 580, else legacy `cuda129`. `--upgrade` updates the shared `uv.lock`; normal setup leaves tracked files unchanged. See **[AGENTS.md](AGENTS.md)** for the full hybrid workflow.

**How it works (step-by-step):**

1. **Hardware Detection**: The installation script detects your hardware:
   - **Windows/Linux**: Checks for NVIDIA GPU via `nvidia-smi` command
   - **macOS**: Detects architecture via `uname -m` (Apple Silicon `arm64` vs Intel `x86_64`)
2. **User Prompt**: If GPU/accelerator is detected, it asks if you want GPU support:
   - Windows: "NVIDIA GPU detected. Install with GPU support (CUDA 13.0, NVIDIA driver 580 or newer)? [Y/n]"
   - Linux: "NVIDIA GPU detected. Install with GPU support (CUDA 13.0, NVIDIA driver 580 or newer)? [Y/n]"
   - macOS: "Apple Silicon detected. Use Metal/MPS acceleration? [Y/n]"
3. **Backend Selection**: Based on your choice, it picks the PyTorch dependency group — `cuda` (NVIDIA, CUDA 13.0 + TensorRT; with a driver older than 580 pick `cuda129` by hand, e.g. `bin/setup_pyproject.sh --target=cuda129`) or `cpu` (CPU wheels; on macOS the PyPI wheel, which is the Metal/MPS build). **No file is copied or modified.**
4. **Environment Creation**: `uv` creates the `.venv` (`uv python pin` + `uv venv`)
5. **Dependency Installation**: Runs `uv sync` (or `uv sync --no-group cpu --group cuda` for NVIDIA), using the committed `uv.lock` — no relock needed, because that lock already contains every hardware variant
6. **Automatic Fallback**: If the CUDA install fails, you can install the CPU stack with a plain `uv sync`

**Important:** `pyproject.toml` and `uv.lock` stay untouched on every machine, so your git tree is always clean after installing.

This ensures that:

- ✅ The virtual environment is created with the correct dependencies from the beginning
- ✅ No dependency resolution conflicts occur during installation
- ✅ Each OS/GPU combination gets its optimized dependency set
- ✅ Automatic fallback to CPU-only if GPU installation fails

For more information about uv, visit: [https://github.com/astral-sh/uv](https://github.com/astral-sh/uv)

### Optional AI modules (SAM 3, Sapiens2, SAM3+Sapiens2, SAM3+DINOv3 3D, Crop Face, FIFA…)

Several GUI tools (Frame B → **Markerless 2D** / **Markerless 3D**, including **Crop Face** under Markerless 2D, and the FIFA Skeletal Tracking Light stack) need an extra `uv sync --extra <name>` and, for some, a one-time gated-weights download or vendored-repo clone. Each one has its **own help page** with the exact extra name, install/setup commands, CUDA requirements, CLI usage, and outputs — start from the **Script Help Index**:

- **[Script Help Index (HTML)](vaila/help/index.html)** · **[Script Help Index (Markdown)](vaila/help/index.md)**

For the hybrid CPU-laptop vs. NVIDIA-workstation workflow (which dependency group, which extras, `bin/setup_pyproject.sh`), see **[AGENTS.md](AGENTS.md)**.

---

## 🪟 For Windows

Installation is now streamlined using **uv** with automatic GPU detection.

### **Important Notice Before Installation**

> _vailá_ values freedom and the goodwill to learn. If you are not the owner of your computer and do not have permission to perform the installation, we recommend doing it on your own computer. If you are prevented from installing software, it means you are not prepared to liberate yourself, make your modifications, and create, which is the philosophy of _vailá!_

### 1. **Download _vailá_**

- **Option A (Git):**

  ```powershell
  git clone https://github.com/vaila-multimodaltoolbox/vaila
  cd vaila
  ```

  > **SSH clone on Windows:** if checkout fails on `osnet_x0_25_msmt17.onnx` with
  > `Permission denied (publickey)` during Git LFS, either clone with **HTTPS** (above)
  > or repair the partial clone:
  >
  > ```powershell
  > cd vaila
  > git config lfs.url https://github.com/vaila-multimodaltoolbox/vaila.git/info/lfs
  > git lfs pull
  > git restore --source=HEAD :/
  > ```
  >
  > `install_vaila_win.ps1` also attempts this repair automatically when it detects
  > LFS pointer files. Newer commits store small default models as plain Git blobs
  > (no LFS) via `.lfsconfig` + updated `vaila/models/.gitattributes`.

- **Option B (Zip):**
  - Download the `.zip` file from the [_vailá_ GitHub Repository](https://github.com/vaila-multimodaltoolbox/vaila)
  - Extract it
  - **Important:** Rename the folder from `vaila-main` to `vaila`

### 2. **Run the Installation Script**

Open **PowerShell** inside the `vaila` folder and run:

```powershell
.\install_vaila_win.ps1
```

The script will:

1.  Detect if you have an **NVIDIA GPU**.
2.  Ask if you want to install with GPU support (optimizes for CUDA 13.0, NVIDIA driver 580 or newer).
3.  Automatically select the PyTorch dependency group (no file is modified):
    - **GPU detected + user chooses GPU**: `cuda` group (CUDA 13.0 wheels, TensorRT)
    - **No GPU or user chooses CPU**: `cpu` group (CPU-only wheels)
4.  Install **uv** and all dependencies with the selected configuration.

**Note:** Default install location is **Local/Portable** (the current repo directory). Choose option **[2]** for a profile/system install: as **Administrator** → `C:\Program Files\vaila`; as a **Standard User** → `~\vaila`.

**Git pull / multi-machine sync:** portable installs into a clone keep the committed `uv.lock` (CPU) on Git so `git pull` works. Use the automated sync runner to pull changes and auto-adapt the local environment cleanly without merge conflicts:

```powershell
pwsh bin/sync_repo.ps1
```

Or manually restore before pulling: `git restore uv.lock pyproject.toml && git pull && pwsh bin/setup_pyproject.ps1`.

### 3. **What the Script Does**

The installation script automatically:

- Checks for **uv**; if missing, installs it automatically
- **Detects your hardware** (NVIDIA GPU) and prompts for GPU support preference
- **Selects the PyTorch dependency group** (`cuda` or `cpu`) — the committed `pyproject.toml` is never modified
- Installs **Python 3.12.16** (via uv) securely isolated for _vailá_
- Creates a virtual environment (`.venv`) with the correct dependencies from the start
- Syncs all dependencies using `uv sync` (with `--no-group cpu --group cuda` if GPU support was selected)
- Installs **FFmpeg** and **Windows Terminal** (if running as Administrator)
- Configures shortcuts:
  - **Desktop shortcut** with proper icon
  - **Start Menu shortcut**
  - **Windows Terminal profile** for quick access
- Sets appropriate permissions for the installation directories
- **Automatically falls back** to CPU-only configuration if GPU installation fails

### ⚠️ **Important Notes**

- The installation script requires **administrative privileges** to install system components (FFmpeg, Windows Terminal)
- If you run without admin privileges, some features may be skipped, but _vailá_ will still be installed
- The script dynamically configures paths, so no manual adjustments are necessary

**Erro de SSL/TLS ao baixar o script?** Se aparecer "could not establish trust relationship for the SSL/TLS secure channel", use o one-liner da seção [Install Now](#-install-now-one-line) (com a linha que ativa TLS 1.2).

### 4. **Launching _vailá_**

See [Running _vailá_ — GUI and CLI](#running-vailá--gui-and-cli) below (Desktop/Start Menu shortcut, Windows Terminal profile, or the `vaila` command).

### 5. **Environment Activation**

The launchers above (shortcuts, `run_vaila.bat`/`run_vaila.ps1`, the `vaila` command) never
need the `.venv` activated — they use it automatically. If you want a `.venv`-activated
shell instead (e.g. to run other `uv`/`python`/`ruff` commands directly), open a terminal in
the project root and run the command for your shell:

- **PowerShell:**

  ```powershell
  .venv\Scripts\Activate.ps1
  ```

  If execution is blocked by policy, run once per session:

  ```powershell
  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
  ```

- **Command Prompt (CMD):**

  ```dos
  .venv\Scripts\activate.bat
  ```

- **Git Bash:**

  ```bash
  source .venv/Scripts/activate
  ```

**Troubleshooting — "Permission denied (publickey)" when checking for updates:**
this means your git `origin` remote is set to SSH (`git@github.com:...`), which needs a
GitHub SSH key most machines don't have configured. The GUI's **Check for Updates**
now detects this and offers to switch it to HTTPS automatically; to do it yourself:

```powershell
git remote set-url origin https://github.com/vaila-multimodaltoolbox/vaila.git
```

---

## 🐧 For Linux

Installation is streamlined using **uv** with automatic GPU detection.

### 1. **Download _vailá_**

- **Option A (Git):**

  ```bash
  git clone https://github.com/vaila-multimodaltoolbox/vaila
  cd vaila
  ```

- **Option B (Zip):**
  - Download the `.zip` file from the [_vailá_ GitHub Repository](https://github.com/vaila-multimodaltoolbox/vaila)
  - Extract it
  - **Important:** Rename the folder from `vaila-main` to `vaila`
  - Open a terminal inside the folder (`cd path/to/vaila`)

### 2. **Run the Installation Script**

If you **already cloned** the repo, prefer running the local script (keeps `uv.lock` / `git pull` clean):

```bash
cd path/to/vaila
chmod +x install_vaila_linux.sh
./install_vaila_linux.sh
```

Without a clone, fetch and run it directly — `curl` or `wget`, same command shape as macOS:

```bash
# with curl
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/vaila-multimodaltoolbox/vaila/main/install_vaila_linux.sh)"

# with wget
/bin/bash -c "$(wget -qO- https://raw.githubusercontent.com/vaila-multimodaltoolbox/vaila/main/install_vaila_linux.sh)"
```

The script will:

1. Detect if you have an **NVIDIA GPU**.
2. Ask if you want to install with GPU support (optimizes for CUDA 13.0, NVIDIA driver 580 or newer).
3. Automatically select the PyTorch dependency group (no file is modified):
   - **GPU detected + user chooses GPU**: `cuda` group (CUDA 13.0 wheels, TensorRT)
   - **No GPU or user chooses CPU**: `cpu` group (CPU-only wheels)
4. Install **uv** and all dependencies with the selected configuration.

**Note:** Default install location is **Local/Portable** (the current repo directory). Choose option **[2]** for user profile install (`~/vaila`).

**Git pull / multi-machine sync:** portable installs into a clone keep the committed `uv.lock` (CPU) on Git so `git pull` works. Use the automated sync runner to pull changes and auto-adapt the local environment cleanly without merge conflicts:

```bash
bash bin/sync_repo.sh
```

Or manually restore before pulling: `git restore uv.lock pyproject.toml && git pull && bash bin/setup_pyproject.sh`.

### 3. **What the Script Does**

The installation script automatically:

- Checks for **uv**; if missing, installs it automatically
- **Detects your hardware** (NVIDIA GPU via `nvidia-smi`) and prompts for GPU support preference
- **Selects the PyTorch dependency group** (`cuda` or `cpu`) — the committed `pyproject.toml` is never modified
- Installs **Python 3.12.16** (via uv) securely isolated for _vailá_
- Creates a virtual environment (`.venv`) with the correct dependencies from the start
- Syncs all dependencies using `uv sync` (with `--no-group cpu --group cuda` if GPU support was selected)
- Installs system packages via package manager if needed (`python3-tk`, `ffmpeg`, etc.)
- Configures desktop shortcut and application launcher (`~/.local/share/applications/vaila.desktop`)
- **Automatically falls back** to CPU-only configuration if GPU installation fails

### 4. **Manual Installation (Alternative)**

If you prefer to install manually using uv:

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and install vailá
git clone https://github.com/vaila-multimodaltoolbox/vaila
cd vaila

# The same pyproject.toml works on every machine: the hardware is a uv group.

# Initialize Python version
uv python pin 3.12.16

# Create virtual environment
uv venv --python 3.12.16

# Install dependencies (committed uv.lock already covers CPU, CUDA and macOS)
uv sync
# Or, on an NVIDIA GPU (CUDA 13.0 + TensorRT, driver 580 or newer; use --group cuda129 with older drivers):
# uv sync --no-group cpu --group cuda

# Create the `vaila` command once (the installers and bin/setup_pyproject.* already do it)
bash bin/install_vaila_command.sh     # Windows: pwsh bin/install_vaila_command.ps1

# Run vailá from any folder
vaila                                 # or: bash bin/run_vaila.sh

# Run a single module: activate the venv, then use python
source .venv/bin/activate             # Windows: .venv\Scripts\Activate.ps1
python vaila/sam3dinov3.py --help
```

**Note:** there is nothing to copy or configure beforehand — pass `--no-group cpu --group cuda` to `uv sync` on an NVIDIA machine and plain `uv sync` everywhere else. After that, start vailá with `vaila`, which never syncs. If you use `uv run` on CUDA machines, add `--no-sync` (or `export UV_NO_SYNC=1`): a bare `uv run` re-syncs the default `cpu` group and would undo the CUDA install.

---

## 🍎 For macOS

Installation is streamlined using **uv** with Apple Silicon Metal/MPS acceleration detection.

### 1. **Download _vailá_**

- **Option A (Git):**

  ```bash
  git clone https://github.com/vaila-multimodaltoolbox/vaila
  cd vaila
  ```

- **Option B (Zip):**
  - Download the `.zip` file from the [_vailá_ GitHub Repository](https://github.com/vaila-multimodaltoolbox/vaila)
  - Extract it
  - **Important:** Rename the folder from `vaila-main` to `vaila`
  - Open a terminal inside the folder (`cd path/to/vaila`)

### 2. **Run the Installation Script**

If you **already cloned** the repo, prefer running the local script (keeps `uv.lock` / `git pull` clean):

```bash
cd path/to/vaila
chmod +x install_vaila_mac.sh
./install_vaila_mac.sh
```

Without a clone, fetch and run it directly — `curl` or `wget`, same command shape as Linux:

```bash
# with curl (preinstalled on macOS)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/vaila-multimodaltoolbox/vaila/main/install_vaila_mac.sh)"

# with wget (brew install wget first)
/bin/bash -c "$(wget -qO- https://raw.githubusercontent.com/vaila-multimodaltoolbox/vaila/main/install_vaila_mac.sh)"
```

The script will:

1. Detect your architecture (**Apple Silicon** `arm64` vs **Intel** `x86_64`).
2. If Apple Silicon, ask if you want to use **Metal/MPS** acceleration (recommended).
3. Automatically select the PyTorch dependency group (no file is modified):
   - **Apple Silicon**: default `cpu` group — the macOS PyPI wheel **is** the Metal/MPS build
   - **Intel**: same default group, CPU-only at runtime
4. Install **uv** and all dependencies with the selected configuration.

**Note:** Default install location is **Local/Portable** (the current repo directory). Choose option **[2]** for user profile install (`~/vaila`).

### 3. **What the Script Does**

The installation script automatically:

- Checks for **uv**; if missing, installs it automatically
- Installs system dependencies via Homebrew (if needed)
- **Detects your architecture** (Apple Silicon vs Intel) and prompts for Metal/MPS acceleration
- **Selects the PyTorch dependency group** (`cpu`, i.e. the Metal/MPS wheel on Apple Silicon) — the committed `pyproject.toml` is never modified
- Installs **Python 3.12.16** (via uv) securely isolated for _vailá_
- Creates a virtual environment (`.venv`) with the correct dependencies from the start
- Syncs all dependencies using `uv sync`
- Sets up the macOS application bundle with icon in Applications folder
- **Automatically falls back** to CPU-only configuration if Metal installation fails

**Notes:**

- You may be prompted for your password when the script uses sudo to create the symbolic link or application launcher.

---

## Running _vailá_ — GUI and CLI

### GUI (recommended)

```bash
vaila            # from any folder; never re-syncs the environment
```

The installers and `bin/setup_pyproject.*` create this command. In a fresh `git clone` without
them, run `bash bin/install_vaila_command.sh` (Windows: `pwsh bin/install_vaila_command.ps1`) once.

From a repo checkout, `uv run vaila` (GUI) and `uv run vaila-cli` (terminal menu) also work.
They are `[project.scripts]` entry points and go through `uv`, so on an NVIDIA machine add
`--no-sync` (or `export UV_NO_SYNC=1`), or the CUDA wheels are replaced by the CPU ones.

Or, without typing that:

- **Desktop / Start Menu / Applications** shortcut created by the installer (with icon)
- **Windows Terminal** profile pre-configured by the installer (Windows)
- Portable launch scripts created by the installer:
  - 🐧 🍎 `./run_vaila.sh` (default install dir, or `~/vaila` if you chose the user-profile option)
  - 🪟 `.\run_vaila.ps1`, or double-click `run_vaila.bat`

All of these run _vailá_ through the same `uv`-managed virtual environment created at install time.

### CLI

Most `vaila/*.py` modules also run standalone from the command line, e.g.:

```bash
uv run vaila/vaila_sam.py -i video.mp4 -o out/ -t person
uv run vaila/sam3dinov3.py -i video.mp4 -o out/ --focal-px 1400
# Lens distortion: camera presets or straight lines; see vaila/help/lens_distortion.md
uv run vaila/lens_distortion.py
# 3D in metres on the laboratory floor (Z-up `_lab` files); see vaila/help/sam3dinov3.md
uv run vaila/sam3dinov3.py -i video.mp4 -o out/ --calib-dir floor/
uv run vaila/interp_smooth_split.py -i /path/to/csv_dir -c smooth_config.toml
```

Every GUI **Run** button also prints its equivalent copy-paste CLI command to the terminal, so you can recover the exact flags used from a GUI session.

### Full script reference

For the CLI flags, GUI button location, required extras, and outputs of **every** script — see the Script Help Index:

- **[Script Help Index (HTML)](vaila/help/index.html)** · **[Script Help Index (Markdown)](vaila/help/index.md)**

---

## 🧪 Automated Testing

_vailá_ includes an automated test suite to ensure the reliability of biomechanical calculations and data processing pipelines.

### Running Tests

To run the full test suite, use **uv**:

```bash
uv run pytest
```

GitHub Actions runs the suite on every push and pull request to `main` with CPU wheels
([`.github/workflows/tests.yml`](.github/workflows/tests.yml); Linux is required, macOS and
Windows are experimental). Tests that need CUDA, gated model weights or large media skip
themselves when those are absent.

You can also run specific test files for more detailed output:

```bash
# Unit tests for biomechanical formulas
uv run pytest tests/test_vaila_and_jump.py -v

# Integration tests for full data pipelines
uv run pytest tests/test_vaila_and_jump_integration.py -v
```

The test suite covers:

- **Unit Tests:** Physics formulas (Force, Power, Energy), TOML configuration loading, and baseline calculations.
- **Integration Tests:** End-to-end processing of Time-of-flight, Jump-height, and MediaPipe data using real sample files.

---

### GPU support at a glance

| GPU | VRAM | Status | SAM 3 video (CUDA) | YOLO / MediaPipe |
|---|---|---|---|---|
| RTX 4090 | 24 GiB | **Measured** (2026-12-12, 400-frame 1080p clip) | chunk 217 frames, peak 10.76 GiB, about 0.36 s/frame | CUDA + TensorRT |
| RTX 3090 | 24 GiB | Supported, **not yet measured** | predicted like the 4090 (chunk about 217, peak about 10.9 GiB); expected to be slower | CUDA + TensorRT |
| RTX 5090 | 32 GiB | Supported, **not yet measured** | predicted chunk about 340 frames, peak about 14.4 GiB; needs driver 580+ and the `cuda` group (sm_120) | CUDA + TensorRT |
| RTX 5050 laptop | 8 GiB | **To be validated** | predicted chunks of about 20 frames (floor 16), peak about 5.4 GiB with ~7 GiB free; slower, and close to the limit if the desktop uses more VRAM | CUDA + TensorRT (profile HIGH) |
| Apple Silicon (M1 to M6), macOS 14 or newer | unified (16 GiB and up) | Supported without CUDA; the installer stops on macOS 13 and earlier, and on Intel Macs | **does not run** (needs CUDA, even with 128 GiB) | YOLO on Metal/MPS (batch defaults by unified memory, estimates not measured yet); MediaPipe on CPU. Measured: not yet on any Mac |
| AMD / Intel GPU | any | CPU only | **does not run** | CPU (AMD ROCm only if you install the ROCm PyTorch yourself) |

Apple Silicon, AMD and Intel run the YOLO and MediaPipe tools; SAM 3, Sapiens2 and SAM 3D Body need NVIDIA CUDA.

Predicted values are estimates until measured. The machine profile (`~/.vaila/gpu_profile.json`) learns from each run. The full matrix is in [`vaila/help/gpu_guide.md`](vaila/help/gpu_guide.md).

---

## ⚡ GPU Support & Optimization

_vailá_ provides comprehensive GPU support across all platforms with automatic hardware detection and optimized dependency installation.

### Installation-Time GPU Support

During installation, the scripts automatically:

- **Detect NVIDIA GPUs** (Windows/Linux) or **Apple Silicon** (macOS)
- **Prompt you** to choose GPU or CPU-only installation
- **Select the PyTorch dependency group**:
  - Windows / Linux + NVIDIA: `cuda` (CUDA 13.0 + TensorRT; older drivers: `--target=cuda129` in `bin/setup_pyproject`)
  - macOS: `cpu` (the PyPI wheel provides Metal/MPS)
  - Fallback: `cpu` (CPU-only, always available)

### Runtime GPU Optimization

_vailá_ includes a **HardwareManager** that automatically optimizes performance for your specific computer:

- **Auto-Export**: The first time you run a model, _vailá_ builds a custom `.engine` file for your GPU.
  - _Note_: This process takes 2-5 minutes on the first run.
- **Cross-Platform**:
  - On **Windows**, it uses `trtexec.exe` to build Windows-compatible engines.
  - On **Linux**, it builds Linux-compatible engines.
  - Both can coexist in the same folder if you dual-boot.
- **Profiles**:
  - **The toolbox automatically selects valid settings (Workspace size, Precision) based on your VRAM.**

---

## Uninstallation Instructions

### For Uninstallation on Linux 🐧

1. **Run the uninstall script**:

```bash
chmod +x uninstall_vaila_linux.sh
./uninstall_vaila_linux.sh
```

- The script will:
  - Remove the uv virtual environment (`.venv`).
  - Delete the `~/vaila` directory.
  - Remove the desktop entry.
  - Best-effort: remove any leftover legacy `vaila` Conda environment from old installs.

**Notes:**

- Run the script as your regular user, not with sudo.

### For Uninstallation on macOS 🍎

1. **Run the uninstall script**:

```bash
chmod +x uninstall_vaila_mac.sh
./uninstall_vaila_mac.sh
```

- The script will:
  - Remove the uv virtual environment (`.venv`).
  - Delete the `~/vaila` directory.
  - Remove `vaila.app` from `/Applications` and `~/Applications`.
  - Refresh the Launchpad to remove cached icons.
  - Best-effort: remove any leftover legacy `vaila` Conda environment from old installs.

**Notes:**

- Run the script as your regular user, not with sudo.
- You will be prompted for your password when the script uses `sudo` to remove the app from `/Applications`.

### For Uninstallation on Windows 🪟

1. **Run the uninstallation script** (PowerShell, Administrator recommended):

```powershell
.\uninstall_vaila_win.ps1
```

If you encounter execution policy restrictions, run:

```powershell
powershell -ExecutionPolicy Bypass -File .\uninstall_vaila_win.ps1
```

The script will:

- Remove the uv virtual environment (`.venv`).
- Delete the installation directory (`C:\Program Files\vaila` or `C:\Users\<YourUser>\vaila`).
- Remove the Windows Terminal `vaila` profile (settings.json).
- Delete the Desktop and Start Menu shortcuts if they exist.
- Best-effort: remove any leftover legacy `vaila` Conda environment from old installs.

---

## Documentation

### 📚 Script Help Documentation

Every module and script in vailá — description, GUI button location, required extras, CLI usage, configuration parameters, and input/output formats — is documented in the **Script Help Index**:

- **[Script Help Index (HTML)](vaila/help/index.html)** - Complete documentation for all Python modules and scripts (HTML version)
- **[Script Help Index (Markdown)](vaila/help/index.md)** - Complete documentation for all Python modules and scripts (Markdown version)

### 📖 Additional Documentation

- **[AGENTS.md](AGENTS.md)** - `uv run` recipes, hybrid CPU vs CUDA dependency groups, SAM 3 / FIFA pointers
- **[Hardware & GPU Diagnostics Guide](vaila/help/gpu_guide.md)** - GPU testing, TensorRT profiles, and CUDA diagnostics (`gputest.py` / footer button **GPU Test**)
- **[Project Documentation](docs/index.md)** - Overview and module documentation
- **[Hugging Face setup (per PC)](docs/huggingface_setup.md)** - Gated SAM / SAM 3D / Sapiens2 login + download
- **[Help Guide](docs/help.md)** - User guide and installation instructions
- **[Install & Run Guide](docs/install.md)** - Detailed Linux/Windows/macOS install, GPU backend selection, and troubleshooting
- **[GUI Button Documentation](docs/vaila_buttons/README.md)** - Complete documentation for all GUI buttons

---

## Citing _vailá_

If you use _vailá_ in your research or project, please consider citing our work:

```bibtex
@misc{vaila2024,
  title={vailá - Versatile Anarcho Integrated Liberation Ánalysis in Multimodal Toolbox},
  author={Paulo Roberto Pereira Santiago and Guilherme Manna Cesar and Ligia Yumi Mochida and Juan Aceros and others},
  year={2024},
  eprint={2410.07238},
  archivePrefix={arXiv},
  primaryClass={cs.HC},
  url={https://arxiv.org/abs/2410.07238}
}

@article{tahara2025predicting,
  title={Predicting walkway spatiotemporal parameters using a markerless, pixel-based machine learning approach},
  author={Tahara, Ariany K and Chinaglia, Abel G and Monteiro, Rafael LM and Bedo, Bruno LS and Cesar, Guilherme M and Santiago, Paulo RP},
  journal={Brazilian Journal of Motor Behavior},
  volume={19},
  number={1},
  pages={e462--e462},
  year={2025}
}

@article{Mochida2025,
  author = {Mochida, Ligia Yumi and Santiago, Paulo R. P. and Lamb, Miranda and Cesar, Guilherme M.},
  title = {Multimodal Motion Capture Toolbox for Enhanced Analysis of Intersegmental Coordination in Children with Cerebral Palsy and Typically Developing},
  journal = {Journal of Visualized Experiments},
  year = {2025},
  number = {206},
  pages = {e69604},
  doi = {10.3791/69604},
  url = {https://www.jove.com/t/69604/multimodal-motion-capture-toolbox-for-enhanced-analysis}
}

@article{chinaglia2026automating,
  title={Automating Timed Up and Go Phase Segmentation and Gait Analysis via the tugturn Markerless 3D Pipeline},
  author={Chinaglia, Abel Gon{\c{c}}alves and Cesar, Guilherme Manna and Santiago, Paulo Roberto Pereira},
  journal={arXiv preprint arXiv:2602.21425},
  year={2026},
  doi = {10.48550/arXiv.2602.21425},
  url = {https://arxiv.org/abs/2602.21425}
}
```

## You can also refer to the tool's GitHub repository for more details and updates

- [_vailá_ on arXiv](https://arxiv.org/abs/2410.07238)
- [_vailá_ GitHub Repository](https://github.com/vaila-multimodaltoolbox/vaila)

## Contribution

We encourage creativity and innovation to enhance and expand the functionality of this toolbox. You can make a difference by contributing to the project! To get involved, feel free to fork the repository, experiment with new ideas, and create a branch for your changes. When you're ready, submit a pull request so we can review and potentially integrate your contributions.

See **[CONTRIBUTING.md](CONTRIBUTING.md)** for workflow, style, and tests. For **security** (secrets, reporting vulnerabilities), see **[SECURITY.md](SECURITY.md)**.

Don't hesitate to learn, explore, and experiment. Be bold, and don't be afraid to make mistakes—every attempt is a step towards improvement!

## Releases and versioning

The **installable package version** is defined in **`pyproject.toml`** (`[project].version`). That is what **`uv`** and **`pip`** report (e.g. when you `uv sync` or install from PyPI). Milestone **`0.4.6`** aligned the package line and the banner. The **GUI/CLI banner** in `vaila.py` and the installable package in `pyproject.toml` are both **`0.4.19`** (25 November 2026). Every time *vailá* opens, it also checks GitHub in the background (no 20 h wait) and prints one line in the terminal saying whether it is up to date or a newer version exists, like the Claude Code CLI. Between milestones the banner is bumped on script changes per the metadata rule in `CLAUDE.md`, while the `pyproject.toml` package version is bumped separately for packaging/releases.

**GitHub releases** may use an additional **milestone codename**: **`rp`** refers to **Ribeirão Preto**, plus a date suffix (day + abbreviated month + two-digit year), e.g. **`rp23mar26`** for 23 Mar 2026. This codename does not replace the package version.

**Ready-made installers:** the newest GitHub release ships `vaila_installer.exe` (Windows) and `vaila_installer.dmg` (macOS), built automatically from the release tag — download them from **[Releases → Latest](https://github.com/vaila-multimodaltoolbox/vaila/releases/latest)**. Linux uses `install_vaila_linux.sh` (above).

Maintainership policy, tag commands, and automated multi-OS installer builds (Windows `.exe` and macOS `.dmg` via GitHub Actions) are documented in **[docs/github_release_guide.md](docs/github_release_guide.md)** and **[CONTRIBUTING.md — Versioning and GitHub releases](CONTRIBUTING.md#versioning-and-github-releases)**.

## License

This project is licensed under the GNU Affero General Public License v3.0 (AGPLv3).
This license ensures that any use of vailá, including network/server usage,
maintains the freedom of the software and requires source code availability.

For more details, see the [LICENSE](LICENSE) file or visit:
<https://www.gnu.org/licenses/agpl-3.0.html>
