# SAM3+DINOv3 3D (`sam3dinov3.py`)

## Module information

- **Category:** Markerless 3D / Meta (Facebook)
- **Version:** 0.4.19
- **Updated:** 2026-12-23
- **GUI:** Frame B → **Markerless 3D** → **SAM3+DINOv3 3D**
- **CLI:** Yes
- **Identity lock (default):** the people picked on the first valid frame (up to `--max-persons`) are kept to the end of the video; if SAM re-assigns a new id to the same person it is bridged by bbox proximity, and another person is never adopted.
- **Runtime:** NVIDIA CUDA required (the upstream estimator moves its batch to `cuda` unconditionally)
- **Retomada:** `--resume /caminho/processed_sam3dinov3_...` pula vídeos já concluídos e reaproveita `sam3/sam_tracks.csv`; informe também `-i` com a pasta original. Sem `--resume`, uma execução repetida com o mesmo `-i`/`-o` já retoma sozinha o `processed_sam3dinov3_*` correspondente (auto-resume); use `--fresh` para forçar uma pasta nova.
- **Batch recursivo:** `--recursive/-r` com `--depth/-d N` percorre `-i` procurando subpastas com vídeos crus, pulando pastas já processadas e nunca descendo em uma saída `processed_sam3dinov3_*`/`*_visualized_id_N` já gerada.
- **GPU profile (SAM3 stage):** the SAM 3 stage plans its VRAM and chunk size with the per-machine profile (`~/.vaila/gpu_profile.json`); the first line of the stage shows `[SAM3 GPU] ... profile=learned|class-default`. See [gpu_profile](gpu_profile.md) and [vaila_sam](vaila_sam.md). Only the RTX 4090 was measured; other cards use extrapolated defaults until the machine learns. Supported GPUs and their validation status: [GPU support matrix](gpu_guide.md#gpu-support-matrix).

## What this pipeline does

Monocular **markerless 3D**: a single video in, a per-person 3D skeleton and body
mesh out. It is the 3D counterpart of [sam3sapiens2](sam3sapiens2.md) — same SAM3
front-end, different second stage.

1. **SAM 3 runs first** and defines each person's bounding box, silhouette, score
   and persistent `obj_id`.
2. **SAM 3D Body (DINOv3 ViT-H/16+ backbone)** receives only those SAM boxes and
   silhouettes, through
   `SAM3DBodyEstimator.process_one_image(bboxes=..., masks=...)`.
   The upstream **ViTDet detector and SAM2 segmentor are never loaded** — that
   saves VRAM and keeps SAM 3 as the single source of identity.
3. For each person the model regresses an **MHR (Momentum Human Rig)** mesh, 3D
   joints in metres, their 2D reprojection in pixels, the camera translation
   `cam_t` and the focal length.
4. `person_id == sam_obj_id`, so no second Re-ID stage can swap identities.

Because the boxes and masks come from a *video* tracker rather than per-frame
detection, identities stay stable across the whole clip — which is what makes the
per-joint 3D trajectories usable for biomechanics.

## Requirements

```bash
# Recommended 1-command installer (installs CUDA, SAM 3, Sapiens2, and SAM 3D Body):
./install_vaila_linux.sh --full            # Linux
.\install_vaila_win.ps1 -Full              # Windows

# Or manual template switch:
bash bin/setup_pyproject.sh --target=cuda --full --yes
uv run hf auth login
uv run hf auth whoami   # must exit 0; need huggingface-hub >= 1.22
uv run vaila/vaila_sam.py --download-weights
bash bin/setup_fifa_sam3d.sh
```

Per-PC Hub login, version pins, and `0.00B` / lock recovery:
**[docs/huggingface_setup.md](../../docs/huggingface_setup.md)**.

> **Why there is no `pip install -e`.** Upstream `sam-3d-body` ships no
> `pyproject.toml`/`setup.py`, so it cannot be installed as a package. The setup
> script clones it to `sam_3d_body/` and installs only its runtime dependencies
> with `--no-deps` (protecting your CUDA torch build); this module then puts the
> **checkout root** on `sys.path` automatically. Set `VAILA_SAM3D_BODY_DIR` to
> use a checkout kept somewhere else.
>
> Two dependency traps worth knowing: `omegaconf` requires
> `antlr4-python3-runtime==4.9.3` (4.13 raises *"Could not deserialize ATN with
> version 3"*), and the MHR body model is the PyPI package **`mhr`**.

The weights land in `vaila/models/sam-3d-dinov3/`:

| File                   | Role                                     |
| ---------------------- | ---------------------------------------- |
| `model.ckpt`           | SAM 3D Body checkpoint (DINOv3 backbone) |
| `model_config.yaml`    | Backbone/decoder configuration           |
| `assets/mhr_model.pt`  | Momentum Human Rig body model            |

Both `facebook/sam3` and `facebook/sam-3d-body-dinov3` are **gated** — a 403 means
the Hugging Face account has not been granted access yet.

Model weights keep their respective **Meta licenses**, separate from vailá's AGPL
source license.

## GUI

Open **Markerless 3D → SAM3+DINOv3 3D**. The dialog collects the input video/folder,
the output parent, the SAM 3 text prompt, and the 3D options. Pressing **Run**
prints the equivalent CLI to the terminal (prefix `>>`) and then launches exactly
that command in an isolated GPU subprocess — so any GUI run is reproducible from
the shell.

## Target mode: follow one person and one ball

Instead of lifting everyone, choose the targets on one frame. Only they are tracked
and only that person goes to SAM 3D Body.

```bash
# 1. Numbered detections on the first frame: targets_preview.png / .json
uv run --no-sync python -u vaila/sam3dinov3.py -i clip.mp4 -o out --preview-targets

# 2. Follow person P24 and ball B5
uv run --no-sync python -u vaila/sam3dinov3.py -i clip.mp4 -o out \
  --targets out/targets_preview.json --person-id 24 --ball-id 5
```

In the GUI: **Preview…**, type the Person ID and Ball ID, then **Run**. When the ball was
not detected, drag a rectangle around it on the preview image (CLI: `--ball-box x1 y1 x2 y2`).

How it works: the SAM 3 *tracker* (no per-frame detector) follows the chosen boxes; a
YOLO26 pass on a crop around each target checks it. Where the detector contradicts the
tracker, the path is rebuilt from detections; other balls and players are excluded.

| Status | Meaning | Measured? |
| --- | --- | --- |
| `tracked` | tracker confirmed by the detector | yes |
| `unverified` | tracker only (detector silent) | yes, check it |
| `reacquired` | tracker was wrong or empty; detector position | yes |
| `predicted` | interpolated, only in `pred_cx`/`pred_cy` | no |
| `lost` | nothing | no |

The chosen person is written as **ID 1** everywhere (tracks, 3D, overlay; e.g.
`sam3dinov3_visualize.py --id 1`). The preview number (P24) stays in the folder name and
in `source_ids` of the summary. An earlier ID-mode run is processed again in the same folder. An earlier region run is not
resumed: a new `_R…` folder is created, the old one is left as it was, and hand edits of
`chosen` must be repeated.

Outputs, in `<video>_P<id>_B<id>/`:

- `<video>_person_tracks.csv`, `<video>_ball_tracks.csv`: status, box, centre and bottom point per frame.
- `<video>_targets_pixel.csv`: `frame,p1_x,p1_y,p2_x,p2_y,p3_x,p3_y` for DLT2D / `rec2d`:
  p1 = person ground contact (lowest foot keypoints), p2 = ball bottom, p3 = ball centre.

Limits:

- DLT2D is valid only on the calibrated plane: a ball in the air, or a foot off the floor, is biased.
- The ball has no 3D. A ball hidden by the foot is left empty (`predicted`).
- Check the overlay: an `unverified` frame can still be wrong.
- IDs belong to one video, so folders and `--recursive` are rejected here (use regions, below).
- Needs `vaila/models/yolo26x.pt` (or `yolo26m`/`yolo26n`) for the check; without it nothing is verified.

## Batch by initial region (no IDs to type)

When every video starts with the athlete and the objects in roughly the same places,
describe those places once and process a whole folder. `regions.toml` uses
**fractions of the frame** (0-1: `x1, y1, x2, y2`), so it also works across resolutions.
It assumes a similar camera position and framing in all videos.

Each line is one object: the name is the SAM 3 text prompt (English). `person` is
required; `ball` is the sports ball; any other name (`cone`, `"traffic cone"`, `chair`)
also works. Objects that start together can share the same box. One target per name.

```toml
[regions]
person = [0.75, 0.45, 0.95, 0.72]   # the feet must be inside
ball   = [0.75, 0.45, 0.95, 0.72]   # optional; the centre must be inside
cone   = [0.75, 0.45, 0.95, 0.72]   # optional

[search]
max_seconds = 2.0                    # if something is missing, look at later frames
step_seconds = 0.25
```

```bash
# 1. choose only, then look at <run>/selection/<video>/targets_preview.png
python vaila/sam3dinov3.py -i videos/ -o out --regions regions.toml --select-only
# 2. process (same -o: reuses the run folder and the choices you checked)
python vaila/sam3dinov3.py -i videos/ -o out --regions regions.toml
```

In the window: **Draw regions…** (first frame of the first video), drag a box, tick
*Person* / *Ball* and type any other names, **Add box**; repeat for objects elsewhere,
**Save regions**, **Check selection**, then **Run**.

**Which one is chosen.** With several candidates inside a region, the score is 60 %
box size (relative to the largest) and 40 % closeness to the region centre. An object
whose box is the same as the person's is judged by closeness to the **person's feet**.
`selection/selection_report.csv` lists each video:

| status | meaning |
|---|---|
| `ok` | one candidate per region |
| `ambiguous_<name>` | more than one candidate: **check the PNG** |
| `no_<name>` | that object was not found; the run goes on without it |
| `no_person` | video skipped (listed under `skipped` in the batch summary) |

A tight region matters: if the athlete has already left it, whoever is inside is
followed. `no_ball` together with `ambiguous_person` is a good sign to check.
To correct a choice, edit `"chosen"` in `selection/<video>/targets_preview.json`
(numbers are those of the PNG labels) and run again with the same `-o`.
Changing `regions.toml` selects again. Outputs go to `<video>_R<code of the regions>/`.

`--regions` cannot be combined with `--targets`, `--person-id`, `--ball-id`,
`--person-box`, `--ball-box`, `--preview-targets`, `--sam-results` or `--sam-frame`
(later frames are covered by `[search]`).

**Other objects.** Outputs are `<video>_<name>_tracks.csv`, one box per name on the
overlay, and two more points each in `_targets_pixel.csv` after the fixed p1-p3
(p4 = bottom, p5 = centre of the first extra object, and so on; see `pixel_points` in the
summary). The YOLO26 check only knows COCO classes: for any other object (such as `cone`)
the SAM 3 track is **not verified** (`unverified`) and drift is not detected. In ID mode
use `--object-id NAME=N` with a preview JSON made by the region selection.

## Laboratory frame in metres (`_lab` files)

`<video>_id_NN_mhr70_rec3d.csv` is in the **camera frame** (metres; X right, **Y down**,
Z away from the camera). Each run also writes, without changing it:
`..._mhr70_rec3d_lab.csv`, `.3d`, `..._lab_m.c3d` and `<video>_lab_info.json`
(read its `mode`).

| mode | what you get |
|---|---|
| `calibrated` | floor frame of your `.ref2d` control points, Z up, camera tilt corrected |
| `approximate` | only rotated (X right, Y forward, Z up), XY centred, floor at Z=0. **Tilt and depth are not corrected: do not use absolute positions or distances** |

Calibrate with the floor DLT2D (at least 4 floor points measured in metres; see
`vaila/help/monocular_planar_align.md`). The same folder serves every video of a fixed camera.

```bash
# new run or batch
python vaila/sam3dinov3.py -i videos/ -o out --regions regions.toml --calib-dir floor/
# a run you already have (no reprocessing)
python vaila/sam3dinov3_lab.py --run-dir processed_sam3dinov3_.../ --calib-dir floor/
```

`floor/` holds `floor.ref2d` plus the clicked pixels of the same points (or a `.dlt2d` and
its `.ref2d`). Also: `--dlt2d`, `--ref2d`, `--calib-pixels`, `--subject-height-m`, `--no-lab`.
In the window: **Floor calibration folder (DLT2D)**.

- The axes and origin are those of the `.ref2d`: number the points so that X and Y are
  right-handed seen from above (X, then Y counter-clockwise). If the body comes out upside
  down the run falls back to `approximate` and says why.
- Body size comes from the network unless `--subject-height-m` is given.
- Lens distortion is not corrected: with a wide-angle camera, undistort the video first.
- Open `_lab` files in mkvis3d **without** *Convert Monocular* (they are already Z-up).

## CLI

```bash
# Simplest run: SAM 3 + SAM 3D Body on one clip or a folder
uv run python -u vaila/sam3dinov3.py -i /path/to/video_or_folder -o /path/to/output -t person

# Reuse an existing SAM run instead of re-segmenting
uv run python -u vaila/sam3dinov3.py -i /path/to/videos -o /path/to/output \
    --sam-results /path/to/processed_sam_YYYYMMDD_HHMMSS

# Metric-accurate run with a known focal length, plus mesh export
uv run python -u vaila/sam3dinov3.py -i clip.mp4 -o /path/to/output \
    --focal-px 1400 --save-mesh

# Same Chessboard Calib TOML as yolo_depth3d (monocular or multi-cam run)
uv run python -u vaila/sam3dinov3.py -i clip.mp4 -o /path/to/output \
    --intrinsics-toml processed_chessboard_calib_*/cam_intrinsics.toml

# Validate paths, weights and the plan without touching the GPU
uv run python -u vaila/sam3dinov3.py -i clip.mp4 -o /tmp/out --dry-run
```

### Main options

| Flag                     | Default   | Meaning                                                        |
| ------------------------ | --------- | -------------------------------------------------------------- |
| `-t, --text`             | `person`  | SAM 3 text prompt                                              |
| `--sam-results`          | –         | Reuse `processed_sam_*` (batch parent or per-video dir)         |
| `--weights-dir`          | auto      | SAM 3D Body weights dir                                        |
| `--inference-type`       | `full`    | `full` (body+hand), `body`, or `hand`                          |
| `--focal-px`             | auto      | Known focal length in px — see *Scale caveat*                   |
| `--focal-from-dlt3d`     | –         | Take the focal from this camera's `.dlt3d` (first row); `--focal-px` wins. Wide lenses (~860 px) run with the 2203 px default give depth ~2.5× too large and a ~5 % small body |
| `--intrinsics-toml`      | –         | Chessboard Calib `<camera>_intrinsics.toml` (overrides `--focal-px`) |
| `--fov-estimator`        | –         | Optional upstream FOV estimator (e.g. `moge2`); extra weights   |
| `--no-mask`              | off       | Use SAM boxes/IDs but skip mask-conditioned inference           |
| `--stride`               | `1`       | Run inference every Nth frame                                   |
| `--bbox-padding`         | `0.12`    | Context padding around the SAM contour box                      |
| `--contour-margin`       | `8`       | Dilation (px) applied to the SAM silhouette                     |
| `--max-persons`          | `32`      | Cap on people per frame                                        |
| `--no-lock-identity`     | off       | Disable identity lock (per-frame re-ranking, may swap people)  |
| `--lock-id ID [ID...]`   | auto      | Lock these SAM `obj_id`s instead of the top people of the first valid frame |
| `--save-mesh`            | off       | Write per-frame MHR vertices to `meshes/*.npz` (large)          |
| `--profile-timing` | off | Print per-stage timing (decode / guidance / inference / write) at the end |
| `--no-fast-math` | off | Disable TF32 + cuDNN autotune (default on for CUDA GPUs) |
| `--sync-io` | off | Write overlay/mesh synchronously (default: ordered background writer thread) |
| `--mesh-compress` | off | zlib-compress `meshes/*.npz` (smaller, slower; default is uncompressed) |
| `--gpu-workers` | 1 | N parallel SAM 3D Body processes on one GPU (frame ranges, merged automatically); integer or `auto`. Measured on an RTX 5090 (1 person, 2084 frames): no speed-up over 1 (8m55 vs 7m53 total) because the GPU time-slices processes — keep 1 unless you have MPS/multiple GPUs |
| `--no-overlay`           | off       | Skip the overlay video                                          |
| `--dry-run`              | off       | Validate and print the plan, no GPU inference                   |
| `--resume RUN_DIR`       | –         | Continue an interrupted batch (explicit pin)                    |
| `--fresh`                | off       | Ignore any matching prior run under `-o`; force a new output dir |
| `--recursive, -r`        | off       | Walk `-i` for subdirectories with raw videos, batch each one     |
| `--depth, -d N`          | `-1`      | With `--recursive`: `-1` unlimited, `0` root only, `1-99` levels |

### Automatic resume (default, no flag needed)

Re-running the same command (same `-i` and `-o`) auto-detects a matching
`processed_sam3dinov3_*` directory already under `-o` — via a
`BATCH_INPUT.json` marker written at batch start, or the completed run's own
`sam3dinov3_batch_summary.json` — and resumes it exactly like `--resume`
would, printing:

```text
Auto-resume: found matching run, reusing /path/to/processed_sam3dinov3_...
Resume: 3/8 videos already completed, 5 remaining
[SKIP] Already processed: clip_003.mp4
```

Pass `--fresh` to ignore any match and start a brand-new timestamped output
directory instead. `--fresh` and `--resume` are mutually exclusive.

## Outputs

Each video gets its own subdirectory inside `processed_sam3dinov3_<timestamp>/`.

| File                                    | Content                                                      |
| --------------------------------------- | ------------------------------------------------------------ |
| `<video>_sam3dinov3_overlay.mp4`        | SAM contour/bbox/ID + reprojected 3D skeleton, colored by joint side (left=green, right=orange, center/spine=blue) — v0.3.98, same palette as [sam3dinov3_visualize](sam3dinov3_visualize.md) |
| `<video>_sam3dinov3_keypoints3d.csv`    | Long table: root-relative **and** camera-frame metres         |
| `<video>_sam3dinov3_keypoints2d.csv`    | Long table: reprojected pixels                                |
| `<video>_sam3dinov3_camera.csv`         | Per-frame focal length, `cam_t`, bbox                         |
| `<video>_sam3dinov3_joint_angles.csv`   | Long table: local (parent-relative) joint angles for the model's own 127-joint MHR rig — Euler XYZ degrees + scalar-first quaternion, from the model's own regressed rotations — v0.3.99, see [joint_kinematics](joint_kinematics.md) |
| `<video>_id_NN_mhr70_3d.csv`            | Wide, named columns (`nose_x,nose_y,nose_z,…`)                |
| `<video>_id_NN_mhr70_rec3d.csv`         | Wide, vailá `rec3d` convention (`p0_x,p0_y,p0_z,…`)           |
| `<video>_id_NN_markers.csv`             | Wide 2D for REC2D / `getpixelvideo.py`                        |
| `<video>_sam3dinov3_predictions.json.gz`| Full provenance + per-instance predictions                    |
| `meshes/frame_NNNNNN.npz`               | Only with `--save-mesh`: vertices, `obj_ids`, `cam_t`         |
| `mesh_faces.npy`                        | Only with `--save-mesh`: shared MHR topology                  |
| `sam3dinov3_summary.json`               | Machine-readable run summary                                  |
| `README_sam3dinov3.txt`                 | Verbose per-run schema/units description                      |
| `FAILED_sam3dinov3.txt`                 | Present only when the stage fails                             |

`NN` is the SAM `obj_id`, zero-padded — the same identity you see in the overlay
and in the SAM outputs.

## Keypoints

The analysis columns use the **first 70 of the 308 MHR keypoints** (`mhr70`):
body, feet, full hands, plus anatomical extras (`left-olecranon`,
`right-cubital-fossa`, `left-acromion`, `neck`, …). Hyphens become underscores in
CSV headers (`left-shoulder` → `left_shoulder_x`).

## Coordinate systems and units

| Columns                | Meaning                                                                 |
| ---------------------- | ----------------------------------------------------------------------- |
| `x_m, y_m, z_m`        | Root-relative 3D joints, metres, camera axes (OpenCV: +x right, +y down, +z forward) |
| `xcam_m, ycam_m, zcam_m` | Camera-frame absolute joints = root-relative + `cam_t`                |
| `x_px, y_px`           | Perspective reprojection into the original full frame                    |
| `frame`                | Zero-based, matching the source video and the SAM outputs                |

Use the **`xcam_*` columns** for inter-person distances and depth; the wide
`*_mhr70_3d.csv` / `*_mhr70_rec3d.csv` files already contain those.

> ### Scale caveat
>
> Monocular depth is metric only up to the assumed camera intrinsics. Prefer
> `--intrinsics-toml` from Chessboard Calib (one-video run is enough) or
> `--focal-px`. Without either, the model falls back to a default FOV
> (`f = sqrt(W² + H²)`), so absolute depth inherits that assumption.
> Priority: `--cam-int-npy` > `--intrinsics-toml` > `--focal-px` > default FOV. Supply the true focal length in pixels
> (or a FOV estimator) whenever absolute distances matter. Relative joint
> geometry within one person is far less sensitive to this than absolute depth.

## Performance notes

- One **isolated GPU subprocess per video**, so a CUDA OOM on one clip cannot
  poison the rest of the batch (`--no-isolate-batch` disables this for debugging).
- `--save-mesh` writes roughly **220 KB per person per frame** — enable it only
  when you actually need the surface, not just joints.
- `--stride N` trades temporal resolution for speed; frames between inference
  steps carry no instances.
- The upstream model prints a banner per person per frame; that chatter is
  silenced by default (`--verbose-model` restores it).

## Related modules

- [video_stabilizer](video_stabilizer.md) — handheld video stabilization to remove camera ego-motion jitter before 3D pose estimation
- [planar_geometry_tracker](planar_geometry_tracker.md) — metric floor plane target calibration (tatame, soccer pitch)
- [monocular_dlt_align](monocular_dlt_align.md) — aligns monocular 3D joints and camera translation into the world coordinate frame
- [`tests/video_stabilizer/README_stabilizer.md`](../../tests/video_stabilizer/README_stabilizer.md) — complete end-to-end tutorial covering stabilization, planar geometry, and 3D capture
- [sam3sapiens2](sam3sapiens2.md) — same SAM3 front-end, 2D 308-keypoint pose
- [sapiens2_3d](sapiens2_3d.md) — this pipeline's bbox tightened by Sapiens2 keypoints before the same SAM 3D Body call
- [vaila_sam](vaila_sam.md) — SAM 3 video segmentation on its own
- [joint_kinematics](joint_kinematics.md) — shared math for `*_sam3dinov3_joint_angles.csv`
- [vaila_sapiens](vaila_sapiens.md) — Sapiens2 pose

## References

- SAM 3 — <https://ai.meta.com/research/sam3/>
- DINOv3 — <https://ai.meta.com/research/dinov3/>
- SAM 3D Body — <https://github.com/facebookresearch/sam-3d-body>
- Weights — <https://huggingface.co/facebook/sam-3d-body-dinov3>
- Rerun viewer — <https://github.com/rerun-io/sam3d-body-rerun>
