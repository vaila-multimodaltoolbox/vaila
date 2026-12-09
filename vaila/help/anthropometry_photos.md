# anthropometry_photos

## Module information

| Field | Value |
|-------|--------|
| **Category** | Analysis / Anthropometry |
| **File** | `vaila/anthropometry_photos.py` (+ `anthropo_views.py`, `anthropo_mesh.py`, `anthropo_geometry.py`, `anthropo_posture.py`, `body_composition.py`, `body_regions.py`, `anthropometry_report.py`) |
| **Version** | 0.4.19 |
| **Updated** | 09 December 2026 |
| **Author** | Paulo Santiago |
| **GUI** | Yes — Frame B → row 7 → **Anthropometry** |
| **CLI** | Yes |
| **Runtime** | GPU recommended (about 20 s for four photos on an RTX 4090, mesh included); YOLO26 weights download on first use |

## What it does

This module estimates body measurements and body composition from three or four photos of a standing person.

*vailá* takes the photos (**frontal**, **lateral** left and/or right, **posterior**) and the person's
**height, mass, age and sex**.

You get:

- **Girths**: neck, chest, waist (three definitions: narrowest/ISAK, rib–iliac midpoint/WHO, iliac
  crest/navel), hip, mid-thigh, calf, relaxed arm, forearm and wrist (left and right).
- **Breadths and depths**: bideltoid, biacromial, chest, waist and hip.
- **Lengths** (joint centres): upper arm, forearm, thigh, shank, trunk, hip height, crotch height and
  an arm-span estimate.
- **Body volume and surface area** of the fitted 3D mesh.
- **Body composition**: body fat (%), fat mass and fat-free mass (kg) with a 95 % interval, BMI,
  waist/hip, waist/height, ABSI, BRI and conicity index.
- A **quality report** for every photo, and with `--reference` a **comparison with tape measures
  and with a lab body composition** (BIA, DXA): subject data, % fat, masses, every equation, body
  volume (see [External reference](#external-reference-tape-bia-dxa)).
- A **teaching report** in Portuguese (`relatorio_pt.html`) and English (`report_en.html`), and an
  **interactive 3D mannequin of the subject** (`body_3d.html`), painted with the photos, stretched to
  the measured girths, with every tape path drawn on the body (see
  [Teaching report and 3D mannequin](#teaching-report-and-3d-mannequin)).
- A **DEXA-style regional analysis**: fat and lean mass of the arms, legs, trunk, head, android
  and gynoid regions, with Hologic-report indices and NHANES percentiles. It is a model, not a
  scan (see [DEXA-style regions](#dexa-style-regions-model)).

Every value carries an **uncertainty** (± cm), a **confidence** (high / medium / low) and **flags**
that say what lowered it.

> These are estimates for research, teaching and screening. They are **not a clinical diagnosis**
> and do not replace DXA, hydrostatic weighing, ADP or a trained anthropometrist.

## Capture protocol

The numbers are only as good as the photos. Follow this protocol:

| Item | Do |
|---|---|
| Clothing | Form-fitting (swimsuit, compression shorts and top). Loose shorts and shirts inflate hip, thigh and waist. |
| Hair, shoes | Barefoot; hair tied or under a swim cap. |
| Posture | Upright, knees straight, both feet on the floor, feet hip-width apart, eyes forward. |
| Arms | **Away from the trunk, 30–45°** (A-pose) in the frontal and posterior photos; along the body in the lateral photos. |
| Camera | On a tripod, at navel height, 2.5–4 m away, **portrait**, the whole body inside the frame with room above the head and **below the feet**. |
| Views | Turn in **90° steps** on floor marks: frontal (facing the camera), lateral left (left side toward the camera), lateral right, posterior (back to the camera). Same camera, same place. |
| Background | Plain and uncluttered; no other people, posters or screens showing people. |
| Light | Even light, no strong back-light; the photo must be sharp. |

File names tell the module which view each photo is: `frontal`, `lateral_left`, `lateral_right`,
`posterior` (also `front`, `left`, `right`, `back`, and in Portuguese `frente`, `lado_esq`,
`lado_dir`, `costas`, with any prefix such as `P01_frente.jpg`).

## Quick start

**GUI.** Frame B → **Anthropometry** → *Load folder…* (or pick each photo) → fill in ID, sex,
age, mass and height → **Run**. A progress bar shows the eight steps; at the end a window shows the
measurements, the body composition and the quality checks, with buttons to open the output folder
and the JSON. The terminal prints the equivalent CLI command.

**CLI.**

```bash
uv run --no-sync vaila/anthropometry_photos.py --input-dir DIR \
    --height-cm 178 --mass-kg 72 --age 24 --sex male --subject-id P01

# Separate files, no 3D mesh:
uv run --no-sync vaila/anthropometry_photos.py --frontal F.png --lateral-left L.png \
    --posterior P.png --height-cm 178 --mass-kg 72 --age 24 --sex male --mesh none

# Subject data, tape measures and a lab composition (BIA/DXA) from one file:
uv run --no-sync vaila/anthropometry_photos.py --write-reference-template DIR/reference.toml
uv run --no-sync vaila/anthropometry_photos.py --input-dir DIR --reference DIR/reference.toml

# Check the inputs without running anything:
uv run --no-sync vaila/anthropometry_photos.py --input-dir DIR --reference DIR/reference.toml --dry-run
```

The frontal photo and at least one lateral photo are required; the posterior photo is optional but
recommended (a second width at every level).

## How it works

1. **Models.** YOLO26-seg (`yolo26x-seg.pt`), YOLO26-pose (`yolo26x-pose.pt`) and YOLO26 Depth
   (`yolo26l-depth.pt`, 768 px) from Ultralytics.
2. **Silhouette and keypoints.** The largest, most central person is the subject. Its YOLO mask is
   refined with GrabCut (reverted if the area changes by more than 15 %). COCO-17 keypoints come
   from YOLO26-pose.
3. **Depth.** The metric depth map is cleaned inside the person (edge erosion, 0.3–15 m, 3 MAD).
   Monocular depth is 8–9 % off on benchmarks (about ±25 cm at 3 m), so it is **not** used for
   widths. It gives the body rotation of the frontal and posterior photos, an independent stature
   estimate (depth × pixel height / focal length) and a point cloud per photo.
4. **Quality control.** See the table below. A failed frontal photo stops the run (unless
   `--force`); a failed lateral or posterior photo is left out.
5. **3D mesh (optional).** SAM 3D Body (Meta, DINOv3 backbone) fits the MHR body model to every
   photo, prompted with the YOLO box and mask. Each fit is checked: the projected mesh must overlap
   the silhouette (IoU ≥ 0.65), and its body yaw must be within 25° of the expected view (0°, −90°,
   +90°, 180°). The shape (45) and skeleton-scale (28) parameters of the good fits are averaged,
   weighted by IoU × cos(yaw error). From them:
   - the **neutral pose** (an A-pose with the arms away from the trunk) is the mesh that is cut;
   - the **standing pose** of the frontal photo gives the native stature, and the whole body is
     scaled by `height_cm / native stature` (the scale idea of `3D_Anthropometric_Measurement`,
     reimplemented; none of its code is used);
   - the pose of every photo gives its keypoint heights, and a robust line through
     *image row ↔ height* gives the pixel scale of that photo. Hair, shoes and feet cut by the frame
     do not enter it.
6. **Measurements.** Girths follow arXiv:2112.11992. The mesh is cut by a **horizontal plane**
   (trunk) or by a **plane normal to the segment** (neck axis, arm, forearm, wrist, thigh, calf),
   and the girth is the perimeter of the convex hull of the section: a tape bridges concavities.
   Arm loops are left out of trunk sections. Each mesh section is then **stretched axis by axis**
   to the silhouette: its width to the frontal/posterior silhouette width, its depth to the
   lateral silhouette depth. The stretch is limited to 0.85–1.15. The final value is the
   inverse-variance mean of the mesh value and the stretched value.
   - A width is not used when an arm touches the trunk on that row, or when wide shorts join the
     legs.
   - Without the mesh, girths come from a superellipse through the silhouette width and depth.
     Its exponent is fitted to the depth relief, which cancels the depth scale; if the relief
     says nothing, a prior is used. Confidence is lower.
7. **Body composition.** See below.
8. **Report.**

Trunk levels are fractions *t* between the shoulder-joint line (*t* = 0) and the hip-joint line
(*t* = 1). The joint centres stand in for the bony landmarks:

| Measurement | Level |
|---|---|
| Chest | *t* = 0.27 (mesosternale proxy) |
| Waist, narrowest (ISAK) | minimum trunk girth for *t* in 0.45–0.85 |
| Waist, WHO | *t* = 0.70 (midpoint lowest rib – iliac crest proxy) |
| Waist, iliac crest / navel | *t* = 0.80 (NHANES, Navy abdomen) |
| Hip | maximum girth for *t* in 0.95–1.30 (buttocks) |
| Neck | 35 % of the way from the neck point to the ears, normal to that axis |
| Mid-thigh | midpoint of hip–knee, normal to the segment |
| Relaxed arm | midpoint of acromion–elbow joint (ISAK mid-acromiale–radiale proxy), normal to the humerus axis |
| Calf, forearm | maximum along the segment (15–55 % below the knee, 10–45 % below the elbow) |
| Wrist | 92 % of elbow–wrist (mesh only, confidence capped at low) |

**Uncertainty** combines five sources:

- the mask edge (2 px on each side);
- the scale fit;
- the difference between views (frontal × posterior widths, left × right depths);
- for the mesh, the spread of the measurement over the per-photo meshes (at least 2.5 % when silhouette-refined, 3.5–4.5 % when unrefined) plus unobserved orthogonal axis aspect-ratio uncertainty when only one silhouette axis is seen;
- axial landmark-localization uncertainty (`|∂P/∂y| × 1 cm`) on fixed-fraction tapered sites.

Confidence is **high** for CV ≤ 2 %, **medium** for CV ≤ 5 % and **low** above that, one step
lower with a serious flag.

## Body composition

`vaila/body_composition.py`, equation set **`vaila-bodycomp-2026.11.1`**. The set is written in
every report.

| Equation | Inputs | SEE (%BF) | Reference |
|---|---|---|---|
| Navy / DoD circumference (`navy_dod_hodgdon_beckett_1984`) | men: waist at navel (iliac level) and neck; women: narrowest waist, hip and neck; height | 3.52 men; 3.72 women | Hodgdon & Beckett 1984 (NHRC 84-11, 84-29); DoDI 1308.3 |
| Relative Fat Mass (`rfm_woolcott_bergman_2018`) | height, waist (iliac) | 4.5 (assumed) | Woolcott & Bergman 2018, *Sci Rep* 8:10980, doi:10.1038/s41598-018-29362-1 |
| Waist + age (`lean_han_deurenberg_1996`) | waist (WHO), age | 4.5 (assumed) | Lean, Han & Deurenberg 1996, *Am J Clin Nutr* 63:4-14 |
| BMI + age + sex (`deurenberg_1991_bmi`) | BMI, age, sex | 4.1 | Deurenberg et al. 1991, *Br J Nutr* 65:105-114. **Fallback only.** |
| Mesh volume → density → Siri (`volume_siri_experimental`) | mesh volume, mass, residual volume | 8 (assumed) | Siri 1961; residual volume as in Goldman & Becklake 1959 (secondary citation). **Experimental**: added to the ensemble only with `--include-volume`. |

"Assumed" means the SEE was not stated in the sources checked, so a conservative value is used.

- **Ensemble.** It uses the circumference equations whose inputs are valid and not low-confidence.
  The mean is inverse-variance weighted; each variance is SEE² plus the measurement error
  propagated by Monte Carlo (2000 draws, fixed seed). The SD is the weighted mean variance plus
  the spread between equations: the equations share their inputs, so their errors do not average
  out. The 95 % interval is ±1.96 SD.
- **Fat mass and fat-free mass.** Fat mass = mass × %BF / 100; fat-free mass = mass − fat mass.
- **Fallback.** When no circumference equation is valid, the ensemble is the BMI equation alone,
  flagged `bmi_only` with low confidence: it says nothing the photos measured.
- **Confidence.** High if SD ≤ 4.0 points and the quality control passed; medium if SD ≤ 5.5;
  low otherwise.
- **Population warnings.** Outside the age range an equation was built on, a warning is written.

## Quality checks

| Check | Fails / warns when |
|---|---|
| `single_person` | no person (fail); another person ≥ 25 % of the subject's area (warn) |
| `full_body_visible` | head or side cut by the frame (fail); feet touch the bottom edge (warn: the floor in that photo is uncertain) or are cut (fail) |
| `person_scale` | person < 50 % of the image height (warn), < 30 % (fail) |
| `sharpness` | variance of the Laplacian < 40 (warn) |
| `keypoint_confidence` | shoulders / hips not found (fail) |
| `knee_extension` | a knee bent more than 15° (warn) |
| `feet_planted` | one foot lifted (warn) |
| `arms_separation` | arms touch the trunk on more than 30 % of the trunk rows (warn) |
| `view_yaw` | body rotated > 10° from the expected view (warn), > 25° (fail); from the 3D fit, else from the depth (frontal / posterior) or the shoulder overlap (lateral) |
| `mesh_fit_iou` | 3D mesh vs silhouette IoU < 0.75 (warn), < 0.65 (fail, view left out of the fusion) |
| `depth_stature_consistency` | stature implied by the depth map differs from the height by > 15 % (warn, informative: the depth scale or the focal length is off) |

## Options

| Option | Meaning |
|---|---|
| `--input-dir`, `--frontal`, `--frontal-relaxed`, `--lateral-left`, `--lateral-right`, `--posterior` | photos (`--frontal-relaxed` optional relaxed-arms frontal view for postural screening; auto-detected from `*frontal_relaxed*` / `*frente_relaxada*`) |
| `--height-cm`, `--mass-kg`, `--age`, `--sex male/female`, `--subject-id` | subject |
| `--depth-model` | `yolo26{n,s,m,l,x}-depth.pt` or a calibrated checkpoint (default `yolo26l-depth.pt`) |
| `--seg-model`, `--pose-model`, `--imgsz`, `--device` | other models, depth input size (768), `auto` / `cpu` / `0` |
| `--mesh auto/sam3d/none` | 3D mesh: if installed / required / off |
| `--mask-refine grabcut/none` | silhouette edge refinement |
| `--depth-calib-yaml` | Ultralytics depth calibration dataset; runs `model.calibrate()` and saves `depth_calibrated.pt` |
| `--subject-distance-m` | measured camera-to-subject distance; rescales the depth maps |
| `--focal-px`, `--fov-deg` | camera focal length (else the image diagonal is assumed); also passed to SAM 3D Body |
| `--scale-reference VIEW:x1,y1,x2,y2,cm` | a known length in the person's plane; the report gives the scale error against it |
| `--vertical-reference VIEW:x1,y1,x2,y2` | true-vertical plumb reference in `VIEW` to calibrate camera roll (otherwise absolute posture angles carry `vertical_uncalibrated`) |
| `--reference reference.toml` | subject data, tape measures and lab composition (BIA/DXA); writes `validation.csv` (tape) and `reference_comparison.csv` (composition) |
| `--no-reference-anchor` | DEXA-style regions from the photo estimate even when the reference has a measured % fat |
| `--include-volume` | add the experimental volume method to the ensemble |
| `--config run_config.toml` | repeat a previous run (command-line options override it) |
| `--write-config-template`, `--write-reference-template` | write the templates |
| `--no-refine-shape` | keep SAM 3D Body's shape; skip the fit to the four silhouettes |
| `--rebuild-report DIR` | rebuild the reports, the 3D mannequin and the renders of an existing run folder (no network runs) |
| `--output-dir`, `--no-point-clouds`, `--force`, `--dry-run` | output and run control |

SAM 3D Body needs the `fifa` extra and the gated weights: `bash bin/setup_fifa_sam3d.sh`.

## Outputs

`processed_anthropometry_YYYYMMDD_HHMMSS/` next to the photos (or in `--output-dir`):

| File | Content |
|---|---|
| `anthropometry_result.json` | everything, schema `vaila.anthropometry_photos/1.0` (includes optional `"posture"` screening block) |
| `measurements.csv` | id, labels (EN/PT), value, unit, uncertainty, confidence, method, mesh and silhouette values, flags |
| `posture.csv` | Photogrammetric Postural Alignment Screening metrics and Static 3D CoM-to-BoS Projection |
| `overlay_posture_frontal.png`, `overlay_posture_lateral.png` | postural overlays with calibrated grid, ankle plumb line, joint levels and dorsal contour |
| `body_composition.csv` | every equation, the ensemble, fat and fat-free mass, indices |
| `quality_report.csv` | every check of every photo, with messages in English and Portuguese |
| `validation.csv` | with `--reference` and tape measures: estimate, tape value, error, error %, within the 95 % uncertainty |
| `reference_comparison.csv` | with `--reference` and a `[composition]`: subject data entered vs reference, BMI / % fat / fat and fat-free mass / FMI / FFMI, every equation with the waist that would match, body volume vs expected, internal checks of the reference |
| `views/<view>_overlay.jpg` | silhouette, keypoints and the measured rows |
| `views/<view>_depth.png`, `_mask.png`, `_points.ply` | YOLO26 depth, silhouette, point cloud (camera frame, metres) |
| `mesh/fused_neutral.obj`, `fused_standing.obj` | fused MHR body in centimetres (neutral and standing pose) |
| `mesh/<view>_fit_overlay.jpg`, `mhr_params.json` | 3D fit (green) over the silhouette (red); fused parameters and weights |
| `summary.png`, `run_config.toml`, `README.txt` | one-page figure, exact settings, file guide |
| `relatorio_pt.html`, `report_en.html` | teaching report, Portuguese / English (self-contained, works offline, prints to PDF) |
| `body_3d.html` | interactive 3D mannequin with the numbered tape paths and bars (needs the mesh) |

## Photogrammetric Postural Alignment Screening

`vaila/anthropo_posture.py` adds static **Photogrammetric Postural Alignment Screening** and **Static 3D CoM-to-BoS Projection (static balance proxy)** reusing only the existing COCO-17 keypoints, 2D silhouettes, and standing 3D MHR mesh:

- **Terminology & boundaries**: this is **not** clinical posturography or stabilometry (which require force-plate centre-of-pressure time series). Unreliable markerless variables from clothed photos — sagittal pelvic tilt (ASIS–PSIS), radiological Cobb angle, and rearfoot varus/valgus — are intentionally excluded.
- **Frontal / Posterior (`+` = anatomical Left higher or shifted Left)**: `head_tilt_deg`, `shoulder_level_deg`, `shoulder_diff_cm`, `pelvic_obliquity_deg`, `hip_diff_cm`, roll-invariant `shoulder_vs_pelvis_deg`, `trunk_lateral_shift_cm`, `trunk_lateral_lean_deg`, `knee_fppa_l_deg`, `knee_fppa_r_deg` (`+` medial / valgus tendency).
- **Sagittal (`+` = Anterior)**: `head_protraction_deg` (ear–shoulder proxy; does not replace palpated C7 CVA), Kendall ankle plumb offsets (`plumb_ear_ap_cm`, `plumb_shoulder_ap_cm`, `plumb_hip_ap_cm`, `plumb_knee_ap_cm`), `knee_sagittal_l_deg` / `knee_sagittal_r_deg` (`+` flexion / `-` recurvatum), and Flexicurve dorsal curvature indices (`thoracic_kyphosis_index`, `lumbar_lordosis_index`, cross-checked against the 3D spinal midline and downgraded when loose clothing, hair, or arm overlap affects the dorsum).
- **Static 3D CoM-to-BoS Projection (when mesh != none)**: `com_bos_ap_cm`, `com_bos_ml_cm`, and `com_within_bos` projecting the exact signed-tetrahedron volumetric CoM of the standing 3D mesh onto the plantar contact convex hull.
- **Protocol controls**: without `--vertical-reference`, absolute angles and plumb offsets carry `vertical_uncalibrated` while `shoulder_vs_pelvis_deg` remains strictly roll-invariant; A-pose shoulder abduction (≥ 20°) flags `a_pose_abduction` on shoulder elevation unless `--frontal-relaxed` (`*frontal_relaxed*` / `*frente_relaxada*`) is supplied.
| `body_3d_views.png` | front, left side, back and three-quarter renders of the mannequin, for print |
| `mesh/measurement_geometry.json`, `mesh/measurement_loops.obj` | where every measure lies on the body (cm): tape loops, bars, joints, the body part of every vertex, the A/G levels; the OBJ opens in Blender or MeshLab |
| `mesh/subject_neutral.obj` (+ `.mtl`, `subject_texture.jpg`), `mesh/subject_standing.obj` | the subject's own mannequin: stretched to the reported girths, with the photo texture (opens textured in Blender / MeshLab) |
| `regional_composition.csv` | DEXA-style regions: volume, fat, lean + bone, total, % fat ± SD; indices with NHANES percentiles (model) |

The JSON `scale` block lists the stature estimates:

- the input height;
- the native mesh stature (SAM 3D Body's own metric scale);
- the stature implied by the depth map;
- the silhouette height, hair and shoes included;
- with `--scale-reference`, the stature implied by the reference object.

Each comes with its error against the input height.

## Teaching report and 3D mannequin

Every run ends by writing two reports and, when the 3D mesh is available, the mannequin. They are
built only from the files in the output folder, so they can be rebuilt at any time without running
the networks (about 2 s):

```bash
uv run --no-sync vaila/anthropometry_photos.py --rebuild-report path/to/processed_anthropometry_YYYYMMDD_HHMMSS
```

In the window, the results have **Relatório (PT)**, **Report (EN)** and **Boneco 3D / 3D body**
buttons; **Report from a previous run...** rebuilds the report of an older folder.

The report (`relatorio_pt.html`, `report_en.html`) explains the results in plain language:

1. **Summary**: BMI, body fat with its 95 % interval, fat and fat-free mass, WHO waist and
   waist/height, and the overall photo quality.
2. **Reference ranges**: each value on a ruler with the bands of a published reference, with the
   95 % interval drawn above it:
   - BMI: WHO (2000);
   - body fat: Gallagher et al. (2000), by sex and age;
   - waist: WHO (2011);
   - waist/height: NICE NG246 (2025);
   - waist/hip: WHO (2011).
3. **The 3D mannequin**, interactive, plus four still views for print, with a box that says how
   it was personalised (silhouette fit accepted or rejected and why, girths it was stretched to,
   share of the surface seen by a photo).
4. **Measurements**: every value with its confidence, how it was taken (level, plane, method),
   mesh and photo values, and the flags in plain words.
5. **Body composition**: fat / fat-free split, every equation with its 95 % interval and the
   ensemble, what each equation uses and the population it came from.
6. **Composition by region (DEXA style)**: fat map front and back with the android / gynoid boxes,
   the Hologic-style table (fat, lean + bone, total, % fat, volume per region) and the report
   indices with their NHANES percentiles; clicking a row selects the region on the mannequin.
7. **Indices**: formula and meaning of BMI, WHR, WHtR, ABSI, BRI and conicity.
8. **Photo quality**: every check of every photo next to the overlays, and a list of what to change
   in the next capture.
9. **Scale check**: the stature estimates and, when the depth disagrees, the focal length that would
   make it agree.
10. Then **how the method works**, **limitations**, **glossary**, **references** and the commands
    that repeat the run.

The mannequin (`body_3d.html`, also inside the report) is the subject's own body:

- **Personalised in three steps:**
  1. *Fit to the silhouettes* (default on, `--no-refine-shape` to skip). The fused MHR shape (45
     shape + 28 skeleton parameters) is optimised on the GPU against the four photos:
     - each photo keeps its own pose and camera;
     - the rim vertices are pulled onto the silhouette contour, hair and shoes left out;
     - the skeleton is anchored on the YOLO26-pose joints;
     - nothing may stick out of the silhouette;
     - it is used only if the mean IoU improves, no photo loses more than 0.01 and the body
       volume at equal stature changes by at most 5 %: loose clothing makes the fit swell the
       body (on the reference photos, tank top and baggy shorts, it asked for +40 % volume and was
       rejected, as it should be).
  2. *Stretched to the measured profile.* Each trunk level is scaled in width and depth so the
     mannequin's tape equals the reported girth (silhouette-corrected). Limbs and neck are scaled
     radially. The numbers do not change; the mannequin now matches the tables.
  3. *Painted with the photos.* Every texel of the MHR UV map takes the colour of the photos that
     see it: in front (depth buffer), inside the silhouette, facing the camera, weighted by
     cos²θ. Unseen areas (soles, top of the head, armpits) are filled from their surroundings.
- **Modes:** **Photo** (the texture), **DEXA** (each region coloured by its estimated % fat, region
  borders and the A / G boxes), **Plain** (clay).
- **Click a body part** to select its region and see volume, mass, fat ± SD, lean + bone mass,
  % fat and the measures inside it; Esc clears the selection.
- **Display:**
  - it stands in the A-pose, the pose where the girths are cut;
  - every girth is a band along the tape path, every length, breadth and height is a bar;
  - colours give the confidence (green high, yellow medium, orange low);
  - numbers match the report tables.
- **Controls:**
  - drag to rotate, scroll or **+ / −** to zoom;
  - view buttons: front, sides, back, 3/4, spin;
  - **Bars** shows the lengths, breadths and depths, with the skin made see-through because those
    lines pass through the body;
  - **Pose** switches to the photo pose, where the heights are measured.
- **Linking:** hovering a row of a report table lights that measure up on the mannequin.
- **Offline:** it is plain WebGL written into the page, with no internet and no external library.
  Without WebGL the still views stand in.

## DEXA-style regions (model)

A DEXA scan measures fat, lean tissue and bone region by region. Here the same regions are drawn on
the subject's 3D body:

- **Arms and head** come from the MHR skeleton. Each of the 127 joints is assigned a part, and a
  vertex takes the part with the largest sum of skinning weights.
- **Legs** follow the Hologic cut: below the oblique line from the crotch through each hip joint.
- **Android (A):** trunk from the pelvic cut up 20 % of the pelvis-to-chin distance.
- **Gynoid (G):** trunk and legs in a band that starts 1.5 × the android height below the pelvic
  cut and is 2 × that height tall. These are the NHANES DXXAG / Hologic APEX definitions.

Region volumes are measured: the closed mesh is voxelised at 0.5 cm, with partial voxels counted by
their filled fraction, and every voxel takes the part of the nearest vertex.

The split between fat and lean is a **model**:

1. **Regional %fat** = a + b × whole-body %fat (the measured reference when the reference file
   has one, else the photo ensemble), with a, b and the residual SD
   fitted by sex and age band (18–29, 30–39, 40–49, 50–59 y) on NHANES 2011–2018 whole-body DXA
   (n = 12,946 adults, exam weights). The script is `bin/nhanes_regional_fat_model.py`; it
   downloads the public CDC files and regenerates the tables in `vaila/body_regions.py`.
2. **Regional mass** = volume × two-compartment density (fat 0.9007, fat-free 1.100 kg/L), rescaled
   so the regions add up to the weighed mass. The air inside the trunk (predicted residual lung
   volume + 0.1 L of gut gas) is taken out of the trunk volume first: it is inside the skin but
   weighs nothing.
3. **Scaling.** The regional %fat values (head excepted, nearly constant in DXA) are scaled together
   so the regional fat masses add up to the whole-body fat mass.
4. **Uncertainty.** The SD of each region combines the NHANES residual SD and the whole-body SD.

The indices are those of a Hologic report: FM/h², FFM/h², appendicular lean/h² (with bone),
android/gynoid % fat ratio, trunk/legs % fat ratio and trunk/limb fat mass ratio. Each comes with
the NHANES percentile for sex and age band.

**Limits of the model.** Two people with the same whole-body %fat and the same arm volume get the
same arm fat: the regional %fat values follow the population pattern, only the volumes are the
subject's. It cannot see visceral fat or bone (DXA's VAT and BMC are not estimated). Sarcopenia
cut-offs use lean mass without bone and are not applied. Use it for teaching and for tracking
volume changes over time, not as a DEXA substitute.

## External reference (tape, BIA, DXA)

A reference file (`--reference`, template from `--write-reference-template`) holds what was
measured by other methods:

```toml
[subject]            # fills the subject data; values typed on the command line win
id = "P01"
sex = "male"
age_years = 24
mass_kg = 72.0
height_cm = 178.0
date = "2026-01-15"

[tape_cm]            # tape measures, same ids as measurements.csv
waist_circ_who = 82.0
wrist_circ_r = 16.5
wrist_circ_l = 16.5

[composition]        # lab body composition
method = "BIA"
date = "2026-01-15"
body_fat_pct = 15.0
fat_mass_kg = 10.8         # optional
fat_free_mass_kg = 61.2    # optional
bmi_kg_m2 = 22.72          # optional, checked
ffmi_kg_m2 = 19.32         # optional, checked
body_fat_sd_pct = 3.5      # optional: SD of the reference method
visceral_fat_level = 4.0   # optional (BIA)
skeletal_muscle_pct = 40.0 # optional (BIA)
```

What the run does with it:

- **Subject data.** Sex, age, mass and height used are compared with `[subject]`; a difference
  beyond 1 cm, 1 kg or 1 year is a warning (the reference was measured, the typed value may be
  wrong). In the window, **Load reference...** fills the subject fields from the file.
- **Reference consistency.** Fat mass vs % fat × mass, fat + fat-free mass vs mass, BMI and FFMI
  vs mass and height: values that do not add up (beyond 0.3 kg or 0.1 kg/m²) are reported.
- **Composition comparison.** BMI, % fat, fat and fat-free mass, FMI and FFMI, photos vs
  reference; every equation with its error and, for the girth equations, the waist that would make
  it match the reference (an order of magnitude: the equation itself errs by 3.5–4.5 points).
- **Body volume.** The volume that the weighed mass at the reference % fat implies (tissue at the
  two-compartment density + residual lung volume + 0.1 L gut gas) is compared with the mannequin
  volume. More than 5 % too large means loose clothing, hair or a shape estimated over the
  clothes; the same excess inflates the girths, so the girth equations overestimate % fat.
- **Anchor.** The DEXA-style regions use the reference % fat instead of the photo estimate
  (`--no-reference-anchor`, or the window checkbox, keeps the photo estimate).

The equations and the ensemble are not changed by a reference: one person does not calibrate the
method. To correct the girths, add tape measures or retake the photos in tight clothing. The
reference date is shown because a lab test weeks away from the photos can differ by itself.

The body volume reported in `measurements.csv` and used by the regions is the volume of the
mannequin stretched to the reported girths; the plain mesh volume is kept in its `sources`.

## Limitations

- **Clothing.** Loose clothes are part of the silhouette: the hip and thigh corrections are
  limited and flagged, but the waist of a loose shirt is still the shirt's.
- **Posture and arms.** Arms against the trunk hide the trunk width: the mesh width is kept and
  the flag `silhouette_width_not_used` is set. A step, a bent knee or a rotated body changes every
  level.
- **One camera.** Perspective and lens distortion are not corrected. The focal length is a guess
  unless given. The depth map is not metric on the body.
- **Landmarks.** Levels are proxies built on joint centres, not palpated bony landmarks. Lengths
  are joint-centre distances, not ISAK lengths.
- **Equations.** They were built on specific adult populations (U.S. Navy, NHANES, Glasgow) and
  are not validated for children, athletes with large muscle mass, the elderly or specific
  clinical groups. The circumference equations themselves have SEE of 3.5–4.5 %BF, and the Navy
  equation is known to underestimate at the individual level.
- **Regional composition.** See [DEXA-style regions](#dexa-style-regions-model): volumes are the
  subject's, the regional fat pattern is the NHANES average.
- **Validation status.** The geometry and equations are unit-tested (synthetic meshes,
  hand-computed values). On real people the pipeline has been run, but its error against tape
  measures has not yet been established: use `--reference` and judge your own data.

## See also

- `yolo_depth3d` (Markerless 3D → YOLO26 Depth 3D): monocular 3D from video with the same depth
  model.
- `sam3dinov3` (Markerless 3D → SAM3+DINOv3 3D): SAM 3D Body on video.
- `fifa_anthropometry`: player anthropometry tables for the FIFA pipeline.
