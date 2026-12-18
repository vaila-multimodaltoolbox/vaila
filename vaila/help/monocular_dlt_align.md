# monocular_dlt_align

## Module information

| Field | Value |
|-------|--------|
| **Category** | Processing / Markerless 3D |
| **File** | `vaila/monocular_dlt_align.py` |
| **Version** | 0.4.5 |
| **Updated** | 24 September 2026 |
| **Author** | Paulo Santiago |
| **GUI** | Yes — Frame B → **Markerless 3D** → **Monocular → DLT world** |
| **CLI** | Yes |
| **Runtime** | CPU only; no model weights are loaded |

---

## What problem this solves

`sam3dinov3.py` writes its 3D output in the **camera frame** (OpenCV convention: +X right, +Y **down**, +Z forward, origin at the lens). Opened directly in `readcsv.py` / Open3D / PyVista / Blender the subject is upside-down and floating somewhere arbitrary — there is no floor, no lab axes, and no true metric scale.

This module applies the **change of basis** (rotation + translation) into the lab frame defined by your `.ref3d` control points, using that camera's `.dlt3d`, so the result drops straight into vailá's normal rec3d workflow.

## Why a rigid transform alone is not enough

Measured on the real 3-camera COD fixture (camera c1, 2026-08-05):

| step | result |
|---|---|
| true focal from the `.dlt3d` decomposition | **851.7 px** |
| focal `sam3dinov3.py` actually assumed (no `--focal-px`, default FOV `√(W²+H²)`) | **2202.9 px** — a factor of **2.56** |
| monocular depth | ~15.9 m, where the calibrated volume is at **3.9–11.7 m** |
| plain rotate+translate into the lab | 58.8 px reprojection, **0 of 70** markers inside the volume |
| rescaling the translation by the focal ratio | **worse** (130.4 px) — the true camera also has a different principal point |

## What actually works

Keep the monocular body's metric **shape** (focal-independent, and the thing the network genuinely estimates), and solve only **where that body sits** by minimising the reprojection of its own 2D keypoints through the **real DLT camera**:

1. `solve_placement_translation` — closed form. The DLT projection equations are linear in the world point, so each keypoint gives two linear equations; all are solved together by least squares.
2. `refine_placement` — refines rotation **and** translation (6 DOF) against the same residual.

Result on that fixture, 631 frames: **1.18 px** mean reprojection — better than the DLT calibration's own **2.35 px** residual on its 12 control points. The 6-DOF refinement rotates the body a median of only **9.5°** from the network's own orientation, the systematic correction expected from a 2.56× focal error rather than noise fitting.

> **Scale is deliberately not a free parameter.** From one camera, a bigger body further away reprojects identically, so a free scale is unidentifiable and would quietly absorb real depth. The body's metric size comes from the network and is left alone.

## Independent validation (constraints the fit never uses)

| check | result |
|---|---|
| lowest foot above the floor plane Z=0 | **+0.050 m** mean (p5 −0.038, p95 +0.123) |
| markers inside the calibrated volume | **100 %** |
| horizontal speed | median 3.4, p95 5.6, max 7.8 m/s |

The fit is driven purely by 2D reprojection and never sees the floor, so the foot contact is genuine evidence that absolute depth **and** body size are jointly right to a few percent.

## Temporal smoothing (`--smooth-hz`, default 6 Hz)

Monocular depth flickers. Raw, the fixture produced pelvis speeds peaking at **27.5 m/s** — physically impossible. The jitter is in the camera's depth direction (translation std 31/45 mm per frame horizontally vs only 6 mm vertically), i.e. a *placement* artifact, not articulation.

The zero-lag Butterworth is therefore applied to the **6-DOF placement**, never to the 70 marker trajectories: the body stays exactly rigid within each frame, so no filter can distort a limb length, and articulated motion is untouched. Measured: peak speed 27.5 → **7.8 m/s**, p95 12.6 → 5.6 m/s, at a cost of only 1.01 → 1.18 px (still well under the calibration's own 2.35 px), floor contact unchanged. Use `--no-smooth` for the raw placement.

> ### Gotcha — the rotation origin decides whether smoothing works at all
> Smoothing `(R, T)` is **not** invariant to where the body shape is centred, because `T` is the world position of the shape's origin, so the filter must track that point. The raw fit *is* invariant (identical 1.01 px either way), which makes this easy to get wrong silently.
>
> Measured: centring on the plain marker centroid — which for MHR70 sits near the **hands**, since 42 of its 70 markers are finger joints, moving at p95 13.6 m/s — left 6 Hz smoothing nearly useless (1.88 px mean / 24.06 px max, still a 26.3 m/s spike). Centring on the hip midpoint (origin at p95 5.6 m/s) gave 1.18 px / 3.45 px and 7.75 m/s.
>
> Hence the default `--origin-markers 10 11` (MHR70 hips); override for a different marker layout.

## Optional mesh export (`--mesh-source-dir` / `--export-mesh`)

When the `sam3dinov3.py` run that produced `--mono3d` was made with `--save-mesh`, its `meshes/frame_NNNNNN.npz` (root-relative vertices + `cam_t`, already filtered to this person by `sam3dinov3_visualize.py`) and `mesh_faces.npy` sit right next to it. This module can then place a full per-frame body **mesh** in the same lab frame, not just the 70 MHR70 keypoints — by applying the exact same per-frame rigid placement `(origin, R, T)` already solved above from the 2D reprojection to every mesh vertex. No extra alignment fit is needed here (unlike `rec3d_one_dlt3d.py`'s multi-camera Umeyama mesh fit): the mesh lives in the identical monocular camera space as the keypoints that placed it, so the same transform applies directly.

- `--mesh-source-dir` defaults to `--mono3d`'s own directory.
- `--export-mesh {none,obj,ply}` defaults to `obj`, and silently no-ops (prints a note) when no `meshes/` is found.
- Mesh files are written in the **raw** `(x, y, z)` world frame — same convention as the reconstruction CSV, and the one the skeleton ends up in once Blender's BVH importer applies its own default axis conversion — matching `rec3d_one_dlt3d.py`'s mesh convention. A `README_mesh_import.txt` is written next to the sequence with the manual-import axis override.
- GUI: after picking the skeleton JSON, you are asked whether to also export the mesh (only if a `meshes/` folder was found next to the CSV).

## Inputs

| Argument | Meaning |
|---|---|
| `--mono3d` | Monocular 3D CSV in the **camera frame**, wide, read by column **order** only (col 0 = frame, then x,y,z per marker): `*_mhr70_rec3d.csv` or `*_mhr70_3d.csv`. |
| `--pixels` | The **same person's** 2D keypoints in pixels, wide (col 0 = frame, then x,y): `*_id_NN_markers.csv`. Optional — falls back to the sibling `*_sam3dinov3_keypoints2d.csv`. |
| `--dlt3d` | That camera's DLT3D coefficients (1 row = fixed camera, or one row per frame). |
| `--ref3d` | Optional control points — used only to **validate** the calibration and report the working volume, never to fit anything. |
| `--allow-bad-calibration` | Run even when the calibration gate rejects the `.dlt3d` (see *Calibration gate*); the result is then unreliable. |
| `--fps` | Point rate in Hz; fractional rates accepted (e.g. `119.88012001`). |
| `--smooth-hz` / `--no-smooth` | Placement smoothing cutoff (default 6 Hz) / disable it. |
| `--origin-markers` | 0-based markers whose midpoint the placement rotates about (default `9 10`, the MHR70 hips; rebased from 1-based in 0.4.3). |
| `--skeleton` | Skeleton JSON for the generated Blender script. |
| `--mesh-source-dir` | Directory with `meshes/frame_NNNNNN.npz` + `mesh_faces.npy` (needs `--save-mesh` in the source `sam3dinov3.py` run). Defaults to `--mono3d`'s own directory. |
| `--export-mesh {none,obj,ply}` | Aligned per-frame mesh format for Blender (default `obj`); silently skipped when no `meshes/` source is found. |

## Calibration gate

Before placing anything the `.dlt3d` is checked as a **physical camera**, and the run stops with an actionable error when it is not:

- non-square pixels: `|fy/fx - 1| > 0.25`;
- skew larger than 15 % of the focal;
- with `--ref3d` (and the sibling `*_markers_1_line.csv`): control points reprojecting with mean > 10 px — the per-point residuals are listed so the wrong correspondence is obvious.

Fewer than 7 control points only warns: DLT3D has 11 unknowns, so with 6 points there is **no redundancy** — a wrong correspondence is absorbed into the camera (3 points reproject at 0 px) instead of showing as residual.

Why: the placement minimises reprojection *through that camera*, so a bent camera produces a result worse than the monocular reconstruction alone (real case, 2026-09-24: focal 92 px, fy/fx 0.29, calibration residual 33 px mean → body placement 360 px mean, feet 0.5 m below the floor). Typical causes: a `.ref3d` whose coordinates do not match the points actually clicked (e.g. three points declared collinear but clicked on an L-shaped seam), control points clicked on the athlete instead of static landmarks, or coplanar/clustered points. Fix the correspondences and rebuild the `.dlt3d`; use 8–12 static, well-spread, non-coplanar points.

**Planar (coplanar) calibration.** When every REF3D control point has the same Z (e.g. a floor/tatame target at Z = 0), the DLT3D solve leaves L3 = L7 = L11 = 0: it is only a floor homography, and camera decomposition used to fail with `numpy.linalg.LinAlgError: Singular matrix`. Since 0.4.5 this is detected and the run switches automatically to the planar alignment (`monocular_planar_align.py`): H = P[:, [0, 1, 3]] is saved as `planar_dlt3d_homographies.npz` in the output directory and the body is placed on the calibrated floor (output folder `processed_monocular_planar_*`). For a true camera placement add at least one control point off the plane (Z ≠ 0) and recalibrate.

## Moving camera (one DLT row per frame)

A `.dlt3d` with several rows is treated as a moving camera: the camera-to-world rotation and the placement use each frame's own row, rows that are not a physical camera drop only their frame (`skipped: bad_camera`), and `calibration_report.json` records `camera_mode`. One row keeps the fixed-camera behaviour.

## Body size and focal length (distant subjects)

SAM 3D Body returns a body of its own size, and measured against a 3-camera REC3D of the same movement (Andreas set, 3 cameras) it was **~4.7 % too small** on every camera. Because the placement is pixel-driven, a too-small body ends up too close to the camera: a bias of 0.31-0.39 m along the optical axis at 8-20 m. Use `--mono-scale 1.047` (body-size factor, applied to keypoints and mesh) or `--subject-height-m H` (the factor is derived from the stature read from eyes-to-ankles in the upright frames, +/-3 %; `--mono-scale` wins when both are given). With the factor the mean 3D error against the REC3D fell from 0.38-0.43 m to 0.18-0.23 m. The factor and its source are stored in `calibration_report.json` (`mono_scale`, `mono_scale_source`); values outside 0.7-1.4 are refused.

When the SAM 3D Body focal (default 2203 px) differs by more than ~30 % from the calibrated camera (the DLT decomposition gave ~860 px on those cameras), a warning suggests re-running `sam3dinov3` with `--focal-from-dlt3d camera.dlt3d` (or `--focal-px <DLT focal>`). The alignment hides most of the effect, but the network's internal depth is only physical with the right field of view. Measured on the Andreas set against the 3-camera REC3D, re-running with the DLT focal and the body-size factor 1.04 cut the mean 3D error from 0.18-0.23 m to 0.13-0.17 m, and the factor needed became 1.04 on all three cameras (optical-axis bias 0.00 to +0.02 m).

What did *not* help: a floor-contact depth cue (planted foot ray-cast to the floor) was inconsistent across cameras, because 5 cm of floor-height uncertainty is ~0.4 m of depth at 10 m; stronger smoothing of the optical-axis distance (0.7 Hz) reduced the error only 4-17 % and blurs real depth motion. The remaining error grows with distance (optical-axis SD 0.08 m at 6 m, ~0.28 m at 10-11 m).

`vaila/mono_vs_rec3d_benchmark.py` reproduces the comparison: `--camera DLT3D RUN_DIR STEM PERSON_ID` (repeat per camera), `--reference rec3d_*.csv` (existing REC3D, otherwise triangulated from the cameras), `-o`. It reports bias / RMS / high-frequency flicker along the optical, lateral and vertical axes, by bbox height, for each camera.

## Outputs

Timestamped subfolder, same conventions as `rec3d_one_dlt3d.py`:

| File | Content |
|---|---|
| `<base>.csv` / `.3d` | World-frame 3D, vailá rec3d convention (`p0_x,p0_y,p0_z,…`) |
| `<base>_m.c3d` / `<base>_mm.c3d` | C3D in metres / millimetres |
| `<base>.bvh` | Mocap for Blender (Y/Z swapped) |
| `<base>_blender_skeleton_viz.py` | Blender companion script |
| `<base>_alignment.csv` | Per-frame reprojection, rotation vector, translation, points used |
| `meshes_obj/` (or `meshes_ply/`) | Aligned per-frame mesh, one file per frame — needs `--save-mesh` in the source run; includes its own `README_mesh_import.txt` |
| `README_monocular_dlt_align.txt` | What was done, the quality numbers, and the caveats |

## Example

```bash
python -m vaila.monocular_dlt_align \
  --mono3d c1_cod_sam3dinov3_visualized_id_04/c1_cod_id_04_mhr70_rec3d.csv \
  --pixels c1_cod_sam3dinov3_visualized_id_04/c1_cod_id_04_markers.csv \
  --dlt3d  c1_cod_markers_1_line.dlt3d \
  --ref3d  c1c2c3_cod.ref3d \
  --skeleton vaila/skeletons/sam3dinov3_mhr70.json \
  --fps 119.88012001 -o ./out
```

## Caveats

- This is still a **monocular** estimate placed in a calibrated frame — **not a triangulation**. Body proportions come entirely from the network; if it estimates the wrong stature, depth absorbs that error.
- **With 2+ synchronised calibrated cameras, prefer [rec3d_one_dlt3d](rec3d_one_dlt3d.md)** — real triangulation.
- Depth is the least certain axis: the reprojection residual constrains the viewing rays far better than the distance along them.

## Related modules

| Module | Role |
|---|---|
| [sam3dinov3](sam3dinov3.md) / [sam3dinov3_visualize](sam3dinov3_visualize.md) | Produce the monocular camera-frame input |
| [sapiens2_3d](sapiens2_3d.md) | Auto-chains into `align_monocular_to_world()` (this module, unmodified) via its own `--dlt3d`/`--ref3d` flags — no manual second step |
| [rec3d_one_dlt3d](rec3d_one_dlt3d.md) | True multi-camera DLT triangulation — prefer it when available |
| [dlt3d](dlt3d.md) | Computes the `.dlt3d` coefficients from calibration |

## Testing

- `tests/test_monocular_dlt_align.py` — synthetic, CPU-only: recovers a known camera from its own DLT, the OpenCV `+Y down` convention on real coefficients, known placements (translation and 6-DOF), missing-pixel handling, smoothing behaviour including quaternion hemisphere continuity, that the rotation origin does **not** change the raw fit, and the mesh export (vertex transform matches the skeleton's own placement exactly, OBJ/PLY writers, missing-frame handling, `--export-mesh none`/no-source no-ops).

---

Part of *vailá* - Multimodal Toolbox  
[GitHub Repository](https://github.com/vaila-multimodaltoolbox/vaila)
