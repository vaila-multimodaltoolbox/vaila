# monocular_planar_align

## Module information

| Field | Value |
|-------|--------|
| **Category** | Processing / Markerless 3D |
| **File** | `vaila/monocular_planar_align.py` |
| **Version** | 0.4.19 |
| **Updated** | 15 December 2026 |
| **Author** | Paulo Santiago |
| **GUI** | Yes — Frame B → **Markerless 3D** → **Monocular → Planar world** |
| **CLI** | Yes |
| **Runtime** | CPU only; no model weights are loaded |

---

## What problem this solves

*vailá* `sam3dinov3` writes 3D in the **camera frame**. When only the **floor** is calibrated (no `.dlt3d` volume, no vertical reference), this module places the body on the metric floor frame. Two inputs are accepted:

- `homographies.npz` from **Planar Geo** (per-frame H), or
- a floor **`.dlt2d`** (+ **`.ref2d`**) built with *DLT/REC 2D-3D* (one H for a fixed camera).

## Floor DLT2D mode (`--dlt2d`)

1. `.dlt2d` → `H = [[L1,L2,L3],[L4,L5,L6],[L7,L8,1]]` (world X,Y metres → pixel). The `.ref2d` control points are reprojected as a check (a warning is printed above 3 px).
2. **Camera pose from H + focal.** The default-FOV focal written by SAM 3D Body (e.g. 2203 px) is usually wrong; the focal is fitted from H (`r1 ⟂ r2`, `|r1| = |r2|`) and used when well conditioned (`--focal-source auto`). The floor normal `r1 × r2` is the **vertical**, so camera tilt is corrected (no "camera Y is up" assumption).
3. **Only feet in stance** anchor the placement (foot low and slow). A raised foot projects further along depth through H⁻¹ (parallax), which corrupts AP/ML. Heel/toe keypoints are mapped on the plane they really lie on (`Z = --heel-height-m / --toe-height-m`), not Z = 0: with a 1.2 m camera at 7 m a 4 cm heel would otherwise shift AP by about 25 cm.
4. **Rotation is fixed by the camera pose**; one global scale and a per-frame translation are solved (translation interpolated across swing). `--refine-yaw` adds one global yaw correction.
5. **Global scale = subject height.** Pass `--subject-height-m` (GUI asks for it): the scale is `0.93 · H / mono eye height` (eye height above the sole, heel marker included). The heel span through H is only a cross-check, because with a low camera (1 px ≈ several cm of depth) it is poorly conditioned (it gave eyes at 2.08 m for a 1.70 m subject); a warning is printed when both scales differ by more than 10 %. **Without a height the native SAM 3D Body scale (s = 1.0) is kept** (explicit warning); the heel span is never used to drive the scale. The GUI asks for the height right after the `.dlt2d`/`.ref2d`, and every run prints a build banner (`monocular_planar_align v0.4.19 · 15 Dec 2026`).
6. **Sanity report:** eye height, stature from eyes and thigh+shank length are printed and compared with the subject height (`[OK]` within 5 %).

In the GUI, picking a `.dlt2d` makes *vailá* use the `.ref2d` with the same name next to it (or ask for it); no `.ref3d` is needed in this mode.

`.ref2d` points must be **counter-clockwise seen from above** (X → Y); otherwise the camera lands below the floor and the run stops with an explicit message (left/right would be mirrored).

## CLI

```bash
uv run --no-sync python -m vaila.monocular_planar_align \
  --mono3d  id_01_mhr70_rec3d.csv --pixels id_01_markers.csv \
  --dlt2d   calib/x_markers_1_line.dlt2d --ref2d calib/x_markers_1_line.ref2d \
  --fps 59.94 -o ./out
```

Optional: `--subject-height-m 1.70`, `--camera-csv`, `--focal-px`, `--focal-source {auto,homography,camera}`, `--image-size W H`, `--refine-yaw`, `--subject-height-m` (alias `--expected-height-m`), `--stance-speed-mps` (0.3), `--stance-height-m` (0.04), `--heel-height-m` (0.04), `--toe-height-m` (0.02).

## Outputs

`processed_monocular_planar_<timestamp>/`: `.csv` / `.3d`, `_m.c3d` / `_mm.c3d`, `.bvh`, `_alignment.csv`, Blender companion script, `README_monocular_planar_align.txt` (focal, camera height/pitch, scale source, stance %, pelvis ML/AP ranges, anchors outside the calibrated rectangle).

## Caveats

- AP accuracy falls with distance from the control points and with a low camera (1 px ≈ several cm of depth); keep the calibration rectangle around the walking path.
- Body proportions still come from the monocular network; only scale, translation (and optional yaw) are solved.
- Prefer `monocular_dlt_align` when a real non-coplanar `.dlt3d` exists.
