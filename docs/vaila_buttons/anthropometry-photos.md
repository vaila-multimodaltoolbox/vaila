# Anthropometry (photos → measurements + body composition)

- **Where:** Frame B → row 7 → **Anthropometry**
- **Module:** `vaila/anthropometry_photos.py` (with `anthropo_views.py`, `anthropo_mesh.py`, `anthropo_geometry.py`, `body_composition.py`, `body_regions.py`, `anthropometry_report.py`)
- **CLI:** `uv run --no-sync vaila/anthropometry_photos.py --input-dir DIR --height-cm 178 --mass-kg 72 --age 24 --sex male [--mesh auto|sam3d|none] [--reference reference.toml]`

Three or four photos of a person standing still (frontal, lateral left and/or right, posterior) plus
height, mass, age and sex give girths (neck, chest, three waists, hip, thigh, calf, arm, forearm,
wrist), breadths, depths, joint-centre lengths, body volume and a body-fat estimate (%BF, fat mass,
fat-free mass, BMI and shape indices) with a 95 % interval.

- **Perception:** YOLO26-seg silhouette (GrabCut edge), YOLO26-pose keypoints, YOLO26 Depth for the
  view rotation, a stature cross-check and point clouds.
- **3D mesh (optional):** SAM 3D Body / MHR fitted to every photo, checked (IoU, yaw), fused, scaled
  to the real height and cut by planes (arXiv:2112.11992); every girth is stretched to the
  silhouette width (frontal/posterior) and depth (lateral). Without it, superellipse sections from
  the silhouettes, at lower confidence.
- **Body composition:** versioned equations (Navy/DoD, RFM, Lean 1996; Deurenberg BMI as fallback;
  experimental mesh-volume density), inverse-variance ensemble with Monte Carlo uncertainty.
- **Quality control:** framing, one person, posture, arms, sharpness, rotation, mesh fit; a failed
  frontal photo stops the run.
- **Outputs:** `processed_anthropometry_<timestamp>/` with JSON, CSVs, overlays, depth maps, OBJ
  meshes, a summary figure and, with `--reference`, `validation.csv` against tape measures.
- **Teaching outputs:** a plain-language report in Portuguese and English (`relatorio_pt.html`,
  `report_en.html`: reference ranges with the uncertainty, every measure and equation explained,
  photo-quality tips) and an interactive offline 3D mannequin (`body_3d.html`) with the numbered
  tape paths. Rebuild them for any run folder with `--rebuild-report DIR`.
- **The subject's mannequin:**
  - fitted to the four silhouettes, kept only if the body volume stays within 5 % (loose clothing
    is rejected);
  - stretched to the reported girths;
  - painted with the photos (MHR UV texture; `mesh/subject_neutral.obj` opens textured in
    Blender).
- **DEXA-style regions (model):**
  - arms, legs, trunk, head, android and gynoid, with Hologic cuts;
  - region volumes from the 3D body;
  - regional %fat from an NHANES 2011-2018 DXA model (`bin/nhanes_regional_fat_model.py`), so it
    is not a scan;
  - report indices with NHANES percentiles;
  - click a body part in the viewer to see its numbers.
- **External reference (`--reference`, or *Load reference...* in the window):** subject data,
  tape measures and a lab composition (BIA/DXA) in one TOML file.
  - Typed subject data that differ from the file are flagged, and so are reference values that do
    not add up (fat + fat-free mass vs mass, BMI, FFMI).
  - Photos vs reference: BMI, %fat, fat and fat-free mass, FMI, FFMI; every equation with the
    waist that would match; body volume vs the volume the mass and %fat imply (loose clothing).
  - The DEXA-style regions use the measured %fat (`--no-reference-anchor` keeps the photo
    estimate). Written to `reference_comparison.csv` and section 5 of the report.

Capture protocol, equations, options and limits: [`vaila/help/anthropometry_photos.md`](../../vaila/help/anthropometry_photos.md).
Not a clinical diagnosis.
