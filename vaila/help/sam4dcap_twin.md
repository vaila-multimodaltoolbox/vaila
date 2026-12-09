# sam4dcap_twin

## Module information

| Field | Value |
|-------|--------|
| **Category** | Processing / Markerless 3D |
| **File** | `vaila/sam4dcap_twin.py` (+ `vaila/sam4dcap_opensim_runner.py`, `vaila/sam4dcap_scene.py`) |
| **Version** | 0.4.19 |
| **Updated** | 09 December 2026 |
| **Author** | Paulo Santiago |
| **GUI** | Yes — Frame B → **Markerless 3D** → **SAM4Dcap Twin -> OpenSim** |
| **CLI** | Yes |
| **Runtime** | CPU only; no video inference, no GPU, a few seconds per trial |
| **Setup** | `bash bin/setup_sam4dcap.sh` (Windows: `pwsh bin/setup_sam4dcap.ps1`) |

---

## What it does

Turns a 3D run that already exists on disk into a **musculoskeletal digital twin** in OpenSim
(markers, scaled model, inverse kinematics), with no video inference. It writes:

- a `.trc` marker file (OpenCap 43 markers, AddBiomechanics 105 markers or MHR70 keypoints);
- a **scaled** `LaiUhlrich2022` model (`*_scaled.osim`);
- the **inverse kinematics** motion (`*_ik.mot`) with the marker errors (`*_ik_marker_errors.sto`)
  and a QC plot of hip, knee and ankle angles;
- a **3D scene** for Blender and mkvis3d (bones, segment axes, markers, skeleton and the body
  surface), so the twin can be inspected without the OpenSim GUI.

It follows the idea of SAM4Dcap (arXiv 2602.13760): take the body surface estimated by SAM 3D Body
(the MHR mesh), place virtual skin markers on it, and feed them to the OpenCap/OpenSim pipeline.
*vailá* does not run sam-body4d or any network here: it reads the output of
`sam3dinov3.py --save-mesh` or of `monocular_dlt_align` / `monocular_planar_align`.

## Typical workflow

1. **Markerless 3D → SAM3+DINOv3 3D** with mesh saving on (`--save-mesh`), then **Visualize ID**
   to pick the person.
2. *(Recommended)* **Monocular → DLT world** or **Monocular → Planar world** with mesh export,
   so the body sits in the lab frame with a real floor.
3. **SAM4Dcap Twin → OpenSim** on that folder, with the subject's mass and height.

## Inputs (auto-detected)

| Case | Folder holds | Frame |
|---|---|---|
| **A — aligned** (recommended) | `meshes_obj/` or `meshes_ply/`, `<base>.csv`, `<base>_alignment.csv` (output of `monocular_dlt_align` / `monocular_planar_align`) | lab, metres, +Z up, floor at Z = 0 |
| **B — camera** | `meshes/frame_NNNNNN.npz` + `mesh_faces.npy`, `*_id_NN_mhr70_rec3d.csv`, `sam3dinov3_summary.json` / `sam3dinov3_selected_id_manifest.json` (output of `sam3dinov3.py --save-mesh`) | OpenCV camera, metres |

The folder itself or its only valid subfolder is used. For case B with several people, choose
the SAM id with `--person-id`. `mhr70_native` does not need the meshes.

## Marker sets

| `--marker-set` | Markers | OpenSim |
|---|---|---|
| `opencap43` (default) | the 43 OpenCap "study" markers of SAM4Dcap: 41 skin points on the body surface + right/left hip joint centres | Scale + IK with OpenCap's `Setup_IK.xml` |
| `addb105` | the 105 BSM markers SAM4Dcap uses for AddBiomechanics | **TRC only** — upload it to <https://app.addbiomechanics.org> |
| `mhr70_native` | 20 OpenPose-named points from the MHR70 keypoints (+ the 70 keypoints as `mhr_*`) | Scale + IK with OpenCap's `Setup_IK_openpose.xml` |

**How the skin markers are placed.** SAM4Dcap picks its markers as SMPL vertex ids. Meta's MHR
repository (Apache-2.0) ships `mhr2smpl_mapping.npz`: for each of the 6890 SMPL vertices, one MHR
triangle and its barycentric weights. *vailá* interpolates each marker directly on the MHR mesh
(numpy, linear, unit-free). No SMPL model, no MHRtoSMPL fit and no PyTorch are needed.

**Hip joint centres.** `--hjc mhr70` (default) uses the MHR70 `right-hip` / `left-hip`
keypoints; `--hjc harrington` uses the Harrington (2007) regression from the ASIS/PSIS markers.
SAM4Dcap itself uses the SMPL joint regressor, so the hips here are not identical to theirs.

**Topology check.** On every run the mapped lateral knee and ankle markers are compared with the
MHR70 knee and ankle centres. The run stops if a median distance exceeds 0.15 m (wrong mesh
topology or vertex order).

## Coordinates

OpenSim axes: **+X anterior, +Y up, +Z right**, metres. `p_opensim = scale · R · p_source + t`;
`R`, `t` and `scale` are saved in `sam4dcap_twin_metadata.json`.

- **Case A:** lab +X right / +Y forward / +Z up → `R = [[0,1,0],[0,0,1],[1,0,0]]`; the lab origin is kept.
- **Case B:** OpenCV +x right / +y down / +z away → `R = [[0,0,-1],[0,-1,0],[-1,0,0]]`
  (anterior = towards the camera, up = −y). The body is centred horizontally and the 5th
  percentile of the lowest marker is put on y = 0. `--rescale-to-height` rescales to `--height-m`
  using the 95th percentile of the mesh height. With a tilted camera "up" is only approximate:
  prefer case A.

## Cleaning

Gaps up to `--max-gap` frames (default 10) are filled linearly; longer gaps stay NaN.
Then a zero-lag 4th-order Butterworth low-pass (`--cutoff-hz`, default 6 Hz, `0` = off) is run on
each valid segment. It runs in case A too: the aligners smooth only the 6-DOF placement of the
body, not its articulation.

## OpenSim stage

- Needs `--mass-kg`; `--height-m` is recommended.
- `--scaling-setup any_pose` (default): a monocular video rarely has a static trial, so the scale
  uses the **quietest 1 s window** of the trial (`--scale-window auto`, or `T0:T1` seconds).
  `upright` uses OpenCap's standing setup.
- IK runs on the longest fully valid stretch (`--ik-range T0:T1` overrides).
- OpenSim runs in a child process (`vaila/sam4dcap_opensim_runner.py`, stdlib + numpy +
  opensim). `--opensim-python` points to another Python that has `opensim`.
- The scale is rejected if the segment scale factors (relative to the generic model) span more
  than 1.0, as in OpenCap.

## Viewing the twin: Blender and mkvis3d

After the IK, the twin is replayed in OpenSim (child process) and saved as a scene in
`scene/`, in the *vailá* lab frame (metres, **+Z up**; `p_lab = Rᵀ_lab→OpenSim · p_opensim`).
A case-A twin comes back in its original lab frame.

| Viewer | File | Shows |
|---|---|---|
| **Blender** | `scene/opensim_twin_blender.py` | the scaled model's **bones** (.vtp) animated by the IK; the **local coordinate system** of every segment (red X, green Y, blue Z, 10 cm); **TRC markers** (blue) and **model markers after IK** (pink), joined by a grey line (the IK error); the **skeleton** through the joint centres (yellow); the **SAM 3D Body (MHR) surface**, semi-transparent, one shape key per frame |
| **mkvis3d** | `scene/<stem>_<set>_twin.c3d` + `_twin_skeleton.json` | segment origins (`seg_<body>`), LCS tips (`seg_<body>_X/_Y/_Z`), TRC markers, model markers (`mdl_<name>`); lines skeleton, LCS and IK error |

- **Open:** the **Open in Blender** / **Open in mkvis3d** buttons of the form (active after a run,
  or when the input folder is already a `processed_sam4dcap_*`), or
  `uv run --no-sync python -u vaila/sam4dcap_scene.py -i <processed_sam4dcap_*> --open blender`.
  Blender is found on the PATH or through `VAILA_BLENDER`; mkvis3d next to *vailá*
  (`../mkvis3d/mkvis3d.py`) or through `VAILA_MKVIS3D`.
- **mkvis3d skeleton:** mkvis3d picks a template by the number of labels. The templates
  `opensim_twin_opencap43` (166 labels) and `opensim_twin_mhr70_native` (190) are written into
  mkvis3d with `--write-mkvis3d-templates ../mkvis3d/skeleton_templates`; otherwise use
  **Load Skeleton** with the `_twin_skeleton.json` of the run.
- **Older twins:** `sam4dcap_scene.py -i <run>` builds the scene of a twin made before this
  step (it replays the `.mot` in OpenSim).
- **Body surface:** read from the original `meshes/*.npz` (case B, chosen person) or
  `meshes_obj/` / `meshes_ply/` (case A), placed with the run's `R`, `t`, `scale` as the
  object matrix. About 0.2 MB of memory per frame in Blender; `--no-surface` leaves it out.
- `addb105` has no local IK, so it has no scene.
- The bone meshes come from `opensim-org/opensim-models` (`/Geometry/`, downloaded by the setup
  script). The used `.vtp` files are copied to `opensim/Geometry/`, so the `.osim` also opens with
  bones in the OpenSim GUI or OpenSim Creator on another machine.
- `--render-test out.png` renders two Workbench views in background Blender (used for testing).

## Command line

```bash
bash bin/setup_sam4dcap.sh          # once: opensim wheel + opencap-core, MHR mapping, SAM4Dcap YAMLs

uv run --no-sync python -u vaila/sam4dcap_twin.py \
  -i /path/to/vaila_mono_dlt_YYYYMMDD_HHMMSS \
  --marker-set opencap43 --mass-kg 70 --height-m 1.75

# camera-frame run, person 2, TRC for AddBiomechanics only
uv run --no-sync python -u vaila/sam4dcap_twin.py -i /path/to/run --person-id 2 --marker-set addb105

# open the 3D scene when done (or later with vaila/sam4dcap_scene.py -i <processed_sam4dcap_*>)
uv run --no-sync python -u vaila/sam4dcap_twin.py -i /path/to/run --mass-kg 70 --open blender
```

Scene flags: `--no-scene`, `--no-surface`, `--open blender|mkvis3d`, `--geometry-dir`.

Without `-i` (or with `--gui`) the form opens. The form prints the equivalent command line before running.

## Outputs

`<output>/processed_sam4dcap_YYYYMMDD_HHMMSS/`:

| File | Content |
|---|---|
| `<stem>_<set>.trc` | markers, OpenSim frame, metres, `NaN` where missing |
| `<stem>_<set>.csv` | same markers, one row per frame |
| `sam4dcap_twin_metadata.json` | input, person, timing, cleaning, R/t/scale, topology QC, sources with sha256, OpenSim results (schema `vaila_sam4dcap_twin_v1`) |
| `README_sam4dcap_twin.txt` | summary and caveats |
| `opensim/<stem>_scaled.osim`, `_scaled_no_patella.osim` | scaled model (the second one is used for IK) |
| `opensim/<stem>_ik.mot`, `_ik_marker_errors.sto` | joint angles; marker errors per frame |
| `opensim/<stem>_ik_angles.png` | hip / knee / ankle, right vs left |
| `opensim/Setup_Scale_*.xml`, `Setup_IK_*.xml`, `opensim_log.txt`, `opensim_result.json` | setups, OpenSim log, summary |
| `opensim/Geometry/*.vtp` | bone meshes used by the model |
| `scene/opensim_twin_blender.py` | Blender scene script |
| `scene/<stem>_<set>_twin.c3d`, `_twin_skeleton.json` | mkvis3d scene and skeleton |
| `scene/twin_motion.npz`, `bones.npz`, `blender_scene.npz`, `scene_manifest.json` | body poses and model markers per frame (OpenSim ground), bones in body coordinates, the lab-frame data the Blender script reads |

## Measured on a real trial

One walking trial (644 frames at 30 fps, sit / walk / turn / sit). Mass 70 kg and height 1.75 m
were placeholders, not the subject's values. 2026-12-09.

| | case A (mono DLT) `opencap43` | case B (camera) `opencap43` | case A `mhr70_native` |
|---|---|---|---|
| lateral knee / malleolus marker to MHR70 joint centre (median) | 5.7 / 3.3 cm | 5.7 / 3.3 cm | — |
| segment scale factors | 0.98–1.21 | 0.98–1.21 | 0.83–1.08 |
| IK marker RMS, mean / worst frame | 1.34 / 2.72 cm | 1.35 / 2.74 cm | 0.82 / 2.13 cm |
| run time (incl. OpenSim) | 12 s | 4 s | 13 s |

Joint angles of case A and case B differed by at most 0.6° (median). Pelvis height while
walking: median 0.99 m.

A second trial, a hopping test filmed from a camera high on the wall (case B, 257 frames at
30 fps, 87 kg / 1.83 m, `opencap43`, 2026-12-09):

| | network scale | `--rescale-to-height` |
|---|---|---|
| lateral knee / malleolus marker to MHR70 joint centre (median) | 5.6 / 3.3 cm | same |
| segment scale factors | 0.93–1.26 (pelvis width 1.26) | 1.11–1.50 (×1.196) |
| IK marker RMS, mean / worst frame | 1.19 / 2.32 cm | 1.42 / 2.78 cm |
| run time, twin + scene with surface | 3.4 s | — |

The network's body is 1.53 m tall (95th percentile of the vertical mesh extent) for a 1.83 m
subject. The camera looks down at about 40°, so in case B the whole body leans 34–49° in the
lab frame during the trial: case B assumes a level camera. Here the floor grid in the video
allows case A (Monocular → Planar world), which fixes both the vertical and the scale.

## Limits

- **Monocular estimate.** Body shape and depth come from the network. Case B also carries the
  monocular depth noise and an approximate vertical.
- **`mhr70_native`:** knees, elbows and ankles are usable, but **pelvis tilt, hip flexion and
  lumbar extension are not identifiable** (RHip, LHip and midHip lie on one line). Use
  `opencap43` whenever meshes exist.
- **No static trial:** `any_pose` scaling over the quietest window is an approximation.
- The MHR mesh vertex order is assumed to be the LOD1 order of the mapping; the topology check
  above stops the run if it is not.
- **Case B and a tilted camera:** "up" is the camera's −y, so a camera looking down tilts the
  whole twin (pelvis tilt and the global orientation are wrong by the camera pitch; the joint
  angles between segments are much less affected). Use case A.
- Not yet checked: OpenSim and the Blender scene on Windows and macOS,
  `setup_sam4dcap.ps1` under PowerShell, the mkvis3d scene in the browser, and the result inside
  the OpenSim GUI.

## Credits and licences

- **SAM4Dcap** (Wang et al., arXiv 2602.13760, <https://github.com/wanglihx/SAM4Dcap-core>): marker
  definitions. The repository has no licence, so nothing from it is shipped with *vailá*; the
  two YAML files are read at run time from the local clone made by the setup script.
- **MHR** (Meta, Apache-2.0): `mhr2smpl_mapping.npz`.
- **OpenCap** (opencap-core, Apache-2.0): `LaiUhlrich2022` model, marker sets, Scale/IK setups;
  the runner adapts `utilsOpenSim.runScaleTool` / `runIKTool`.
- **OpenSim** 4.6 (Apache-2.0), official PyPI wheel (`uv sync --extra opensim`, or the setup
  script on CUDA machines).
- **opensim-models** (<https://github.com/opensim-org/opensim-models>): bone geometry `.vtp`,
  downloaded at run time, not shipped with *vailá*.
- Harrington ME et al. (2007) J Biomech 40:595–602 (hip joint centre regression).

## Related

| Module | Role |
|---|---|
| [sam3dinov3](sam3dinov3.md) / [sam3dinov3_visualize](sam3dinov3_visualize.md) | produce the meshes and MHR70 keypoints (case B) |
| [monocular_dlt_align](monocular_dlt_align.md) | lab frame through a `.dlt3d` (case A) |
| [rec3d](rec3d.md) | the Blender companion-script pattern the scene follows |

## Testing

`tests/test_sam4dcap_twin.py`: synthetic, no network. It covers:

- axis rotations;
- barycentric interpolation and the topology checks;
- both YAML layouts, and the 43 and 20 marker names against OpenCap's IK setups;
- the Harrington regression, including frame invariance;
- MHR70 → OpenPose mapping;
- gap filling, filtering, timeline and the quiet window;
- the TRC writer, including reading it back in OpenSim;
- detection of both cases;
- an end-to-end TRC run;
- an OpenSim smoke test: the generic model's own markers give IK RMS < 1 mm.

`tests/test_sam4dcap_scene.py` covers the scene:

- lab frame (proper rotation, +Z up, case A returns to its lab), the surface matrix, continuous
  quaternions, NaN hold;
- C3D labels and edges, both mkvis3d templates (valid, unique size, no `_pN` labels, right/left
  sides);
- `build_scene` on a synthetic twin: C3D read back with ezc3d, LCS tips, skeleton JSON, the
  Blender script compiles, surface frames, refusal without IK;
- the OpenSim replay of the generic model: pelvis position equals `pelvis_tx/ty/tz`, orthonormal
  rotations, all bone meshes loaded and copied.
