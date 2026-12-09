# SAM4Dcap Twin -> OpenSim

- **Where:** Frame B → **Markerless 3D** → **SAM4Dcap Twin -> OpenSim**
- **Module:** `vaila/sam4dcap_twin.py` (OpenSim child process: `vaila/sam4dcap_opensim_runner.py`; 3D scene: `vaila/sam4dcap_scene.py`)
- **Setup (once):** `bash bin/setup_sam4dcap.sh` (Windows: `pwsh bin/setup_sam4dcap.ps1`, not yet run under PowerShell)
- **CLI:** `uv run --no-sync python -u vaila/sam4dcap_twin.py -i <run folder> [--marker-set opencap43|addb105|mhr70_native] [--mass-kg 70 --height-m 1.75]`

OpenSim digital twin in *vailá* from a 3D run that already exists: no video inference, CPU only,
a few seconds per trial.

- **Input:** a `sam3dinov3.py --save-mesh` run (camera frame) or, better, the output of
  **Monocular -> DLT world** / **Monocular -> Planar world** with mesh export (lab frame, real floor).
- **Markers:** the 43 OpenCap markers of SAM4Dcap, placed on the MHR body surface with Meta's
  MHR→SMPL barycentric mapping (no SMPL model needed); or the 105 AddBiomechanics markers (TRC only);
  or 20 OpenPose points from the MHR70 keypoints.
- **OpenSim:** scale of the `LaiUhlrich2022` model over the quietest 1 s of the trial, then inverse
  kinematics with OpenCap's setups. Outputs: `.trc`, scaled `.osim`, IK `.mot`, marker errors, a
  hip/knee/ankle plot and a metadata JSON with every transform.
- **3D scene (no OpenSim GUI needed):** **Open in Blender** shows the bones animated by the IK, the
  local axes of every segment, TRC vs model markers (IK error lines), the joint-centre skeleton and
  the SAM 3D Body surface (semi-transparent); **Open in mkvis3d** opens a C3D whose skeleton
  template (`opensim_twin_opencap43` / `opensim_twin_mhr70_native`) mkvis3d applies by itself.
  CLI: `uv run --no-sync python -u vaila/sam4dcap_scene.py -i <processed_sam4dcap_*> --open blender|mkvis3d`.

On a real walking trial (644 frames) the IK marker RMS was 1.3 cm (mean) with the 43 markers, and
the joint angles from the camera-frame and the lab-frame inputs agreed within 0.6° (median).
Full description, limits and credits: [`vaila/help/sam4dcap_twin.md`](../../vaila/help/sam4dcap_twin.md).
