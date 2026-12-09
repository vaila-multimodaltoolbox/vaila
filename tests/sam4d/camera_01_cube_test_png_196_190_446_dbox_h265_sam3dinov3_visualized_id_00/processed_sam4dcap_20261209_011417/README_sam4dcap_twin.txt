vailá SAM4Dcap Twin -- OpenSim digital twin from an existing markerless run
==========================================================================

input folder      : /home/preto/data/vaila/tests/sam4d/camera_01_cube_test_png_196_190_446_dbox_h265_sam3dinov3_visualized_id_00
input case        : camera  (person id 0)
marker set        : opencap43 (43 markers)
hip joint centres : mhr70
frames            : 0..256 (257 samples, 30.000 Hz)
cleaning          : gaps <= 10 frames interpolated; 6.0 Hz zero-lag Butterworth (order 4)
coordinates       : OpenCV camera (+x right, +y down, +z away) -> OpenSim (anterior = towards camera, up = -y_cam); centred horizontally, lowest-marker p5 on y = 0
                    p_opensim = scale * R @ p_source + t  (R, t, scale in sam4dcap_twin_metadata.json)

QC: mapped skin marker -> MHR70 joint centre (median, metres)
  r_knee_study_to_right-knee_median_m        0.056
  L_knee_study_to_left-knee_median_m         0.057
  r_ankle_study_to_right-ankle_median_m      0.033
  L_ankle_study_to_left-ankle_median_m       0.032
  (lateral epicondyle ~4-6 cm and malleolus ~3-4 cm from the joint centre)

OpenSim           : ok  (4.6-2026-06-22-85aaf64)
scaling           : any_pose over 7.333-8.333 s -- quietest 1 s window, max marker range 0.433 m
scale factors     : 0.926 .. 1.258
IK marker RMS     : mean 0.0119 m, max 0.0232 m

3D scene          : 257 frames, 166 C3D labels (mkvis3d template opensim_twin_opencap43), MHR surface 257; TRC -> model marker mean 0.0103 m

Caveats
-------
* Monocular estimate: body shape comes from the network (SAM 3D Body / MHR).
  Camera-frame input (case B) also carries monocular depth noise and assumes a
  level camera for 'up'; prefer a monocular_dlt_align / planar output (case A).
* Skin markers are SAM4Dcap's SMPL vertex picks moved onto the MHR surface with
  Meta's barycentric MHR->SMPL mapping; hip joint centres differ from SAM4Dcap
  (SMPL joint regressor there, MHR70 keypoints or Harrington here).
* Without a static trial the model is scaled in the quietest window of the
  motion ('any_pose' setup): an approximation, check the scale factors.

Files
-----
<stem>_<set>.trc            OpenSim markers (m, +X anterior, +Y up, +Z right)
<stem>_<set>.csv            same markers, wide CSV with source frame numbers
sam4dcap_twin_metadata.json full provenance (sources + sha256, R/t, filter, RMS)
opensim/                    scaled .osim, IK .mot, marker errors .sto, setups,
                            opensim_log.txt, opensim_result.json, *_ik_angles.png,
                            Geometry/ (bone .vtp, so the .osim opens anywhere)
scene/                      3D scene in the vaila lab frame (metres, +Z up):
  opensim_twin_blender.py   blender --python scene/opensim_twin_blender.py
                            bones, segment axes (LCS), TRC/model markers, skeleton,
                            MHR surface (semi-transparent shape keys)
  <stem>_<set>_twin.c3d     mkvis3d: segment origins, LCS tips, TRC + model markers
  <stem>_<set>_twin_skeleton.json  mkvis3d skeleton (Load Skeleton if not automatic)
  twin_motion.npz, bones.npz, blender_scene.npz  data behind the scene

View: uv run --no-sync python -u vaila/sam4dcap_scene.py -i <this folder> --open blender|mkvis3d
The OpenSim GUI / OpenSim Creator also open opensim/<stem>_scaled.osim + _ik.mot.
