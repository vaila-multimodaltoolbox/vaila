vailá SAM3+DINOv3 3D selected-ID visualization
selected_id=0
source_run=/home/preto/data/vaila/tests/sam4d/processed_sam3dinov3_20261209_004212/camera_01_cube_test_png_196_190_446_dbox_h265
source_video=/home/preto/data/vaila/tests/sam4d/camera_01_cube_test_png_196_190_446_dbox_h265.mp4
identity_authority=SAM3 obj_id (person_id == sam_obj_id)
coordinate_units=full-frame pixels for 2D; metres for 3D; frame_index=zero-based
marker_source=automatic (/home/preto/data/vaila/tests/sam4d/processed_sam3dinov3_20261209_004212/camera_01_cube_test_png_196_190_446_dbox_h265/camera_01_cube_test_png_196_190_446_dbox_h265_id_00_markers.csv)
The root contains filtered artifacts. source_artifacts/ preserves the original run.
Overlay style: SAM3 contour fill/outline + MHR70 skeleton (left=green RGB 0,255,0; right=orange RGB 255,128,0; center=blue) + depth label.
Wide marker CSVs start at p0 (a legacy p1..pN header is shifted down on copy).
C3D/rec3d pN map (0-based MHR70): p5/p7/p9/p11/p13=left shoulder/elbow/hip/knee/ankle; p6/p8/p10/p12/p14=right; p0=nose; p69=neck. Camera-frame mono (+Y down) is not L/R swapped — use monocular_dlt_align for lab C3D; bare Y/Z swap mirrors in Blender.
camera_01_cube_test_png_196_190_446_dbox_h265_sam3dinov3_joint_angles.csv: local (parent-relative) joint angles for the
127-joint MHR rig -- Euler XYZ degrees + scalar-first (w,x,y,z) quaternion, from the
model's own regressed rotations (present only for runs made after this feature was
added; older runs have no *_joint_angles.csv to filter).
mesh_export=obj -> /home/preto/data/vaila/tests/sam4d/camera_01_cube_test_png_196_190_446_dbox_h265_sam3dinov3_visualized_id_00/meshes_obj (257 frames)
Blender: Edit > Preferences > Add-ons > enable 'Mesh: Stop Motion OBJ', then
File > Import > Mesh Sequence, and point it at the meshes_obj/ (or meshes_ply/) folder.
