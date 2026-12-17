# vailá GUI Buttons Documentation

This directory contains documentation for all buttons in the vailá GUI (`vaila.py`).

## Structure

Each button in the vailá GUI has its own documentation file:
- **Markdown format** (`.md`) - For easy editing and version control
- **HTML format** (`.html`) - For web viewing (to be generated)

## Button List

| Position | Button Text | Method | Documentation |
|----------|-------------|--------|---------------|
| A_r1_c1 | Rename | `rename_files` | [rename-files.md](rename-files.md) |
| A_r1_c2 | Import | `import_file` | [import-file.md](import-file.md) |
| A_r1_c3 | Export | `export_file` | [export-file.md](export-file.md) |
| A_r1_c4 | Copy | `copy_file` | [copy-file.md](copy-file.md) |
| A_r1_c5 | Move | `move_file` | [move-file.md](move-file.md) |
| A_r1_c6 | Remove | `remove_file` | [remove-file.md](remove-file.md) |
| A_r1_c7 | Tree | `tree_file` | [tree-file.md](tree-file.md) |
| A_r1_c8 | Find | `find_file` | [find-file.md](find-file.md) |
| A_r1_c9 | Transfer | `transfer_file` | [transfer-file.md](transfer-file.md) |
| B_r1_c1 | IMU | `imu_analysis` | [imu-analysis.md](imu-analysis.md) |
| B_r1_c2 | Motion Capture Cluster | `cluster_analysis` | [cluster-analysis.md](cluster-analysis.md) |
| B_r1_c3 | Motion Capture Full Body | `mocap_analysis` | [mocap-analysis.md](mocap-analysis.md) |
| B_r1_c4 | Markerless 2D | `markerless_2d_analysis` | [markerless-2d-analysis.md](markerless-2d-analysis.md) (coringa: MediaPipe (CPU/GPU), Advanced, YOLOv26 MediaPipe, Yolo+Markerless_MP, YOLOv26 Tracker/Pose/Seg/Train, SAM 3, Sapiens2, SAM3+Sapiens2 [+Visualize ID], Markerless Hands, MP Angles, Face Mesh, Crop Face, Markerless Live) |
| B_r1_c5 | Markerless 3D | `markerless_3d_analysis` | [markerless-3d-analysis.md](markerless-3d-analysis.md) (coringa: SAM3+DINOv3 3D [+Visualize ID], Monocular -> DLT/Planar world, [SAM4Dcap Twin -> OpenSim](sam4dcap-twin.md), [YOLO26 Depth 3D](yolo-depth-3d.md)) |
| B_r2_c1 | Vector Coding | `vector_coding` | [vector-coding.md](vector-coding.md) |
| B_r2_c2 | EMG | `emg_analysis` | [emg-analysis.md](emg-analysis.md) |
| B_r2_c3 | Force Plate | `force_analysis` | [force-analysis.md](force-analysis.md) |
| B_r2_c4 | GNSS/GPS | `gnss_analysis` | [gnss-analysis.md](gnss-analysis.md) |
| B_r2_c5 | MEG/EEG | `vaila_btn3` | [meg-eeg-analysis.md](meg-eeg-analysis.md) |
| B_r3_c1 | HR/ECG | `ecg_btn` | [hr-analysis.md](hr-analysis.md) |
| B_r3_c3 | Vertical Jump | `vailajump` | [vailajump.md](vailajump.md) |
| B_r6_c5 | Deadlift | `deadlift_analysis` | [deadlift.md](deadlift.md) |
| B_r3_c4 | Cube2D | `cube2d_kinematics` | [cube2d-kinematics.md](cube2d-kinematics.md) |
| B_r3_c5 | Animal Open Field | `animal_open_field` | [animal-open-field.md](animal-open-field.md) |
| B_r4_c2 | ML Walkway | `ml_walkway` | [ml-walkway.md](ml-walkway.md) |
| (in Markerless 2D chooser) | Markerless Hands | `markerless_hands` | [markerless-hands.md](markerless-hands.md) |
| (in Markerless 2D chooser) | Face Mesh | `face_mesh_analysis` | [face-mesh.md](face-mesh.md) |
| (in Markerless 2D chooser) | Crop Face | `crop_faces_atletas` | [crop-face.md](crop-face.md) |
| (in Markerless 2D chooser) | MP Angles | `mp_angles_calculation` | [mp-angles-calculation.md](mp-angles-calculation.md) |
| (in Markerless 2D chooser) | Markerless Live | `markerless_live` | [markerless-live.md](markerless-live.md) |
| B_r5_c1 | Ultrasound | `ultrasound` | [ultrasound.md](ultrasound.md) |
| B_r5_c2 | Brainstorm | `brainstorm` | [brainstorm.md](brainstorm.md) |
| B_r5_c3 | Scout | `scout` | [scout.md](scout.md) |
| B_r5_c4 | Start Block | `startblock` | [startblock.md](startblock.md) |
| B_r5_c5 | Pynalty | `pynalty` | [pynalty.md](pynalty.md) |
| B_r6_c1 | Sprint | `sprint` | [sprint.md](sprint.md) |
| (in Markerless 2D chooser) | Face Mesh | `face_mesh_analysis` | [face-mesh.md](face-mesh.md) |
| B_r6_c3 | tugturn | `tugturn` | [tugturn.md](tugturn.md) |
| B_r6_c4 | Field KPs (AI) | `soccerfield_keypoints_ai` | [soccerfield-keypoints-ai.md](soccerfield-keypoints-ai.md) |
| B_r6_c5 | Soccer-Field Calib | `soccerfield_calib` | [soccerfield-calib.md](soccerfield-calib.md) |
| Soccer Tools | VEK ElasticKick | `vek` | [vek-elastickick.md](vek-elastickick.md) |
| Soccer Tools | FreeKiki (49 field KPs) | `freekiki` | [freekiki.md](freekiki.md) |
| B_r7_c1 | FIFA cams→DLT | `fifa_cams_to_dlt_per_frame` | [fifa-to-dlt.md](fifa-to-dlt.md) |
| B_r7_c2 | FIFA Dataset Builder | `fifa_dataset_builder` | [fifa-dataset-builder.md](fifa-dataset-builder.md) |
| C_A_r1_c1 | Edit CSV/C3D | `reorder_csv_data` (runs `edit_csv_c3d.py`) | [reorder-csv-data.md](reorder-csv-data.md) |
| C_A_r1_c2 | C3D <--> CSV | `convert_c3d_csv` | [convert-c3d-csv.md](convert-c3d-csv.md) |
| C_A_r1_c3 | Smooth & Filter | `gapfill_split` | [smooth-filter.md](smooth-filter.md) |
| C_A_r2_c1 | DLT/REC 2D-3D | `dlt_rec_toolkit` | coringa: Make DLT2D ([dlt2d.md](dlt2d.md)), Rec2D 1DLT ([rec2d-one-dlt2d.md](rec2d-one-dlt2d.md)), Rec2D MultiDLT ([rec2d.md](rec2d.md)), Make DLT3D ([dlt3d.md](dlt3d.md)), Rec3D 1DLT ([rec3d-one-dlt3d.md](rec3d-one-dlt3d.md)), Rec3D MultiDLT ([rec3d.md](rec3d.md)) |
| C_A_r2_c3 | Sync Multi-Rate | `sync_multirate` | [sync-multirate.md](sync-multirate.md) |
| C_A_r3_c1 | Chessboard Calib | `chessboard_calib` | [chessboard-calib.md](chessboard-calib.md) |
| C_A_r4_c1 | ReID Marker | `reid_marker` | [reid-marker.md](reid-marker.md) |
| C_B_r1_c1 | Video <--> PNG | `extract_png_from_videos` | [extract-png.md](extract-png.md) |
| C_B_r1_c2 | Planar Geo | `planar_geometry_tracker` | [planar-geo.md](planar-geo.md) |
| C_B_r1_c3 | Draw Box | `draw_box` | [draw-box.md](draw-box.md) |
| C_B_r2_c1 | Compress Video | `compress_videos_gui` | [compress-video.md](compress-video.md) |
| C_B_r2_c2 | Video Stabilizer | `video_stabilizer` | [video-stabilizer.md](video-stabilizer.md) |
| C_B_r2_c3 | Make Sync file | `sync_videos` | [sync-videos.md](sync-videos.md) |
| C_B_r3_c1 | Get Pixel Coord | `getpixelvideo` | [getpixelvideo.md](getpixelvideo.md) |
| C_B_r3_c2 | Metadata info | `count_frames_in_videos` | [metadata-info.md](metadata-info.md) |
| C_B_r3_c3 | Merge\|Split Video | `process_videos_gui` | [merge-split-video.md](merge-split-video.md) |
| C_B_r4_c1 | Distort Video/data | `run_distortvideo` | [distort-video.md](distort-video.md) |
| C_B_r4_c2 | Cut Video | `cut_video` | [cut-video.md](cut-video.md) |
| C_B_r4_c3 | Resize Video | `resize_video` | [resize-video.md](resize-video.md) |
| C_B_r5_c1 | YT Downloader | `ytdownloader` | [yt-downloader.md](yt-downloader.md) |
| C_B_r5_c2 | Insert Audio | `run_iaudiovid` | [insert-audio.md](insert-audio.md) |
| C_B_r5_c3 | rm Dup PNG | `remove_duplicate_frames` | [rm-dup-png.md](rm-dup-png.md) |
| C_C_r1_c1 | Show C3D | `show_c3d_data` | [show-c3d.md](show-c3d.md) |
| C_C_r1_c2 | Show CSV 3D | `show_csv_file` | [show-csv.md](show-csv.md) |
| C_C_r2_c1 | Plot 2D | `plot_2d_data` | [plot-2d.md](plot-2d.md) |
| C_C_r2_c2 | Plot 3D | `plot_3d_data` | [plot-3d.md](plot-3d.md) |
| C_C_r3_c1 | Draw Sports | `draw_sports_fields_courts` | [draw-sports.md](draw-sports.md) |
| C_C_r3_c2 | Stroboscopic | `run_stroboscopic` | [stroboscopic.md](stroboscopic.md) |


## Categories

### File Manager (Frame A)
- A_r1_c1 through A_r1_c9

### Multimodal Analysis (Frame B)
- B1_r1_c1 through B5_r5_c5

### Tools (Frame C)
- C_A, C_B, C_C sections

## Related Documentation

- Script-specific help: `vaila/help/` - Contains help for individual Python scripts
- Module documentation: `docs/` - Contains module-level documentation

---

**Last Updated:** 15 September 2026
