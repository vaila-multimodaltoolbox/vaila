# vaila_and_jump

## 📋 Module Information

- **Category:** Analysis
- **File:** `vaila\vaila_and_jump.py`
- **Lines:** 7311
- **Size:** ~150000 characters
- **Version:** 0.4.19
- **Author:** Prof. Paulo R. P. Santiago
- **GUI Interface:** ✅ Yes
- **Last Update:** 02 December 2026

## 📖 Description

### CMJ Performance Profile — PODS

MediaPipe and Team Batch now report Person (mass), Outcome (recommended height,
explicitly sourced velocity/momentum, mRSI), Driver (estimated braking/bottom/propulsive
force and power) and Strategy (onset-to-takeoff time, depth and phase durations).
**Markerless force/power estimates are not force-platform measurements.**
The calibrated CSV gains `cmj_phase` and `*_est_*` force/power aliases; the scalar
CSV gains phase events, sources and QC. A `*_cmj_pods_*.png` diagnostic uses the same
events as the HTML/CSV. Team summaries, charts and z-scores include the new metrics.

Read the [complete variable dictionary, event definitions, configuration and
validation limits](../../docs/cmj_pods.md). Historical `takeoff_frame` is the CoM
standing-height crossing. Historical `propulsion_time_s` is preserved and is never
used for mRSI; use `time_to_takeoff_s` and check `mrsi_qc_status`.

This script processes jump data from multiple .csv files in a specified directory, performing biomechanical calculations based on either the time of flight or the jump height. The results are saved in a new output directory with a timestamp for each processed file.

For MediaPipe data, the script automatically inverts y-coordinates (1.0 - y) to transform from screen coordinates (where y increases downward) to biomechanical coordinates (where y increases upward). This allows proper visualization and analysis of the jumping motion.

### Video + vertical reference (mode 5, v0.4.19)

Mode 5 measures the CMJ straight from the jump videos of a fixed camera, with the metric scale given by a striped
pole held vertically at the jump spot (a **calibration video**) instead of the shank length. The workflow, the pose
methods and the validation are in [cmj_video](cmj_video.md). In short:

- the calibration window gives metres per pixel (`vaila_cmj_calibration.toml`);
- every jump video is cropped to the calibration-video geometry, so pole and athlete share one pixel system;
- **you choose the pose method** (MediaPipe per frame, YOLO26 pose + depth, SAM 3D Body, Sapiens2, monocular 3D); the tool
  recommends none;
- the height is the CoM rise from take-off to apex, scaled by the pole; the flight-time height `g·T²/8` is a **check**
  next to it, and the gravity QC compares the measured *g* in flight with the fixed 9.81 m/s² (it never changes the result).

### Engine changes in v0.4.19

- **`[jump_context] scale_method = "shank" | "vertical_reference"`.** `shank` (default) is the old behaviour of the CSV
  modes 1–4 and is unchanged. `vertical_reference` needs only mass and fps (the shank length becomes optional) and reads
  `calibration_toml` (default `vaila_cmj_calibration.toml` next to the data).
- **`process_mediapipe_data(..., scale=..., coords="normalized" | "pixel" | "metric", foot_events=...)`.** Coordinates may be
  normalized, in pixels, or already in metres (`metric`, y up: nothing is scaled). A precomputed CoM (columns `cg_x`/`cg_y`)
  is used when present, otherwise the 2D Winter (2009) segment model. `foot_events` overrides the keypoint take-off and
  landing with an external detector (for example the SAM 3 silhouette).
- **Foot-event refinement `[jump_phase] foot_event_refine = true` (default).** The old 2 cm threshold detected take-off
  late and landing early, so both the flight-time height and the take-off-referenced CoM height were biased by about 2 cm
  on a 0.20 m jump. The refined events walk back/forward to `baseline + max(5 mm, 3·1.4826·MAD)`. The raw crossings stay in
  the `*_thr2cm` result keys. Set `foot_event_refine = false` to reproduce old results.

```toml
[jump_context]
mass_kg = 30.0
fps = 119.88
scale_method = "vertical_reference"
calibration_toml = "vaila_cmj_calibration.toml"

[jump_phase]
foot_event_refine = true
```

### Features:

- **Three calculation modes (plus team batch and video, see below):**
  - Based on time of flight (calculates jump height)
  - Based on measured jump height (uses the height directly)
  - Processes MediaPipe pose estimation data:
    - Automatically inverts y-coordinates for proper biomechanical analysis
    - Converts normalized coordinates to meters using shank length as reference
    - Calculates center of gravity (CG) position for accurate jump height

- **Jump Performance Metrics:**
  - Force
  - Liftoff Force (Thrust)
  - Velocity (takeoff)
  - Potential Energy
  - Kinetic Energy
  - Average Power (if contact time is provided)
  - Relative Power (W/kg)
  - Jump Performance Index (JPI)
  - Total time (if time of flight and contact time are available)

- **Robust CMJ phase detection (v0.3.47):**
  - Uses the maximum CoM height as an anatomical anchor
  - Searches propulsion start and takeoff only before or at the CoM peak
  - Applies median smoothing only to the event-detection signal
  - Supports robust initial baseline rectification through optional `[jump_phase]` TOML settings

- **macOS GUI handling (v0.3.47):**
  - When launched from the main *vailá* GUI, reuses the existing Tk root instead of creating a second `Tk()` window.
  - Keeps directory, batch, and MediaPipe parameter dialogs movable and correctly focused on macOS.

- **CMJ height quality control (v0.3.47):**
  - `height_cg_method_m > 0.80` is flagged for manual review
  - `height_cg_method_m > 1.00` is flagged as probable error
  - All modes export `height_qc_status`; MediaPipe mode can set `height_qc_recommended_m` from foot-contact flight time (last foot takeoff to first foot landing) when CoM height is suspicious
  - If CoM height/timing is inconsistent with foot-contact timing, MediaPipe mode can also recommend corrected `flight_time_s`, takeoff frame, and landing frame from last-foot-off to first-foot-contact
  - Raw CoM height/time remain exported for audit in `height_cg_method_m` and `flight_time_com_method_s`

- **Team comparison visuals (v0.3.47):**
  - Team batch reports include a height beeswarm/distribution plot, a Z-score matrix, and a color-coded QC/Z-score table.
  - Corrected trials are highlighted in orange; review-only trials are highlighted in red.
  - `team_jump_quality_zscores_<timestamp>.csv` stores group z-scores and `team_qc_flag`.

- **Advanced Kinematic Analysis:**
  - **FPPA (Frontal Plane Projection Angle):** Rigorous 2D vector-based calculation
    - Vector v1: HIP → KNEE (Femur)
    - Vector v2: KNEE → ANKLE (Tibia)
    - Calculates internal angle at the knee joint
    - Positive values = Valgus (adduction, medial collapse)
    - Negative values = Varus (abduction, lateral collapse)
    - **Right side sign inversion:** For consistent visualization, right side FPPA is inverted to match left side convention (both show valgus as positive)
  
  - **Landing Phase Analysis:** Multiple time points based on scientific literature
    - Initial Contact (IC) at landing
    - IC + 40ms
    - IC + 100ms
    - Max Valgus (within 0.2s post-landing window)
  
  - **Risk Classification:** Evidence-based categorization
    - **< 5°:** Good Alignment (Green)
    - **5° - 10°:** Moderate Risk (Yellow)
    - **> 10°:** High Risk / Excessive Dynamic Valgus (Red)
  
  - **Valgus Ratio:** Knee-Hip Separation Ratio (Knee Dist / Hip Dist)
    - Ratio < 0.8 indicates excessive knee approximation (High Risk)
  
  - **KASR (Knee-to-Ankle Separation Ratio):** Additional alignment metric
  
  - **Landing Stability:** Horizontal CG sway in 0.4s post-landing window

- **Visualizations:**
  - Jump phase analysis plots
  - CG and feet position analysis
  - Power curves
  - **FPPA Time Series Plot:** Shows adduction/abduction angles over time with key events highlighted
  - **Valgus Event Stick Figures:** Multi-moment landing analysis with FPPA values, knee/ankle separation, and risk classification
  - Animated GIF of jump cycle
  - Comprehensive HTML report with all metrics and visualizations

- **Output Files:**
  - CSV files with jump metrics
  - Full processed data with all original and calculated values
  - Calibrated data in meters with proper coordinate orientation
  - Visualizations of the jump performance
  - HTML report summarizing all analysis

## 🔧 Main Functions

**Total functions found:** 30+

### Core Calculation Functions:
- `calculate_force` - Calculate weight force based on mass
- `calculate_jump_height` - Calculate jump height from time of flight
- `calculate_power` - Calculate power output during jump
- `calculate_velocity` - Calculate takeoff velocity
- `calculate_kinetic_energy` - Calculate kinetic energy
- `calculate_potential_energy` - Calculate potential energy
- `calculate_average_power` - Calculate average power output
- `calculate_liftoff_force` - Calculate total liftoff force (thrust)
- `calculate_time_of_flight` - Calculate time of flight from jump height

### Phase Identification:
- `calculate_baseline` - Calculate baseline using first n frames
- `identify_jump_phases` - Identify CMJ phases with propulsion/takeoff constrained before the CoM peak
- `_robust_baseline_value` - Robust baseline estimate for initial stance windows with short MediaPipe spikes
- `_cmj_phase_signal` - Median-smoothed CoM signal used only for event detection
- `_cmj_height_quality_check` - Flags implausible CMJ heights and recommends foot-contact correction when appropriate

### Kinematic Analysis:
- `calculate_kinematics` - Calculate advanced kinematic metrics for injury screening
  - FPPA (Frontal Plane Projection Angle) using rigorous 2D vector method
  - Valgus Ratio (Knee-Hip Separation Ratio)
  - KASR (Knee-to-Ankle Separation Ratio)
  - Landing Stability (Sway)
  - Risk classification based on scientific evidence

### Visualization Functions:
- `plot_valgus_ratio` - Generate plot of Knee-Hip Separation Ratio over time
- `plot_fppa_time_series` - Generate time series plot of FPPA angles with key events
- `plot_valgus_event` - Generate annotated stick figure plots for Squat and Landing events
  - Multi-moment landing analysis (IC, IC+40ms, IC+100ms, Max Valgus)
  - Displays FPPA values with risk classification
  - Shows knee and ankle separation distances
- `generate_jump_plots` - Generate power curve visualizations
- `plot_jump_phases_analysis` - Generate visualization showing jump phases with colored regions
- `plot_jump_cg_feet_analysis` - Generate visualization showing CG and feet positions
- `generate_jump_animation_gif` - Generate animated GIF of jump cycle
- `plot_jump_stickfigures_subplot` - Plot sequence of stick figures at key phases
- `plot_jump_stickfigures_with_cg` - Plot stick figures with CG pathway

### Data Processing:
- `process_mediapipe_data` - Process MediaPipe data and generate visualizations
- `process_all_mediapipe_files` - Process all MediaPipe CSV files in directory
- `process_team_batch` - Walk athlete folders (one TOML each) and build a team report
- `generate_team_report` - Consolidated team CSV + summary CSV + HTML report with charts
- `process_jump_data` - Process jump data from input file
- `calc_fator_convert_mediapipe` - Calculate conversion factor from normalized to meters
- `calc_fator_convert_mediapipe_simple` - Simplified conversion factor calculation
- `calculate_cg_frame` - Calculate center of gravity for a frame

### Reporting:
- `generate_html_report` - Generate comprehensive HTML report with all metrics and plots
- `generate_normalized_diagnostic_plot` - Generate diagnostic plot showing normalized CG position

### Helper Functions:
- `draw_fppa_overlay` - Draw FPPA overlay on matplotlib axes (optional visualization)
- `_get_fppa_risk_classification` - Classify FPPA angle into risk categories
- `_format_fppa_with_risk` - Format FPPA angle with color coding for HTML report

## 📊 Key Metrics Explained

### FPPA (Frontal Plane Projection Angle)
The FPPA is calculated using a rigorous 2D vector-based method:
- **Vector v1 (Femur):** From HIP to KNEE
- **Vector v2 (Tibia):** From KNEE to ANKLE
- **Internal Angle:** Calculated at the knee joint using dot product and cross product
- **Convention:** 
  - 0° = straight alignment (180° internal angle)
  - Positive = Valgus (knee collapses medially/inward)
  - Negative = Varus (knee collapses laterally/outward)
- **Right Side:** Sign is inverted for consistent visualization (both sides show valgus as positive)

### Risk Classification
Based on scientific evidence (DOI: 10.1016/j.heliyon.2024):
- **< 5°:** Good Alignment (Green) - Low risk
- **5° - 10°:** Moderate Risk (Yellow) - Requires attention
- **> 10°:** High Risk / Excessive Dynamic Valgus (Red) - Significant risk factor

### Landing Phase Analysis
Based on "Mechanisms for Noncontact Anterior Cruciate Ligament Injury":
- **Initial Contact (IC):** Moment of landing
- **IC + 40ms:** Critical window for ACL injury risk
- **IC + 100ms:** Extended landing phase analysis
- **Max Valgus:** Maximum valgus angle within 0.2s post-landing window

## 📝 Usage

1. Run the script: `python vaila_and_jump.py`
2. Select the target directory containing .csv files
3. Choose data type:
   - **Option 1:** Time of Flight Data
   - **Option 2:** Jump Height Data
   - **Option 3:** MediaPipe Shank Length Data
   - **Option 4:** Team Batch (MediaPipe; one config TOML per athlete folder)
   - **Option 5:** Video + vertical reference (jump videos plus a calibration video of a pole; see [cmj_video](cmj_video.md))
4. For MediaPipe data, provide:
   - Subject mass (kg)
   - Video FPS (frames per second)
   - Shank length (m) for calibration
5. The script processes all files and generates comprehensive reports

### Team Batch (mode 4)

Process a whole team/squad in one run, then get a consolidated report.

1. Organize your data so each athlete/collection has its **own folder** under one
   MAIN directory. Each folder must contain:
   - its own `vaila_and_jump_config.toml` (with `[jump_context]` mass/fps/shank), and
   - one or more MediaPipe CSV files.
2. Run mode 4 (GUI option 4, or CLI `--batch` / `-d 4`) and select the MAIN directory.
3. *vailá* walks every folder, runs the MediaPipe analysis with that folder's TOML, and
   writes a timestamped output dir `vaila_team_jump_<timestamp>/` at the root of the MAIN
   directory containing:
   - `team_jump_results_<ts>.csv` — one row per processed jump (all athletes),
   - `team_jump_summary_<ts>.csv` — team descriptive stats (n, mean, SD, min, median, max),
   - `team_jump_quality_zscores_<ts>.csv` — team z-scores and QC flags,
   - `team_jump_report_<ts>.html` — team report with rankings and per-athlete charts,
   - `team_plots/` — bar charts, plus per-athlete subfolders with the individual reports.

Example MAIN directory layout:

```
team_2026/
├── S01_joao/
│   ├── S01_joao.csv
│   └── vaila_and_jump_config.toml
├── S02_maria/
│   ├── S02_maria.csv
│   └── vaila_and_jump_config.toml
└── ...
```

### CLI (command line)
Unified arguments for all modes. Use `-d` for data type:

- `-i` — Input: CSV file (mode 3), directory of CSVs (modes 1 and 2), or MAIN directory of athlete folders (mode 4)
- `-c` — Config TOML (required for mode 3 MediaPipe)
- `-o` — Output directory (optional)
- `-d` — Data type: 1 = Time of Flight, 2 = Jump Height, 3 = MediaPipe, 4 = Team Batch, 5 = Video + vertical reference (`-i` is the video folder, optional `-c` calibration TOML)
- `--batch` — Shortcut for `-d 4` (team batch over subfolders of `-i`)
- `--gui` — Force GUI mode

Example (MediaPipe): `python vaila_and_jump.py -i file.csv -c config.toml -o out/ -d 3`  
Example (batch CSV dir): `-i <dir> -o <out> -d 1` or `-d 2`  
Example (team batch): `python vaila_and_jump.py -i <main_dir> --batch`  
Example (video + vertical reference): `python vaila_and_jump.py -d 5 -i /path/to/jumps [-c vaila_cmj_calibration.toml] [-o out]`

Optional CMJ phase settings in `vaila_and_jump_config.toml`:

```toml
[jump_phase]
baseline_rectify_start = true
baseline_start_frame = 10
baseline_end_frame = 20
phase_smoothing_window_s = 0.06
baseline_tolerance_m = 0.02
anchor_events_to_com_peak = true
movement_onset_velocity_threshold_m_s = 0.05
movement_onset_displacement_threshold_m = 0.005
movement_onset_noise_multiplier = 3.0
movement_onset_min_duration_s = 0.03
phase_min_duration_s = 0.03
takeoff_agreement_tolerance_s = 0.04
```

Keep `anchor_events_to_com_peak = true` for CMJ data so propulsion and ascent events cannot be placed after maximum CoM height.

## 📁 Input File Formats

### 1. Time-of-flight based format:
```
mass_kg,time_of_flight_s,contact_time_s
75.0,0.45,0.22
80.2,0.42,0.25
```

### 2. Jump-height based format:
```
mass_kg,height_m,contact_time_s
75.0,0.25,0.22
80.2,0.22,0.25
```

### 3. MediaPipe pose estimation format:
CSV file with MediaPipe pose landmark coordinates (frame_index, nose_x, nose_y, etc.)

## 🎯 Output

The script generates:
- **CSV files:** Jump metrics, calibrated data, database entries
- **Visualizations:** PNG plots of all analyses
- **HTML Report:** Comprehensive report with all metrics, plots, and risk classifications
- **Animated GIF:** Jump cycle animation (if imageio is available)

## 📚 Scientific References

- Santiago, P. R. P., et al. (2024). vailá: Versatile Anarcho Integrated Liberation Ánalysis in Multimodal Toolbox. arXiv preprint arXiv:2410.07238
- Mechanisms for Noncontact Anterior Cruciate Ligament Injury (DOI: 10.1016/j.heliyon.2024)
- Samozino, P., et al. (2008). A simple method for measuring force, velocity and power output during squat jump. Journal of Biomechanics, 41(14), 2940-2945.

## ⚠️ Notes

- Ensure all necessary libraries are installed (pandas, numpy, matplotlib, tkinter)
- For accurate results, MediaPipe landmark detection should be of good quality
- Shank length calibration is critical for accurate metric calculations (`scale_method = "shank"`); with a vertical reference the pole replaces it
- FPPA calculations use rigorous vector-based methods for clinical validity
- FPPA sign is anatomical, not geometric: the knee's offset from the HIP→ANKLE line is
  projected onto the *medial* direction of that limb (hip → contralateral hip), so
  **positive = valgus** and **negative = varus** on *both* sides. A cross-product sign
  cannot be used directly, because it mirrors between limbs
- Robust CMJ phase detection anchors propulsion and takeoff before the maximum CoM height
- `takeoff_frame` / `landing_frame` are the frames where the CoM crosses its **standing
  baseline**, not foot-off and foot-contact. Use `takeoff_frame_foot_contact`,
  `landing_frame_foot_contact` and `flight_time_foot_contact_s` for flight events
- Jump height: `height_com_takeoff_ref_m` (peak CoM minus CoM at foot-off) is the
  comparable jump height and is what the QC recommends. `height_cg_method_m` /
  `height_com_above_standing_m` measure the peak above *standing* height and are larger
- **Free-fall calibration check:** gravity is recovered by fitting a parabola to the CoM
  during flight. A measured *g* outside 85–115% of 9.81 m/s² proves the frame rate or the
  pixel-to-metre scale is wrong; the report gives both implied corrections. The most
  common cause is entering the playback fps for a slow-motion clip (e.g. 120 instead
  of the 240 fps capture rate)
- The CoM is low-pass filtered at 12 Hz (zero-lag Butterworth) before differentiation, and
  the modelled ground reaction force is forced to zero during flight, where it is
  physically zero
- Potential energy at the apex and kinetic energy at take-off are the **same** energy
  (v is derived from h), so `total_energy_J` is m·g·h and never their sum

## 📄 License

This script is licensed under the GNU General Public License v3.0.

---

📅 **Last Updated:** 02 December 2026
🔗 Part of *vailá* - Multimodal Toolbox  
🌐 [GitHub Repository](https://github.com/vaila-multimodaltoolbox/vaila)
