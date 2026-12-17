# sync_multirate

## Module information

| Field | Value |
|-------|--------|
| **Category** | Processing |
| **File** | `vaila/sync_multirate.py` |
| **Button** | Frame C-A → **Sync Multi-Rate** (`C_A_r2_c3`, next to C3D Metadata) |
| **Version** | 0.4.19 |
| **Updated** | 17 December 2026 |
| **Author** | Anna Carolina (USP-RP) & *vailá* team |
| **GUI** | Yes |
| **CLI** | Yes |

---

## What it does

Synchronizes **two arbitrary `.c3d` files** captured at **different sampling rates**, for example a markerless monocular reconstruction (240 Hz) against a Vicon capture (200 Hz). Nothing is hard-coded: labels, rates, units and frame counts are read from the selected files. The sync marker of each file is chosen by **label** (`LTOE`) or by **index** (`15`, 0-based, so it means `p15`).

1. **Read** both files: labels, X/Y/Z, rate (Hz), frames, duration (s), units.
2. **Optional filter:** zero-phase Butterworth low-pass (`scipy.signal.filtfilt`), configurable order and cutoff (default 4th order, 6 Hz). NaN-aware: each valid segment is filtered on its own, and gaps stay empty.
3. **Temporal model** `t_A = offset_s + (1 + drift) · t_B`:
   - from **event pairs** (frame in A, frame in B). 1 pair gives the offset only. With 2 or more pairs, the module also estimates the linear **drift** between the two clocks (least squares) and reports the residual error per event in seconds and in frames.
   - or the **X-Corr suggestion**: `scipy.signal.correlate` on one marker/axis per file. The median (or mean) is removed and both signals are resampled to the highest rate. The integer peak is refined to sub-sample precision with a parabolic fit.
4. **Trim**. Start: start of A, start of B, the intersection, or event 1. End: end of the intersection, or a typed frame of A or of B.
5. **Resample** both files to one common rate (rate of A, rate of B or a custom value) using `cubic` (`CubicSpline`, default) or `linear` interpolation. The same function upsamples and downsamples. Interpolation runs inside each valid segment, so a gap is never bridged and a NaN never spreads. **Both outputs have exactly the same number of frames.**
6. **Export** to the chosen folder (default `synced_<common name>/`, next to file A):

| Output | Content |
|--------|---------|
| `<A>_sync.c3d`, `<B>_sync.c3d` | synced points; labels, units, `ANGLE/FORCE/MOMENT/POWER_UNITS`, `ANGLES/FORCES/...` groups, `MANUFACTURER`, `SUBJECTS`, a new `TRIAL` range and a `VAILA_SYNC` group (offset, drift, original rate) |
| `<A>_sync.csv`, `<B>_sync.csv` | `frame, time_s, <label>_X, <label>_Y, <label>_Z, ...` (missing = empty cell) |
| `sync_report.csv` | original files, `fs_A`, `fs_B`, `fs_output`, `interpolation_method`, `offset_s`, `drift` (and ppm), trim start/end in seconds and in frames of A and of B, final frames, X-corr details, warnings, then the per-event error table |
| `sync_plot.png` | check plot: X and Z of the sync markers (median removed), numbered event lines `1..N`, offset, drift and residuals |

If the folder already holds a `sync_report.csv`, a new `<folder>_YYYYMMDD_HHMMSS` is created: earlier runs are never overwritten.

## Conventions

- **`offset_s > 0`:** frame 0 of B happens `offset_s` seconds **after** frame 0 of A. A negative value means B started first.
- **Frames:** 0-based by default (ezc3d, *vailá*). Choose **1-based (Vicon Nexus)** in the GUI or use `--frame-base 1`.
- **Marker index:** 0-based. A label made of digits wins over the index reading. Combobox entries look like `[15] p15`.
- **Points at (0, 0, 0)** are treated as missing, because several systems write occlusions that way. Use `--keep-zeros` to keep them.
- **Different units** (m vs mm): each output keeps its own units. The plot converts both to mm.
- **Analog channels** (force plates, EMG) are **not** copied to the synced C3D. Their count is written in the report.

## GUI

1. **Files:** `Browse...` for File A and File B. Hz, frames, duration, units and labels appear when the file loads.
2. **Sync events:** a 10-row table (`+ row` adds more) with `Event #`, `Frame File A` and `Frame File B`. Blank rows are ignored. You also set the frame numbering, choose whether to estimate drift, and pick the offset source (**Event pairs** or **X-Corr**).
3. **Auto-Suggest Offset (X-Corr):** pick or type a marker in each file, then set the axis (X/Y/Z), offset removal (median/mean), the Butterworth filter (order, cutoff), an optional maximum lag and whether inverted polarity is allowed. *Also apply this filter to the exported data* is off by default, so the export keeps the raw data.
4. **Trim:** start and end options.
5. **Resampling and output:** *Resample to the same rate* (checked by default), rate A, B or custom, interpolation method, *Export .c3d* and *Export .csv* (both checked), and the output folder.
6. **Preview** opens the check plot (Matplotlib, zoomable). **Sync & Export** writes all files and prints the equivalent CLI command in the terminal.

Clear messages are shown for: an invalid `.c3d`, a missing marker or index, a frame out of range, an event row with only one frame, no event pair while *Event pairs* is selected, no temporal intersection, and a trim end before the trim start.

## CLI

```bash
# Open the GUI
uv run vaila/sync_multirate.py

# Summary of both files (rate, frames, duration, units, labels)
uv run vaila/sync_multirate.py --a markerless.c3d --b vicon.c3d --info

# X-corr suggestion only (marker 15 of A vs LTOE of B, X axis, Butterworth 4th/6 Hz)
uv run vaila/sync_multirate.py --a markerless.c3d --b vicon.c3d \
    --marker-a 15 --marker-b LTOE --axis X --suggest

# Sync with the X-corr offset, resample to the rate of B (cubic)
uv run vaila/sync_multirate.py --a markerless.c3d --b vicon.c3d \
    --marker-a 15 --marker-b LTOE --offset-source xcorr --rate B --output-dir synced_trial

# Sync from event pairs (offset + drift), start at event 1, 100 Hz linear, CSV only
uv run vaila/sync_multirate.py --a A.c3d --b B.c3d --event 812:280 --event 5120:3870 \
    --trim-start event1 --rate 100 --method linear --no-c3d
```

Main options: `--event FA:FB` (repeatable), `--frame-base {0,1}`, `--offset-source {events,xcorr}`, `--no-drift`, `--marker-a/--marker-b`, `--axis`, `--no-filter`, `--order`, `--cutoff`, `--center {median,mean}`, `--max-lag`, `--allow-inverted`, `--filter-export`, `--trim-start {A,B,intersection,event1}`, `--trim-end-frame N --trim-end-ref {A,B}`, `--no-resample`, `--rate {A,B,Hz}`, `--method {cubic,linear}`, `--no-c3d`, `--no-csv`, `--output-dir`.

## Python API

```python
from vaila import sync_multirate as smr

cfg = smr.SyncConfig("A.c3d", "B.c3d", events=[("812", "280")],
                     marker_a="15", marker_b="LTOE", target_rate="B")
plan = smr.build_plan(cfg)          # nothing written yet
files = smr.export_plan(plan)       # c3d/csv/report/png
```

## Validation

- `tests/test_sync_multirate.py`: synthetic files (240 Hz in m vs 100 Hz in mm, known offset 1.858 s and drift 200 ppm). The tests check offset and drift recovery from events, the X-corr offset (within 1 sample), cubic and linear up/downsampling with gaps kept empty, trim options, all error messages, the export round trip and the CLI.
- Pilot (markerless `#15` vs Vicon `LTOE`, X axis, Butterworth 4th order 6 Hz, median removed): integer X-corr peak **446 samples at 240 Hz = 1.858 s** (sub-sample estimate 1.860 s, r = 0.996). This matches the reference delay.
