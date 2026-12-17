# Sync Multi-Rate Button

The **Sync Multi-Rate** button (Frame C-A, `C_A_r2_c3`, next to **C3D Metadata**) synchronizes two arbitrary `.c3d` files captured at different sampling rates, for example markerless monocular vs. Vicon, and exports them on one common time base.

## Overview

The module (`vaila/sync_multirate.py`) reads labels, rates, frames, durations and units from the two selected files. It estimates the time model `t_A = offset_s + (1 + drift) · t_B` from event pairs (1 pair gives the offset; 2 or more pairs also give the drift) or from a cross-correlation of one marker/axis per file. It then trims both files, resamples them to the same rate (cubic or linear, NaN-safe) and writes:

- `<A>_sync.c3d` / `<B>_sync.c3d` and `<A>_sync.csv` / `<B>_sync.csv`
- `sync_report.csv` (rates, interpolation, offset, drift, trim, frames, per-event errors)
- `sync_plot.png` (check plot)

Nothing is hard-coded: the markers can be any label (`LTOE`) or index (`15`), on any axis.

## Usage

```bash
uv run vaila/sync_multirate.py                          # GUI
uv run vaila/sync_multirate.py --a A.c3d --b B.c3d --marker-a 15 --marker-b LTOE --suggest
uv run vaila/sync_multirate.py --a A.c3d --b B.c3d --event 812:280 --event 5120:3870 --rate B
```

Full help: [`vaila/help/sync_multirate.md`](../../vaila/help/sync_multirate.md).
