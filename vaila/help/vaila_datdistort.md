# vaila_datdistort

## Module Information

- **Category:** Tools
- **File:** `vaila/vaila_datdistort.py`
- **Version:** 0.4.19
- **Updated:** 2026-12-23
- **GUI Interface:** Yes

## What it does

Removes lens distortion from pixel coordinates (CSV/DAT with `<name>_x`, `<name>_y` columns, for example from getpixelvideo). The points land on the same pixels as in the video corrected with the same lens.

The video size comes from the TOML, from `--video` or from `--size`; old TOML files without a size need one of the two.

```bash
python vaila/vaila_datdistort.py --input data/ --params_file lens.toml [--size 1920x1080] [--video video.mp4]
```
