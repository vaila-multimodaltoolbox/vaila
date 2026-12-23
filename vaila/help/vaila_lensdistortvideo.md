# vaila_lensdistortvideo

## Module Information

- **Category:** Tools
- **File:** `vaila/vaila_lensdistortvideo.py`
- **Version:** 0.4.19
- **Updated:** 2026-12-23
- **GUI Interface:** Yes

## What it does

Removes lens distortion from every video of a folder with one lens TOML (from `lens_distortion.py` or Chessboard Calib). Frame count, frame rate and audio are kept, and the camera of each corrected video is written as `_intrinsics.toml`. A lens made for another resolution is scaled when the aspect ratio is the same, and refused otherwise.

```bash
python vaila/vaila_lensdistortvideo.py --input_dir videos/ --params_file lens.toml [--output_dir out/]
```
