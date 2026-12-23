# Camera lens presets

One JSON per GoPro camera and lens mode, used by `vaila/lens_distortion.py`
(`--preset NAME`). Focal lengths and centre offsets are divided by the image
height, so a preset works at 1080p, 2.7K, 4K...

- Values: measured OpenCV fisheye profiles from
  <https://github.com/gyroflow/lens_profiles> (CC0-1.0); each file names its
  source profile.
- `*_superview`: the Wide 4:3 profile plus the in-camera SuperView stretch
  (polynomial from Gyroflow, GPL-3.0-or-later). Checked on real footage only for
  the HERO10 Black.
- HyperSmooth and digital zoom crop the image and change the focal length: check
  with a straight line and use FIT.
- `gopro_nominal_fov.csv`: nominal fields of view, for reference only (not used
  to correct anything).
