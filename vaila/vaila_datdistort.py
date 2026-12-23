"""
===============================================================================
vaila_datdistort.py
===============================================================================
Author: Paulo R. P. Santiago
Creation Date: 20 March 2025
Update Date: 23 December 2026
Version: 0.4.19

Remove lens distortion from pixel coordinates (CSV/DAT with <name>_x, <name>_y
columns, e.g. from getpixelvideo.py). The result matches the video corrected with
the same lens TOML.

    python vaila/vaila_datdistort.py                             # asks for the files
    python vaila/vaila_datdistort.py --input data/ --params_file lens.toml [--size 1920x1080]
===============================================================================
"""

from __future__ import annotations

import argparse
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, simpledialog

try:
    from . import lens_distortion as ld
except ImportError:
    import lens_distortion as ld  # ty: ignore[unresolved-import]


def run_datdistort(argv: list[str] | None = None) -> None:
    """Correct CSV/DAT files (asks for what was not given on the command line)."""
    parser = argparse.ArgumentParser(description="Lens distortion correction for CSV/DAT files.")
    parser.add_argument("--input", type=Path, help="CSV/DAT file or folder")
    parser.add_argument("--params_file", type=Path, help="lens TOML")
    parser.add_argument("--output_dir", type=Path, help="output folder")
    parser.add_argument("--size", type=ld.parse_size, help="video size of the coordinates, WxH")
    parser.add_argument("--video", type=Path, help="video the coordinates came from")
    args, _ = parser.parse_known_args(argv)

    interactive = not (args.input and args.params_file)
    root = None
    if interactive and not getattr(tk, "_default_root", None):
        root = tk.Tk()
        root.withdraw()
    try:
        params = args.params_file or filedialog.askopenfilename(
            title="Select lens parameters (TOML)", filetypes=[("Lens TOML", "*.toml")]
        )
        source = args.input or filedialog.askdirectory(title="Folder with CSV/DAT files")
        if not (params and source):
            print("Nothing selected.")
            return
        size = args.size
        if interactive and not (size or args.video) and ld.load_lens(params).size is None:
            text = simpledialog.askstring(
                "Image size", "Video size of these coordinates (WxH):", initialvalue="1920x1080"
            )
            if not text:
                return
            size = ld.parse_size(text)
    finally:
        if root:
            root.destroy()

    command = ["csv", "-i", str(source), "-p", str(params)]
    if args.output_dir:
        command += ["-o", str(args.output_dir)]
    if size:
        command += ["--size", f"{size[0]}x{size[1]}"]
    if args.video:
        command += ["--video", str(args.video)]
    try:
        ld.main(command)
    except SystemExit as error:  # keep the vailá launcher alive
        print(error)


if __name__ == "__main__":
    run_datdistort()
