"""
===============================================================================
lens_distortion_gui.py
===============================================================================
Author: Paulo R. P. Santiago
Creation Date: 23 December 2026
Update Date: 23 December 2026
Version: 0.4.19

Window for lens_distortion.py: pick a camera preset (preselected from the video
metadata) or click points along lines that are straight in the real world, look at the corrected image and apply the correction
to videos or pixel CSV files.
===============================================================================
"""

from __future__ import annotations

import contextlib
import queue
import threading
import tkinter as tk
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageTk

try:
    from . import lens_distortion as ld
    from .camera_metadata import describe, read_camera_info
except ImportError:
    import lens_distortion as ld  # ty: ignore[unresolved-import]
    from camera_metadata import describe, read_camera_info  # ty: ignore[unresolved-import]

_VIDEO_TYPES = [
    ("Video or image", "*.mp4 *.avi *.mov *.mkv *.webm *.m4v *.png *.jpg *.jpeg *.MP4 *.MOV *.AVI"),
    ("All files", "*.*"),
]
_HELP = (
    "Left click: add points along ONE line that is straight in reality (5+ points). "
    "Works on the original and on the corrected view.\n"
    "Enter or right click: finish the line.  Backspace: undo point.\n"
    "Dashed line: the straight reference.\n"
    "Wheel: zoom.  Middle drag (or Shift+drag): pan.  0: fit view.\n"
    "Auto lines: green = used, grey = ignored; Ctrl+click one to switch."
)


class LensWindow:
    def __init__(self, window: tk.Tk | tk.Toplevel, video: Path | None = None) -> None:
        self.window = window
        window.title("vailá - Lens distortion")
        window.geometry(
            f"{min(1500, window.winfo_screenwidth() - 40)}x"
            f"{min(880, window.winfo_screenheight() - 90)}"
        )
        self.video: Path | None = None
        self.image: np.ndarray | None = None
        self.lens: ld.Lens | None = None
        self.lines: list[np.ndarray] = []
        self.current: list[tuple[float, float]] = []
        self.candidates: list[np.ndarray] = []
        self.chosen: list[bool] = []
        self.zoom, self.offset = 1.0, np.zeros(2)
        self._pan: tuple[int, int] | None = None
        self._pointer: tuple[int, int] | None = None  # for the rubber-band segment
        self._photo: ImageTk.PhotoImage | None = None
        self._corrected: tuple[ld.Lens, np.ndarray] | None = None
        self._tasks: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._busy = False
        self._cancel = threading.Event()
        window.protocol("WM_DELETE_WINDOW", self.close)
        self.show_corrected = tk.BooleanVar(window, False)
        self.first = tk.DoubleVar(window, 0.0)  # k1, or zoom for a fisheye preset
        self.second = tk.DoubleVar(window, 0.0)  # k2, or focal scale
        self.preset = tk.StringVar(window, "")
        self.status = tk.StringVar(window, "Open a video or image.")
        self._build()
        if video:
            window.after(100, lambda: self.open(Path(video)))

    def close(self) -> None:
        if self._busy and not messagebox.askokcancel(
            "Lens distortion", "A task is running. Stop it and close?", parent=self.window
        ):
            return
        self._cancel.set()  # the video writer stops and removes its partial file
        self.window.destroy()

    # ------------------------------------------------------------- layout

    def _build(self) -> None:
        bar = ttk.Frame(self.window, padding=4)
        bar.pack(fill="x")
        for text, command in (
            ("Open video/image", self.ask_open),
            ("Median background", self.use_median),
            ("Reset", self.reset),
            ("Auto-detect lines", self.auto_detect),
            ("FIT", self.fit),
            ("Load lens", self.load_lens),
            ("Save lens", self.save_lens),
            ("Correct video", self.apply_video),
            ("Correct folder", self.apply_folder),
            ("Correct CSV", self.apply_csv),
        ):
            ttk.Button(bar, text=text, command=command).pack(side="left", padx=2)
        ttk.Checkbutton(
            bar, text="Show corrected", variable=self.show_corrected, command=self.draw
        ).pack(side="left", padx=8)

        row = ttk.Frame(self.window, padding=(4, 0))
        row.pack(fill="x")
        ttk.Label(row, text="Camera preset:").pack(side="left")
        ttk.Combobox(
            row, textvariable=self.preset, values=ld.list_presets(), width=32, state="readonly"
        ).pack(side="left", padx=4)
        ttk.Button(row, text="Use preset", command=self.use_preset).pack(side="left")

        ttk.Label(self.window, textvariable=self.status, padding=4, anchor="w").pack(
            side="bottom", fill="x"
        )
        side = ttk.Frame(self.window, padding=6)
        side.pack(side="right", fill="y")
        self.sliders = []
        for var in (self.first, self.second):
            slider = tk.Scale(
                side,
                variable=var,
                resolution=0.001,
                orient="horizontal",
                length=260,
                command=lambda _v: self.manual_lens(),
            )
            slider.pack(fill="x")
            self.sliders.append(slider)
        self.set_sliders(None)
        ttk.Label(side, text="Lines (error before -> after, px)").pack(anchor="w", pady=(8, 0))
        self.listbox = tk.Listbox(side, width=36, height=10, exportselection=False)
        self.listbox.pack(fill="both", expand=True)
        self.listbox.bind("<<ListboxSelect>>", lambda _e: self.draw())
        row = ttk.Frame(side)
        row.pack(fill="x", pady=4)
        ttk.Button(row, text="Finish line", command=self.finish_line).pack(side="left")
        ttk.Button(row, text="Undo point", command=self.undo).pack(side="left", padx=4)
        row = ttk.Frame(side)
        row.pack(fill="x")
        ttk.Button(row, text="Delete line", command=self.delete_line).pack(side="left")
        ttk.Button(row, text="Clear", command=self.clear_lines).pack(side="left", padx=4)
        row = ttk.Frame(side)
        row.pack(fill="x", pady=4)
        ttk.Button(row, text="Load lines", command=self.load_lines).pack(side="left")
        ttk.Button(row, text="Save lines", command=self.save_lines).pack(side="left", padx=4)
        ttk.Label(side, text=_HELP, wraplength=280, justify="left").pack(anchor="w", pady=8)

        self.canvas = tk.Canvas(self.window, bg="#202020", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _e: self.fit_view())
        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<Control-Button-1>", self.toggle_candidate)
        self.canvas.bind("<Motion>", self.on_motion)
        self.canvas.bind("<Leave>", self.on_leave)
        self.canvas.bind("<Button-3>", lambda _e: self.finish_line())
        self.canvas.bind("<ButtonPress-2>", self.start_pan)
        self.canvas.bind("<B2-Motion>", self.do_pan)
        self.canvas.bind("<Shift-ButtonPress-1>", self.start_pan)
        self.canvas.bind("<Shift-B1-Motion>", self.do_pan)
        self.canvas.bind("<MouseWheel>", lambda e: self.zoom_at(e, e.delta > 0))
        self.canvas.bind("<Button-4>", lambda e: self.zoom_at(e, True))
        self.canvas.bind("<Button-5>", lambda e: self.zoom_at(e, False))
        self.window.bind("<Return>", lambda _e: self.finish_line())
        self.window.bind("<BackSpace>", lambda _e: self.undo())
        self.window.bind("0", lambda _e: self.fit_view())

    # ---------------------------------------------------------------- view

    def fit_view(self) -> None:
        if self.image is None:
            return
        h, w = self.image.shape[:2]
        cw, ch = max(self.canvas.winfo_width(), 2), max(self.canvas.winfo_height(), 2)
        self.zoom = min(cw / w, ch / h)
        self.offset = np.array([(cw - w * self.zoom) / 2, (ch - h * self.zoom) / 2])
        self.draw()

    def zoom_at(self, event: tk.Event, closer: bool) -> None:
        pointer = np.array([event.x, event.y], float)
        factor = 1.25 if closer else 0.8
        factor = float(np.clip(self.zoom * factor, 0.1, 16)) / self.zoom
        self.offset = pointer - (pointer - self.offset) * factor
        self.zoom *= factor
        self.draw()

    def start_pan(self, event: tk.Event) -> None:
        self._pan = (event.x, event.y)

    def do_pan(self, event: tk.Event) -> None:
        if self._pan:
            self.offset += [event.x - self._pan[0], event.y - self._pan[1]]
            self._pan = (event.x, event.y)
            self.draw()

    def _shown_image(self) -> np.ndarray:
        assert self.image is not None
        if not (self.show_corrected.get() and self.lens):
            return self.image
        if self._corrected is None or self._corrected[0] != self.lens:
            self._corrected = (self.lens, ld.correct_image(self.image, self.lens))
        return self._corrected[1]

    def _to_screen(self, points: np.ndarray) -> list[float]:
        if self.show_corrected.get() and self.lens:
            points = ld.undistort_points(points, self.lens)
        return (np.asarray(points) * self.zoom + self.offset).ravel().tolist()

    def draw(self) -> None:
        if self.image is None:
            return
        image = self._shown_image()
        matrix = np.array(
            [[self.zoom, 0, self.offset[0]], [0, self.zoom, self.offset[1]]], np.float64
        )
        size = (max(self.canvas.winfo_width(), 2), max(self.canvas.winfo_height(), 2))
        view = cv2.warpAffine(image, matrix, size, flags=cv2.INTER_LINEAR)
        self._photo = ImageTk.PhotoImage(
            Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)), master=self.window
        )
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self._photo, anchor="nw")
        for line, used in zip(self.candidates, self.chosen, strict=True):
            self.canvas.create_line(
                *self._to_screen(line), fill="#00ff40" if used else "#909090", width=2
            )
        selected = self.listbox.curselection()
        for index, line in enumerate(self.lines):
            colour = "#ff30ff" if selected and selected[0] == index else "#ffd000"
            self._draw_line(line, colour)
        if self.current:
            self._draw_line(np.array(self.current), "#00e0ff")
        self._draw_rubber_band()

    def _draw_line(self, points: np.ndarray, colour: str) -> None:
        screen = self._to_screen(points)
        xy = list(zip(screen[::2], screen[1::2], strict=True))
        if len(xy) > 2:  # straight reference: the gap to it is the bend
            self.canvas.create_line(*xy[0], *xy[-1], fill="#ffffff", dash=(4, 4))
        if len(xy) > 1:
            self.canvas.create_line(*screen, fill=colour, width=2)
        for number, (x, y) in enumerate(xy, 1):
            self.canvas.create_oval(
                x - 6, y - 6, x + 6, y + 6, fill=colour, outline="#000000", width=2
            )
            self.canvas.create_text(x + 11, y - 11, text=str(number), fill="#000000")
            self.canvas.create_text(x + 10, y - 12, text=str(number), fill=colour)

    def _draw_rubber_band(self) -> None:
        self.canvas.delete("rubber")
        if self.current and self._pointer:
            x, y = self._to_screen(np.array(self.current[-1:]))
            self.canvas.create_line(
                x, y, *self._pointer, fill="#00e0ff", dash=(2, 3), width=2, tags="rubber"
            )

    # -------------------------------------------------------------- editing

    def on_motion(self, event: tk.Event) -> None:
        self._pointer = (event.x, event.y)
        self._draw_rubber_band()

    def on_leave(self, _event: tk.Event) -> None:
        self._pointer = None
        self._draw_rubber_band()

    def _image_point(self, x: int, y: int) -> np.ndarray:
        """Canvas position to a pixel of the ORIGINAL image, in either view."""
        point = (np.array([x, y]) - self.offset) / self.zoom
        if self.show_corrected.get() and self.lens:
            point = ld.distort_points(point, self.lens)[0]
        return point

    def toggle_candidate(self, event: tk.Event) -> None:
        if not self.candidates:
            return
        pointer = np.array([event.x, event.y], float)
        distance = [
            np.linalg.norm(
                np.reshape(self._to_screen(_densify(line)), (-1, 2)) - pointer, axis=1
            ).min()
            for line in self.candidates
        ]
        nearest = int(np.argmin(distance))
        if distance[nearest] < 8:
            self.chosen[nearest] = not self.chosen[nearest]
            self.draw()

    def on_click(self, event: tk.Event) -> None:
        if self.image is None or int(event.state) & 0x0005:  # Shift = pan, Ctrl = toggle
            return
        point = self._image_point(event.x, event.y)
        h, w = self.image.shape[:2]
        if not (np.isfinite(point).all() and 0 <= point[0] < w and 0 <= point[1] < h):
            self.status.set("That point is outside the recorded image.")
            return
        self.current.append((float(point[0]), float(point[1])))
        self.status.set(
            f"Line {len(self.lines) + 1}: {len(self.current)} point(s). "
            "Enter or right click to finish it."
        )
        self.draw()

    def finish_line(self) -> None:
        if len(self.current) < 3:
            self.status.set("A line needs at least 3 points (5 or more is better).")
            return
        self.lines.append(np.array(self.current))
        self.current = []
        self.refresh_list()
        self.status.set(f"{len(self.lines)} line(s). Click another one, or press FIT.")

    def undo(self) -> None:
        if self.current:
            self.current.pop()
            self.draw()

    def delete_line(self) -> None:
        selected = self.listbox.curselection()
        if selected:
            del self.lines[selected[0]]
            self.refresh_list()

    def clear_lines(self) -> None:
        self.lines, self.current, self.candidates, self.chosen = [], [], [], []
        self.refresh_list()

    def refresh_list(self) -> None:
        self.listbox.delete(0, "end")
        zero = ld.nominal_lens(self.size) if self.image is not None else None
        for index, line in enumerate(self.lines):
            text = f"{index + 1:2d}: {len(line)} pts"
            if zero and self.lens:
                text += f"   {ld.line_rms(line, zero):.2f} -> {ld.line_rms(line, self.lens):.2f}"
            self.listbox.insert("end", text)
        self.draw()

    # ----------------------------------------------------------------- lens

    @property
    def size(self) -> tuple[int, int]:
        assert self.image is not None
        return self.image.shape[1], self.image.shape[0]

    def set_sliders(self, lens: ld.Lens | None) -> None:
        """k1/k2 for a fitted lens; output zoom and focal scale for a fisheye preset."""
        if lens is not None and lens.model == "fisheye":
            base = ld.preset_lens(lens.preset, lens.size) if lens.preset and lens.size else lens
            rows = (("zoom", 0.5, 1.6, lens.zoom), ("focal scale", 0.8, 1.25, lens.fx / base.fx))
        else:
            k1, k2 = (lens.k1, lens.k2) if lens else (0.0, 0.0)
            rows = (("k1", -0.5, 0.3, k1), ("k2", -0.2, 0.3, k2))
        for slider, var, (label, low, high, value) in zip(
            self.sliders, (self.first, self.second), rows, strict=True
        ):
            slider.configure(label=label, from_=low, to=high)
            var.set(round(value, 3))

    def set_lens(self, lens: ld.Lens) -> None:
        self.lens = lens
        if lens.preset:
            self.preset.set(lens.preset)
        self.set_sliders(lens)
        self.refresh_list()

    def use_preset(self) -> None:
        if self.image is None or not self.preset.get():
            self.status.set("Open a video and choose a preset.")
            return
        try:
            lens = ld.preset_lens(self.preset.get(), self.size)
        except ValueError as error:
            self.status.set(str(error))
            return
        self.show_corrected.set(True)
        self.set_lens(lens)
        self.status.set(f"Preset {lens.preset}: check that straight lines look straight.")

    def manual_lens(self) -> None:
        if self.image is None:
            return
        a, b = self.first.get(), self.second.get()
        base = self.lens or ld.nominal_lens(self.size)
        if base.model == "fisheye":
            raw = ld.preset_lens(base.preset, self.size) if base.preset else base
            if (round(base.zoom, 3), round(base.fx / raw.fx, 3)) == (round(a, 3), round(b, 3)):
                return
            lens = replace(base, zoom=a, fx=raw.fx * b, fy=raw.fy * b)
        else:
            if (round(base.k1, 3), round(base.k2, 3)) == (round(a, 3), round(b, 3)):
                return  # the slider only echoed a fitted value
            lens = replace(base, k1=a, k2=b, k3=0.0)
            if not ld.is_invertible(lens):
                self.status.set("This k1/k2 folds the image corners; raise k2.")
                return
        self.lens = lens
        self.show_corrected.set(True)
        self.refresh_list()

    def fit(self) -> None:
        if self.image is None:
            return
        if len(self.current) >= 3:
            self.finish_line()
        lines = self.lines + [c for c, use in zip(self.candidates, self.chosen, strict=True) if use]
        if not lines:
            self.status.set("Click at least one line, or use Auto-detect lines.")
            return
        size = self.size
        automatic = any(self.chosen)
        preset = self._preset_base()

        def work() -> ld.FitResult:
            result = ld.fit_lines(lines, size, preset=preset)
            if automatic:
                result.warnings.append(ld.AUTO_WARNING)
            return result

        self.run("Fitting...", work, self.fitted)

    def _preset_base(self) -> ld.Lens | None:
        """The unmodified preset in use, or None for a plumb-line lens."""
        if not (self.lens and self.lens.preset):
            return None
        return replace(ld.preset_lens(self.lens.preset, self.size), zoom=self.lens.zoom)

    def fitted(self, result: ld.FitResult) -> None:
        self.set_lens(result.lens)
        self.status.set(
            f"{result.model}  straightness "
            f"{result.rms_before:.2f} -> {result.rms_after:.2f} px  " + "  ".join(result.warnings)
        )
        print(result.summary())
        self.show_corrected.set(True)
        self.draw()

    def load_lens(self) -> None:
        path = filedialog.askopenfilename(parent=self.window, filetypes=[("Lens TOML", "*.toml")])
        if not path:
            return
        try:
            lens = ld.load_lens(path)
            if self.image is not None:
                lens = ld.lens_for_size(lens, self.size)
        except (ValueError, OSError) as error:
            messagebox.showerror("Lens", str(error), parent=self.window)
            return
        self.set_lens(lens)

    def save_lens(self) -> None:
        if not self.lens:
            self.status.set("Fit or load a lens first.")
            return
        path = filedialog.asksaveasfilename(
            parent=self.window,
            defaultextension=".toml",
            initialdir=self.video.parent if self.video else None,
            initialfile=f"{self.video.stem}_lens.toml" if self.video else "lens.toml",
            filetypes=[("Lens TOML", "*.toml")],
        )
        if path:
            out = ld.save_lens(path, self.lens, note="saved from the lens distortion window")
            if self.lines:
                ld.save_lines(out.with_name(f"{out.stem}_lines.json"), self.lines, self.size)
            self.status.set(f"Saved {out}")

    def save_lines(self) -> None:
        if self.image is None or not self.lines:
            return
        path = filedialog.asksaveasfilename(
            parent=self.window, defaultextension=".json", filetypes=[("Lines", "*.json")]
        )
        if path:
            ld.save_lines(path, self.lines, self.size)

    def load_lines(self) -> None:
        path = filedialog.askopenfilename(parent=self.window, filetypes=[("Lines", "*.json")])
        if not path or self.image is None:
            return
        lines, size = ld.load_lines(path)
        if size != self.size:
            messagebox.showerror("Lines", f"Lines were clicked on {size}.", parent=self.window)
            return
        self.lines = lines
        self.refresh_list()

    # ---------------------------------------------------------------- input

    def ask_open(self) -> None:
        path = filedialog.askopenfilename(parent=self.window, filetypes=_VIDEO_TYPES)
        if path:
            self.open(Path(path))

    def open(self, path: Path) -> None:
        try:
            image = ld.read_frame(path)
        except ValueError as error:
            messagebox.showerror("Open", str(error), parent=self.window)
            return
        self.video, self.image, self.lens, self._corrected = path, image, None, None
        self.set_sliders(None)
        self.show_corrected.set(False)
        self.clear_lines()
        self.fit_view()
        info = read_camera_info(path)
        found = ld.suggest_preset(info, self.size)
        self.preset.set(found or "")
        hint = f"  preset {found}: press 'Use preset'" if found else "  (choose a preset if known)"
        self.status.set(
            f"{path.name}  {image.shape[1]}x{image.shape[0]}  camera: {describe(info)}{hint}"
        )

    def reset(self) -> None:
        """Back to the state right after the video was opened."""
        if self.video is None:
            return
        if self._busy:
            self.status.set("Wait for the current task.")
            return
        if (self.lines or self.current) and not messagebox.askyesno(
            "Reset", "Discard the clicked lines and the lens?", parent=self.window
        ):
            return
        self.open(self.video)

    def use_median(self) -> None:
        video = self.video
        if video is None or video.suffix.lower() not in ld.VIDEO_EXTENSIONS:
            return

        def done(image: np.ndarray) -> None:
            self.image, self._corrected = image, None
            self.status.set("Median of the video: moving people removed (static camera).")
            self.draw()

        self.run("Building median background...", lambda: ld.median_frame(video), done)

    def auto_detect(self) -> None:
        if self.image is None:
            return
        image, size = self.image, self.size
        preset = self._preset_base()

        def work() -> tuple[list[np.ndarray], list[bool]]:
            found = ld.detect_lines(image)
            return found, ld.suggest_lines(found, size, preset=preset)

        def done(result: tuple[list[np.ndarray], list[bool]]) -> None:
            self.candidates, self.chosen = result
            self.show_corrected.set(False)
            self.status.set(
                f"{sum(self.chosen)} of {len(self.chosen)} lines suggested (green). It is a "
                "guess: Ctrl+click curved-in-reality lines to turn them off, then FIT."
            )
            self.draw()

        self.run("Looking for lines...", work, done)

    # ---------------------------------------------------------------- apply

    def _need_lens(self) -> ld.Lens | None:
        if not self.lens:
            self.status.set("Fit or load a lens first.")
        return self.lens

    def apply_video(self) -> None:
        lens = self._need_lens()
        if not lens:
            return
        path = filedialog.askopenfilename(
            parent=self.window,
            title="Video to correct",
            initialdir=self.video.parent if self.video else None,
            initialfile=self.video.name if self.video else "",
            filetypes=_VIDEO_TYPES,
        )
        if path:
            self._correct_videos(Path(path), lens)

    def apply_folder(self) -> None:
        lens = self._need_lens()
        if not lens:
            return
        path = filedialog.askdirectory(parent=self.window, title="Folder of videos")
        if path:
            self._correct_videos(Path(path), lens)

    def _correct_videos(self, source: Path, lens: ld.Lens) -> None:
        out_dir = ld.default_output_dir(source, "vaila_lensdistort")

        def work() -> str:
            videos = ld.list_inputs(source, ld.VIDEO_EXTENSIONS)
            if not videos:
                raise ValueError(f"No videos in {source}")

            def report(video: Path, done: int, total: int) -> None:
                if self._cancel.is_set():
                    raise RuntimeError("cancelled")
                if done % 25 == 0:
                    self._tasks.put(("status", f"{video.name}: {done}/{total} frames"))

            failures = ld.correct_videos(videos, out_dir, lambda _video: lens, report)
            if failures:
                raise RuntimeError(
                    f"{len(failures)} of {len(videos)} failed (others are in {out_dir}):\n"
                    + "\n".join(failures)
                )
            return f"{len(videos)} video(s) written to {out_dir}"

        self.run("Correcting video...", work, self.status.set)

    def apply_csv(self) -> None:
        lens = self._need_lens()
        if not lens:
            return
        paths = filedialog.askopenfilenames(
            parent=self.window,
            title="Pixel CSV/DAT files (clicked on the ORIGINAL video)",
            filetypes=[("CSV / DAT", "*.csv *.dat"), ("All files", "*.*")],
        )
        if not paths:
            return
        out_dir = ld.default_output_dir(paths[0], "undistorted")
        chosen: ld.Lens = lens

        def work() -> str:
            count = sum(
                ld.correct_table(p, out_dir / f"{Path(p).stem}_undistorted.csv", chosen)
                for p in paths
            )
            ld.save_lens(out_dir / "lens_used.toml", lens)
            return f"{count} points corrected in {out_dir}"

        self.run("Correcting CSV...", work, self.status.set)

    # ----------------------------------------------------------- background

    def run(self, message: str, work: Callable[[], Any], done: Callable[[Any], None]) -> None:
        if self._busy:
            self.status.set("Wait for the current task.")
            return
        self._busy = True
        self.status.set(message)

        def target() -> None:
            try:
                self._tasks.put(("done", work()))
            except Exception as error:  # noqa: BLE001 - shown to the user
                self._tasks.put(("error", error))

        threading.Thread(target=target, daemon=True).start()
        self._poll(done)

    def _poll(self, done: Callable[[Any], None]) -> None:
        if not self.window.winfo_exists():
            return
        with contextlib.suppress(queue.Empty):
            while True:
                kind, value = self._tasks.get_nowait()
                if kind == "status":
                    self.status.set(value)
                    continue
                self._busy = False
                if kind == "error":
                    self.status.set(f"ERROR: {value}")
                    messagebox.showerror("Lens distortion", str(value), parent=self.window)
                else:
                    done(value)
                return
        self.window.after(100, self._poll, done)


def _densify(line: np.ndarray) -> np.ndarray:
    return np.concatenate([np.linspace(a, b, 20) for a, b in zip(line[:-1], line[1:], strict=True)])


def run_lens_distortion_gui(video: Path | None = None) -> LensWindow:
    """Open the window; blocks only when no Tk application is running yet."""
    parent = getattr(tk, "_default_root", None)
    window = tk.Toplevel(parent) if parent else tk.Tk()
    app = LensWindow(window, video)
    if not parent:
        window.mainloop()
    return app


if __name__ == "__main__":
    run_lens_distortion_gui()
