# SAM 3 Video Segmentation (vailá)

Use when the user works on **SAM 3 video segmentation**, text-prompt masks, `vaila_sam.py` (non-FIFA mode), or troubleshoots SAM 3 checkpoint/VRAM/BFloat16 issues.

## vailá maintenance rule (version/date)

When you edit `vaila/vaila_sam.py` (or any `*.py` in repo), also update:

- edited script header **Update Date** (today) + **Version** (global, from `vaila.py` header/banner)
- root `README.md` line `Last updated: YYYY-MM-DD`
- help docs: `vaila/help/vaila_sam.md` + `.html`, plus `vaila/help/index.md` + `.html` (“Generated on”)
- installers / `vaila.py` if change impacts install/run UX

Reference checklist: `AGENTS.md` (“Mandatory: Update metadata on any script change”).

---

## Overview

`vaila/vaila_sam.py` performs video segmentation using Meta's **SAM 3** (Segment Anything Model 3). It supports:

- Text-prompt masks (e.g., "person", "ball", "car") — open-vocabulary, any free-text prompt
- Single video or batch directory processing
- GUI mode (Tkinter dialog) and headless CLI
- Automatic VRAM management sized to GPU memory
- Overlay MP4 + per-frame mask PNG outputs

### GUI Help button (v0.0.3+)

`SamVideoDialog` and `SamBatchProgress` both expose a **Help** button that
opens `vaila/help/vaila_sam.html` in the user's default browser (or falls back
to the GitHub raw version). Point users to this when they ask "where is the
documentation?" — no need to quote the `.md` in chat.

### Prompt presets

The text-prompt input in `SamVideoDialog` is an editable `ttk.Combobox`
populated from the module-level tuple:

```python
SAM3_PROMPT_PRESETS = (
    "person", "player", "goalkeeper", "referee",
    "ball", "soccer ball", "basketball", "volleyball",
    "coach", "crowd", "car", "bike", "dog", "cat",
)
```

Because SAM 3 is open-vocabulary, any free-text prompt works; the combobox is
only a convenience. CLI: `-t "goalkeeper"`.

### Platform (read before promising CPU / macOS)

| Environment | SAM 3 *video* in vailá |
|---------------|------------------------|
| Linux / Windows + NVIDIA CUDA | Supported |
| CPU-only Windows / no CUDA | **Not supported** — CLI/GUI exit early with an explanation |
| macOS (MPS / integrated GPU) | **Not supported** for this predictor (CUDA-only stack) |

`--frame-by-frame` reduces **VRAM on CUDA**; it is **not** a CPU fallback. Without CUDA, point users to Markerless 2D / YOLO or a remote CUDA box.

---

## Setup

```bash
# Standard install (CPU PyTorch group — SAM 3 inference still needs CUDA)
uv sync --extra sam

# Workstation (CUDA PyTorch group)
bash bin/setup_pyproject.sh --target=cuda --yes   # or Windows equivalent
uv sync --no-group cpu --group cuda --extra sam
```

### Weights (Hugging Face, gated)

The repo `facebook/sam3` is gated. Accept the license on [huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3), then:

```bash
uv run hf auth login
uv run vaila/vaila_sam.py --download-weights
```

Or manually:

```bash
uv run hf download facebook/sam3 sam3.pt --local-dir vaila/models/sam3
```

---

## Checkpoint Resolution

The resolver tries these locations in order:

1. CLI `-w` / `--checkpoint` argument
2. Environment: `SAM3_CHECKPOINT` or `VAILA_SAM3_CHECKPOINT`
3. `vaila/models/sam3/sam3.pt`
4. `vaila/models/sam3/sam3_weights/sam3.pt` (nested HF layout)
5. `models/sam3/sam3.pt` (repo-root models layout)
6. `models/sam3/sam3_weights/sam3.pt` (repo-root nested HF layout)
7. Legacy: `<repo>/sam3_weights/sam3.pt`
8. Auto-download from Hugging Face Hub

Supported checkpoint: `sam3.pt`. `sam3.1_multiplex.pt` (SAM 3.1) is refused with an explanatory
error since 05 November 2026: the pinned `sam3==0.1.3` (and PyPI 0.1.4) cannot build the multiplex
model, which exists only in the `facebookresearch/sam3` GitHub sources.

**Important:** `vaila/models/sam-3d-dinov3/` contains SAM 3D Body / FIFA weights — these are **not** SAM 3 video. Passing them will raise `ValueError`.

---

## CLI Usage

```bash
# Single video
uv run vaila/vaila_sam.py -i video.mp4 -o output/ -t person

# Batch (directory)
uv run vaila/vaila_sam.py -i videos_dir/ -o output/ -t person

# With VRAM cap
uv run vaila/vaila_sam.py -i video.mp4 -o output/ -t person --max-frames 80

# Frame-by-frame fallback (low VRAM)
uv run vaila/vaila_sam.py -i video.mp4 -o output/ -t person --frame-by-frame

# GUI mode (no args)
uv run vaila/vaila_sam.py

# From main vailá GUI: Frame B → YOLO + FB → SAM 3 video
# On Run, terminal prints: >> vaila/vaila_sam: Equivalent CLI (copy/paste): ...

# Download weights only
uv run vaila/vaila_sam.py --download-weights

# Open help in browser
uv run vaila/vaila_sam.py --open-help
```

Text prompt is open-vocabulary (no fixed class list). `person` is only the default.

### GUI path & CLI mirror (v0.3.72)

- Main vailá: **Frame B → YOLO + FB → SAM 3 video** (not “Video AI tools”)
- Launcher CLI (chooser): `uv run python -u vaila/vaila_sam.py`
- On **Run**, stdout + progress log show full command via `_build_sam_cli_argv` /
  `_print_sam_equivalent_cli` (`>>` prefix)
- Skill for whole chooser: `.claude/skills/yolo-fb-gui-cli/SKILL.md`

### All CLI Flags

| Flag | Short | Default | Description |
|------|-------|---------|-------------|
| `--input` | `-i` | — | Input video file or directory |
| `--output` | `-o` | — | Output base directory |
| `--text` | `-t` | `person` | Text prompt |
| `--frame` | `-f` | `0` | Prompt frame index |
| `--weights`/`--checkpoint` | `-w` | auto | Checkpoint path (file or folder) |
| `--max-frames` | — | auto | VRAM frame cap; `0` = full clip |
| `--no-overlay` | — | — | Skip overlay MP4 |
| `--no-png` | — | — | Skip mask PNGs |
| `--keep-mask-png` / `--keep-masks` | — | — | Keep masks/ and sam_masks_manifest.csv after exports finish (by default they are deleted to save disk space) |
| `--delete-mask-png` | — | — | Delete masks/ and sam_masks_manifest.csv after exports finish (this is now the default behavior) |
| `--keep-masks` | — | — | Alias for --keep-mask-png |
| `--frame-by-frame` | — | — | Per-frame fallback (no temporal tracking) |
| `--chunk-size` | — | N | Chunk length; always wins over the estimator, the machine profile and the OOM hint (v0.4.19) |
| `--chunked` | — | — | Chunks from the start, skip the single pass (v0.4.19) |
| `--no-auto-chunk` | — | — | Do not go to chunks automatically when frames > estimated `safe_frames` (old single pass) (v0.4.19) |
| `--no-gpu-profile` | — | — | Do not read/write `~/.vaila/gpu_profile.json` (same as `VAILA_GPU_PROFILE=off`) (v0.4.19) |
| `--download-weights` | — | — | Download from HF |
| `--open-help` | — | — | Open help in browser |
| `--no-isolate-batch` | — | — | Disable subprocess-per-video isolation in batch mode (legacy in-process loop). Default isolation is ON when batch has >1 video; do not disable unless debugging. |
| `--video-output-dir` | — | — | **Internal** (hidden from `--help`): used by parent batch loop to instruct a child process to write outputs directly to this dir instead of creating its own `processed_sam_TS/` wrapper. Do not set manually. |

---

## VRAM Management

SAM 3 loads **all session frames** onto the GPU. Long clips exceed VRAM easily.

| Strategy | How |
|----------|-----|
| Auto (default) | Frame cap computed from **currently free** GPU VRAM (logged as `[SAM3 VRAM]`) |
| Environment | `SAM3_MAX_FRAMES=80` |
| CLI | `--max-frames 80` |
| Full clip | `--max-frames 0` (large VRAM only) |
| Per-frame fallback | `--frame-by-frame` (loses temporal tracking) |

vailá auto-sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before the first `import torch` to reduce fragmentation OOMs.

### VRAM plan and machine profile (v0.4.19, 2026-12-12)

- **Estimator, measured on an RTX 4090 only** (400 frames 1080p, chunks 32/64/96/128, peaks 5.72/6.76/7.60/8.44 GiB): about **29 MiB per frame** at the worst peak (`SAM3_IMAGE_MIB` 5.81 + `SAM3_TRACKED_MIB` 24), about **4.8 GiB fixed** (model 3.35 GiB), about **0.35 s/frame**, nearly independent of the chunk size. A larger chunk or a single pass removes chunk seams but is not faster. The old 70 MiB tracker estimate was 2.9x too high. Other VRAM sizes (3090, 5090, 8/12/16/32 GiB) are extrapolations until the machine learns; claim no speed gains that were not measured.
- **Chunks from the start:** frames > `safe_frames` (and no `--max-frames`) goes straight to chunks and prints `[SAM3] path=chunked(auto) frames=N chunk=C` (`_sam3_plan_video_path`). The `[SAM3 GPU] ...` line ends with `profile=learned|class-default`.
- **Machine profile:** `vaila/gpu_profile.py`, file `~/.vaila/gpu_profile.json` (`$VAILA_GPU_PROFILE`; `off` disables). Key = GPU + sm + VRAM + torch major.minor, no host/user. `SAM3_CALIBRATION` (default on) writes `sam3_vram_calibration.json`, which the profile learns from (linear fit, `max_ok_frames`, `oom_frames`); chunk rule (`_sam3_learned_chunk`): no fit and no OOM -> `next_probe` (<= 1.25x the largest proven chunk); with a linear fit -> `min(recommended, 2 x max_ok, hard cap of free VRAM)` (`_sam3_hard_cap_frames`, x0.85, may pass the class ceiling); with a known OOM never above 0.85 x it; floor 16. Single pass when a session as long as the clip was proven and fits the free VRAM now (`_sam3_proven_single_pass`; log `path=single-pass ... proven by profile: max_ok=N`). `--chunk-size`, `--chunked`, `--no-auto-chunk` win. **Measured, one RTX 4090 and one 400-frame 1080p clip (not a guarantee for other videos/GPUs):** run1 class-default chunk 217 -> 10.76 GiB, 145.5 s; run2 same; run3 chunk 264 (next_probe) -> 11.99 GiB, 147.4 s; run4 chunk 400 (fit) -> 15.54 GiB, 153.4 s; run5 single-pass -> 15.54 GiB, 152.6 s; no OOM; fit converged to ~4.2 GiB + 29.3 MiB/frame; time/frame ~0.36-0.38 s throughout, so a bigger chunk or single pass removes ID seams but is not faster. CLI: `python -m vaila.gpu_profile detect [--write] [--json] | show | reset [--yes] | record <json> [--failed]`. Help: `vaila/help/gpu_profile.md`. YOLO/Sapiens2 batches there are class defaults, not measured.
- **`SAM3_OFFLOAD`** (default `0`): measured on the 4090 it saves only ~0.2-0.4 GiB and costs ~4 % speed; leave off.

### Batch loop guarantees

- **Subprocess-per-video isolation (default for batch >1 video)**: each video is spawned in a fresh `python vaila_sam.py --input <single.mp4> --video-output-dir <out>` subprocess. When the subprocess exits (success or OOM crash), the OS releases 100% of GPU memory, so the next video always starts with `alloc=0`. Disable with `--no-isolate-batch` to fall back to the legacy in-process loop.
- Between videos in legacy in-process mode: `del predictor` + `gc.collect()` + `torch.cuda.empty_cache()` (helper `_release_sam3_gpu_memory`).
- On CUDA OOM **while propagating** (inside each subprocess, v0.4.19): **no in-process retry**; the process exits with `SAM3_NEEDS_CHUNKING` (exit 7) and the coordinator runs the chunked path with `chunk_hint = max(16, 0.7 x propagated frames)` (`_sam3_chunk_hint.json`). The earlier `max_frames=64 -> 32` retry and the long-edge cascade (1280 -> 960 -> 640 -> 512) were removed. (Historical, before v0.4.19: `_process_one_video_with_oom_retry` retried with `max_frames=64`, then `32`.)
- On final failure: write `FAILED_sam.txt` inside the per-video output folder (no more silent empty dirs); subprocess exits with code 3 and the parent batch loop logs `subprocess exit=3` and continues with the next video.
- GUI: progress window (`SamBatchProgress`) running the batch on a background thread; supports Cancel.

### Why subprocess-per-video (debug session 42b4a5, Apr 2026)

**Rule (v0.4.19): an OOM in propagation leaves the process, with no in-process retry.** The orphan tensors of a failed `start_session`/`propagate_in_video` cannot be freed by Python (hypothesis H7 below), so any retry in the same process runs on a poisoned GPU; the right response is to exit and let the coordinator chunk from a clean process. Do not reintroduce frame or resolution ladders inside the process.

Multi-video batches kept failing with cascading `CUDA OOM while loading the video into SAM3` after the first OOM, even with the 256→64→32 retry ladder. Runtime instrumentation (`_dbg_log` → `.cursor/debug-42b4a5.log`) tested and rejected:

| Hyp | Status | Evidence |
|-----|--------|----------|
| H1 weights accumulate across videos | REJECTED | run1 (no OOM) showed `alloc=0.009` between videos |
| H2 `outputs_by_frame` retains GPU tensors | REJECTED | same as H1 |
| H3 `predictor = None` ineffective | REJECTED | run1 cleanup proved it works without OOM |
| H5 allocator fragmentation | REJECTED | post-cleanup `alloc ≈ reserved` (no fragmentation) |
| **H4 OOM `Exception e` retains traceback locals** | **CONFIRMED** | `_release_sam3_gpu_memory()` inside `except` was a no-op (alloc unchanged); ~7-8 GiB only freed AFTER `e` died (top of next iteration). Fix: call release at top of each retry loop iteration, not inside `except`. |
| **H7 SAM3 C++-level state leak on failed start_session** | **CONFIRMED (irrecoverable in-process)** | After `e` death + gc.collect + empty_cache, ~13 GiB of orphan tensors still reported as `allocated` by PyTorch but unreachable by Python gc. These persist across videos and `_release_sam3_gpu_memory()` calls. Only killing the Python process releases them. |

**Fix**: subprocess-per-video isolation in the CLI batch loop (`vaila_sam.py`, around `main()`). Each video runs in its own Python process via `subprocess.call([sys.executable, vaila_sam.py, "--input", vid, "--video-output-dir", out, ...])`. The new internal flag `--video-output-dir` makes the child write directly into the supplied dir (no `processed_sam_TS` wrapper). Cost: ~5-7 s startup per video for predictor build — acceptable vs. cascading failures.

If you need to revisit this with full context, see the agent transcript: [SAM3 OOM cascade debug](42b4a5fd-2701-458b-b7ec-e554e2265426).

### Cross-Chunk Tracklet Linking with Overlap (v0.3.54, June 2026)

When the coordinator falls back to `_process_video_chunked`, each chunk runs
its **own** SAM3 session and therefore allocates **chunk-local object IDs**
starting from 1. Without stitching, the merged output would assign random IDs
to the same person across chunks. v0.3.54 fixes this with a 6-step pipeline
implemented entirely in `vaila/vaila_sam.py`:

1. **Sliding window overlap** — `_split_video_into_chunks(..., overlap_frames=2)`
   makes adjacent chunks share **exactly 2 frames** at the boundary. Default
   from `_process_video_chunked` is also `overlap_frames=2`.
2. **Feature caching** — for each chunk we read its `sam_tracks.csv` and
   collect, per local-id, a list of `(global_frame, bbox, centroid)` rows for
   the overlap frames.
3. **Temporary PNG preservation** — to render the overlay video in chunked mode,
   the coordinator needs the PNG masks. If keeping masks is disabled, they are still
   written temporarily (by invoking chunk subprocesses with `--keep-mask-png` to prevent
   premature deletion), merged, and deleted by the coordinator at the end of the run.
4. **Graph-based association** — at every boundary N → N+1, candidate
   chunk-N+1 *local* IDs (with detections in the overlap zone) form one side
   of a bipartite graph; previously-assigned chunk-N *global* IDs form the
   other.
5. **Cost matrix** — per shared frame the score is
   `(1 − IoU) + min(1, dist / max_centroid_dist_px)` averaged across overlap
   frames. Gates: `min_iou ≥ 0.05` **or** `mean_centroid_dist ≤ 180 px`.
6. **Optimal matching** — solved by `_assignment_min_cost(cost_matrix)` which
   uses `scipy.optimize.linear_sum_assignment` (Hungarian) when SciPy is
   available, with a greedy minimum-cost fallback otherwise. Matched local IDs
   inherit the persistent global ID from chunk N; unmatched IDs get a fresh
   `next_gid`. Mappings are stored in `maps[ci]` and applied when assembling
   the final `sam_tracks.csv` and mask filenames.

#### Bug that caused the rewrite

`_build_cross_chunk_id_maps` previously called `_assignment_min_cost`, but
that helper was **never defined in `vaila_sam.py`** — it was assumed to be
importable from `reid_markers.py`. Result: `NameError` at runtime, and the
chunked path silently produced random per-chunk IDs.

**v0.3.54 fix:** defined the helper inline.
**v0.3.68 fix:** all Re-ID helpers consolidated in `vaila/geometric_reid.py`
(Hungarian, IoU, velocity, mask IoU). `vaila_sam.py` imports from there via
`from .geometric_reid import assignment_min_cost, bbox_iou_xywh, ...`.

**VideoWriter subsample (v0.3.69):** `_open_sam3_video_writer()` tries
**MJPG → XVID → mp4v** when writing temp clips (`_sam3_subsample_input.*`,
spatial downscale, chunks, overlay). Stale destination files are removed
before open. Error text includes `w×h`, fps, and codecs tried.

#### Tunable knobs (v0.3.68)

`_build_cross_chunk_id_maps(max_centroid_dist_px=180.0, min_iou=0.05, mask_iou_weight=0.25)`.

- **`--overlap-frames N`** (CLI, default 2) — shared frames between adjacent
  chunks for cross-chunk linking. Use 4 for fast camera motion.
- **`mask_iou_weight`** — when mask PNGs exist, per-object binary mask IoU
  is a cost term (`mask_iou_u8` from `geometric_reid.py`); reduces swap on
  partial occlusions.

`_stabilize_sam_track_ids` now uses `GeometricFrameLinker` from
`vaila/geometric_reid.py` (Hungarian + velocity direction), consistent with
the YOLO linker. Parameters: `max_gap=12`, `max_centroid_dist_px=180`,
`min_iou=0.05`, `direction_weight=0.5`. No CLI flags yet for per-frame
stabilize params (only the chunk overlap is tunable via `--overlap-frames`).

#### Tests

`tests/test_vaila_sam.py::test_merge_chunk_outputs` validates the remapping:
with non-overlapping synthetic chunks, chunk-0 local ID 1 → global ID 0 and
chunk-1 local ID 1 → global ID 1, so the merged mask folder contains
`frame_000000_obj_0.png` and `frame_000019_obj_1.png`.

Full session: `docs/sessions/2026-06-14-getpixel-sam3-crosschunk.md`.

### Coordinator pattern + chunked fallback (debug session 2026-04-30)

A second OOM cascade was hit on a single 1080p × 1189-frame clip on a clean RTX 4090 (`~/Videos/CRO_MOR_182145.mp4`, 22 MB):

1. The per-video subprocess OOMed at `max_frames=128` (auto from `safe_frames=128`) around frame 70/127 — KV cache for 128 frames at 1080p exceeds 24 GiB.
2. The in-process retry ladder (`128→64→32→24→16→12→8→4→2→1`) cascaded: each prior OOM left orphan tensors that poisoned the next attempt.
3. After exhausting frame caps, the long-edge ladder `1280→960→640→512` also cascaded.
4. The chunked fallback then kicked in **inside the same poisoned process** — it spawned chunk subprocesses while the parent still held ~20.5 GiB → every chunk OOMed at `start_session` (only ~3 GiB free).
5. Worse: each chunk subprocess re-entered the same OOM ladder and again fell back to chunking → produced `_chunks/out_*/_chunks/out_*/...` 10+ levels deep before disk filled.

**Fix** (`vaila/vaila_sam.py`):

- New module-level `EXIT_NEEDS_CHUNKING = 7`.
- New private CLI flag `--no-chunked-fallback` (recursion guard) on `_process_one_video_with_oom_retry`. When set, exhausting the OOM ladder writes `FAILED_sam.txt` and returns; the CLI single-video handler converts a true OOM exhaustion into `SystemExit(EXIT_NEEDS_CHUNKING)`.
- `use_isolation = not args.no_isolate_batch` (drop the `len(video_files) > 1` requirement). **Single-video CLI now also runs through the coordinator-subprocess pattern.**
- Per-video isolated subprocesses are spawned with `--no-chunked-fallback` so they cannot recurse into chunking.
- The outer coordinator (which only ran `_sam3_guard_cuda_cli` → ~100 MiB CUDA context) catches `EXIT_NEEDS_CHUNKING` and runs `_process_video_chunked` itself, against a near-empty GPU.
- `_process_video_chunked` clamps the chunk size: `chunk_size = max(16, min(48, auto_safe_frames))`. We are here precisely because the in-process ladder failed at the source resolution; 48 frames at 1080p×1280-long-edge fits comfortably.
- Chunk subprocesses are forced to `--max-frames=chunk_size` and `--max-input-long-edge=min(user, 1280)`, so they don't try the optimistic auto value (e.g. auto=128 inside a 48-frame chunk would still try to load 48 frames into one session — fine — but if the chunk is shorter than auto, the subprocess otherwise reports auto=128 and tries the full 128→64→32… ladder per chunk, recreating the cascade).

Verified end-to-end on 1920×1080 / 50 fps / 1189 frames / 22 MB:

```
[per-video subprocess]  CUDA OOM at max_frames=128 → 64 → 32 → … → 1
                        long-edge 1280 → 960 → 640 → 512  (all OOM)
                        OOM EXHAUSTED; exiting with EXIT_NEEDS_CHUNKING
[coordinator]           running chunked divide-and-conquer (clean GPU)
[SAM3-CHUNK]            Divide and conquer: 1189 frames → 25 chunks of ≤48 frames
[chunk subprocess]      48/48 [01:52<00:00, 2.34s/it]   ✓ Done
[chunk subprocess]      48/48 [01:52<00:00, 2.34s/it]   ✓ Done   …repeats…
```

**Operational guidance for users on 1080p+ sources**: pass `--max-frames 48 --max-input-long-edge 1280` upfront to skip the failing OOM ladder and go straight to a single happy session per chunk if you happen to be running tight on free VRAM (e.g. desktop session still attached). On a fully clean GPU (run `sudo gpu-mode --cuda` to drop into multi-user.target), 64 should also fit. If you do hit the cascade, the coordinator fallback now recovers automatically — but it costs the SAM3 model reload (~10 s) per chunk.

If you need to revisit this with full context, see the agent transcripts: [SAM3 OOM cascade debug](42b4a5fd-2701-458b-b7ec-e554e2265426) and the 2026-04-30 follow-up in `~/Videos/CRO_MOR_182145.mp4`.

---

## Output Format

```
output/processed_sam_YYYYMMDD_HHMMSS/
  video_name/
    masks/                          PNG per frame (only kept if --keep-mask-png or checked in GUI)
    <video_stem>_sam_overlay.mp4    coloured mask overlay (unless --no-overlay)
    sam_frames_meta.csv             per-frame metadata (normalised bbox)
    sam_tracks.csv                  long bbox+area+centroid per (frame, obj_id)
    sam_bbox_tracks.csv             hardlink/copy of sam_tracks.csv (discoverable)
    sam_points.csv                  optional vailá pixel-marker CSV
    sam_id_map.csv                  obj_id -> p{N} column slot mapping
    sam_contours.json               polygon vertices per object/frame
    sam_masks_manifest.csv          index of mask PNGs (when written)
    README_sam.txt                  verbose, explains every file
```

Since **v0.3.55** every run writes a **verbose `README_sam.txt`** (schema,
units, role) plus **`sam_bbox_tracks.csv`** as a sibling **hardlink** (or
copy on filesystems that disallow hardlinking) of `sam_tracks.csv`. Same
bytes, different name; helps users spot the bbox file in a long directory
listing without breaking any consumer that already reads `sam_tracks.csv`.

Helpers (single source of truth, reused by both chunked and single-pass
paths):

| Function | Role |
|----------|------|
| `_write_sam_run_readme(output_dir, *, header)` | Append run-specific `header` to the shared `SAM_OUTPUT_FILE_GLOSSARY` and write `README_sam.txt`. |
| `_make_sam_bbox_tracks_alias(output_dir)` | Create `sam_bbox_tracks.csv` next to `sam_tracks.csv` (POSIX `os.link`, falls back to `shutil.copy2`). |
| `SAM_OUTPUT_FILE_GLOSSARY` | Plain-text glossary of every produced file, embedded in the README. |

---

## Key Functions

| Function | Description |
|----------|-------------|
| `run_sam3_on_video()` | Core: run SAM 3 on a single video (CLI batch path) |
| `run_sam_video()` | GUI entry: Tkinter dialog → batch |
| `download_sam3_weights_to_vaila_models()` | Download gated SAM 3 from HF Hub |
| `_resolve_sam3_checkpoint_file()` | Auto-detect checkpoint location |
| `_maybe_subsample_video_for_vram()` | VRAM auto-sizing logic |
| `_composite_masks_bgr()` | Overlay coloured masks on BGR frames |
| `_resolve_bpe_path()` | Find CLIP BPE vocabulary file |
| `_patch_sam3_disable_perpetual_tracker_autocast()` | BFloat16 fix |
| `_patch_sam3_force_fp32_tracker_backbone_features()` | BFloat16 fix |
| `main()` | CLI entry point + `fifa` dispatch |

---

## Troubleshooting

### BFloat16 type mismatch

```
ERROR: Input type (c10::BFloat16) and bias type (float) should be the same
```

vailá monkey-patches SAM 3's tracker to disable autocast and force FP32 on backbone features. If the error persists:
- Ensure you have the latest `vaila_sam.py`
- Try `--frame-by-frame` as a workaround
- Check PyTorch version compatibility with SAM 3

### CUDA OOM

```
torch.cuda.OutOfMemoryError
```

- Reduce frame cap: `--max-frames 64` (or lower)
- Use `--frame-by-frame` for very long clips
- Close other GPU processes
- Check `nvidia-smi` for available VRAM

#### Cascading OOM in batch (multiple videos failing in a row)

If a batch run shows the first OOM-failing video poisoning every subsequent video with the same error, you are hitting the SAM3 C++-level GPU leak documented in *Why subprocess-per-video* above. Confirm subprocess isolation is active:

- Look for `[batch] subprocess-per-video isolation: ENABLED` in the CLI stdout.
- Each video log line should say `(isolated)` next to the video name.
- If isolation is disabled (you passed `--no-isolate-batch` or there is only 1 video in the batch), the legacy in-process loop is used and a CUDA OOM in `predictor.handle_request("start_session")` will leak ~13 GiB of orphan tensors that no in-process `gc.collect()` / `empty_cache()` can free. The next video then OOMs immediately.

**Recovery options**:
1. Re-run the batch without `--no-isolate-batch` so each video is isolated.
2. Lower `--max-frames` (e.g. `32`) so no video OOMs in the first place.
3. If running through the GUI, the GUI batch path already isolates per video by spawning the CLI; the CLI's own batch loop adds a second layer of subprocess isolation when given a directory.

### HF 403 / Gated Repo

```
GatedRepoError: ... not in the authorized list
```

1. Accept the license at https://huggingface.co/facebook/sam3
2. `uv run hf auth login --force` (ensure the correct account)
3. Retry: `uv run vaila/vaila_sam.py --download-weights`
4. Or set `HF_TOKEN=hf_...` environment variable

### Missing BPE File

```
FileNotFoundError: ... bpe_simple_vocab_16e6.txt.gz
```

The SAM 3 PyPI wheel may omit the CLIP BPE vocabulary. vailá falls back to `boxmot`'s copy. Ensure `boxmot` is installed or place the file manually under the `sam3` package's `assets/` directory.

---

## Testing

```bash
# Unit tests (no GPU, no weights)
uv run pytest tests/test_vaila_sam.py -v

# GPU smoke test (needs CUDA + sam3 + test1000.mp4)
export VAILA_TEST_SAM_GPU=1
uv run pytest tests/test_vaila_sam.py -v -k sam3_smoke
```

Place a short MP4 at `tests/SAM/test1000.mp4` for smoke tests (see `tests/SAM/README.md`).

---

## Code Map

| File | Role |
|------|------|
| `vaila/vaila_sam.py` | All SAM 3 video logic + CLI + GUI + FIFA dispatch |
| `vaila/models/sam3/` and `models/sam3/` | Checkpoint directories (sam3.pt) |
| `vaila/models/sam3/merges.txt` | BPE fallback vocabulary |
| `vaila/help/vaila_sam.html` | Browser help page |
| `vaila/help/vaila_sam.md` | Markdown help source |
| `tests/test_vaila_sam.py` | Unit + GPU smoke tests |
| `tests/SAM/README.md` | Test setup instructions |
