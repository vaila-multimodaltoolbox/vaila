# gpu_profile

## Module Information

- **Category:** Utils
- **File:** `vaila/gpu_profile.py`
- **Version:** 0.4.19
- **Updated:** 14 December 2026
- **Authors:** Paulo Santiago
- **GUI Interface:** No (used by the installers and by [vaila_sam](vaila_sam.md))
- **CLI Interface:** Yes (`python -m vaila.gpu_profile ...`)
- **Email:** paulosantiago@usp.br
- **GitHub:** [vaila-multimodaltoolbox/vaila](https://github.com/vaila-multimodaltoolbox/vaila)
- **License:** AGPL-3.0

## Description

**gpu_profile** keeps a small per-machine profile that *vailá* learns by itself: what the computer is (GPU, VRAM, driver, torch) and what the heavy video-AI tools proved they can do on it. The next run then starts "as far as the machine holds" instead of from a fixed guess. Today only the SAM 3 video stage ([vaila_sam](vaila_sam.md), and therefore SAM3+DINOv3 and SAM3+Sapiens2) learns from it.

### How it works

1. **Detection.** The installers and the **GPU Test** button (`gputest.py`, also from the CLI; skip it with `--no-save-profile`) call `python -m vaila.gpu_profile detect --write`. Detection reads `nvidia-smi` (no CUDA context, so it is safe while another job is using the GPU) and the torch version from the package metadata; torch itself is imported only as a last resort when `nvidia-smi` is missing. With no GPU it prints `no CUDA GPU detected; CPU defaults will be used` and the tools keep their defaults.
2. **Learning.** After each SAM 3 video, *vailá* reads `sam3_vram_calibration.json` (peaks and OOMs per chunk) and updates the entry of this machine: a linear fit `peak = fixed + slope × frames`, the largest chunk that finished without OOM (`max_ok_frames`) and the smallest chunk that ran out of memory (`oom_frames`). A run that died with OOM is recorded as failed.
3. **Recommendation.** `recommend_sam3` returns the limit of the fit, the largest chunk proven (`max_ok_frames`), the smallest chunk that ran out of memory (`oom_frames`) and a cautious `next_probe` (at most 1.25× the largest chunk proven). The SAM 3 planner in [vaila_sam](vaila_sam.md) then chooses:
   - **no linear fit and no known OOM:** `next_probe`, limited by the free VRAM and the clip length, so the profile keeps growing from run to run;
   - **with a linear fit:** `min(recommended, 2 × max_ok, hard cap of the free VRAM)`;
   - **with a known OOM:** never above 0.85 × the smallest OOM chunk; never below 16 frames;
   - **single pass:** when a session as long as the whole clip was already proven (`max_ok ≥ frames`) and it fits in the free VRAM now;
   - `--chunk-size`, `--chunked` and `--no-auto-chunk` always win. The first line of a SAM 3 run shows `profile=learned` or `profile=class-default`.
4. **Nothing learned yet.** The machine falls back to a default per VRAM class (`<=8`, `12`, `16`, `24`, `32`, `48+` GiB).

> **What is measured and what is not.** Only the RTX 4090 was measured (see [vaila_sam](vaila_sam.md#vram-plan-chunks-and-the-machine-profile)). On it, five runs of the same 400-frame 1080p clip went from chunk 217 (class default) to 264, to 400 and to a single pass, with peaks of 10.76, 11.99 and 15.54 GiB and about the same time (145–153 s, no OOM); that is one machine and one video, not a guarantee for others, and the single pass was measured only on that clip. The SAM 3 defaults for 8, 12, 16 and 32 GiB cards (RTX 3090 and 5090 included) are **extrapolations** until the machine learns its own limits. The YOLO and Sapiens2 batch sizes returned by `recommend_batch` are **only defaults per VRAM class, not measured**. Any statement that one card is faster than another is an estimate. Per-card status: [GPU support matrix](gpu_guide.md#gpu-support-matrix).

## Where the file is

| Item | Value |
|---|---|
| Default path | `~/.vaila/gpu_profile.json` (Windows: `%USERPROFILE%\.vaila\gpu_profile.json`) |
| Override | environment variable `VAILA_GPU_PROFILE=/path/to/file.json` |
| Format | JSON, schema `vaila_gpu_profile_v1`: `{"machines": {"<fingerprint>": {"hardware": {...}, "tasks": {"sam3": {...}}, "updated": "<iso>"}}}` |
| Key of a machine | GPU name, sm, rounded VRAM and torch major.minor joined by vertical bars (example below the table) |
| Writes | atomic (temporary file + replace); an unreadable file is moved to `gpu_profile.json.bad` and replaced by an empty profile |

Example key: `<GPU name>|sm_89|24GiB|torch2.13` (no host name, no user name).

One file can hold several machines (for example when the home folder is shared); each machine only reads and changes its own entry.

## Command line

```bash
# On a CUDA machine always use --no-sync (a bare `uv run` would reinstall the CPU wheels)
uv run --no-sync python -m vaila.gpu_profile detect            # print this machine's hardware summary
uv run --no-sync python -m vaila.gpu_profile detect --write    # ... and store it in the profile (what the installers run)
uv run --no-sync python -m vaila.gpu_profile detect --json     # raw JSON on stdout
uv run --no-sync python -m vaila.gpu_profile show              # the stored entry of this machine
uv run --no-sync python -m vaila.gpu_profile reset --yes       # delete only this machine's entry (asks without --yes)
uv run --no-sync python -m vaila.gpu_profile record /path/to/sam3_vram_calibration.json            # learn from one run
uv run --no-sync python -m vaila.gpu_profile record /path/to/sam3_vram_calibration.json --failed   # that run died out of memory
```

Python:

```python
from vaila.gpu_profile import record_detection, recommend_sam3, recommend_batch
record_detection()                        # what the installer does
recommend_sam3(n_frames=426)["chunk_size"]
recommend_batch("yolo")["batch"]          # class default, not measured
```

## How to reset

- Forget what this machine learned: `python -m vaila.gpu_profile reset --yes`.
- Start over completely: delete `~/.vaila/gpu_profile.json` (it is recreated on the next detection or SAM 3 run).

## How to turn it off

| Where | How |
|---|---|
| One SAM 3 run | `--no-gpu-profile` |
| Every run | `export VAILA_GPU_PROFILE=off` (also `0`, `false`, `no`, `none`, `disabled`): reading and writing stop and no file is created |
| At install time | `VAILA_SKIP_GPU_PROFILE=1` (PowerShell: `$env:VAILA_SKIP_GPU_PROFILE = "1"`) before running the installer |

The installer step never fails the installation: if detection does not work it prints `GPU profile skipped; vaila will detect your GPU on first run`.

## Privacy

The profile holds **only hardware and software facts of the machine**: GPU name, compute capability, VRAM, driver, torch/CUDA version, CPU thread count, RAM size, OS and Python version, plus the chunk sizes, peaks and OOMs of the runs. It has no host name, no user name, no video names and no paths, and the module never opens a network connection. The file stays on your disk.

## Installers

`install_vaila_linux.sh`, `install_vaila_mac.sh` and `install_vaila_win.ps1` have a step "Detecting GPU and saving the machine profile" right after the dependencies are synced. **Tested:** the Linux step. **Not tested:** the PowerShell step and the macOS step (no PowerShell and no Mac were available); on macOS the profile will say no CUDA GPU, since SAM 3 needs NVIDIA CUDA.

## Version History

- **v0.4.19 (12 December 2026):** first version: per-machine profile, hardware detection without torch, SAM 3 learning (linear fit, `max_ok_frames`, `oom_frames`, cautious growth), class defaults, CLI `detect | show | reset | record`, installer step.

---

Generated: December 12, 2026
Part of *vailá* - Multimodal Toolbox
[GitHub Repository](https://github.com/vaila-multimodaltoolbox/vaila)
Contact: paulosantiago@usp.br
