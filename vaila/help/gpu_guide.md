# Dynamic Hardware Optimization & GPU Diagnostic Guide

Version: 0.4.19  
Updated: 15 December 2026

*vailá* is designed to adapt intelligently to the hardware it runs on. Whether you are using a high-end workstation with an RTX 4090 or a sleek laptop with limited graphic memory, the toolbox automatically configures itself for the best possible performance.

---

## GPU support matrix

Which GPU runs what, and how far each one has been validated. Only the RTX 4090 row is measured; every other value is a prediction and is labelled as such.

| GPU | VRAM | Status | SAM 3 video / 3D (CUDA) | YOLO / MediaPipe |
| :--- | :--- | :--- | :--- | :--- |
| RTX 4090 | 24 GiB | **Measured** (2026-12-12, 400-frame 1080p clip, about 4 people) | chunk 217 frames, peak 10.76 GiB, about 0.36 s/frame | CUDA + TensorRT |
| RTX 3090 | 24 GiB | Supported, **not yet measured** | predicted like the 4090 (chunk about 217, peak about 10.9 GiB); expected to be slower | CUDA + TensorRT |
| RTX 5090 | 32 GiB | Supported, **not yet measured** | predicted chunk about 340 frames, peak about 14.4 GiB; needs driver 580+ and the `cuda` group (CUDA 13.0, sm_120) | CUDA + TensorRT |
| RTX 5050 laptop | 8 GiB | **To be validated** | predicted chunks of about 20 frames (floor 16), peak about 5.4 GiB with ~7 GiB free; slower, and close to the limit if the desktop uses more VRAM | CUDA + TensorRT (profile HIGH) |
| Apple Silicon (M1 to M6), macOS 14 or newer | unified (16 GiB and up) | Supported without CUDA; the installer stops on macOS 13 and earlier, and on Intel Macs | **does not run** (SAM 3, Sapiens2 and SAM 3D Body need CUDA, even with 128 GiB) | YOLO on Metal/MPS (batch defaults by unified memory, estimates not measured yet); MediaPipe on CPU. Measured: not yet on any Mac |
| AMD / Intel GPU | any | CPU only | **does not run** | CPU (AMD ROCm only if you install the ROCm PyTorch yourself; *vailá* does not ship a ROCm group) |

Notes:

- **Predicted values** come from the SAM 3 VRAM estimator (per frame about 5.8 MiB of images + about 24 MiB of tracker state; fixed part about 4.8 GiB). They are replaced by what the machine proves: the first line of a SAM 3 run shows `[SAM3 GPU]` and `path=...`, and `[SAM3 profile] learned:` appears after runs. The per-machine profile lives in `~/.vaila/gpu_profile.json` (see [gpu_profile.md](gpu_profile.md)).
- **RTX 50xx (sm_120)** needs the CUDA 13.0 wheels: driver 580+ and `uv sync --no-group cpu --group cuda`. With an older driver use `--group cuda129`, where torchvision has no sm_120 kernels and YOLO NMS fails.
- **TensorRT engines are NVIDIA only.** The first export takes a few minutes (2 to 10, depending on the hardware) and is cached. `HardwareManager` picks a TensorRT profile by VRAM: ULTRA > 20 GiB (workspace 8 GiB, FP16), HIGH 7-20 GiB (2 GiB, FP16), LITE < 7 GiB or CPU (512 MiB, FP32); see [How Hardware Profiles Work](#how-hardware-profiles-work).
- **Sapiens2 1B** is documented for 24 GiB. Smaller checkpoints (`--model 0.4b` / `0.8b`) exist for less VRAM and have not been measured on 8 GiB.
- **Laptops with hybrid graphics:** make sure the NVIDIA GPU is the one PyTorch sees (`nvidia-smi`, **GPU Test** button).

---

## 🔍 GPU & AI Stack Diagnostics (GPU Test)

vailá includes a built-in diagnostic test suite to verify whether PyTorch, CUDA, and model pipelines are operational.

### How to Run

1. **GUI**: Click the **GPU Test** button in the footer of `vaila.py` (next to **Help** and **Check for Updates**).
2. **CLI**: Run in terminal:
   ```bash
   uv run --no-sync python vaila/gputest.py
   ```
3. **GUI Mode from Terminal**:
   ```bash
   uv run --no-sync python vaila/gputest.py --gui
   ```

**Machine profile.** Every GPU Test run (button or CLI) also stores this machine's hardware (GPU, VRAM, driver, torch) in `~/.vaila/gpu_profile.json`, the same file the installers write and the SAM 3 runs learn from (see [gpu_profile](gpu_profile.md)). It only reads `nvidia-smi`, never touches what SAM 3 already learned, and prints `Machine profile saved: <path>`. To skip it, use `--no-save-profile` or `VAILA_GPU_PROFILE=off`.

### Tested Scripts & AI Models

The diagnostic suite validates the entire AI and GPU stack across 5 target areas:

1. **PyTorch & CUDA Core**:
   - PyTorch version, CUDA runtime build version.
   - `torch.cuda.is_available()` check.
   - GPU device detection, Compute capability, and VRAM memory.
   - CUDA MatMul tensor allocation smoke test.
   - **torchvision CUDA NMS** smoke test (`torchvision.ops.nms` on GPU) — catches wheels
     built without this GPU's architecture (e.g. cu129 on RTX 50xx / sm_120: matmul OK,
     YOLO NMS fails with "no kernel image is available").
   - `nvidia-smi` presence and driver status.

2. **markerless2d_yolo26.py (2D Pose)**:
   - Ultralytics YOLO module and keypoint schema check.
   - Pose weights discovery (`yolo11n-pose.pt` / `yolo26*-pose.pt` in `vaila/models/`).
   - 1-frame dummy inference smoke test with device routing and latency reporting.

3. **yolov26track.py (Tracking & Markers)**:
   - Object detection and tracking runtime check.
   - Linear assignment solver check (`lap` / `lapx` / `scipy`).
   - FFmpeg availability for fast video transcode and overlay export.
   - 1-frame tracking smoke test.

4. **sam3sapiens2.py (SAM 3 + Sapiens2)**:
   - CUDA hardware availability (hard requirement).
   - SAM 3 package & checkpoint (`sam3.pt`).
   - Sapiens2 package & config (`configs/keypoints308/...`).
   - Sapiens2 1B pose weights (`sapiens2_1b_pose.safetensors`) & DETR detector.

5. **sam3dinov3.py (SAM 3 + DINOv3 3D)**:
   - CUDA hardware availability (hard requirement).
   - SAM 3 package & checkpoint.
   - SAM 3D Body checkout (`ensure_sam3d_importable()`).
   - SAM 3D DINOv3 model checkpoint (`model.ckpt`) & MHR rig (`assets/mhr_model.pt`).
   - PyTorch Lightning & Transformers stack.

---

## 🛠️ Common Fixes & Setup Commands

If the diagnostic report indicates errors or missing dependencies, apply the relevant command below:

### 1. Choose the PyTorch Backend (Linux / Windows CUDA)

PyTorch CUDA wheels are selected by **uv dependency group** (one portable
`pyproject.toml` / `uv.lock`):

| Group | Wheels | When |
| :--- | :--- | :--- |
| `cuda` | cu130 + TensorRT | NVIDIA driver **≥ 580** (includes Blackwell sm_120 / RTX 50xx) |
| `cuda129` | cu129 + TensorRT | Legacy drivers **&lt; 580** (no sm_120 in torchvision → YOLO/NMS fails on RTX 50xx) |
| `cpu` | CPU / macOS Metal | Default / no NVIDIA |

`bin/setup_pyproject.sh` / `.ps1` with `--target=cuda` auto-picks `cuda` or
`cuda129` from the installed driver major version.

```bash
# Linux CUDA Workstation (RTX 4090 / 3090 / Ada / Blackwell) — prefers cu130 when driver ≥ 580
bash bin/setup_pyproject.sh --target=cuda --extras=sam,fifa,sapiens --yes

# Force legacy cu129 (only if driver < 580 and you cannot update)
bash bin/setup_pyproject.sh --target=cuda129 --extras=sam,fifa,sapiens --yes
# or: uv sync --no-group cpu --group cuda129 --extra sam --extra fifa --extra sapiens

# Windows CUDA Workstation
pwsh bin/setup_pyproject.ps1 -Target cuda -Extras gpu,sam,fifa,sapiens -Yes
```

### 2. Sapiens2 Setup
```bash
# Clone Sapiens2 repo and download 1B weights:
bash bin/setup_sapiens2.sh
```

### 3. SAM 3D Body (FIFA) Setup
```bash
# Clone sam_3d_body repo and download DINOv3 weights:
bash bin/setup_fifa_sam3d.sh
```

### 3b. Never use a bare `uv run` on a CUDA machine

`uv run` **auto-syncs the project with the default dependency groups (`dev` + `cpu`)**
before it runs anything. On a CUDA machine that silently does two destructive things:

1.  it replaces the `torch`/`torchvision`/`torchaudio` **CUDA** wheels with the **CPU**
    ones, so `torch.cuda.is_available()` starts returning `False`; and
2.  it uninstalls the `sapiens` editable install, because `uv pip install -e` registers
    it outside `uv.lock` — after which `import sapiens` fails.

The visible symptoms are exactly the two most-reported SAM3+Sapiens2 failures:
`SAM3 stage failed with subprocess exit=2` (SAM 3 refuses to run without CUDA) and
`ImportError: Failed to load PyTorch C extensions` while validating `import sapiens`.

Always use one of:

```bash
uv run --no-sync vaila.py        # per command
export UV_NO_SYNC=1              # per shell
bash bin/run_vaila.sh            # wrapper that already sets it
```

Explicit `uv sync --no-group cpu --group cuda ...` is unaffected, but note that every
`uv sync` still drops the `sapiens` editable install, so re-run
`bash bin/setup_sapiens2.sh` (or `uv pip install -e .local/third_party/sapiens2`) after
any sync. `bin/setup_pyproject.sh` does this automatically.

---

### 4. Gated Hugging Face Weights Authentication

Full per-PC steps (licenses, hub version, lock cleanup): **[docs/huggingface_setup.md](../../docs/huggingface_setup.md)**.

```bash
uv run --no-sync hf auth login
uv run --no-sync hf auth whoami   # must exit 0 (need huggingface-hub >= 1.22)
uv run --no-sync vaila/vaila_sam.py --download-weights
bash bin/setup_fifa_sam3d.sh   # SAM 3D Body → vaila/models/sam-3d-dinov3/
uv run --no-sync vaila/vaila_sapiens.py --download-weights --model 1b
```

---

## How Hardware Profiles Work

The built-in **HardwareManager** scans your system at startup to detect:
1.  **Operating System**: Linux or Windows.
2.  **GPU Model**: Specifically checking for NVIDIA GPUs.
3.  **VRAM (Video Memory)**: The amount of memory available on your graphics card.

Based on this scan, it assigns one of three performance profiles:

| Profile | Hardware | Description | Optimization Settings |
| :--- | :--- | :--- | :--- |
| **ULTRA** | > 20GB VRAM | High-end cards (RTX 5090, RTX 4090, RTX 3090, RTX 6000) | **FP16** Precision, **8GB** Workspace. Maximum speed. |
| **HIGH** | 7GB - 20GB | Mid-range & Laptops (RTX 5050, 4070, 3060) | **FP16** Precision, **2GB** Workspace. Balanced performance. |
| **LITE** | < 7GB or CPU | Entry-level GPUs or CPU-only systems | **FP32** (CPU) or minimal GPU usage. Compatibility mode. |

---

## Auto-Export & Cross-Platform Support

*vailá* uses **TensorRT** (`.engine` files) for extreme acceleration on NVIDIA GPUs. These files are hardware-specific—an engine built for an RTX 4090 will **not** work on an RTX 5050, and an engine built on Linux will **not** work on Windows.

To solve this, *vailá* implements **Auto-Export**:

1.  **Automatic Detection**: When you load a model (e.g., `yolo26x-pose`), the system checks if a `.engine` file exists for **your specific OS and GPU**.
2.  **Automatic Creation**: If the optimized file is missing, *vailá* automatically creates it from the source `.pt` model.
    *   *Example Filename*: `yolo26x-pose_NVIDIA_GeForce_RTX_4090.engine`
3.  **Coexistence**: You can keep the `vaila/models` folder on a shared drive or cloud sync. The system will simply create multiple `.engine` files side-by-side, one for each machine you use.

### First Run Notification ⚠️

**The first time** you run a new model on a new computer (or after updating drivers), the Auto-Export process will run.

*   **What happens**: The terminal will show `⚡ Auto-Exporting [model]...` and `⚙️ Building TensorRT Engine...`.
*   **Duration**: This process can take **2 to 10 minutes** depending on your hardware.
*   **Action**: **Do not close the window.** It is not frozen! It is compiling a high-performance binary for you.
*   **Subsequent Runs**: Loading will be instant (milliseconds).

---

## Windows vs. Linux

The experience is identical on both platforms.

*   **Linux**: Uses the `trtexec` binary provided by the `tensorrt` package.
*   **Windows**: Uses `trtexec.exe` provided by the installed Python package.

If you dual-boot the same machine, *vailá* will detect the OS change and generate separate engines for Windows and Linux automatically.

---

## Troubleshooting

### "GPU Not Detected"
If your report shows `Mode: LITE` or `CUDA Available: False` but you have an NVIDIA GPU:
1.  Run the **GPU Test** button in the `vaila.py` footer or run `uv run --no-sync python vaila/gputest.py`.
2.  Ensure you have the latest **NVIDIA Drivers** installed (`nvidia-smi`).
3.  Ensure the CUDA dependency group is installed (`bash bin/setup_pyproject.sh --target=cuda --extras=sam,fifa,sapiens --yes`).

### "torchvision has no CUDA kernels" / YOLO NMS fails on RTX 50xx
If **GPU Test** reports a torchvision CUDA NMS failure (or Ultralytics NMS raises
`no kernel image is available for execution on the device`) while plain CUDA matmul
still passes:
1.  You are on a **Blackwell** GPU (sm_120) with **cu129** wheels — torchvision cu129
    has no sm_120 kernels.
2.  **Fix:** upgrade the NVIDIA driver to **≥ 580**, then re-sync the `cuda` (cu130) group:
    ```bash
    bash bin/setup_pyproject.sh --target=cuda --extras=sam,fifa,sapiens --yes
    # or: uv sync --no-group cpu --group cuda
    ```
3.  Re-run `uv run --no-sync python vaila/gputest.py` and confirm
    `torchvision CUDA NMS Test: [OK]`.

### "Out of Memory" (OOM)
If you get memory errors during Auto-Export on cards with limited VRAM:
*   The **HIGH** profile limits workspace to 2GB to prevent this, but other apps (browser, background processes) might be using VRAM.
*   **Solution**: Close other heavy applications before the first run of a large model.
