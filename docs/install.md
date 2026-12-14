# Install &amp; Run — _vailá_ (Linux, Windows, macOS)

Detailed, platform-by-platform install and troubleshooting guide for _vailá_. This
page goes deeper than the root [`README.md`](../README.md) — for the quick one-liners,
GUI/CLI overview, and full button map, start there. This guide only covers install
mechanics; anything already fully documented in README (uninstall steps, the GPU
support matrix) is linked, not duplicated, so the two pages can't drift apart.

_vailá_'s single, official install method on every platform is
**[uv](https://github.com/astral-sh/uv)** — no separate Python distribution or Conda
needed. The install scripts below install `uv`, pin Python `3.12.16`, pick the right
PyTorch **dependency group** (`cpu` or `cuda`) for your hardware, and run `uv sync`.
There is a single portable `pyproject.toml` / `uv.lock` for every machine and OS —
nothing tracked by git is rewritten per computer.

## Before you start

- **Disk space:** a few GB (Python 3.12 runtime + dependencies; CUDA/Sapiens2 extras add more).
- **Git**: recommended for a clone-first install (lets `git pull` update later); the
  one-line installers work without a prior clone too.
- Windows: PowerShell 5.1 (already on Windows 10/11) is enough to bootstrap — no
  separate `git`/`pwsh`/`node` required upfront.
- macOS: [Homebrew](https://brew.sh) is used for system dependencies.
- Linux: `apt` is used for system dependencies (Debian/Ubuntu family).

## Linux

### One-line install

Same command shape as macOS — only the script name differs. Use `curl` or `wget`:

```bash
# with curl
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/vaila-multimodaltoolbox/vaila/main/install_vaila_linux.sh)"

# with wget
/bin/bash -c "$(wget -qO- https://raw.githubusercontent.com/vaila-multimodaltoolbox/vaila/main/install_vaila_linux.sh)"
```

> Keep the `/bin/bash -c "$(...)"` form instead of `... | bash`: a piped script owns
> stdin, so the installer's questions (location, profile, GPU/SAM 3/Sapiens2) read
> EOF and silently take the defaults.

> Without a local clone, the script downloads *vailá* to a temporary directory
> and installs it as `./vaila` inside the directory you launched it from;
> option `[2]` installs to `~/vaila` instead.

### Clone-first install (recommended)

```bash
git clone https://github.com/vaila-multimodaltoolbox/vaila.git
cd vaila
bash install_vaila_linux.sh
```

### What `install_vaila_linux.sh` does

1. Installs system dependencies via `apt` and self-installs `uv` if missing.
2. Runs `uv self update` so the latest CPython builds (e.g. 3.12.16) are available.
3. Pins Python `3.12.16` (`uv python pin 3.12.16`).
4. Detects an NVIDIA GPU and prompts for optional extras (`sam`, `sapiens`, `fifa`).
5. Picks the PyTorch dependency group: `--no-group cpu --group cuda` for NVIDIA
   CUDA 13.0 (NVIDIA driver 580 or newer) + TensorRT, otherwise the default `cpu` group. No file is copied.
6. Runs `uv sync --frozen ...` against the committed universal `uv.lock`, then
   verifies CUDA wheels and the Sapiens2 editable install if those extras were
   selected.
   Then it detects the GPU and saves the machine profile (`~/.vaila/gpu_profile.json`,
   see [gpu_profile](../vaila/help/gpu_profile.md)); skip with `VAILA_SKIP_GPU_PROFILE=1`.
7. Adds finishing touches: a desktop entry and SSH-transfer setup for the File Manager.

For the auto-detecting alternative (same logic, callable any time you want to
switch backend), see [`bin/setup_pyproject.sh`](../bin/setup_pyproject.sh) in
root `README.md`'s [Installation and Setup](../README.md#installation-and-setup)
section.

To update packages on an NVIDIA workstation without replacing CUDA wheels with
CPU wheels, run `bash bin/setup_pyproject.sh --target=cuda --full --upgrade --yes`.
This upgrades the shared `uv.lock` and syncs the CUDA group plus the AI extras.
The Windows equivalent is `pwsh bin/setup_pyproject.ps1 -Target cuda -Full -Upgrade -Yes`.

### GPU vs CPU-only

NVIDIA CUDA 13.0 (NVIDIA driver 580 or newer) + TensorRT is used automatically when a compatible GPU is
detected (`uv sync --no-group cpu --group cuda`); otherwise the default `cpu`
group is used (`uv sync`). See root README's
[Cross-Platform support note](../README.md#-engine-powered-by-uv) for the full
matrix, including the one hard exception (SAM 3 video needs CUDA, no CPU/MPS path).

### Troubleshooting

- **`Permission denied (publickey)` during Git LFS / clone / update check:** your
  `origin` remote is set to SSH (`git@github.com:...`), which needs a GitHub SSH key
  most machines don't have. Re-clone with HTTPS instead (as shown above), or add an
  SSH key to your GitHub account.
- If `uv sync` fails partway through an extra (`sam`/`sapiens`/`fifa`), re-run the
  install script — it retries `uv sync` idempotently.

## Windows

### One-line install

```powershell
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor 3072; irm https://raw.githubusercontent.com/vaila-multimodaltoolbox/vaila/main/install_vaila_win.ps1 | iex
```

### Clone-first install (recommended)

```powershell
git clone https://github.com/vaila-multimodaltoolbox/vaila.git
cd vaila
powershell -ExecutionPolicy Bypass -File .\install_vaila_win.ps1
```

> **SSH clone on Windows:** if checkout fails on a Git LFS asset with
> `Permission denied (publickey)`, clone with **HTTPS** (as shown above) instead of
> an SSH remote.

### What `install_vaila_win.ps1` does

1. Self-installs `uv` (winget or the official installer) if missing.
2. Runs `uv self update` so the latest CPython builds (e.g. 3.12.16) are available.
3. Pins Python `3.12.16`.
4. Detects an NVIDIA GPU and prompts for optional extras (`sam`, `sapiens`, `fifa`).
5. Picks the PyTorch dependency group: `--no-group cpu --group cuda` for NVIDIA
   CUDA 13.0 (NVIDIA driver 580 or newer) + TensorRT, otherwise the default `cpu` group. No file is copied.
6. Runs `uv sync --frozen ...` against the committed universal `uv.lock`, then detects
   the GPU and saves the machine profile (`~/.vaila/gpu_profile.json`, see
   [gpu_profile](../vaila/help/gpu_profile.md); skip with `$env:VAILA_SKIP_GPU_PROFILE = "1"`;
   this PowerShell step has not been run yet).
7. Adds finishing touches: PowerShell/batch launchers, Desktop and Start Menu
   shortcuts, and a Windows Terminal profile.

### GPU vs CPU-only

NVIDIA CUDA 13.0 (NVIDIA driver 580 or newer) + TensorRT is used automatically when a compatible GPU is
detected; otherwise CPU-only. See root README's Windows section for the
Local/Portable vs profile-install path choice.

### Troubleshooting

- **Script won't run ("running scripts is disabled"):** run
  `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, or use the
  `-ExecutionPolicy Bypass -File` form shown above.
- **`Permission denied (publickey)` when checking for updates:** your git `origin`
  remote is SSH-based; re-clone with HTTPS, or configure a GitHub SSH key.

## macOS

### One-line install

Same command shape as Linux — only the script name differs. Use `curl` or `wget`:

```bash
# with curl (preinstalled on macOS)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/vaila-multimodaltoolbox/vaila/main/install_vaila_mac.sh)"

# with wget (brew install wget first)
/bin/bash -c "$(wget -qO- https://raw.githubusercontent.com/vaila-multimodaltoolbox/vaila/main/install_vaila_mac.sh)"
```

> Keep the `/bin/bash -c "$(...)"` form instead of `... | bash`: a piped script owns
> stdin, so the installer's questions (location, profile, extras) read EOF and
> silently take the defaults.

> Without a local clone, the script downloads *vailá* to a temporary directory
> and installs it as `./vaila` inside the directory you launched it from;
> option `[2]` installs to `~/vaila` instead.

### Clone-first install (recommended)

```bash
git clone https://github.com/vaila-multimodaltoolbox/vaila.git
cd vaila
bash install_vaila_mac.sh
```

### What `install_vaila_mac.sh` does

1. Installs system dependencies via Homebrew and self-installs `uv` if missing.
2. Runs `uv self update` so the latest CPython builds (e.g. 3.12.16) are available.
3. Pins Python `3.12.16`.
4. Prompts for optional extras (`sam`/`sapiens`/`fifa` as applicable to Apple
   hardware).
5. Uses the default `cpu` dependency group — on macOS the PyPI PyTorch wheel **is**
   the Metal/MPS build, so no file is copied or swapped.
6. Runs `uv sync --frozen ...` against the committed universal `uv.lock`, then runs
   the GPU detection that saves the machine profile (`~/.vaila/gpu_profile.json`; no
   CUDA GPU on a Mac, so it records the CPU/MPS defaults; skip with
   `VAILA_SKIP_GPU_PROFILE=1`; this macOS step has not been run yet).
7. Builds a full `.app` bundle (with icon conversion) so _vailá_ can be launched from
   Applications/Launchpad like a native app.

### GPU vs CPU-only

Apple Silicon uses Metal/MPS acceleration automatically via the general PyTorch
stack; Intel Macs fall back to CPU-only. Note the one exception in root README:
[SAM 3 video](../vaila/help/vaila_sam.md) requires NVIDIA CUDA at runtime and has no
MPS/CPU path — it is not usable on macOS.

### Troubleshooting

- **Homebrew missing:** install it from <https://brew.sh> first, then re-run the
  script.
- **"App can't be opened because it is from an unidentified developer":** right-click
  the `.app` in Applications and choose **Open** once to bypass Gatekeeper for an
  unsigned local build.

## Running _vailá_ after install

- **GUI:** `uv run vaila.py`
- **CLI:** see root README's *Running _vailá_ — GUI and CLI* section for per-module
  CLI invocation.

## Updating / uninstalling

Don't duplicate those steps here — see root README's *Staying up to date* note and
*Uninstallation Instructions* section, which stay the single source of truth.

## See also

- [Root README — Installation and Setup](../README.md#installation-and-setup)
- [AGENTS.md](../AGENTS.md) — hybrid CPU/CUDA dependency-group workflow, `uv run` recipes
- [Hugging Face setup](huggingface_setup.md) — gated SAM / SAM 3D / Sapiens2 login
- [Help Index](help.html) / [Help Guide](help.md) — back to the docs hub
