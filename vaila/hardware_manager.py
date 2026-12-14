"""
# vailá - Multimodal Toolbox
# © Paulo Santiago, Guilherme Cesar, Ligia Mochida, Bruno Bedo
# https://github.com/paulopreto/vaila-multimodaltoolbox
#
# HardwareManager.py
# Manages hardware detection (GPU/CPU/RAM) and auto-optimizes models for the current system.
#
# Update Date: 14 December 2026
# Version: 0.4.19
"""

import logging
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

import psutil

# Force Ultralytics to keep cache/weights/runs under vailá `vaila/models/` even if cwd is repo root.
_DEFAULT_MODELS_DIR = Path(__file__).resolve().parent / "models"
os.environ.setdefault("ULTRALYTICS_DIR", str(_DEFAULT_MODELS_DIR / "ultralytics"))

from ultralytics import YOLO  # noqa: E402

try:
    import pynvml  # type: ignore[import-not-found]
except ImportError:
    pynvml: Any = None


class HardwareManager:
    """
    Hardware Manager for vailá Multimodal Toolbox.
    Detects GPU, CPU, and RAM to dynamically optimize models and execution parameters.
    """

    def __init__(self, models_dir="models"):
        self.logger = logging.getLogger("vaila.hardware")
        # Ensure models_dir is absolute or relative to this file if not absolute
        if not os.path.isabs(models_dir):
            self.models_dir = Path(os.path.dirname(__file__)) / models_dir
        else:
            self.models_dir = Path(models_dir)

        # Keep Ultralytics artifacts out of repo root / $PWD.
        try:
            from ultralytics import settings

            ul_root = self.models_dir / "ultralytics"
            ul_root.mkdir(parents=True, exist_ok=True)
            settings.update(
                {
                    "runs_dir": str(ul_root / "runs"),
                    "weights_dir": str(self.models_dir),
                    "datasets_dir": str(ul_root / "datasets"),
                }
            )
        except Exception:
            pass

        self.gpu_info = self._detect_gpu()
        self.sys_info = self._detect_system()
        self.profile = self._get_hardware_profile()
        self.config = self.get_trt_config()

    def _trtexec_workspace_cli_args(self, trtexec_cmd: str) -> list[str]:
        """TensorRT 10+ replaces ``--workspace`` with ``--memPoolSize``; probe ``trtexec --help``."""
        try:
            r = subprocess.run(
                [trtexec_cmd, "--help"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return []
        h = f"{r.stdout or ''}\n{r.stderr or ''}"
        w = int(self.config["workspace"])
        if "memPoolSize" in h:
            return [f"--memPoolSize=workspace:{w}MiB"]
        if "--workspace" in h:
            return [f"--workspace={w}"]
        return []

    def _detect_gpu(self):
        """Detects NVIDIA GPU VRAM and Name using pynvml."""
        if not pynvml:
            return {"name": "CPU", "total_vram_gb": 0, "cuda_capable": False}

        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            name = pynvml.nvmlDeviceGetName(handle)
            # Handle bytes vs string return depending on pynvml version
            if isinstance(name, bytes):
                name = name.decode("utf-8")
            name = name.replace(" ", "_")

            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return {
                "name": name,
                "total_vram_gb": round(info.total / 1024**3, 2),
                "cuda_capable": True,
            }
        except Exception as e:
            self.logger.warning(f"NVIDIA GPU not detected or driver error: {e}")
            return {"name": "CPU", "total_vram_gb": 0, "cuda_capable": False}

    def _detect_system(self):
        """Detects CPU and RAM info."""
        return {
            "cpu": platform.processor(),
            "cores": psutil.cpu_count(logical=False),
            "ram_total_gb": round(psutil.virtual_memory().total / 1024**3, 2),
            "os": f"{platform.system()} {platform.release()}",
        }

    def _get_hardware_profile(self):
        """Categorizes hardware into performance profiles."""
        vram = self.gpu_info["total_vram_gb"]
        if vram > 20:
            return "ULTRA"  # ULTRA: > 20 GiB (RTX 3090 / 4090 / 5090)
        elif 7 <= vram <= 20:
            return "HIGH"  # HIGH: 7-20 GiB (8-16 GiB cards, e.g. RTX 5050 laptop)
        else:
            return "LITE"  # LITE: < 7 GiB, or CPU only

    def get_trt_config(self):
        """Returns TensorRT configuration based on hardware profile."""
        configs = {
            "ULTRA": {
                "workspace": 8192,
                "precision": "fp16",
                "desc": "High Performance (8GB Workspace, FP16)",
            },
            "HIGH": {
                "workspace": 2048,
                "precision": "fp16",
                "desc": "Balanced (2GB Workspace, FP16)",
            },
            "LITE": {
                "workspace": 512,
                "precision": "fp32",
                "desc": "Compatibility (512MB Workspace, FP32)",
            },  # FP16 might be supported but safer default
        }
        return configs.get(self.profile)

    def auto_export(self, model_input, imgsz=640):
        """
        Checks for and automatically exports models to .engine format optimized for the current GPU.

        Args:
            model_input (str): Catalog name (``yolo11n-pose.pt``) or absolute path to a
                custom ``.pt`` / ``.onnx`` / ``.engine`` file.
            imgsz (int): Image size for export (default: 640).

        Returns:
            str: Path to the optimal model to load (.engine if available/created, else .pt).
        """
        import hashlib

        raw = Path(str(model_input)).expanduser()
        if raw.is_file():
            pt_path = raw.resolve()
            # Unique engine stem per absolute path (avoids ``best.pt`` collisions).
            path_hash = hashlib.sha1(str(pt_path).encode()).hexdigest()[:10]
            model_name = f"{pt_path.stem}_{path_hash}"
        else:
            model_name = raw.stem
            pt_path = self.models_dir / f"{model_name}.pt"

        # If no CUDA capability, just return the PT file (CPU execution)
        if not self.gpu_info["cuda_capable"]:
            return str(pt_path)

        # Engine path specific to this GPU to avoid conflicts
        # e.g. yolo11n-pose_NVIDIA_GeForce_RTX_4090.engine
        engine_name = f"{model_name}_{self.gpu_info['name']}.engine"
        engine_path = self.models_dir / engine_name

        if engine_path.exists():
            print(f"OPTIMIZED MODEL: Loading tailored TensorRT engine: {engine_path.name}")
            return str(engine_path)

        # Check if we should auto-export:
        # We need the source .pt file first. If it doesn't exist, we can't convert.
        # Ensure directory exists
        self.models_dir.mkdir(parents=True, exist_ok=True)

        if not pt_path.exists():
            # If the PT file is not found, we might need to download it first via YOLO()
            # The calling script usually handles download, but we can double check.
            # Returning original input lets the caller handle download of .pt
            return str(pt_path)

        # Check for trtexec
        trtexec_cmd = shutil.which("trtexec")
        if not trtexec_cmd:
            print("Warning: trtexec not found. Skipping auto-optimization.")
            return str(pt_path)

        print(
            f"\nAuto-Exporting {model_name} for {self.gpu_info['name']} ({self.profile} Profile)..."
        )
        print(f"   Config: {self.config['desc']}")

        # 1. Export to ONNX
        onnx_path = self.models_dir / f"{model_name}.onnx"
        if not onnx_path.exists():
            print("Step 1/2: Exporting to ONNX...")
            try:
                model = YOLO(str(pt_path))
                model.export(format="onnx", dynamic=True, simplify=True, imgsz=imgsz)
                # Ultralytics exports to same dir as pt usually
            except Exception as e:
                print(f"[FAIL] ONNX export failed: {e}")
                return str(pt_path)

        if not onnx_path.exists():
            # Sometimes export names slightly differently or fails silently
            print("[FAIL] ONNX file not found after export attempt.")
            return str(pt_path)

        # 2. Convert to Engine
        print("Step 2/2: Building TensorRT Engine (this takes a few minutes)...")
        precision_flag = f"--{self.config['precision']}"
        workspace_args = self._trtexec_workspace_cli_args(trtexec_cmd)

        # Explicit shapes are required for dynamic ONNX to avoid 1x3x1x1 default.
        shapes_args = [
            f"--minShapes=images:1x3x{imgsz}x{imgsz}",
            f"--optShapes=images:1x3x{imgsz}x{imgsz}",
            f"--maxShapes=images:1x3x{imgsz}x{imgsz}",
        ]

        cmd = [
            trtexec_cmd,
            f"--onnx={onnx_path}",
            f"--saveEngine={engine_path}",
            *workspace_args,
            *shapes_args,
            precision_flag,
            "--avgRuns=10",
            "--verbose" if self.profile == "ULTRA" else "--noDataTransfer",  # Less verbose usually
        ]

        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            print(f"SUCCESS! Optimized engine created: {engine_name}")
            return str(engine_path)

        except subprocess.CalledProcessError as e:
            err = e.stderr.decode("utf-8", errors="replace") if e.stderr else ""
            self.logger.info("TensorRT trtexec failed; full stderr:\n%s", err)
            print("[FAIL] TensorRT optimization failed.")
            if err.strip():
                print(err)
            return str(pt_path)

    def print_report(self):
        print("-" * 40)
        print("vailá Hardware Report")
        print("-" * 40)
        print(f"OS  : {self.sys_info['os']}")
        print(f"CPU : {self.sys_info['cpu']} ({self.sys_info['cores']} cores)")
        print(f"RAM : {self.sys_info['ram_total_gb']} GB")
        print(f"GPU : {self.gpu_info['name']} ({self.gpu_info['total_vram_gb']} GB VRAM)")
        print(f"Mode: {self.profile} Profile")
        print("-" * 40)
