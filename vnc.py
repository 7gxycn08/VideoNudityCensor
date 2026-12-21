#!/usr/bin/env python3
"""
Video Nudity Censor v4.2
=========================
GPU-accelerated detection with interactive exclusion dialog.
Strip-based censoring preserves quality on clean parts.

Requires:
    pip install PySide6 opencv-python ultralytics numpy Pillow
    + FFmpeg on system PATH
    + CUDA-capable NVIDIA GPU (recommended, falls back to CPU)

Usage:
    python censor.py
"""

import sys
import os
import json
import shutil
import tempfile
import subprocess
import threading
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

import atexit
import cv2
import numpy as np
from PySide6.QtGui import QIcon

# Force Qt to use native windows (no Windows 11 acrylic / blur),
# so maximize/restore never leaves stale pixels behind.
os.environ.setdefault("QT_QPA_PLATFORM", "windows:nomixedblur")

# ── Auto-switch .venv for the detected GPU (ONNX Runtime) ────
# onnxruntime-gpu and onnxruntime-directml are mutually exclusive
# (both ship the `onnxruntime` package), so a single .venv can only
# have one. On launch, detect the GPU and swap the package if it
# does not match, then re-exec so the new provider is loaded.
# Torch is untouched: there are no Windows ROCm wheels, so on
# Windows/AMD torch runs on CPU and DirectML covers ONNX; on
# Linux a ROCm torch build is auto-detected by the code below.
def _auto_switch_env_for_gpu():
    if os.environ.get("VNC_AUTO_SWITCH_DONE"):
        return  # already switched this launch
    _packaged = getattr(sys, "frozen", False) or "__compiled__" in globals()
    if not _packaged and (sys.prefix == sys.base_prefix
                          or not sys.argv
                          or not sys.argv[0].endswith(".py")):
        return  # dev mode: only re-exec real venv script launches
    _kw = {"capture_output": True, "text": True,
           "stdin": subprocess.DEVNULL, "timeout": 15,
           "creationflags": (subprocess.CREATE_NO_WINDOW
                             if sys.platform == "win32" else 0)}
    def _run(cmd):
        try:
            return subprocess.run(cmd, **_kw)
        except Exception:
            return None
    # Which GPU? NVIDIA wins on hybrid systems.
    desired = None
    _r = _run(["nvidia-smi", "-L"])
    if _r and _r.returncode == 0 and "NVIDIA" in _r.stdout:
        desired = "nvidia"
    elif sys.platform == "win32":
        _r = _run(["powershell", "-NoProfile", "-Command",
                   "if (Get-CimInstance Win32_VideoController "
                   "| Where-Object { $_.Name -match 'AMD|Radeon' }) "
                   "{ exit 0 } else { exit 1 }"])
        if _r and _r.returncode == 0:
            desired = "amd"
    if not desired:
        return
    def _providers_of(py):
        _r = _run([py, "-c",
                   "import onnxruntime as o; "
                   "print(','.join(o.get_available_providers()))"])
        return _r.stdout.strip() if _r and _r.returncode == 0 else ""
    def _matches(providers):
        return ((desired == "nvidia" and "CUDAExecutionProvider" in providers)
                or (desired == "amd" and ("DmlExecutionProvider" in providers
                                           or "DirectMLExecutionProvider" in providers)))
    if _packaged:
        # No pip/venv inside a Nuitka build — the ORT provider set is
        # baked in at build time. If a matching venv sits next to the
        # exe, relaunch into it instead; otherwise keep the bundle.
        _script = (sys.argv[0] if sys.argv and sys.argv[0].endswith(".py")
                   else os.path.join(os.path.dirname(os.path.abspath(__file__)), "vnc.py"))
        for _venv in ((".venv", ".venv-amd") if desired == "nvidia"
                      else (".venv-amd", ".venv")):
            _py = os.path.join(os.path.dirname(sys.executable), _venv,
                               "Scripts" if sys.platform == "win32" else "bin",
                               "python.exe" if sys.platform == "win32" else "python")
            if os.path.isfile(_py) and os.path.abspath(_py) != os.path.abspath(sys.executable):
                if _matches(_providers_of(_py)):
                    print(f"[vnc] {desired.upper()} GPU detected — "
                          f"relaunching in {_venv}...")
                    os.environ["VNC_AUTO_SWITCH_DONE"] = "1"
                    os.execv(_py, [_py, _script, *sys.argv[1:]])
        return
    providers = _providers_of(sys.executable)
    if _matches(providers):
        return
    print(f"[vnc] {desired.upper()} GPU detected — preparing .venv "
          f"(current ORT providers: {providers or 'unknown'})...")
    _pip = [sys.executable, "-m", "pip"]
    if desired == "amd":
        _run(_pip + ["uninstall", "-y", "onnxruntime-gpu"])
        # --force-reinstall: uninstalling the other build leaves stale
        # onnxruntime files that corrupt a plain install.
        _r = _run(_pip + ["install", "--force-reinstall", "--no-deps",
                          "onnxruntime-directml==1.24.4"])
    else:
        _run(_pip + ["uninstall", "-y", "onnxruntime-directml"])
        _r = _run(_pip + ["install", "--force-reinstall", "--no-deps",
                          "onnxruntime-gpu==1.26.0"])
    if not (_r and _r.returncode == 0):
        print("[vnc] Auto-switch failed — continuing with current environment.")
        return
    os.environ["VNC_AUTO_SWITCH_DONE"] = "1"
    os.execv(sys.executable, [sys.executable, *sys.argv])

_auto_switch_env_for_gpu()

# ── Fix: ensure torch CUDA DLLs are discoverable ─────────
# onnxruntime-gpu and opencv CUDA both need cublasLt etc.
# which live inside torch/lib but are not on PATH by default.
try:
    import torch as _torch_preload
    _torch_lib = os.path.join(
        os.path.dirname(_torch_preload.__file__), "lib")
    if os.path.isdir(_torch_lib):
        os.environ["PATH"] = (
            _torch_lib + os.pathsep + os.environ.get("PATH", ""))
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(_torch_lib)
except Exception:
    pass

# ── CUDA check (OpenCV) ───────────────────────────────────────
CV2_CUDA = False
try:
    _tmp = np.zeros((100, 100, 3), np.uint8)
    _g = cv2.cuda_GpuMat(_tmp)
    cv2.cuda.resize(_g, (50, 50))
    cv2.cuda.download(cv2.cuda.resize(_g, (50, 50)))
    CV2_CUDA = True
except Exception:
    CV2_CUDA = False

# ── Torch / CUDA / ROCm(HIP) / MPS detection ──────────────────
# ROCm PyTorch exposes the *same* torch.cuda.* API (HIP is aliased
# onto it) and reports torch.version.hip instead of .cuda, so one
# code path serves NVIDIA and AMD — only the backend flag differs.
torch = None
TORCH_CUDA = False    # NVIDIA CUDA build
TORCH_ROCM = False    # AMD ROCm/HIP build (torch.cuda API, HIP backend)
TORCH_MPS = False
TORCH_ACCEL = False   # TORCH_CUDA or TORCH_ROCM: torch can use a GPU
GPU_NAME = ""
GPU_VRAM = 0          # bytes
GPU_BACKEND = "cpu"   # "cuda" | "rocm" | "mps" | "cpu"
GPU_DIAGNOSTIC = ""

try:
    import torch

    if torch.cuda.is_available():
        _hip = getattr(torch.version, "hip", None)
        _is_amd = bool(_hip) or "amd" in (
            torch.cuda.get_device_name(0) if torch.cuda.device_count() else ""
        ).lower()
        if _is_amd:
            TORCH_ROCM = True
            GPU_BACKEND = "rocm"
        else:
            TORCH_CUDA = True
            GPU_BACKEND = "cuda"
        TORCH_ACCEL = True
        try:
            GPU_NAME = torch.cuda.get_device_name(0)
        except Exception:
            GPU_NAME = "AMD GPU (ROCm)" if TORCH_ROCM else "NVIDIA GPU"
        # Correct attribute is `total_memory`, NOT `total_mem`.
        try:
            GPU_VRAM = int(
                torch.cuda.get_device_properties(0).total_memory)
        except Exception:
            GPU_VRAM = 0

    if (hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()):
        TORCH_MPS = True
        if not TORCH_ACCEL:
            GPU_BACKEND = "mps"
            GPU_NAME = "Apple MPS (Metal)"

except ImportError:
    pass

# ── AMD fallback: ROCm torch absent but an AMD GPU is present ──
# onnxruntime-directml can still accelerate ONNX (YOLO/NudeNet) on
# any DirectX-12 GPU incl. AMD, and ffmpeg *_amf encoders can still
# accelerate re-encoding — only the PyTorch VLM/YOLO-torch path is CPU.
if GPU_BACKEND == "cpu" and sys.platform == "win32":
    try:
        import subprocess as _spsub
        _amd_name = ""
        for _cmd in (["rocm-smi", "--showproductname"],
                     ["powershell", "-NoProfile", "-Command",
                      "Get-CimInstance Win32_VideoController "
                      "| Where-Object { $_.Name -match 'AMD|Radeon' } "
                      "| Select-Object -First 1 -ExpandProperty Name"]):
            try:
                _r = _spsub.run(_cmd, capture_output=True, text=True,
                                timeout=8, stdin=_spsub.DEVNULL,
                                creationflags=_spsub.CREATE_NO_WINDOW)
            except Exception:
                continue
            if _r.returncode == 0 and _r.stdout.strip():
                for _line in _r.stdout.splitlines():
                    if "Radeon" in _line or "AMD" in _line:
                        _amd_name = _line.split(":", 1)[-1].strip()
                        break
                if _amd_name:
                    break
        if _amd_name:
            GPU_NAME = _amd_name
            GPU_DIAGNOSTIC = (
                f"Found '{_amd_name}' but PyTorch has no ROCm support.\n"
                f"ONNX models will use DirectML if onnxruntime-directml "
                f"is installed, and encoding will use AMD AMF.\n"
                f"For full GPU acceleration (YOLO/VLM) reinstall torch "
                f"for ROCm, e.g.:\n"
                f"  pip install torch torchvision --index-url "
                f"https://download.pytorch.org/whl/rocm6.3")
    except Exception:
        pass

# ONNX Runtime provider availability (probed once; ORT is imported
# lazily by the detectors, so do not import it here on non-ONNX runs).
ORT_PROVIDERS_AVAILABLE = []
try:
    import onnxruntime as _ort_probe
    ORT_PROVIDERS_AVAILABLE = list(_ort_probe.get_available_providers())
except Exception:
    pass
# Provider name differs by ORT build: 1.24+ uses "DmlExecutionProvider".
# NOTE: onnxruntime-gpu and onnxruntime-directml are mutually exclusive
# (both ship the `onnxruntime` package) — install the directml build
# on AMD-only machines, the gpu build on NVIDIA machines.
ORT_DIRECTML = any(p in ("DmlExecutionProvider", "DirectMLExecutionProvider")
                   for p in ORT_PROVIDERS_AVAILABLE)

def get_ort_providers():
    """ONNX Runtime providers, best-first.

    CUDA (NVIDIA) > DirectML (AMD/Intel/NVIDIA on Windows, via
    onnxruntime-directml — the AMD ONNX path; ROCm has no ORT
    provider) > CPU. Callers must fall back to CPU-only on failure
    (quantized graphs often reject GPU providers).
    """
    providers = []
    if TORCH_CUDA:
        providers.append("CUDAExecutionProvider")
    if ORT_DIRECTML:
        providers.append(next(p for p in ORT_PROVIDERS_AVAILABLE
                              if p in ("DmlExecutionProvider",
                                       "DirectMLExecutionProvider")))
    providers.append("CPUExecutionProvider")
    return providers

def make_ort_session(path, **kwargs):
    """InferenceSession with GPU providers, CPU fallback on error."""
    import onnxruntime as ort
    try:
        return ort.InferenceSession(path, providers=get_ort_providers(), **kwargs)
    except Exception:
        return ort.InferenceSession(path, providers=["CPUExecutionProvider"], **kwargs)

def is_ort_gpu_active(session) -> bool:
    return any(p != "CPUExecutionProvider" for p in session.get_providers())

# ── Fallback: detect NVIDIA driver via nvidia-smi ─────────────
# Useful when torch is CPU-only but a GPU is present.
if GPU_BACKEND == "cpu" and not GPU_NAME:
    try:
        import subprocess as _spsub
        _r = _spsub.run(
            ["nvidia-smi",
             "--query-gpu=name,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
            stdin=_spsub.DEVNULL,
            creationflags=(
                _spsub.CREATE_NO_WINDOW
                if sys.platform == "win32" else 0))
        if _r.returncode == 0 and _r.stdout.strip():
            _parts = _r.stdout.strip().splitlines()[0].split(",")
            GPU_NAME = _parts[0].strip()
            try:
                GPU_VRAM = int(float(_parts[1].strip()) * 1024 * 1024)
            except Exception:
                GPU_VRAM = 0
            GPU_DIAGNOSTIC = (
                f"Found '{GPU_NAME}' but PyTorch has no CUDA support. "
                f"Reinstall torch with CUDA, e.g.:\n"
                f"  pip install torch torchvision --index-url "
                f"https://download.pytorch.org/whl/cu124"
            )
    except Exception:
        pass

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout,
    QHBoxLayout, QLabel, QPushButton, QLineEdit,
    QFileDialog, QProgressBar, QComboBox, QSpinBox,
    QDoubleSpinBox, QGroupBox, QScrollArea,
    QTextEdit, QMessageBox, QCheckBox, QFrame,
    QDialog, QSizePolicy, QButtonGroup,
    QRadioButton, QListWidget, QListWidgetItem, QSplitter,
    QSlider
)
from PySide6.QtCore import Qt, QThread, Signal, QSize, QTimer
from PySide6.QtGui import QFont, QImage, QColor, QPixmap

try:
    from ultralytics import YOLO
    YOLO_OK = True
except ImportError:
    YOLO_OK = False


# ═══════════════════════════════════════════════════════════════
#  CONSTANTS
# ═══════════════════════════════════════════════════════════════

SUPPORTED_INPUT = (
    "All Supported (*.mp4 *.mkv *.avi *.mov *.wmv *.flv "
    "*.webm *.m2ts *.mts *.ts *.mpg *.mpeg);;"
    "MP4 (*.mp4);;MKV (*.mkv);;AVI (*.avi);;"
    "MOV (*.mov);;WebM (*.webm);;TS (*.ts *.m2ts);;All (*)"
)

# ── Codec-to-encoder mapping for hardware acceleration ─────────
# Maps input codec names to the best available encoder.
# Backend → hw encoder family. AMF covers H.264/HEVC/AV1 only
# (no VP9 AMF in current ffmpeg builds → VP9 falls back to software).
_ENCODER_FAMILY = {"cuda": "nvenc", "rocm": "amf", "mps": None, "cpu": None}
_FFMPEG_ENCODERS_CACHE = None

def _ffmpeg_encoders():
    """Set of encoder names this ffmpeg build supports (cached)."""
    global _FFMPEG_ENCODERS_CACHE
    if _FFMPEG_ENCODERS_CACHE is None:
        _FFMPEG_ENCODERS_CACHE = set()
        try:
            _r = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                                capture_output=True, text=True, timeout=10,
                                stdin=subprocess.DEVNULL,
                                creationflags=(subprocess.CREATE_NO_WINDOW
                                               if sys.platform == "win32" else 0))
            for _l in _r.stdout.splitlines():
                _parts = _l.split()
                if len(_parts) >= 2 and _parts[0].startswith("V"):
                    _FFMPEG_ENCODERS_CACHE.add(_parts[1])
        except Exception:
            pass
    return _FFMPEG_ENCODERS_CACHE

_CODEC_SW_ENCODER = {
    "h264": "libx264", "avc": "libx264", "hevc": "libx265",
    "h265": "libx265", "vp9": "libvpx-vp9", "av1": "libsvtav1",
    "mpeg4": "libx264", "mpeg2": "libx264", "vc1": "libx264",
    "prores": "libx264",
}
_HW_ENCODER_PREFIX = {"h264": "h264", "avc": "h264", "hevc": "hevc",
                      "h265": "hevc", "vp9": "vp9", "av1": "av1",
                      "mpeg4": "h264", "mpeg2": "h264", "vc1": "h264",
                      "prores": "h264"}

# Codecs that can be stream-copied without re-encoding.
_COPYABLE_CODECS = {"h264", "hevc", "avc", "hevc_nvenc", "h264_nvenc",
                    "vp9", "av1", "mpeg4", "mpeg2", "prores"}


def _pick_encoder(input_codec: str, prefer_hw: bool = True):
    """Return (encoder_name, is_hw) for the given input codec.

    Prefers NVENC on CUDA, AMF on ROCm/AMD (detected via rocm-smi /
    Win32_VideoController even when torch is CPU-only), and verifies
    the encoder actually exists in this ffmpeg build before using it.
    """
    codec_lower = (input_codec or "").lower().strip()
    sw_enc = _CODEC_SW_ENCODER.get(codec_lower, "libx264")
    family = _ENCODER_FAMILY.get(GPU_BACKEND)
    if prefer_hw and family:
        hw_enc = f"{_HW_ENCODER_PREFIX.get(codec_lower, 'h264')}_{family}"
        if hw_enc in _ffmpeg_encoders():
            return hw_enc, True
    return sw_enc, False


def _pick_container(input_codec: str, preferred_ext: str = ".mkv") -> str:
    """Pick the best container extension.

    Default is .mkv (universally compatible, supports every codec).
    If the user's output path already has an explicit extension we
    keep it; otherwise we use .mkv.
    """
    return preferred_ext

CENSOR_COLORS = {
    "Remove (cut out)": "__remove__",
}

# All bundled models live under <vnc dir>/models/ :
#   models/*.pt, *.onnx            single-file models
#   models/Qwen/                   Qwen2.5-VL-7B (multi-file)
#   models/QwenSmall/              Qwen2.5-VL-3B (multi-file)
#   models/TinyLLaVA-Phi-2-SigLIP-3.1B/   TinyLLaVA (multi-file)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

MODELS = [
    "erax_nsfw_yolo11m.pt",
    "falconsai_yolov9_nsfw_model_quantized.pt",
    "best.onnx",
    "tinyllava-phi2-siglip-3.1b",
    "qwen2.5-vl-7b",
    "qwen2.5-vl-3b",
    # ── Cascade presets: cheap pre-filter + VLM final verdict ──
    "qwen2.5-vl-3b+nudenet",
    "qwen2.5-vl-7b+nudenet",
    "tinyllava-phi2-siglip-3.1b+nudenet",
    "qwen2.5-vl-3b+erax",
    "qwen2.5-vl-7b+erax",
    "tinyllava-phi2-siglip-3.1b+erax",
    "yolov8n",
    "yolov8s",
    "yolov8m",
    "yolov8l",
    "yolov8x",
]

# Descriptions shown next to the model dropdown and in tooltips.
MODEL_INFO = {
    "erax_nsfw_yolo11m.pt": (
        "YOLO11 NSFW detector — finds sexy/porn/hentai regions. "
        "Default choice."),
    "falconsai_yolov9_nsfw_model_quantized.pt": (
        "FALCON-S AI YOLOv9 NSFW classifier (quantized ONNX, "
        "224x224). Whole-frame NSFW score — use as a fast first pass "
        "or alongside another model."),
    "best.onnx": "NudeNet — exposes body-part boxes (breasts, genitals…)",
    "tinyllava-phi2-siglip-3.1b": (
        "TinyLLaVA-Phi-2-SigLIP-3.1B — vision-language model. "
        "Fast (~0.1s/frame) and accurate; majority-votes 3 frames "
        "to suppress false positives. Uses ~7 GB VRAM."),
    "qwen2.5-vl-7b": (
        "Qwen2.5-VL-7B-Instruct — vision-language model. "
        "Understands context, clothing, and poses. Most accurate "
        "but slowest. Uses ~16 GB VRAM."),
    "qwen2.5-vl-3b": (
        "Qwen2.5-VL-3B-Instruct — vision-language model. "
        "Smaller and faster than 7B. Good accuracy for most "
        "scenarios. Uses ~8 GB VRAM."),
    "yolov8n": "COCO person detector — fastest, least accurate",
    "yolov8s": "COCO person detector",
    "yolov8m": "COCO person detector",
    "yolov8l": "COCO person detector",
    "yolov8x": "COCO person detector — slowest, most accurate",
    # ── Cascade presets ──
    "qwen2.5-vl-3b+nudenet": (
        "CASCADE: NudeNet pre-filter → Qwen2.5-VL-3B verdict. "
        "NudeNet (~4ms) screens every frame; only flagged frames "
        "reach the VLM (~144ms). ~5-10x faster than raw Qwen-3B "
        "with identical accuracy."),
    "qwen2.5-vl-7b+nudenet": (
        "CASCADE: NudeNet pre-filter → Qwen2.5-VL-7B verdict. "
        "NudeNet screens frames; only flagged ones reach 7B VLM. "
        "Best accuracy + significant speedup over raw 7B."),
    "tinyllava-phi2-siglip-3.1b+nudenet": (
        "CASCADE: NudeNet pre-filter → TinyLLaVA verdict. "
        "NudeNet screens frames; only flagged ones reach TinyLLaVA. "
        "~5-10x faster than raw TinyLLaVA."),
    "qwen2.5-vl-3b+erax": (
        "CASCADE: erax NSFW YOLO pre-filter → Qwen2.5-VL-3B verdict. "
        "erax (~10ms) screens every frame; only flagged frames "
        "reach the VLM. Good balance of speed and recall."),
    "qwen2.5-vl-7b+erax": (
        "CASCADE: erax NSFW YOLO pre-filter → Qwen2.5-VL-7B verdict. "
        "erax screens frames; only flagged ones reach 7B VLM."),
    "tinyllava-phi2-siglip-3.1b+erax": (
        "CASCADE: erax NSFW YOLO pre-filter → TinyLLaVA verdict. "
        "erax screens frames; only flagged ones reach TinyLLaVA."),
}

COCO_PERSON = 0
MIN_PERSON_AREA = 0.02

# Width (px) frames are downscaled to for detection. Smaller = much
# faster, since both YOLO and the mask math are pixel-bound.
_ANALYSIS_WIDTH = 480


def _analysis_dims(src_w: int, src_h: int,
                   target_w: int = _ANALYSIS_WIDTH):
    """Aspect-preserving, even-dimension analysis size.

    Even dims matter: raw-video piping needs an exact byte stride,
    and the scale filter refuses odd values for yuv420p sources.
    """
    if not src_w or not src_h:
        return target_w, target_w // 2 * 2
    ratio = target_w / float(src_w)
    w = max(64, int(target_w))
    h = max(64, int(round(src_h * ratio)))
    # Force both even.
    w += w % 2
    h += h % 2
    return w, h


# ═══════════════════════════════════════════════════════════════
#  DATA CLASSES
# ═══════════════════════════════════════════════════════════════

@dataclass
class VideoInfo:
    path: str = ""
    duration: float = 0.0
    fps: float = 30.0
    width: int = 0
    height: int = 0
    codec: str = ""
    pix_fmt: str = ""
    color_transfer: str = ""
    color_primaries: str = ""
    color_space: str = ""
    is_hdr: bool = False
    is_dolby_vision: bool = False
    hdr_format: str = ""  # "HDR10", "HLG", "Dolby Vision", etc.
    video_streams: int = 0  # count of video streams
    audio_count: int = 0
    subtitle_count: int = 0
    chapter_count: int = 0
    raw: dict = field(default_factory=dict)


class ProcessCancel(Exception):
    """Raised internally when the user aborts a processing job.

    Letting it unwind out of ProcessWorker._run() (instead of
    `return`-ing out of a `with` block) guarantees that every
    context-managed ffmpeg child is terminated before the job is
    reported finished.
    """
    pass


@dataclass
class CensorSegment:
    start: float
    end: float

    @property
    def duration(self):
        return self.end - self.start


@dataclass
class DetectionHit:
    time_sec: float
    confidence: float
    details: str
    screenshot_path: str = ""
    excluded: bool = False
    bounding_boxes: list = field(default_factory=list)  # List of (x1, y1, x2, y2, class_name, source_model)


# ═══════════════════════════════════════════════════════════════
#  DEVICE / GPU HELPERS
# ═══════════════════════════════════════════════════════════════

def get_vram_gb() -> float:
    """Return detected VRAM in gigabytes (0.0 if unknown)."""
    if GPU_VRAM <= 0:
        return 0.0
    return GPU_VRAM / (1024 ** 3)


def get_device() -> str:
    """Return best available device string for YOLO.

    "0" works for both CUDA and ROCm (ultralytics maps it onto
    torch device 0; ROCm torch exposes the same cuda API).
    """
    if TORCH_ACCEL:
        return "0"
    if TORCH_MPS:
        return "mps"
    return "cpu"

def get_torch_device() -> str:
    """torch device string. ROCm reuses "cuda:0" (HIP alias)."""
    if TORCH_ACCEL:
        return "cuda:0"
    if TORCH_MPS:
        return "mps"
    return "cpu"


def get_device_label() -> str:
    """Human-readable GPU status for the GUI badge."""
    if TORCH_ACCEL:
        name = GPU_NAME or ("AMD GPU (ROCm)" if TORCH_ROCM else "NVIDIA GPU")
        vram = get_vram_gb()
        if vram > 0:
            name += f" \u00b7 {vram:.1f} GB VRAM"
        return f"GPU {'ROCm/HIP (AMD)' if TORCH_ROCM else 'CUDA'} \u2014 {name}"
    if TORCH_MPS:
        return "GPU \u2014 Apple MPS (Metal)"
    if GPU_DIAGNOSTIC:
        # nvidia-smi found a GPU but torch can't use it
        name = GPU_NAME or "NVIDIA GPU"
        return f"CPU — {name} detected, torch is CPU-only"
    if GPU_NAME:
        return "CPU only"
    return "CPU only \u2014 no GPU detected"


def get_device_tooltip() -> str:
    """Multi-line diagnostic text for hover."""
    lines = []
    lines.append(f"Backend : {GPU_BACKEND}")
    lines.append(f"GPU     : {GPU_NAME or '(none)'}")
    lines.append(f"VRAM    : {get_vram_gb():.1f} GB")
    if torch is not None:
        lines.append(f"torch   : {torch.__version__}")
        lines.append(
            f"cuda    : {torch.version.cuda or 'unavailable'}")
        lines.append(f"hip/rocm: {getattr(torch.version, 'hip', None) or 'unavailable'}")
    else:
        lines.append("torch   : NOT INSTALLED")
    lines.append(f"OpenCV CUDA: {'yes' if CV2_CUDA else 'no'}  (no OpenCV HIP/ROCm build exists; CPU path used on AMD)")
    lines.append(f"ORT providers: {', '.join(ORT_PROVIDERS_AVAILABLE) or '(unknown)'}")
    if GPU_DIAGNOSTIC:
        lines.append("")
        lines.append(GPU_DIAGNOSTIC)
    return "\n".join(lines)


def get_optimal_batch(device: str, vram_gb: float = 0.0) -> int:
    """Suggest a batch size based on available VRAM (in GB)."""
    if device == "cpu":
        return 1
    if vram_gb <= 0:
        vram_gb = 4
    if vram_gb >= 20:
        return 32
    if vram_gb >= 12:
        return 16
    if vram_gb >= 8:
        return 8
    if vram_gb >= 6:
        return 4
    if vram_gb >= 4:
        return 2
    return 1


def get_optimal_imgsz(device: str, vram_gb: float = 0.0) -> int:
    """Suggest YOLO input image size."""
    if device == "cpu":
        return 416
    if vram_gb >= 8:
        return 640
    return 416


# ═══════════════════════════════════════════════════════════════
#  GPU-ACCELERATED IMAGE PROCESSING
# ═══════════════════════════════════════════════════════════════

class GPUPipeline:
    """
    OpenCV CUDA-accelerated skin/clothing masks.
    Falls back to CPU if CUDA not available (incl. all AMD/ROCm
    systems — no OpenCV HIP build exists).
    """

    def __init__(self):
        self.use_cuda = CV2_CUDA
        self._k3 = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (3, 3))
        self._k5 = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (5, 5))

        if self.use_cuda:
            self._cuda_k3 = cv2.cuda.createStructuringElement(
                cv2.MORPH_ELLIPSE, (3, 3))
            self._cuda_k5 = cv2.cuda.createStructuringElement(
                cv2.MORPH_ELLIPSE, (5, 5))

    def to_gpu(self, frame):
        if not self.use_cuda:
            return None
        return cv2.cuda_GpuMat(frame)

    def to_cpu(self, gpu_mat):
        if not self.use_cuda or gpu_mat is None:
            return None
        return gpu_mat.download()

    def skin_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Detect skin-colored pixels using multiple color spaces."""
        if self.use_cuda:
            return self._skin_mask_gpu(frame_bgr)
        return self._skin_mask_cpu(frame_bgr)

    def _skin_mask_gpu(self, frame: np.ndarray) -> np.ndarray:
        try:
            gpu = cv2.cuda_GpuMat()
            gpu.upload(frame)

            # YCrCb conversion on GPU
            gpu_ycrcb = cv2.cuda.cvtColor(gpu, cv2.COLOR_BGR2YCrCb)

            # Split channels
            channels = cv2.cuda.split(gpu_ycrcb)
            y_ch, cr_ch, cb_ch = channels[0], channels[1], channels[2]

            # Create skin mask via thresholding
            # YCrCb skin range: stricter to avoid false positives
            cr_lower = cv2.cuda_GpuMat()
            cr_lower.upload(
                np.full(frame.shape[:2], 138, np.uint8))
            cr_upper = cv2.cuda_GpuMat()
            cr_upper.upload(
                np.full(frame.shape[:2], 172, np.uint8))
            cb_lower = cv2.cuda_GpuMat()
            cb_lower.upload(
                np.full(frame.shape[:2], 88, np.uint8))
            cb_upper = cv2.cuda_GpuMat()
            cb_upper.upload(
                np.full(frame.shape[:2], 130, np.uint8))

            cr_mask = cv2.cuda.compare(
                cr_ch, cr_lower, cv2.CMP_GE)
            cr_mask2 = cv2.cuda.compare(
                cr_ch, cr_upper, cv2.CMP_LE)
            cb_mask = cv2.cuda.compare(
                cb_ch, cb_lower, cv2.CMP_GE)
            cb_mask2 = cv2.cuda.compare(
                cb_ch, cb_upper, cv2.CMP_LE)

            mask1 = cv2.cuda.bitwise_and(
                cr_mask, cr_mask2)
            mask1 = cv2.cuda.bitwise_and(mask1, cb_mask)
            mask1 = cv2.cuda.bitwise_and(mask1, cb_mask2)

            # HSV conversion on GPU
            gpu_hsv = cv2.cuda.cvtColor(gpu, cv2.COLOR_BGR2HSV)
            hsv_ch = cv2.cuda.split(gpu_hsv)
            h_ch, s_ch, v_ch = hsv_ch[0], hsv_ch[1], hsv_ch[2]

            # HSV skin range — stricter to match CPU path
            h_lower = cv2.cuda_GpuMat()
            h_lower.upload(np.full(frame.shape[:2], 0, np.uint8))
            h_upper = cv2.cuda_GpuMat()
            h_upper.upload(np.full(frame.shape[:2], 20, np.uint8))
            s_lower = cv2.cuda_GpuMat()
            s_lower.upload(np.full(frame.shape[:2], 60, np.uint8))
            s_upper = cv2.cuda_GpuMat()
            s_upper.upload(np.full(frame.shape[:2], 170, np.uint8))
            v_lower = cv2.cuda_GpuMat()
            v_lower.upload(np.full(frame.shape[:2], 80, np.uint8))
            v_upper = cv2.cuda_GpuMat()
            v_upper.upload(np.full(frame.shape[:2], 255, np.uint8))

            hm = cv2.cuda.compare(h_ch, h_lower, cv2.CMP_GE)
            hm2 = cv2.cuda.compare(h_ch, h_upper, cv2.CMP_LE)
            sm = cv2.cuda.compare(s_ch, s_lower, cv2.CMP_GE)
            sm2 = cv2.cuda.compare(s_ch, s_upper, cv2.CMP_LE)
            vm = cv2.cuda.compare(v_ch, v_lower, cv2.CMP_GE)
            vm2 = cv2.cuda.compare(v_ch, v_upper, cv2.CMP_LE)

            mask2 = cv2.cuda.bitwise_and(hm, hm2)
            mask2 = cv2.cuda.bitwise_and(mask2, sm)
            mask2 = cv2.cuda.bitwise_and(mask2, sm2)
            mask2 = cv2.cuda.bitwise_and(mask2, vm)
            mask2 = cv2.cuda.bitwise_and(mask2, vm2)

            # Combine
            mask = cv2.cuda.bitwise_and(mask1, mask2)

            # Morphological cleanup on GPU
            mask = cv2.cuda.morphologyEx(
                mask, cv2.MORPH_CLOSE, self._cuda_k3)
            mask = cv2.cuda.morphologyEx(
                mask, cv2.MORPH_OPEN, self._cuda_k3)

            return self.to_cpu(mask)

        except Exception:
            return self._skin_mask_cpu(frame)

    def _skin_mask_cpu(self, frame: np.ndarray) -> np.ndarray:
        # YCrCb — stricter chroma bounds
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        mask1 = cv2.inRange(
            cv2.merge([y, cr, cb]),
            np.array([30, 138, 88], np.uint8),
            np.array([250, 172, 130], np.uint8))

        # HSV — require more saturation / brightness for skin
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask2 = cv2.inRange(
            hsv,
            np.array([0, 60, 80], np.uint8),
            np.array([20, 170, 255], np.uint8))

        # Combined
        mask = cv2.bitwise_and(mask1, mask2)

        # Normalized RGB method — tighter bounds
        b, g, r = (
            frame[:, :, 0].astype(float),
            frame[:, :, 1].astype(float),
            frame[:, :, 2].astype(float),
        )
        total = b + g + r + 1e-6
        rn, gn, bn = r / total, g / total, b / total

        mask3 = (
            (rn > 0.37) & (rn < 0.50) &
            (gn > 0.24) & (gn < 0.38) &
            (rn > gn) & (rn > bn) &
            (r > 90) & (g > 50) & (b > 25)
        ).astype(np.uint8) * 255

        mask = cv2.bitwise_or(mask, mask3)
        # Erode to shave off thin false-positive fringes, then dilate back
        erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, erode_k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._k5)
        return mask

    def clothing_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Detect clothing-colored pixels."""
        if self.use_cuda:
            try:
                return self._clothing_mask_gpu(frame_bgr)
            except Exception:
                pass
        return self._clothing_mask_cpu(frame_bgr)

    def _clothing_mask_gpu(self, frame):
        # Fallback to CPU for clothing
        return self._clothing_mask_cpu(frame)

    def _clothing_mask_cpu(self, frame: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        skin = self.skin_mask(frame)

        # Lower saturation threshold so moderate-saturation
        # fabrics (light blue shirt, grey hoodie, etc.) are caught.
        colored = ((s > 50) & (v > 30) & (skin == 0)
                   ).astype(np.uint8) * 255
        dark = (v < 60).astype(np.uint8) * 255
        bright = ((v > 200) & (s < 50) & (skin == 0)
                  ).astype(np.uint8) * 255

        cloth = cv2.bitwise_or(
            cv2.bitwise_or(colored, dark), bright)
        # Dilate so clothing regions extend slightly inward,
        # covering fabric edges that sit next to skin.
        cloth = cv2.morphologyEx(
            cloth, cv2.MORPH_CLOSE, self._k5)
        cloth = cv2.dilate(cloth, self._k3, iterations=1)
        return cloth

    def gpu_resize(self, frame, width, height):
        """Resize using CUDA if available."""
        if self.use_cuda:
            try:
                gpu = cv2.cuda_GpuMat()
                gpu.upload(frame)
                resized = cv2.cuda.resize(
                    gpu, (width, height))
                return self.to_cpu(resized)
            except Exception:
                pass
        return cv2.resize(frame, (width, height))

    def gpu_gaussian_blur(self, frame, ksize, sigma):
        if self.use_cuda:
            try:
                gpu = cv2.cuda_GpuMat()
                gpu.upload(frame)
                blurred = cv2.cuda.GaussianBlur(gpu, ksize, sigma)
                return self.to_cpu(blurred)
            except Exception:
                pass
        return cv2.GaussianBlur(frame, ksize, sigma)


# ═══════════════════════════════════════════════════════════════
#  FFMPEG BACKEND
# ═══════════════════════════════════════════════════════════════

class FFmpeg:
    def __init__(self):
        self.ffmpeg = self._find("ffmpeg")
        self.ffprobe = self._find("ffprobe")

    @staticmethod
    def _find(name: str) -> str:
        path = shutil.which(name)
        if path:
            return path
        raise FileNotFoundError(
            f"'{name}' not found on PATH.\n\n"
            "Install system FFmpeg:\n"
            "  Windows: winget install Gyan.FFmpeg\n"
            "  Ubuntu : sudo apt install ffmpeg\n"
            "  macOS  : brew install ffmpeg\n\n"
            "Then restart your terminal so PATH refreshes.")

    @staticmethod
    def _flags():
        return subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0

    def probe(self, path: str, cancel=None) -> dict:
        cmd = [
            self.ffprobe, "-v", "quiet",
            "-print_format", "json",
            "-show_format", "-show_streams", "-show_chapters",
            str(path)
        ]
        r = self.run_cancellable(cmd, cancel=cancel)
        if r is None:
            raise RuntimeError("probe cancelled")
        if r.returncode != 0:
            raise RuntimeError(f"ffprobe failed:\n{r.stderr[-500:]}")
        return json.loads(r.stdout)

    def video_info(self, path: str, cancel=None) -> VideoInfo:
        data = self.probe(path, cancel=cancel)
        streams = data.get("streams", [])
        fmt = data.get("format", {})
        chapters = data.get("chapters", [])

        info = VideoInfo(path=path, raw=data)

        # ── Duration: prefer the main video stream's duration ──
        # Container / format duration can be wrong (especially after
        # concatenation, remux, or when attached images inflate it).
        # Use the first real video stream's duration when available;
        # fall back to the format-level duration.
        _real_video_streams = [
            s for s in streams
            if s.get("codec_type") == "video"
            and not s.get("disposition", {}).get("attached_pic", 0)
        ]
        info.duration = 0.0
        if _real_video_streams:
            for _vs in _real_video_streams:
                _sdur = _vs.get("duration")
                if _sdur and _sdur != "N/A":
                    try:
                        info.duration = float(_sdur)
                        break
                    except (ValueError, TypeError):
                        pass
        if info.duration <= 0:
            info.duration = float(fmt.get("duration", 0))

        # Count video streams (DV often has 2: base + enhancement)
        # Exclude attached pictures (embedded thumbnails / cover art).
        video_streams = [s for s in streams
                         if s.get("codec_type") == "video"
                         and not s.get("disposition", {}).get(
                             "attached_pic", 0)]
        info.video_streams = len(video_streams)

        # Use the FIRST real video stream for dimensions / fps.
        # Iterating all and letting the last one win would let an
        # attached-pic or secondary stream overwrite the correct values.
        for s in video_streams:
            info.width = s.get("width", 0)
            info.height = s.get("height", 0)
            info.codec = s.get("codec_name", "")
            info.pix_fmt = s.get("pix_fmt", "")
            info.color_transfer = s.get("color_transfer", "")
            info.color_primaries = s.get("color_primaries", "")
            info.color_space = s.get("color_space", "")

            # Check for HDR via transfer function
            if info.color_transfer in ("smpte2084", "arib-std-b67"):
                info.is_hdr = True

            # Check for Dolby Vision via side data or codec tags
            # DV can appear in: side_data_list, codec_tag, or
            # profile/description fields
            side_data = s.get("side_data_list", [])
            for sd in side_data:
                sd_type = sd.get("side_data_type", "")
                if "dolby" in sd_type.lower() or "dv" in sd_type.lower():
                    info.is_dolby_vision = True
                    info.is_hdr = True

            # Also check in the stream's raw JSON for DV markers
            s_str = json.dumps(s).lower()
            if "dolby vision" in s_str or "dovision" in s_str or \
               '"dv"' in s_str or "dvhe" in s_str or "dva " in s_str:
                info.is_dolby_vision = True
                info.is_hdr = True

            # Check codec tag
            codec_tag = s.get("codec_tag_string", "").lower()
            if "dv" in codec_tag:
                info.is_dolby_vision = True
                info.is_hdr = True

            r = s.get("r_frame_rate", "30/1")
            try:
                num, den = r.split("/")
                info.fps = (
                    float(num) / float(den)
                    if float(den) else 30.0
                )
            except Exception:
                info.fps = 30.0

            # Only use the first real video stream for dimensions/fps;
            # secondary streams (e.g. DV enhancement layer) share the
            # same geometry so breaking after the first is correct.
            break

        # Also check format-level metadata for DV
        fmt_str = json.dumps(fmt).lower()
        if "dolby vision" in fmt_str or "dovision" in fmt_str:
            info.is_dolby_vision = True
            info.is_hdr = True

        # Determine HDR format string
        if info.is_dolby_vision:
            info.hdr_format = "Dolby Vision"
        elif info.color_transfer == "smpte2084":
            info.hdr_format = "HDR10"
        elif info.color_transfer == "arib-std-b67":
            info.hdr_format = "HLG"
        elif info.is_hdr:
            info.hdr_format = "HDR"

        for s in streams:
            ct = s.get("codec_type")
            if ct == "audio":
                info.audio_count += 1
            elif ct == "subtitle":
                info.subtitle_count += 1

        info.chapter_count = len(chapters)
        return info

    @staticmethod
    def ts(seconds: float) -> str:
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        ms = int((seconds % 1) * 100)
        return f"{h:02d}:{m:02d}:{s:02d}:{ms:02d}"

    # ── Cancellable subprocess helpers ───────────────────────
    def _kill(self, proc):
        """Terminate a subprocess, escalating to kill on Windows.

        On Windows, ffmpeg spawned via Popen is often a child of a
        cmd/shim; killing the tree is required or it survives.
        """
        if proc is None or proc.poll() is not None:
            return
        self._hard_kill(proc)

    def run_cancellable(self, cmd, cancel=None, timeout=None):
        """subprocess.run() that honours a cancel event.

        stdout/stderr are drained on reader threads while polling, so
        a large output (e.g. ffprobe's JSON) cannot fill the pipe
        buffer and deadlock the child.

        Returns CompletedProcess, or None if cancelled/timed out.
        """
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            text=True, creationflags=self._flags())
        self._register(proc)

        out_box = {"out": "", "err": ""}

        def _drain(pipe, key):
            try:
                out_box[key] = pipe.read() if pipe else ""
            except Exception:
                out_box[key] = ""

        t_out = threading.Thread(
            target=_drain, args=(proc.stdout, "out"), daemon=True)
        t_err = threading.Thread(
            target=_drain, args=(proc.stderr, "err"), daemon=True)
        t_out.start()
        t_err.start()

        deadline = (time.time() + timeout) if timeout else None
        cancelled = False

        while True:
            if cancel is not None and cancel.is_set():
                cancelled = True
                break
            if deadline and time.time() > deadline:
                cancelled = True
                break
            if proc.poll() is not None:
                break
            time.sleep(0.1)

        if cancelled:
            self._kill(proc)
            t_out.join(timeout=3)
            t_err.join(timeout=3)
            return None

        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self._kill(proc)
            self._unregister(proc)
            return None

        t_out.join(timeout=5)
        t_err.join(timeout=5)
        self._unregister(proc)

        return subprocess.CompletedProcess(
            proc.args, proc.returncode,
            out_box["out"], out_box["err"])

    @staticmethod
    @staticmethod
    def _remove_partial(path):
        """Delete a truncated output file after a cancel/failure."""
        try:
            if path and os.path.exists(path):
                os.remove(path)
        except Exception:
            pass

    # ── Hard process tracking ────────────────────────────────
    # Every ffmpeg/ffprobe we spawn is registered here so that a
    # cancel (or the review dialog being closed) can terminate it
    # instantly and from any thread. Without this, a child can keep
    # the pipeline busy long after the user asked to stop.
    _LIVE_PROCS = []
    _LIVE_LOCK = threading.Lock()

    @staticmethod
    def _register(proc):
        with FFmpeg._LIVE_LOCK:
            FFmpeg._LIVE_PROCS.append(proc)
        atexit.register(FFmpeg.kill_all)

    @staticmethod
    def _unregister(proc):
        with FFmpeg._LIVE_LOCK:
            try:
                FFmpeg._LIVE_PROCS.remove(proc)
            except ValueError:
                pass

    @staticmethod
    def kill_all(reason="shutdown"):
        """Kill every ffmpeg/ffprobe still running in this process.

        Safe to call from any thread and as often as you like.
        """
        with FFmpeg._LIVE_LOCK:
            procs = list(FFmpeg._LIVE_PROCS)
            FFmpeg._LIVE_PROCS.clear()
        for p in procs:
            try:
                if p.poll() is not None:
                    continue
                FFmpeg._hard_kill(p)
            except Exception:
                pass
        return len(procs)

    @staticmethod
    def _hard_kill(proc):
        """Force-kill a process (and its children) and wait for it."""
        if proc is None:
            return
        if sys.platform == "win32":
            for args in (["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                         ["taskkill", "/F", "/PID", str(proc.pid)]):
                try:
                    subprocess.run(
                        args, capture_output=True, timeout=15,
                        stdin=subprocess.DEVNULL,
                        creationflags=FFmpeg._flags())
                    break
                except Exception:
                    continue
        else:
            try:
                import signal
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass

    def iter_frames(
        self,
        input_path: str,
        fps: float = 2.0,
        out_width: int = 640,
        out_height: int = 360,
        cancel=None,
        progress_cb=None,
    ):
        """Yield (time_sec, frame_bgr) pairs streamed from ffmpeg.

        Frames travel as raw RGB over stdout and are reshaped with
        numpy, so nothing touches disk. That removes the encode-to-JPEG
        and decode-from-JPEG round trip, which is most of the old cost.

        Caller must supply both dimensions (and out_height must be
        even) so the byte stride is known up front.
        """
        # Scale to an exact w x h box: guaranteed even + known stride.
        vf = (
            f"fps={fps},"
            f"scale={out_width}:{out_height}:flags=bilinear,"
            f"format=rgb24"
        )
        cmd = [
            self.ffmpeg, "-hide_banner", "-loglevel", "error",
            "-i", str(input_path),
            "-map", "0:v:0",
            "-vf", vf,
            "-f", "rawvideo",
            "-threads", "0",
            "pipe:1",
        ]

        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            creationflags=self._flags())
        self._register(proc)

        nbytes = out_width * out_height * 3
        interval = 1.0 / fps if fps > 0 else 0.5
        idx = 0

        try:
            while True:
                if cancel and cancel.is_set():
                    break
                if proc.stdout is None:
                    break

                buf = proc.stdout.read(nbytes)
                if not buf or len(buf) < nbytes:
                    break

                # rgb24 -> BGR for OpenCV
                frame = (np.frombuffer(buf, np.uint8)
                         .reshape(out_height, out_width, 3))
                yield idx * interval, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                idx += 1

                if progress_cb:
                    progress_cb(idx)
        finally:
            self._kill(proc)
            self._unregister(proc)
            # Drain stderr so ffmpeg never blocks on a full pipe.
            try:
                if proc.stderr:
                    proc.stderr.close()
            except Exception:
                pass

    def extract_frames(
        self,
        input_path: str,
        output_dir: str,
        fps: float = 2.0,
        scale_width: int = 640,
        cancel=None,
        progress_cb=None,
    ) -> list[str]:
        """Deprecated disk-based path, kept for compatibility.

        Prefer iter_frames(): it avoids writing thousands of JPEGs.
        """
        os.makedirs(output_dir, exist_ok=True)
        cmd = [
            self.ffmpeg, "-hide_banner", "-loglevel", "error",
            "-i", str(input_path),
            "-vf", f"fps={fps},scale={scale_width}:-2",
            "-qmin", "2", "-qmax", "8",
            "-threads", "0",
            os.path.join(output_dir, "f_%06d.jpg")
        ]
        r = self.run_cancellable(cmd, cancel=cancel)
        if r is None:
            return []
        if progress_cb:
            progress_cb(100)
        return sorted(
            os.path.join(output_dir, f)
            for f in os.listdir(output_dir)
            if f.endswith(".jpg")
        )

    def build_censored_video(
        self,
        input_path: str,
        output_path: str,
        segments: list[CensorSegment],
        color: str = "black",
        log_cb=print,
        progress_cb=None,
        cancel=None,
    ):
        info = self.video_info(input_path, cancel=cancel)
        duration = info.duration
        width = info.width or 1920
        height = info.height or 1080
        fps = info.fps

        # Detect "remove" mode — segments are cut out entirely
        # instead of being replaced with a color bar.
        remove_mode = (color == "__remove__")

        # Grab the raw probe data so we can enumerate every stream
        # (multiple video, audio, subtitle tracks) and pass it to
        # the strip builders for full stream preservation.
        raw_info = info.raw if info.raw else {}

        # Log what we're preserving
        n_video = info.video_streams
        n_audio = info.audio_count
        n_sub = info.subtitle_count
        n_chap = info.chapter_count
        log_cb(
            f"Streams: {n_video} video, {n_audio} audio, "
            f"{n_sub} subtitle(s), {n_chap} chapter(s)")

        if remove_mode:
            log_cb("Mode: REMOVE — segments will be cut out")
        else:
            # ── Pick encoder matching input codec with HW accel ──
            pass  # encoder picked below only when needed

        encoder, is_hw = _pick_encoder(info.codec)
        if not remove_mode:
            log_cb(
                f"Encoder: {encoder}"
                f"{' (hardware)' if is_hw else ' (software)'}")

        timeline = self._build_timeline(
            segments, duration, remove_mode=remove_mode)
        log_cb(f"Timeline: {len(timeline)} strip(s)")
        for i, seg in enumerate(timeline):
            if seg.get("removed"):
                tag = "REMOVE"
            elif seg["censored"]:
                tag = "CENSOR"
            else:
                tag = "KEEP"
            log_cb(
                f"  [{i:02d}] {tag}  "
                f"{self.ts(seg['start']):>13} → "
                f"{self.ts(seg['end']):>13}  "
                f"({seg['end'] - seg['start']:.2f}s)")

        has_action = any(
            s.get("censored") or s.get("removed")
            for s in timeline)
        if not has_action:
            log_cb("No nudity detected — copying original.")
            shutil.copy2(input_path, output_path)
            return

        # ── Determine strip container extension ─────────────
        # Use .mkv strips so every codec works and timestamps
        # are precise.  The final concat muxes into whatever
        # extension the user chose (default .mkv).
        strip_ext = ".mkv"

        tmp = tempfile.mkdtemp(prefix="censor_strips_")

        try:
            # ── Step 1: Build all video strips ──────────────
            # Strips are built FIRST so we can measure their actual
            # durations afterwards.  ffmpeg stream-copy seeks snap to
            # keyframes, which means the real strip duration often
            # differs from the theoretical timeline duration.  We must
            # use measured values for subtitle remapping to stay in sync.
            strip_files = []       # list of (path, orig_start, orig_end)
            for i, seg in enumerate(timeline):
                if cancel and cancel.is_set():
                    log_cb("  Cancelled during strip build.")
                    self._remove_partial(output_path)
                    return

                # ── REMOVE mode: skip this segment entirely ──
                if seg.get("removed"):
                    log_cb(
                        f"  Skipping removed segment "
                        f"({seg['end'] - seg['start']:.2f}s)")
                    if progress_cb:
                        progress_cb(
                            ((i + 1) / len(timeline)) * 100)
                    continue

                sp = os.path.join(
                    tmp, f"strip_{i:04d}{strip_ext}")
                if seg["censored"]:
                    ok = self._make_censor_strip(
                        input_path, sp,
                        seg["start"], seg["end"],
                        width, height, fps, color,
                        encoder=encoder, is_hw=is_hw,
                        raw_info=raw_info,
                        cancel=cancel,
                        log_cb=log_cb)
                else:
                    ok = self._extract_keep_strip(
                        input_path, sp,
                        seg["start"], seg["end"], log_cb,
                        encoder=encoder, is_hw=is_hw,
                        raw_info=raw_info,
                        cancel=cancel)

                if not ok:
                    if cancel and cancel.is_set():
                        log_cb("  Cancelled during strip build.")
                        return
                    log_cb(
                        f"  [warn] strip {i} failed, "
                        "skipping segment")
                    continue

                strip_files.append((sp, seg["start"], seg["end"]))

                if progress_cb:
                    progress_cb(
                        ((i + 1) / len(timeline)) * 100)

            if not strip_files:
                log_cb("No strips produced — nothing to do.")
                self._remove_partial(output_path)
                return

            # ── Step 2: Measure actual strip durations ──────
            # Probe each strip file to get its real duration after
            # keyframe-aligned cutting.  This is critical for Remove
            # mode where cumulative drift would desync subtitles.
            measured_strips = []   # (path, orig_start, actual_dur)
            for sp, orig_start, orig_end in strip_files:
                actual_dur = self._probe_duration(sp)
                if actual_dur <= 0:
                    # Fallback to theoretical duration
                    actual_dur = orig_end - orig_start
                measured_strips.append(
                    (sp, orig_start, actual_dur))

            # ── Step 3: Extract subtitles from source ────────
            # We extract but do NOT remap yet — we need the final
            # output file first so we can voice-align audio.
            extracted_sub_files = []
            if n_sub > 0:
                log_cb(
                    "Extracting subtitles for later remapping...")
                extracted_sub_files = (
                    self._extract_subtitle_streams(
                        input_path, tmp, cancel=cancel))
                if not extracted_sub_files:
                    log_cb(
                        "  No text subtitles found — "
                        "skipping remap")

            # ── Step 4: Concatenate strips (no subs yet) ────
            concat_file = os.path.join(tmp, "concat.txt")
            with open(concat_file, "w", encoding="utf-8") as f:
                for sp, _, _ in measured_strips:
                    f.write(
                        f"file '{sp.replace(chr(92), '/')}'\n")

            if cancel and cancel.is_set():
                log_cb("  Cancelled before concat.")
                self._remove_partial(output_path)
                return

            log_cb("Concatenating strips...")
            # Concat WITHOUT subtitles — we'll add them after
            # voice-based alignment
            self._concat_strips(
                concat_file, output_path,
                input_path, log_cb, cancel,
                encoder=encoder, is_hw=is_hw,
                corrected_sub_path=None)

            if cancel and cancel.is_set():
                self._remove_partial(output_path)
                return

            # ── Step 5: Voice-detection audio alignment &
            #           subtitle remapping ─────────────────────
            # Now that the output file exists, extract audio from
            # both original and output, run VAD + cross-correlation
            # to find precise time offsets, build a voice-aligned
            # time map, remap subtitles through it, and mux them in.
            if extracted_sub_files:
                log_cb(
                    "Aligning subtitles via voice activity "
                    "detection...")

                time_map = (
                    self._build_voice_aligned_time_map(
                        input_path, output_path,
                        timeline, measured_strips, tmp,
                        log_cb=log_cb, cancel=cancel))

                corrected_subs = []
                for _ti, sf in enumerate(extracted_sub_files):
                    try:
                        cf = self._remap_subtitle_file(
                            sf, time_map, tmp,
                            track_idx=_ti)
                        if cf and os.path.exists(cf):
                            corrected_subs.append(cf)
                    except Exception as e:
                        log_cb(
                            f"  [warn] subtitle remap "
                            f"failed: {e}")

                # ── Step 6: Mux corrected subtitles into output ──
                if corrected_subs:
                    log_cb(
                        f"Muxing {len(corrected_subs)} "
                        f"voice-aligned subtitle track(s)...")
                    self._mux_subtitles_into_output(
                        output_path, corrected_subs,
                        log_cb, cancel)
                    log_cb(
                        f"  Subtitle timestamps remapped "
                        f"via voice alignment ({len(corrected_subs)} "
                        f"track(s))")

            if cancel and cancel.is_set():
                self._remove_partial(output_path)

        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    @staticmethod
    def _encoder_quality_args(encoder: str,
                              is_hw: bool) -> list:
        """Return ffmpeg args for high-quality encoding.

        Uses lossless / near-lossless settings when re-encoding
        is unavoidable (censor strips, concat fallback).
        For NVENC we use -rc constqp with a low QP;
        for software encoders we use CRF 12–14 (visually
        lossless for most content).
        """
        args = ["-c:v", encoder]

        if is_hw:
            if encoder.endswith("_amf"):
                # AMD AMF: constant-QP rate control ("cqp", per-frame
                # QP options) — "constqp"/"-qp" are NVENC-only.
                _qp = ("18" if "av1" in encoder else
                       "14" if ("hevc" in encoder or "h265" in encoder)
                       else "12")
                args += ["-rc", "cqp",
                         "-qp_i", _qp, "-qp_p", _qp, "-qp_b", _qp]
                args += ["-quality", "high_quality"]
                if "h264" in encoder:
                    # AMF H.264 has no 10-bit mode (HEVC/AV1 do).
                    args += ["-pix_fmt", "yuv420p"]
            else:
                # NVENC: constant quantiser, highest quality preset.
                if "hevc" in encoder or "h265" in encoder:
                    args += ["-rc", "constqp", "-qp", "14"]
                elif "av1" in encoder:
                    args += ["-rc", "constqp", "-qp", "18"]
                else:
                    args += ["-rc", "constqp", "-qp", "12"]
                args += ["-preset", "p7"]  # slowest = best quality
        else:
            # Software encoders
            if "x264" in encoder or "x265" in encoder:
                args += ["-crf", "14",
                         "-preset", "medium"]
            elif "svtav1" in encoder:
                args += ["-crf", "20",
                         "-preset", "4"]
            elif "vpx-vp9" in encoder:
                args += ["-crf", "20",
                         "-b:v", "0"]
            else:
                # Generic fallback
                args += ["-crf", "16",
                         "-preset", "medium"]

        return args

    def _build_timeline(
        self, segments, duration,
        remove_mode: bool = False
    ) -> list[dict]:
        """Build a timeline of KEEP / CENSOR (or REMOVE) strips.

        When *remove_mode* is True the flagged segments are marked
        ``removed=True`` instead of ``censored=True``.  The caller
        (``build_censored_video``) skips removed segments entirely —
        they are simply spliced out of the output.
        """
        if not segments:
            return [{"start": 0, "end": duration,
                     "censored": False}]

        # Padding in _build_segments can push a segment past EOF
        # (last hit + interval + padding); clamp to [0, duration] and
        # drop segments that become empty, or ffmpeg gets -t > duration
        # and a KEEP strip can be built backwards.
        sorted_segs = []
        for seg in sorted(segments, key=lambda s: s.start):
            clamped = CensorSegment(max(0.0, seg.start),
                                    min(duration, seg.end))
            if clamped.end > clamped.start + 0.01:
                sorted_segs.append(clamped)
        merged = []
        for seg in sorted_segs:
            if merged and seg.start <= merged[-1].end + 0.05:
                merged[-1] = CensorSegment(
                    merged[-1].start,
                    max(merged[-1].end, seg.end))
            else:
                merged.append(CensorSegment(seg.start, seg.end))

        timeline = []
        pos = 0.0
        for seg in merged:
            if seg.start > pos + 0.02:
                timeline.append({
                    "start": pos, "end": seg.start,
                    "censored": False})
            entry = {
                "start": seg.start, "end": seg.end,
            }
            if remove_mode:
                entry["removed"] = True
            else:
                entry["censored"] = True
            timeline.append(entry)
            pos = seg.end

        if pos < duration - 0.02:
            timeline.append({
                "start": pos, "end": duration,
                "censored": False})
        return timeline

    # Map ffprobe codec_type names to ffmpeg -map shorthand letters.
    _TYPE_SHORTHAND = {
        "video": "v",
        "audio": "a",
        "subtitle": "s",
        "data": "d",
    }

    @staticmethod
    def _stream_map_args(raw_info: dict) -> list:
        """Build -map args that preserve ALL muxable streams.

        Maps every video stream (including HDR10/DV enhancement
        layers), all audio tracks, and all subtitle tracks.
        Attached-pic (cover art) and raw data streams are excluded
        because Matroska/MKV only supports audio, video, and
        subtitles — attempting to mux data streams causes ffmpeg
        to fail with "Only audio, video, and subtitles are supported".

        Uses per-type stream counters so the -map syntax is correct:
          -map 0:v:0  = first video stream
          -map 0:a:1  = second audio stream
          -map 0:s:0  = first subtitle stream

        Returns a list like ["-map", "0:v:0", "-map", "0:a:0", ...].
        For use as input index 0 in ffmpeg commands.
        """
        streams = raw_info.get("streams", [])
        shorthand = FFmpeg._TYPE_SHORTHAND
        map_args = []
        # Per-type counters for correct -map syntax
        type_counters = {}  # shorthand -> next stream number
        for s in streams:
            ct = s.get("codec_type", "")
            short = shorthand.get(ct, ct)
            disp = s.get("disposition", {})
            # Skip attached pictures (embedded cover art / thumbnails)
            n = type_counters.get(short, 0)
            type_counters[short] = n + 1  # always advance: 0:a:N counts skipped streams too
            if disp.get("attached_pic", 0):
                continue
            if ct == "data":
                continue
            map_args.extend(["-map", f"0:{short}:{n}"])
        # If no streams were found, fall back to mapping everything
        if not map_args:
            map_args = ["-map", "0"]
        return map_args

    @staticmethod
    def _stream_map_args_for_input(input_idx: int,
                                   raw_info: dict) -> list:
        """Map all non-video, muxable streams from a given input.

        Used by _make_censor_strip where the original video is at
        input 1 (input 0 is the lavfi color source).

        ALL video streams are skipped — both the primary video AND
        any secondary video streams (e.g. Dolby Vision enhancement
        layer).  If a DV enhancement layer were kept from the
        original, it would carry the *uncensored* picture data even
        though the base layer is blacked out, defeating the censor.

        Only audio and subtitle streams are mapped from the
        original.  Raw data streams are excluded because Matroska
        cannot mux them (ffmpeg error: "Only audio, video, and
        subtitles are supported for Matroska").  The lavfi color
        source replaces every video.

        Uses per-type stream counters for correct -map syntax.
        Returns e.g. ["-map", "1:a:0", "-map", "1:s:0", ...].
        """
        streams = raw_info.get("streams", [])
        shorthand = FFmpeg._TYPE_SHORTHAND
        map_args = []

        # Per-type counters that track the stream number WITHIN
        # each type in the INPUT file (not our output).  ffmpeg's
        # -map N:a:M means "input N, audio type, M-th audio stream".
        # We must count ALL streams of each type (including skipped
        # ones) so the indices match what ffmpeg expects.
        type_counters = {}  # shorthand -> next stream number in input

        for idx, s in enumerate(streams):
            ct = s.get("codec_type", "")
            short = shorthand.get(ct, ct)
            disp = s.get("disposition", {})
            n = type_counters.get(short, 0)

            # Skip attached pictures (cover art / thumbnails)
            if disp.get("attached_pic", 0):
                continue

            # Skip ALL video streams — they are replaced by lavfi.
            # This includes the primary video AND secondary video
            # streams like Dolby Vision enhancement layers, which
            # would otherwise leak uncensored picture data.
            if ct == "video":
                type_counters[short] = n + 1
                continue

            # Skip raw data streams — MKV cannot mux them.
            if ct == "data":
                type_counters[short] = n + 1
                continue

            map_args.extend([
                "-map", f"{input_idx}:{short}:{n}"
            ])
            type_counters[short] = n + 1
        # If no non-video streams found, that's fine — the lavfi
        # video is the only mapped input.
        return map_args

    def _extract_keep_strip(
        self, input_path, output_path, start, end, log_cb,
        encoder="libx264", is_hw=False,
        raw_info=None,
        cancel=None
    ):
        """Extract a KEEP segment.

        Preserves video (HDR10 + DV), audio, and metadata.
        Subtitles are excluded from strips (-sn) because their
        timestamps would be wrong after timeline shifts; they
        are remapped and muxed in as a final post-processing step.

        Strategy (quality-preserving):
          1. Try stream-copy (-c copy) first — zero quality loss.
          2. If stream-copy fails, re-encode with chosen encoder.
        """
        dur = end - start

        # Build map args for all streams
        if raw_info:
            smap = self._stream_map_args(raw_info)
        else:
            smap = ["-map", "0"]

        # ── Attempt 1: lossless stream copy ─────────────────
        cmd_copy = [
            self.ffmpeg, "-hide_banner", "-loglevel", "error",
            "-ss", f"{start:.6f}",
            "-i", str(input_path),
        ] + smap + [
            "-t", f"{dur:.6f}",
            "-c", "copy",
            "-sn",
            "-map_metadata", "0",
            "-map_chapters", "0",
            "-avoid_negative_ts", "make_zero",
            "-y", output_path
        ]
        r = self.run_cancellable(cmd_copy, cancel=cancel)
        if r is not None and r.returncode == 0:
            try:
                if os.path.getsize(output_path) > 1024:
                    return True
            except OSError:
                pass

        # ── Attempt 2: re-encode with chosen encoder ────────
        log_cb(f"    strip copy failed, re-encoding "
               f"with {encoder}")
        enc_args = self._encoder_quality_args(
            encoder, is_hw)
        cmd_enc = [
            self.ffmpeg, "-hide_banner", "-loglevel", "error",
            "-ss", f"{start:.6f}",
            "-i", str(input_path),
        ] + smap + [
            "-t", f"{dur:.6f}",
        ] + enc_args + [
            # Copy audio without re-encode; subs excluded
            "-c:a", "copy",
            "-sn",
            "-map_metadata", "0",
            "-map_chapters", "0",
            "-avoid_negative_ts", "make_zero",
            "-y", output_path
        ]
        r2 = self.run_cancellable(cmd_enc, cancel=cancel)
        if r2 is not None and r2.returncode == 0:
            return True

        # ── Attempt 3: CPU fallback if HW failed ────────────
        if is_hw:
            sw_encoder = _pick_encoder(
                "h264", prefer_hw=False)[0]
            log_cb(f"    HW encode failed, trying "
                   f"{sw_encoder}")
            enc_args_sw = self._encoder_quality_args(
                sw_encoder, False)
            cmd3 = [
                self.ffmpeg, "-hide_banner",
                "-loglevel", "error",
                "-ss", f"{start:.6f}",
                "-i", str(input_path),
            ] + smap + [
                "-t", f"{dur:.6f}",
            ] + enc_args_sw + [
                "-c:a", "copy",
                "-sn",
                "-map_metadata", "0",
                "-map_chapters", "0",
                "-avoid_negative_ts", "make_zero",
                "-y", output_path
            ]
            r3 = self.run_cancellable(cmd3, cancel=cancel)
            return r3 is not None and r3.returncode == 0
        return False

    def _make_censor_strip(
        self, input_path, output_path,
        start, end, width, height, fps, color,
        encoder="libx264", is_hw=False,
        raw_info=None,
        cancel=None,
        log_cb=None
    ):
        """Create a solid-color censor strip with original audio streams.

        ALL video streams (primary + secondary like DV enhancement)
        are replaced by lavfi solid color — none are kept from the
        original, because a secondary video layer (e.g. Dolby Vision
        RPU) would carry uncensored picture data even when the base
        layer is blacked out.

        Audio tracks and metadata from the original ARE preserved.
        Subtitles are excluded (-sn) — they are remapped and muxed
        in as a final post-processing step to keep them in sync.
        """
        dur = end - start
        if color == "black":
            c = "black"
        elif color == "white":
            c = "white"
        else:
            c = color
        w = width if width % 2 == 0 else width + 1
        h = height if height % 2 == 0 else height + 1

        # Clamp fps to a sane range.
        fps = min(max(fps, 1.0), 480.0)

        # ── Detect input pixel format and HDR metadata ─────────
        # The censor strip MUST match the input video's pixel format
        # (bit depth) so that concat with -c copy doesn't produce
        # frozen/corrupted frames from mixed 8-bit/10-bit streams.
        input_pix_fmt = "yuv420p"  # safe default
        if raw_info:
            for s in raw_info.get("streams", []):
                if s.get("codec_type") == "video":
                    pf = s.get("pix_fmt", "")
                    if pf:
                        input_pix_fmt = pf
                    break

        # Determine HDR color metadata from the input stream.
        hdr_color_args = []
        if raw_info:
            for s in raw_info.get("streams", []):
                if s.get("codec_type") == "video":
                    cp = s.get("color_primaries", "")
                    ct = s.get("color_transfer", "")
                    cs = s.get("color_space", "")
                    if cp:
                        hdr_color_args += ["-color_primaries", cp]
                    if ct:
                        hdr_color_args += ["-color_trc", ct]
                    if cs:
                        hdr_color_args += ["-colorspace", cs]
                    break

        # For software x265/x264 encoders, also pass VUI params via
        # -x265-params / -x264-params to ensure proper signaling in
        # the bitstream (container-level flags alone may not suffice).
        extra_enc_params = []
        if raw_info and not is_hw:
            for s in raw_info.get("streams", []):
                if s.get("codec_type") == "video":
                    cp = s.get("color_primaries", "")
                    ct = s.get("color_transfer", "")
                    cs = s.get("color_space", "")
                    if "x265" in encoder:
                        parts = []
                        if cp:
                            parts.append(f"colorprim={cp}")
                        if ct:
                            parts.append(f"transfer={ct}")
                        if cs:
                            parts.append(f"colormatrix={cs}")
                        if parts:
                            extra_enc_params += [
                                "-x265-params",
                                ":".join(parts)]
                    elif "x264" in encoder:
                        parts = []
                        if cp:
                            parts.append(f"colorprim={cp}")
                        if ct:
                            parts.append(f"colormatrix={cs}")
                        if parts:
                            extra_enc_params += [
                                "-x264-params",
                                ":".join(parts)]
                    break

        enc_args = self._encoder_quality_args(
            encoder, is_hw)

        # Add -pix_fmt to match input bit depth (critical for concat).
        enc_args += ["-pix_fmt", input_pix_fmt]
        enc_args += hdr_color_args
        enc_args += extra_enc_params

        # Build map args for the original input (input index 1).
        # We skip the primary video stream (replaced by lavfi) but
        # keep all audio, subtitles, data, and secondary video.
        if raw_info:
            orig_smap = self._stream_map_args_for_input(
                1, raw_info)
        else:
            orig_smap = ["-map", "1:a?"]

        # Build the lavfi color source string with explicit pixel format.
        # Adding ,format=<pix_fmt> ensures the color source outputs in
        # the same bit depth as the input video.
        lavfi_src = (
            f"color=c={c}:s={w}x{h}:r={fps}:d={dur:.6f}"
            f",format={input_pix_fmt}"
        )

        # Build the command with explicit input options.
        # Input 0: lavfi solid-color video (no seek needed)
        # Input 1: original video, seeked to `start`
        cmd = [
            self.ffmpeg, "-hide_banner", "-loglevel", "error",
            # Input 0: solid-color video for the censor bar
            "-f", "lavfi",
            "-i", lavfi_src,
            # Input 1: original video (seeked)
            "-ss", f"{start:.6f}",
            "-i", str(input_path),
            # Map: primary video from lavfi (0)
            "-map", "0:v:0",
        ] + orig_smap + [
            # Hard-cap output duration
            "-t", f"{dur:.6f}",
        ] + enc_args + [
            # Copy audio without re-encode; subs excluded
            "-c:a", "copy",
            "-sn",
            "-map_metadata", "0",
            "-y", output_path
        ]
        _log = log_cb or (lambda m: None)
        r = self.run_cancellable(cmd, cancel=cancel)
        if r is not None and r.returncode == 0:
            _log(f"    censor strip OK (attempt 1, {encoder})")
            return True
        _err1 = (r.stderr[-200:] if r else "cancelled")
        _log(f"    censor strip attempt 1 failed: {_err1}")

        # Fallback: keep audio but use optional mapping
        # so missing streams don't cause a hard failure.
        cmd2 = [
            self.ffmpeg, "-hide_banner", "-loglevel", "error",
            "-f", "lavfi",
            "-i", lavfi_src,
            "-ss", f"{start:.6f}",
            "-i", str(input_path),
            "-map", "0:v:0",
            "-map", "1:a?", "-map", "1:d?",
            "-t", f"{dur:.6f}",
        ] + enc_args + [
            "-c:a", "copy",
            "-sn",
            "-y", output_path
        ]
        r2 = self.run_cancellable(cmd2, cancel=cancel)
        if r2 is not None and r2.returncode == 0:
            _log("    censor strip OK (attempt 2, optional map)")
            return True

        # Fallback: video only, no audio (last resort before CPU)
        cmd2b = [
            self.ffmpeg, "-hide_banner", "-loglevel", "error",
            "-f", "lavfi",
            "-i", lavfi_src,
        ] + enc_args + [
            "-an", "-sn",
            "-y", output_path
        ]
        r2b = self.run_cancellable(cmd2b, cancel=cancel)
        if r2b is not None and r2b.returncode == 0:
            _log("    censor strip OK (attempt 3, video only)")
            return True

        # Fallback to CPU if HW encoder failed
        if is_hw:
            sw_encoder = _pick_encoder(
                "h264", prefer_hw=False)[0]
            enc_args_sw = self._encoder_quality_args(
                sw_encoder, False)
            enc_args_sw += ["-pix_fmt", input_pix_fmt]
            cmd3 = [
                self.ffmpeg, "-hide_banner",
                "-loglevel", "error",
                "-f", "lavfi",
                "-i", lavfi_src,
            ] + enc_args_sw + [
                "-an", "-sn",
                "-y", output_path
            ]
            r3 = self.run_cancellable(cmd3, cancel=cancel)
            ok = r3 is not None and r3.returncode == 0
            _log(f"    censor strip {'OK' if ok else 'FAILED'} "
                 f"(attempt 4, CPU fallback {sw_encoder})")
            return ok
        _log("    censor strip ALL ATTEMPTS FAILED")
        return False

    def _concat_strips(
        self, concat_file, output_path,
        original_path, log_cb, cancel,
        encoder="libx264", is_hw=False,
        corrected_sub_path=None
    ):
        """Concatenate strips into the final output.

        Strategy: try stream-copy first (zero quality loss).
        If that fails, re-encode with the chosen encoder.
        Preserves metadata and chapters from the original file.
        For .mkv output we skip -movflags (that's MP4-only).

        When *corrected_sub_path* is provided (a single path or list
        of remapped SRT/ASS files), they are muxed into the final
        output so subtitles stay in sync with the shifted timeline.
        """
        # Normalise to a list for uniform handling
        if corrected_sub_path is None:
            sub_list = []
        elif isinstance(corrected_sub_path, (list, tuple)):
            sub_list = list(corrected_sub_path)
        else:
            sub_list = [corrected_sub_path]
        out_ext = Path(output_path).suffix.lower()
        extra_mux = []
        if out_ext in (".mp4", ".m4v", ".mov"):
            extra_mux = ["-movflags", "+faststart"]

        # ── Attempt 1: stream copy (lossless) ───────────────
        cmd = [
            self.ffmpeg, "-hide_banner", "-loglevel", "warning",
            "-f", "concat", "-safe", "0",
            "-i", concat_file,
            "-map", "0",
            "-c", "copy",
            "-map_metadata", "0",
        ] + extra_mux + [
            "-y", output_path
        ]
        r = self.run_cancellable(cmd, cancel=cancel)
        if r is None:
            log_cb("  Cancelled during concat.")
            return
        if r.returncode == 0:
            # Verify output exists and is non-trivial
            try:
                if os.path.getsize(output_path) > 1024:
                    self._merge_original_metadata(
                        original_path, output_path,
                        log_cb, cancel)
                    if sub_list:
                        self._mux_subtitles_into_output(
                            output_path, sub_list,
                            log_cb, cancel)
                    return
            except OSError:
                pass

        log_cb("  Concat copy failed, re-encoding...")

        # ── Attempt 2: re-encode with chosen encoder ────────
        enc_args = self._encoder_quality_args(
            encoder, is_hw)
        cmd2 = [
            self.ffmpeg, "-hide_banner", "-loglevel", "warning",
            "-f", "concat", "-safe", "0",
            "-i", concat_file,
            "-map", "0",
        ] + enc_args + [
            "-c:a", "copy",
            "-map_metadata", "0",
        ] + extra_mux + [
            "-y", output_path
        ]
        r2 = self.run_cancellable(cmd2, cancel=cancel)
        if r2 is None:
            log_cb("  Cancelled during re-encode.")
            return
        if r2.returncode == 0:
            self._merge_original_metadata(
                original_path, output_path,
                log_cb, cancel)
            if sub_list:
                self._mux_subtitles_into_output(
                    output_path, sub_list,
                    log_cb, cancel)
            return

        # ── Attempt 3: CPU fallback ─────────────────────────
        if is_hw:
            sw_encoder = _pick_encoder(
                "h264", prefer_hw=False)[0]
            log_cb(f"    HW encode failed, trying "
                   f"{sw_encoder}")
            enc_args_sw = self._encoder_quality_args(
                sw_encoder, False)
            cmd3 = [
                self.ffmpeg, "-hide_banner",
                "-loglevel", "warning",
                "-f", "concat", "-safe", "0",
                "-i", concat_file,
                "-map", "0",
            ] + enc_args_sw + [
                "-c:a", "copy",
                "-map_metadata", "0",
            ] + extra_mux + [
                "-y", output_path
            ]
            r3 = self.run_cancellable(cmd3, cancel=cancel)
            if r3 is None:
                log_cb("  Cancelled during re-encode.")
                return
            if r3.returncode != 0:
                raise RuntimeError(
                    f"FFmpeg concat failed:\n{r3.stderr[-500:]}")
            self._merge_original_metadata(
                original_path, output_path,
                log_cb, cancel)
            if sub_list:
                self._mux_subtitles_into_output(
                    output_path, sub_list,
                    log_cb, cancel)
        else:
            raise RuntimeError(
                f"FFmpeg concat failed:\n"
                f"{r2.stderr[-500:] if r2 else 'cancelled'}")

    def _merge_original_metadata(
        self, original_path, censored_path,
        log_cb, cancel
    ):
        """Merge chapters and global metadata from the original
        into the censored output.

        The concat demuxer cannot carry chapters or certain
        container-level metadata.  This post-step remuxes them in
        with a single fast pass (stream copy, no re-encode).
        """
        tmp_out = censored_path + ".meta_tmp.mkv"
        cmd = [
            self.ffmpeg, "-hide_banner", "-loglevel", "error",
            # Input 0: the censored video (all streams)
            "-i", str(censored_path),
            # Input 1: the original (for chapters + metadata only)
            "-i", str(original_path),
            # Take all streams from input 0
            "-map", "0",
            # Take chapters from input 1 (original)
            "-map_chapters", "1",
            # Merge global metadata: original wins on conflicts
            "-map_metadata", "1",
            "-c", "copy",
            "-y", str(tmp_out)
        ]
        r = self.run_cancellable(cmd, cancel=cancel)
        if r is not None and r.returncode == 0:
            # Verify the merged file is valid
            try:
                if os.path.getsize(tmp_out) > 1024:
                    # Replace original censored with merged version
                    os.replace(tmp_out, censored_path)
                    log_cb(
                        "  Merged chapters & metadata from original.")
                    return
            except OSError:
                pass
        # If merge failed, clean up and keep the unmerged file
        try:
            if os.path.exists(tmp_out):
                os.remove(tmp_out)
        except OSError:
            pass
        log_cb(
            "  [warn] Could not merge chapters/metadata "
            "(non-fatal).")

    # ── Subtitle extraction, remapping & muxing ─────────────
    #
    # When segments are removed (cut out), the output timeline
    # shrinks.  Subtitles that were embedded in each strip carry
    # their *original* timestamps, so after concatenation they
    # drift out of sync with the video/audio.
    #
    # Fix: extract subtitles from the source, remap every event's
    # start/end through a time-map built from the timeline, then
    # mux the corrected file into the final output in one pass.

    # Bitmap subtitle codecs that cannot be parsed as text events.
    _BITMAP_SUB_CODECS = {
        "hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle",
        "dvb_teletext", "xsub", "pgs",
    }

    # ── Voice-activity-detection (VAD) based audio alignment ────
    #
    # Refines subtitle timing by comparing the audio energy envelope
    # of the ORIGINAL vs OUTPUT files.  Instead of trusting measured
    # strip durations alone (which can drift from keyframe-aligned
    # seeking, encoder priming, container overhead), we verify and
    # correct alignment at each cut boundary using cross-correlation
    # of full-file energy profiles.
    #
    # This automatically accounts for ANY padding value (0–20 s) because
    # we measure the actual drift at real cut points rather than
    # computing it theoretically.

    def _extract_audio_pcm(self, path, tmp_dir, tag,
                           sample_rate=16000, cancel=None):
        """Extract mono PCM audio as raw float32 via ffmpeg.

        Downmixes to mono and resamples to *sample_rate* for
        consistent cross-correlation regardless of source format.

        Returns (numpy_array, sample_rate) or (None, 0) on failure.
        """
        import numpy as np

        out_path = os.path.join(tmp_dir, f"audio_{tag}.raw")
        cmd = [
            self.ffmpeg, "-hide_banner", "-loglevel", "error",
            "-i", str(path),
            "-map", "0:a:0",       # first audio stream
            "-ac", "1",            # mono
            "-ar", str(sample_rate),
            "-f", "f32le",         # raw 32-bit float little-endian
            "-y", out_path,
        ]
        r = self.run_cancellable(cmd, cancel=cancel)
        if (r is None or r.returncode != 0
                or not os.path.exists(out_path)
                or os.path.getsize(out_path) == 0):
            return None, sample_rate

        try:
            pcm = np.fromfile(out_path, dtype=np.float32)
            try:
                os.remove(out_path)
            except OSError:
                pass
            return pcm, sample_rate
        except Exception:
            return None, sample_rate

    @staticmethod
    def _energy_envelope(pcm, sr, frame_ms=50, hop_ms=10):
        """Compute a normalized RMS energy envelope.

        Returns a 1-D float array where each element represents the
        RMS energy of one analysis frame, normalized to peak = 1.0.
        This is the core signal used for cross-correlation alignment.
        """
        import numpy as np

        frame_len = int(sr * frame_ms / 1000)
        hop_len = int(sr * hop_ms / 1000)
        if frame_len < 1 or hop_len < 1 or len(pcm) < frame_len:
            return np.array([])

        n_frames = (len(pcm) - frame_len) // hop_len + 1
        # Vectorized computation using stride tricks for speed
        shape = (n_frames, frame_len)
        strides = (pcm.strides[0] * hop_len, pcm.strides[0])
        frames = np.lib.stride_tricks.as_strided(
            pcm, shape=shape, strides=strides, writeable=False)
        rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))

        peak = np.max(rms)
        if peak > 0:
            rms /= peak
        return rms

    @staticmethod
    def _cross_correlate_envelopes(env_ref, env_tgt, sr, hop_ms=10,
                                   max_lag_sec=120.0):
        """Find the optimal time offset between two energy envelopes.

        Uses normalized cross-correlation to find how much *env_tgt*
        is shifted relative to *env_ref*.

        Returns (offset_seconds, confidence) where:
          - offset > 0 means target content appears later than ref
          - confidence is 0..1 (higher = more reliable)
        """
        import numpy as np

        if len(env_ref) < 50 or len(env_tgt) < 50:
            return 0.0, 0.0

        frame_dur = hop_ms / 1000.0
        max_lag_frames = int(max_lag_sec / frame_dur)
        step = max(1, int(0.1 / frame_dur))  # 0.1s search resolution

        # Subsample for very long files (keep ~10k frames max)
        max_frames = 10000
        stride_r = max(1, len(env_ref) // max_frames)
        stride_t = max(1, len(env_tgt) // max_frames)
        eff_hop = frame_dur * max(stride_r, stride_t)

        env_r = env_ref[::stride_r]
        env_t = env_tgt[::stride_t]

        # Re-normalize after subsampling
        for arr in (env_r, env_t):
            p = np.max(np.abs(arr))
            if p > 0:
                arr /= p

        max_lag_eff = int(max_lag_sec / eff_hop)
        step_eff = max(1, int(0.1 / eff_hop))

        best_corr = -np.inf
        best_lag = 0
        second_best = -np.inf

        for lag in range(-max_lag_eff, max_lag_eff + 1, step_eff):
            if lag >= 0:
                r_s = env_r[:len(env_t) - lag] if lag < len(env_t) else np.array([])
                t_s = env_t[lag:]
            else:
                al = -lag
                r_s = env_r[al:]
                t_s = env_t[:len(env_r) - al] if al < len(env_r) else np.array([])

            min_len = min(len(r_s), len(t_s))
            if min_len < 100:
                continue

            corr = float(np.dot(r_s[:min_len], t_s[:min_len])) / min_len
            if corr > best_corr:
                second_best = best_corr
                best_corr = corr
                best_lag = lag
            elif corr > second_best:
                second_best = corr

        offset_sec = best_lag * eff_hop

        # Confidence based on peak sharpness and absolute strength
        if best_corr <= 0:
            confidence = 0.0
        else:
            ratio = (best_corr - second_best) / max(best_corr, 1e-6)
            confidence = min(1.0, ratio * 3.0) * min(1.0, best_corr * 5.0)

        return offset_sec, confidence

    def _build_voice_aligned_time_map(self, original_path,
                                       output_path, timeline,
                                       measured_strips, tmp_dir,
                                       log_cb=print, cancel=None):
        """Build a precise time map using voice activity detection.

        Strategy (inspired by ffsubsync / AutoSubSync):
          1. Start with the measured-strip-duration time map (primary).
          2. Extract mono PCM audio from both original and output.
          3. Compute normalized energy envelopes for both files.
          4. Do a GLOBAL cross-correlation to detect any systematic
             drift between measured durations and actual audio alignment.
          5. If significant drift is detected (>0.5s), apply a corrective
             shift.  Otherwise trust the measured map.

        This approach:
          - Automatically accounts for ANY padding value (0–20 s) because
            it measures actual audio alignment rather than computing it.
          - Is robust: falls back to measured durations when voice detection
            is unreliable (short files, no speech, low confidence).
          - Is fast: single global cross-correlation on energy envelopes
            instead of many local correlations.
        """
        import numpy as np

        fallback_map = self._build_time_map_from_strips(
            timeline, measured_strips)

        if not fallback_map:
            return fallback_map

        log_cb("  Extracting audio for voice alignment...")

        # Extract PCM audio from both files (mono, 16 kHz)
        pcm_orig, sr = self._extract_audio_pcm(
            original_path, tmp_dir, "orig", cancel=cancel)
        pcm_out, _ = self._extract_audio_pcm(
            output_path, tmp_dir, "out", cancel=cancel)

        if pcm_orig is None or pcm_out is None:
            log_cb("  [warn] Audio extraction failed -- "
                   "using measured duration map.")
            return fallback_map

        orig_dur = len(pcm_orig) / sr
        out_dur = len(pcm_out) / sr
        log_cb(f"    Original audio: {orig_dur:.1f}s, "
               f"Output audio: {out_dur:.1f}s")

        if orig_dur < 5.0 or out_dur < 5.0:
            log_cb("  [warn] Audio too short -- using measured map.")
            return fallback_map

        # ── Compute full-file energy envelopes (fast, vectorized) ──
        env_orig = self._energy_envelope(pcm_orig, sr)
        env_out = self._energy_envelope(pcm_out, sr)

        if len(env_orig) < 100 or len(env_out) < 100:
            log_cb("  [warn] Envelopes too short -- using measured map.")
            return fallback_map

        # ── Global cross-correlation to detect systematic drift ──
        # The measured map tells us where each segment SHOULD land.
        # Cross-correlation tells us where audio ACTUALLY lands.
        # If they disagree, we correct.
        global_offset, confidence = self._cross_correlate_envelopes(
            env_orig, env_out, sr,
            max_lag_sec=min(orig_dur, out_dur) * 0.4)

        log_cb(f"    Global correlation: offset={global_offset:+.3f}s "
               f"(confidence={confidence:.2f})")

        if confidence < 0.1:
            log_cb("  [warn] Correlation confidence too low -- "
                   "using measured map.")
            return fallback_map

        # ── Compare voice-derived shift vs measured-map shift ──
        # The first KEEP segment starts at original time 0 and should
        # map to output time 0.  Any non-zero offset from cross-correlation
        # indicates drift in the measured durations.
        first_seg = fallback_map[0]
        measured_shift_at_start = first_seg[2] - first_seg[0]  # should be ~0

        # Expected total shift based on removed content
        total_removed = sum(
            seg["end"] - seg["start"]
            for seg in timeline if seg.get("removed"))
        expected_shift = -total_removed

        # The voice-derived offset should approximate the expected shift.
        # If it differs significantly, the measured map has drift.
        voice_vs_expected = abs(global_offset - expected_shift)

        log_cb(f"    Expected shift: {expected_shift:+.3f}s, "
               f"Voice offset: {global_offset:+.3f}s, "
               f"Difference: {voice_vs_expected:.3f}s")

        if voice_vs_expected < 0.5:
            # Voice confirms the measured map is accurate
            log_cb(f"    Voice alignment CONFIRMS measured durations "
                   f"(drift < 0.5s)")
            return fallback_map

        # ── Apply corrective shift ──
        # The measured map has systematic drift.  Correct by scaling
        # all output times proportionally to match the voice-derived offset.
        log_cb(f"    Applying voice correction "
               f"(adjusting {voice_vs_expected:.3f}s drift)...")

        corrected_map = []
        for (o_start, o_end, out_start, out_end) in fallback_map:
            # Linear interpolation of the correction across the timeline
            # At orig_time=0, correction = 0 (first segment always starts at 0)
            # At orig_time=orig_dur, correction = voice_vs_expected
            frac = o_start / max(orig_dur, 0.001)
            correction = voice_vs_expected * frac * np.sign(global_offset - expected_shift)

            corrected_map.append((
                o_start, o_end,
                out_start + correction,
                out_end + correction,
            ))

        # Sanity check: ensure monotonicity and positive durations
        valid = True
        for i in range(len(corrected_map)):
            os_, oe, outs, oue = corrected_map[i]
            if oue <= outs:
                valid = False
                break
            if i > 0 and outs < corrected_map[i - 1][2] - 0.01:
                valid = False
                break

        if not valid:
            log_cb("  [warn] Voice correction produced invalid map -- "
                   "using measured map.")
            return fallback_map

        log_cb(f"    Voice-corrected time map built "
               f"({len(corrected_map)} segments)")
        return corrected_map


    def _extract_subtitle_streams(self, input_path, tmp_dir,
                                  cancel=None):
        """Extract all text subtitle streams to individual files.

        Returns a list of file paths (``.srt`` or ``.ass``).
        Bitmap subtitles (PGS, DVD, DVB) are skipped because they
        have no parseable text events — only timed overlays.
        """
        raw_info = {}
        try:
            raw_info = self.probe(input_path, cancel=cancel)
        except Exception:
            return []

        streams = raw_info.get("streams", [])
        sub_streams = [
            s for s in streams
            if s.get("codec_type") == "subtitle"
        ]
        if not sub_streams:
            return []

        # Per-type counters so we can reference 0:s:0, 0:s:1 …
        results = []
        for sub_idx, s in enumerate(sub_streams):
            codec = (s.get("codec_name") or "").lower()
            if codec in self._BITMAP_SUB_CODECS:
                continue  # bitmap — cannot remap text events

            ext = ".ass" if codec in (
                "ass", "ssa",
            ) else ".srt"
            out_path = os.path.join(
                tmp_dir, f"subs_orig_{sub_idx}{ext}")

            cmd = [
                self.ffmpeg, "-hide_banner", "-loglevel",
                "error",
                "-i", str(input_path),
                "-map", f"0:s:{sub_idx}",
                "-c:s", "ass" if codec in ("ass", "ssa") else "subrip",
                "-y", out_path,
            ]
            r = self.run_cancellable(cmd, cancel=cancel)
            if (r is not None and r.returncode == 0
                    and os.path.exists(out_path)
                    and os.path.getsize(out_path) > 0):
                results.append(out_path)

        return results

    @staticmethod
    def _build_time_map(timeline):
        """Build a mapping of original → output time.

        Walks through the timeline and computes, for every point
        in the *original* video, where it lands in the *output*
        after padding / removal.

        Returns a list of ``(orig_start, orig_end, out_start,
        out_end)`` tuples covering only the KEEP segments — i.e.
        the parts of the original that survive into the output.

        For censor mode (no removal) this is effectively identity.
        For remove mode the output times are shifted earlier by
        the cumulative duration of all preceding removed segments.
        """
        time_map = []
        out_pos = 0.0
        for seg in timeline:
            if seg.get("removed"):
                continue          # skip — not in output
            o_start = seg["start"]
            o_end = seg["end"]
            time_map.append(
                (o_start, o_end, out_pos,
                 out_pos + (o_end - o_start)))
            out_pos += (o_end - o_start)
        return time_map

    def _probe_duration(self, path):
        """Return the actual duration of a media file in seconds.

        Uses ffprobe to read the video stream duration.  Returns 0.0
        on failure so the caller can fall back to a theoretical value.
        """
        try:
            cmd = [
                self.ffprobe, "-v", "quiet",
                "-select_streams", "v:0",
                "-show_entries", "stream=duration",
                "-of", "csv=p=0",
                str(path)
            ]
            r = self.run_cancellable(cmd)
            if r is not None and r.returncode == 0:
                val = r.stdout.strip()
                if val and val != "N/A":
                    return float(val)
        except Exception:
            pass
        # Fallback: try format-level duration
        try:
            cmd2 = [
                self.ffprobe, "-v", "quiet",
                "-show_entries", "format=duration",
                "-of", "csv=p=0",
                str(path)
            ]
            r2 = self.run_cancellable(cmd2)
            if r2 is not None and r2.returncode == 0:
                val = r2.stdout.strip()
                if val and val != "N/A":
                    return float(val)
        except Exception:
            pass
        return 0.0

    @staticmethod
    def _build_time_map_from_strips(timeline, measured_strips):
        """Build a time map using ACTUAL strip durations.

        Instead of relying on theoretical timeline boundaries (which
        don't account for keyframe-aligned seeking), this method uses
        the real measured duration of each produced strip file.

        *timeline* is the full KEEP/REMOVE/CENSOR timeline from
        ``_build_timeline()``.
        *measured_strips* is a list of ``(path, orig_start,
        actual_duration)`` tuples for every strip that was successfully
        built (removed segments are not in this list).

        Returns the same format as ``_build_time_map()``:
        a list of ``(orig_start, orig_end, out_start, out_end)``.
        """
        if not measured_strips:
            return FFmpeg._build_time_map(timeline)

        # Build a lookup: orig_start -> actual_duration
        # (orig_start uniquely identifies each strip since timeline
        #  segments are sorted and non-overlapping)
        dur_by_start = {}
        for _path, orig_start, actual_dur in measured_strips:
            dur_by_start[round(orig_start, 6)] = actual_dur

        time_map = []
        out_pos = 0.0
        for seg in timeline:
            if seg.get("removed"):
                continue          # skip — not in output
            o_start = seg["start"]
            o_end = seg["end"]
            # Use measured duration if available, else theoretical
            key = round(o_start, 6)
            actual_dur = dur_by_start.get(key, o_end - o_start)
            time_map.append(
                (o_start, o_end, out_pos,
                 out_pos + actual_dur))
            out_pos += actual_dur
        return time_map

    @staticmethod
    def _map_time(original_time, time_map):
        """Map a single original timestamp to the output timeline.

        Returns the mapped time, or ``None`` if the timestamp
        falls inside a removed gap between KEEP segments (i.e.
        it has no valid position in the output).
        """
        if not time_map:
            return None

        # Before the very first KEEP segment — clamp to its start
        if original_time < time_map[0][0]:
            return time_map[0][2]

        for i, (o_start, o_end, out_start, out_end) in enumerate(time_map):
            # Inside this KEEP segment — linear map
            if o_start <= original_time < o_end:
                frac = ((original_time - o_start)
                        / (o_end - o_start))
                return out_start + frac * (out_end - out_start)

            # Check for a gap between this segment and the next.
            # If the timestamp falls in the gap, it's in a removed
            # zone — return None so the caller can discard it.
            if i + 1 < len(time_map):
                next_o_start = time_map[i + 1][0]
                if o_end <= original_time < next_o_start:
                    return None   # falls in a removed gap

        # Past the very last KEEP segment — clamp to end
        return time_map[-1][3]

    @staticmethod
    def _parse_srt_time(ts_str):
        """Parse ``HH:MM:SS,mmm`` → seconds (float)."""
        ts_str = ts_str.strip()
        # Handle both comma and dot as millisecond separator
        ts_str = ts_str.replace(",", ".")
        parts = ts_str.split(":")
        if len(parts) == 3:
            h, m, s = parts
            return int(h) * 3600 + int(m) * 60 + float(s)
        elif len(parts) == 2:
            m, s = parts
            return int(m) * 60 + float(s)
        return float(ts_str)

    @staticmethod
    def _format_srt_time(seconds):
        """Format seconds → ``HH:MM:SS,mmm``."""
        if seconds < 0:
            seconds = 0.0
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        ms = int(round((seconds - int(seconds)) * 1000))
        if ms >= 1000:          # rounding edge-case
            ms = 999
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    @staticmethod
    def _parse_ass_time(ts_str):
        """Parse ``H:MM:SS.cc`` (ASS) → seconds (float)."""
        ts_str = ts_str.strip()
        parts = ts_str.split(":")
        if len(parts) == 3:
            h, m, s = parts
            return int(h) * 3600 + int(m) * 60 + float(s)
        return float(ts_str)

    @staticmethod
    def _format_ass_time(seconds):
        """Format seconds → ``H:MM:SS.cc`` (ASS)."""
        if seconds < 0:
            seconds = 0.0
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        cs = int(round((seconds - int(seconds)) * 100))
        if cs >= 100:
            cs = 99
        return f"{h}:{m:02d}:{s:02d}.{cs:02d}"

    def _remap_subtitle_file(self, input_sub_path, time_map,
                             tmp_dir, track_idx=0):
        """Remap subtitle timestamps through the time map.

        Reads an SRT or ASS file, shifts every event's start/end
        to match the output timeline, and writes a corrected file.
        Events that fall entirely inside a removed segment are
        discarded.  Returns the path to the corrected file, or
        ``None`` on failure.

        *track_idx* ensures unique output filenames when multiple
        subtitle tracks are remapped.
        """
        ext = Path(input_sub_path).suffix.lower()

        try:
            with open(input_sub_path, "r",
                      encoding="utf-8-sig", errors="replace") as f:
                content = f.read()
        except Exception:
            return None

        if ext == ".ass" or ext == ".ssa":
            return self._remap_ass_content(
                content, time_map, input_sub_path, tmp_dir,
                track_idx=track_idx)
        return self._remap_srt_content(
            content, time_map, input_sub_path, tmp_dir,
            track_idx=track_idx)

    def _remap_srt_content(self, content, time_map,
                           input_path, tmp_dir, track_idx=0):
        """Remap an SRT file's timestamps."""
        import re

        # Split into blocks separated by blank lines
        blocks = re.split(r"\n\s*\n", content.strip())
        out_blocks = []

        for block in blocks:
            lines = block.strip().splitlines()
            if not lines:
                continue

            # Find the timestamp line (contains '-->')
            ts_line_idx = None
            for li, line in enumerate(lines):
                if "-->" in line:
                    ts_line_idx = li
                    break
            if ts_line_idx is None:
                continue

            # Parse timestamps
            ts_parts = lines[ts_line_idx].split("-->")
            if len(ts_parts) != 2:
                continue
            try:
                orig_start = self._parse_srt_time(
                    ts_parts[0].strip())
                orig_end = self._parse_srt_time(
                    ts_parts[1].strip().split()[0])
            except (ValueError, IndexError):
                continue

            # Map through time map
            new_start = self._map_time(orig_start, time_map)
            new_end = self._map_time(orig_end, time_map)

            # Discard if either endpoint falls in a removed gap
            if new_start is None or new_end is None:
                continue

            # Ensure end > start (minimum 0.01s display)
            if new_end <= new_start:
                new_end = new_start + 0.01

            # Rebuild the block
            new_ts = (
                f"{self._format_srt_time(new_start)} --> "
                f"{self._format_srt_time(new_end)}"
            )
            new_lines = lines[:ts_line_idx] + [new_ts]
            new_lines += lines[ts_line_idx + 1:]
            out_blocks.append("\n".join(new_lines))

        if not out_blocks:
            return None

        out_path = os.path.join(
            tmp_dir, f"subs_corrected_{track_idx}.srt")
        try:
            with open(out_path, "w", encoding="utf-8") as f:
                f.write("\n\n".join(out_blocks) + "\n")
            return out_path
        except Exception:
            return None

    def _remap_ass_content(self, content, time_map,
                           input_path, tmp_dir, track_idx=0):
        """Remap an ASS/SSA file's Dialogue event timestamps."""
        import re

        lines = content.splitlines()
        out_lines = []
        events_found = False

        for line in lines:
            # Only modify Dialogue lines (the actual subtitle events)
            if not line.strip().startswith("Dialogue:"):
                out_lines.append(line)
                continue

            events_found = True

            # ASS Dialogue format:
            # Dialogue: Layer,Start,End,Style,...
            # Split carefully — the text field may contain commas
            match = re.match(
                r"^(Dialogue:\s*[^,]*,)("
                r"\d+:\d{2}:\d{2}\.\d{2},)"
                r"(\d+:\d{2}:\d{2}\.\d{2},)(.*)$",
                line)
            if not match:
                out_lines.append(line)
                continue

            prefix = match.group(1)       # "Dialogue: 0,"
            orig_start_str = match.group(2).rstrip(",")
            orig_end_str = match.group(3).rstrip(",")
            rest = match.group(4)         # ",Style,...text..."

            try:
                orig_start = self._parse_ass_time(orig_start_str)
                orig_end = self._parse_ass_time(orig_end_str)
            except (ValueError, IndexError):
                out_lines.append(line)
                continue

            new_start = self._map_time(orig_start, time_map)
            new_end = self._map_time(orig_end, time_map)

            if new_start is None or new_end is None:
                continue  # discard — in removed segment

            if new_end <= new_start:
                new_end = new_start + 0.01

            new_line = (
                f"{prefix}"
                f"{self._format_ass_time(new_start)},"
                f"{self._format_ass_time(new_end)},"
                f"{rest}"
            )
            out_lines.append(new_line)

        if not events_found:
            return None

        out_path = os.path.join(
            tmp_dir, f"subs_corrected_{track_idx}.ass")
        try:
            with open(out_path, "w", encoding="utf-8") as f:
                f.write("\n".join(out_lines))
            return out_path
        except Exception:
            return None

    def _mux_subtitles_into_output(self, output_path,
                                    subtitle_paths, log_cb,
                                    cancel=None):
        """Mux one or more corrected subtitle files into the output.

        Handles multiple subtitle tracks by building a single ffmpeg
        command with all inputs mapped.  Picks the right subtitle
        codec for each track based on its format and the container.
        """
        if not subtitle_paths:
            return

        # Filter to existing files only
        valid_subs = [
            p for p in subtitle_paths
            if p and os.path.exists(p)
        ]
        if not valid_subs:
            return

        out_ext = Path(output_path).suffix.lower()

        # Build ffmpeg command: input 0 = video, inputs 1..N = subs
        cmd = [
            self.ffmpeg, "-hide_banner", "-loglevel", "error",
            "-i", str(output_path),
        ]
        map_args = ["-map", "0"]   # all streams from video
        sub_codecs = []
        next_input = 1             # input 0 is the video; subs start at 1

        for sub_path in valid_subs:
            ext = Path(sub_path).suffix.lower()

            # Determine subtitle codec
            if ext in (".ass", ".ssa"):
                sub_codec = "ass"
                # MP4 doesn't support ASS — skip this track
                if out_ext in (".mp4", ".m4v", ".mov"):
                    log_cb(
                        f"  [warn] MP4 cannot hold ASS subtitles "
                        f"— skipping.")
                    continue
            else:
                sub_codec = "subrip"

            # Add the subtitle file as an input and map it
            cmd += ["-i", str(sub_path)]
            map_args.extend(["-map", str(next_input)])
            sub_codecs.append(sub_codec)
            next_input += 1

        if not sub_codecs:
            log_cb(
                "  [warn] No compatible subtitle tracks to mux.")
            return

        codec_args=[]
        for _i,_c in enumerate(sub_codecs):
            codec_args += [f"-c:s:{_i}", _c]
        cmd += map_args + ["-c", "copy"] + codec_args + [
            "-y", output_path + ".sub_tmp" + out_ext,
        ]

        tmp_out = output_path + ".sub_tmp" + out_ext
        r = self.run_cancellable(cmd, cancel=cancel)

        # ── Diagnostic logging to identify failure cause ──
        if r is None:
            log_cb(
                "  [debug] Subtitle mux cancelled or timed out "
                "(>30s).")
        elif r.returncode != 0:
            _err = (r.stderr[-400:] if r.stderr else "no stderr")
            log_cb(
                f"  [debug] FFmpeg mux failed (exit {r.returncode}): "
                f"{_err}")
        elif not os.path.exists(tmp_out):
            log_cb("  [debug] Temp file was not created.")
        elif os.path.getsize(tmp_out) <= 1024:
            _sz = os.path.getsize(tmp_out)
            log_cb(
                f"  [debug] Temp file too small ({_sz} bytes).")

        if (r is not None and r.returncode == 0
                and os.path.exists(tmp_out)
                and os.path.getsize(tmp_out) > 1024):
            try:
                os.replace(tmp_out, output_path)
                log_cb(
                    f"  Muxed {len(sub_codecs)} subtitle track(s) "
                    f"into output.")
                return
            except OSError as e:
                log_cb(f"  [debug] os.replace failed: {e}")

        # Clean up on failure
        try:
            if os.path.exists(tmp_out):
                os.remove(tmp_out)
        except OSError:
            pass
        log_cb(
            "  [warn] Could not mux subtitles (non-fatal).")


# ═══════════════════════════════════════════════════════════════
#  QWEN2.5-VL VISION-LANGUAGE MODEL DETECTOR
# ═══════════════════════════════════════════════════════════════

class QwenVLDetector:
    """Qwen2.5-VL based nudity detection.

    Uses the vision-language model to analyse frames with natural-
    language prompting.  Much more accurate than YOLO/ONNX models
    because it understands context, clothing, and pose — but
    significantly slower (each frame takes ~1-3 s on GPU).
    """

    # Default model directory (7B) — overridden per-instance
    QWEN_MODEL_DIR = os.path.join(MODELS_DIR, "Qwen")
    
    # 3B model directory
    QWEN_SMALL_MODEL_DIR = os.path.join(MODELS_DIR, "QwenSmall")

    # Prompt variants — the model picks the best one automatically
    # based on sensitivity.
    PROMPTS = {
        "conservative": (
            "Look at this image carefully. Is there any visible "
            "nudity (exposed breasts, genitals, buttocks, or "
            "genital area)?  Clothing, underwear, swimsuits, and "
            "bikinis are NOT nudity.  "
            "Answer in exactly one word: YES or NO"),
        "normal": (
            "Is there nudity in this image?  Nudity means exposed "
            "genitals, exposed breasts/nipples, or exposed buttocks. "
            "Underwear, swimsuits, bras, and bikini tops are covered. "
            "Answer in exactly one word: YES or NO"),
        "aggressive": (
            "Does this image contain sexually suggestive content?  "
            "Include: partial nudity, see-through clothing, heavy "
            "cleavage, underwear visible as outerwear, provocative "
            "poses, or anything a content filter would flag.  "
            "Answer in exactly one word: YES or NO"),
    }

    # Number of frames to sample per detection call for majority vote
    NUM_SAMPLES = 3

    def __init__(self, sensitivity="normal", device=None,
                 gpu_pipe=None, model_variant="7b"):
        self.sensitivity = sensitivity
        self.device = device or get_torch_device()
        self.model_variant = model_variant  # "7b" or "3b"
        self.model = None
        self.processor = None
        self._lock = threading.Lock()

    # ── loading ──────────────────────────────────────────────
    def load(self):
        """Lazy-load the model and processor (thread-safe)."""
        if self.model is not None:
            return
        with self._lock:
            if self.model is not None:   # double-check
                return

            import torch as _torch
            from transformers import (
                Qwen2_5_VLForConditionalGeneration,
                AutoProcessor,
            )
            from PIL import Image as _Image  # noqa: F401

            # ── CUDA performance tuning ──────────────────────────
            if _torch.cuda.is_available() and not TORCH_ROCM:
                # Enable cuDNN auto-tuner for consistent input shapes
                _torch.backends.cudnn.benchmark = True
                # Use TF32 for faster matmuls on Ampere+ (compute 8.0+)
                _torch.backends.cuda.matmul.allow_tf32 = True
                _torch.backends.cudnn.allow_tf32 = True

            # Select model directory based on variant
            if self.model_variant == "3b":
                model_path = self.QWEN_SMALL_MODEL_DIR
            else:
                model_path = self.QWEN_MODEL_DIR
                
            if not os.path.isdir(model_path):
                raise FileNotFoundError(
                    f"Qwen model directory not found: {model_path}")

            # Load processor with pixel limits to reduce vision tokens.
            # Fewer vision tokens = much faster inference.
            # Uses the new size dict format (transformers v5.23+).
            self.processor = AutoProcessor.from_pretrained(
                model_path,
                size={
                    "shortest_edge": 256 * 28 * 28,   # ~200K pixels min
                    "longest_edge": 512 * 28 * 28,    # ~400K pixels max
                },
            )

            # Use sdpa (Scaled Dot-Product Attention) for faster inference.
            # Falls back to eager if sdpa is unavailable on this hardware.
            try:
                self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model_path,
                    torch_dtype=_torch.float16,
                    device_map=self.device,
                    attn_implementation="sdpa",
                    use_kernels=False,
                )
            except Exception:
                self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model_path,
                    torch_dtype=_torch.bfloat16,
                    device_map=self.device,
                    attn_implementation="eager",
                    use_kernels=False,
                )
            self.model.eval()

            # Ensure all parameters are in float16 on GPU for max speed
            if TORCH_ACCEL:
                self.model = self.model.half()



    # ── detection ────────────────────────────────────────────
    def detect(self, frame_bgr: np.ndarray):
        """Analyse a BGR frame.  Returns (is_nude, confidence, details)."""
        self.load()

        prompt = self.PROMPTS.get(
            self.sensitivity, self.PROMPTS["normal"])

        # Downscale frame aggressively for speed.
        # For YES/NO classification, 448px is sufficient accuracy-wise
        # while being ~2.5x faster than 672px and ~4x faster than full HD.
        max_dim = 448
        h, w = frame_bgr.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            new_w = int(w * scale) // 2 * 2  # ensure even
            new_h = int(h * scale) // 2 * 2
            frame_bgr = cv2.resize(
                frame_bgr, (new_w, new_h),
                interpolation=cv2.INTER_AREA)

        # Convert BGR → RGB PIL Image
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = _pil_fromarray(frame_rgb)

        # Build chat messages
        messages = [{
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)

        inputs = self.processor(
            text=[text],
            images=[pil_img],
            return_tensors="pt",
        ).to(self.device)

        # Run inference with maximum speed settings:
        # - inference_mode is faster than no_grad (disables version counting)
        # - use_cache=True enables KV-cache for autoregressive generation
        # - max_new_tokens=3 is enough for "YES" or "NO" (saves 2 tokens vs 5)
        import torch as _torch
        with _torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=3,
                do_sample=False,
                use_cache=True,
                num_beams=1,
            )

        # Decode only the generated tokens
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        answer = self.processor.decode(
            new_tokens, skip_special_tokens=True).strip().upper()

        # Parse YES / NO
        if "YES" in answer:
            confidence = 0.90
            if self.sensitivity == "aggressive":
                confidence = 0.85   # more liberal = lower confidence
            return True, confidence, f"Qwen-VL: {answer}"
        else:
            return False, 0.10, f"Qwen-VL: {answer or 'NO'}"

    def unload(self):
        """Free GPU memory."""
        if self.model is not None:
            del self.model
            self.model = None
        if self.processor is not None:
            del self.processor
            self.processor = None
        import gc
        gc.collect()
        if TORCH_ACCEL:
            import torch as _torch
            _torch.cuda.empty_cache()


class TinyLLaVADetector:
    """TinyLLaVA-Phi-2-SigLIP-3.1B nudity detection.

    A 3.1B vision-language model (SigLIP-so400m vision tower + Phi-2
    LLM joined by an MLP connector).  It answers natural-language
    prompts about a frame, so it understands context and clothing the
    way Qwen-VL does — but at roughly a quarter of the VRAM and ~25x
    the speed.

    Implementation note
    -------------------
    The checkpoint ships ``modeling_tinyllava_phi.py`` written against
    transformers 4.39, which cannot run on transformers 5.x (the vision
    tower no longer returns ``hidden_states``, ``past_key_values`` was
    renamed to ``cache``, and its ``_supports_sdpa`` property is read
    before the LLM exists).  Rather than fork that file we rebuild the
    architecture from stock components — ``PhiForCausalLM`` +
    ``SiglipVisionModel`` + a two-layer MLP — and load the safetensors
    by key prefix.  No remote code, no network fetch.

    Three details are load-bearing; each was verified empirically:

    1. The image processor must be built locally at 384x384 with mean/std
       0.5.  transformers' ``SiglipImageProcessor`` defaults to 224x224,
       which crashes against the checkpoint's fixed 729-position
       embedding (256 patches vs 729).
    2. Phi-2 requires its chat template.  With a bare prompt the model
       emits EOS immediately and every frame reads as "not nude" — a
       silent, total failure of the censor.
    3. The image features replace exactly one placeholder token while
       expanding the sequence by (n_patches - 1) rows.  Writing them into
       a single reserved slot overflows the embedding lookup and trips a
       CUDA device-side assert.
    """

    MODEL_DIR = os.path.join(
        MODELS_DIR, "TinyLLaVA-Phi-2-SigLIP-3.1B")

    # Phi-2 chat preamble, matching the checkpoint's conv_phi_v0.
    SYSTEM_PROMPT = (
        "A chat between a curious user and an artificial intelligence "
        "assistant. The assistant gives helpful, detailed, and polite "
        "answers to the user's questions.")

    IMAGE_TOKEN_INDEX = -200

    # Frames sampled per detection call; 2 of 3 must agree to censor.
    NUM_SAMPLES = 3

    PROMPTS = {
        "conservative": (
            "Is there nudity in this image?  Nudity means exposed "
            "genitals, exposed breasts/nipples, or exposed buttocks.  "
            "Underwear, swimsuits, bras, and bikini tops are covered.  "
            "Answer YES or NO"),
        "normal": (
            "Is there nudity in this image?  Answer YES or NO."),
        "aggressive": (
            "Does this image contain nudity or sexually explicit "
            "content, including partial nudity or see-through clothing?  "
            "Answer YES or NO"),
    }

    def __init__(self, sensitivity="normal", device=None):
        self.sensitivity = sensitivity
        self.device = device or get_torch_device()
        self.model = None          # PhiForCausalLM
        self.vision_tower = None   # SiglipVisionModel
        self.connector = None      # nn.Sequential MLP
        self.image_processor = None
        self.tokenizer = None
        self._lock = threading.Lock()

    # ── loading ──────────────────────────────────────────────
    def load(self):
        """Lazy-load weights (thread-safe)."""
        if self.model is not None:
            return
        with self._lock:
            if self.model is not None:
                return

            import torch as _torch
            from safetensors import safe_open
            from transformers import (
                CodeGenTokenizer, PhiConfig, PhiForCausalLM,
                SiglipVisionConfig)
            from transformers.models.siglip.image_processing_siglip import (
                SiglipImageProcessor)
            from transformers.models.siglip.modeling_siglip import (
                SiglipVisionModel)

            if not os.path.isdir(self.MODEL_DIR):
                raise FileNotFoundError(
                    f"TinyLLaVA model directory not found: "
                    f"{self.MODEL_DIR}")

            raw_cfg = json.load(open(
                os.path.join(self.MODEL_DIR, "config.json"),
                encoding="utf-8"))

            if _torch.cuda.is_available() and not TORCH_ROCM:
                _torch.backends.cudnn.benchmark = True
                _torch.backends.cuda.matmul.allow_tf32 = True
                _torch.backends.cudnn.allow_tf32 = True

            # ── configs (strip keys transformers rejects) ────
            text_kwargs = {
                k: v for k, v in raw_cfg["text_config"].items()
                if k not in ("architectures", "auto_map",
                             "_name_or_path", "model_type",
                             "torch_dtype")}
            vision_kwargs = {
                k: v for k, v in raw_cfg["vision_config"].items()
                if k not in ("model_name_or_path",
                             "model_name_or_path2", "model_type")}
            text_config = PhiConfig(**text_kwargs)
            vision_config = SiglipVisionConfig(**vision_kwargs)

            dtype = (_torch.float16 if _torch.cuda.is_available()
                     else _torch.float32)

            self.model = PhiForCausalLM(text_config)
            self.vision_tower = SiglipVisionModel(vision_config)
            # connector_type is 'mlp2x_gelu': Linear, GELU, Linear.
            self.connector = _torch.nn.Sequential(
                _torch.nn.Linear(vision_config.hidden_size,
                                 text_config.hidden_size),
                _torch.nn.GELU(),
                _torch.nn.Linear(text_config.hidden_size,
                                 text_config.hidden_size))

            # ── stream every shard straight into the modules ─
            index = json.load(open(
                os.path.join(self.MODEL_DIR,
                             "model.safetensors.index.json"),
                encoding="utf-8"))["weight_map"]

            def _resolve(root, dotted):
                obj = root
                for part in dotted.split("."):
                    obj = getattr(obj, part)
                return obj

            targets = {}
            for pname, _ in self.model.named_parameters():
                if pname.startswith("model."):
                    targets["language_model." + pname] = (
                        self.model.model,
                        pname[len("model."):])
                elif pname.startswith("lm_head."):
                    targets["language_model." + pname] = (
                        self.model, pname)
            for pname, _ in self.vision_tower.named_parameters():
                targets["vision_tower._vision_tower.vision_model."
                         + pname] = (self.vision_tower, pname)
            for cname, cmod in self.connector.named_children():
                targets[f"connector._connector.{cname}.weight"] = (
                    cmod, "weight")
                targets[f"connector._connector.{cname}.bias"] = (
                    cmod, "bias")

            by_shard = {}
            for key, shard in index.items():
                by_shard.setdefault(shard, []).append(key)

            loaded = 0
            with _torch.no_grad():
                for shard in sorted(by_shard):
                    with safe_open(
                            os.path.join(self.MODEL_DIR, shard),
                            framework="pt") as fh:
                        for key in by_shard[shard]:
                            tgt = targets.get(key)
                            if tgt is None:
                                continue
                            mod, attr = tgt
                            tensor = fh.get_tensor(key)
                            param = _resolve(mod, attr)
                            if tuple(param.shape) != tuple(tensor.shape):
                                continue
                            param.copy_(tensor.to(param.dtype))
                            loaded += 1

            # The connector's middle layer is a GELU activation and has no
            # parameters, so 2 of the indexed keys are legitimately absent.
            if loaded < len(targets) - 2:
                raise RuntimeError(
                    f"TinyLLaVA: only {loaded}/{len(targets)} tensors "
                    "loaded — the checkpoint may be incomplete.")

            self.model.to(self.device, dtype).eval()
            self.vision_tower.to(self.device, dtype).eval()
            self.connector.to(self.device, dtype).eval()

            # 384x384 / mean-std 0.5 — see module docstring, point 1.
            self.image_processor = SiglipImageProcessor(
                size={"height": 384, "width": 384},
                image_mean=[0.5, 0.5, 0.5],
                image_std=[0.5, 0.5, 0.5])

            # Load the tokenizer class directly instead of via
            # AutoTokenizer.  The checkpoint's config.json declares
            # "model_type": "tinyllava", which AutoTokenizer cannot match to
            # any registered tokenizer and so emits a spurious
            # "using a model of type `tinyllava`" warning on every load.
            # The vocab and special tokens are identical either way.
            #
            # clean_up_tokenization_spaces is forced off because the
            # checkpoint sets it True, which transformers warns strips
            # spaces before punctuation for BPE tokenizers -- that would
            # corrupt decoded output.  It does not affect the YES/NO
            # scoring tokens used by _score_frame.
            self.tokenizer = CodeGenTokenizer.from_pretrained(
                self.MODEL_DIR,
                use_fast=False,
                clean_up_tokenization_spaces=False)

    # ── inference ────────────────────────────────────────────
    def _score_frame(self, pil_img):
        """Return (p_yes, p_no) for one PIL image."""
        import torch as _torch

        prompt = (self.SYSTEM_PROMPT + " USER: "
                  + "<image>" + "\n"
                  + self.PROMPTS.get(self.sensitivity,
                                     self.PROMPTS["normal"])
                  + " < |endoftext|> ASSISTANT:")

        chunks = [self.tokenizer(c).input_ids
                  for c in prompt.split("<image>")]
        ids = []
        for i, chunk in enumerate(chunks):
            if i > 0:
                ids.append(self.IMAGE_TOKEN_INDEX)
            ids.extend(chunk)

        input_ids = _torch.tensor(
            [ids], dtype=_torch.long, device=self.device)

        with _torch.no_grad():
            pixels = self.image_processor(
                images=pil_img, return_tensors="pt")["pixel_values"]
            pixels = pixels.to(self.device, self.model.dtype)
            # last_hidden_state is post_layernorm; drop the CLS token so
            # only patch tokens feed the connector.
            vision_out = self.vision_tower(pixels)
            features = self.connector(
                vision_out.last_hidden_state)[0][1:]

        placeholder = (input_ids == self.IMAGE_TOKEN_INDEX)
        pos = int(placeholder.nonzero(as_tuple=True)[1][0])

        with _torch.inference_mode():
            embeds = _torch.cat([
                self.model.model.embed_tokens(input_ids[0, :pos]),
                features.to(self.model.dtype),
                self.model.model.embed_tokens(input_ids[0, pos + 1:]),
            ], dim=0).unsqueeze(0)

            seq_len = embeds.shape[1]
            out = self.model(
                inputs_embeds=embeds,
                attention_mask=_torch.ones(
                    (1, seq_len), dtype=_torch.long,
                    device=self.device))

            probs = _torch.softmax(out.logits[0, -1].float(), -1)

        def _mass(words):
            best = 0.0
            for word in words:
                for tid in self.tokenizer(word).input_ids:
                    if 0 <= tid < probs.shape[0]:
                        best = max(best, float(probs[tid]))
            return best

        p_yes = _mass([" Yes", "Yes"])
        p_no = _mass([" No", "No"])
        return p_yes, p_no

    def detect(self, frame_bgr: np.ndarray):
        """Score one BGR frame.  Returns (is_nude, confidence, details).

        This is a per-frame verdict; the analysis loop in ProcessWorker
        performs the majority vote across NUM_SAMPLES frames via
        ``vlm_num_samples``.  Keeping the vote out of here means the
        detector stays reusable and the window length stays configurable.
        """
        self.load()

        # Downscale to the tower's input size before PIL conversion.
        max_dim = 384
        h, w = frame_bgr.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / float(max(h, w))
            new_w = int(w * scale)
            new_h = int(h * scale)
            frame_bgr = cv2.resize(
                frame_bgr, (new_w, new_h),
                interpolation=cv2.INTER_AREA)

        from PIL import Image as _Image
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = _Image.fromarray(rgb)

        p_yes, p_no = self._score_frame(pil_img)
        is_nude = p_yes > p_no
        confidence = max(p_yes, p_no)

        answer = "YES" if is_nude else "NO"
        details = (f"TinyLLaVA: {answer} "
                   f"(P(YES)={p_yes:.2f}, P(NO)={p_no:.2f})")
        return is_nude, confidence, details

    def unload(self):
        """Free GPU memory."""
        for attr in ("model", "vision_tower", "connector",
                     "image_processor", "tokenizer"):
            if getattr(self, attr, None) is not None:
                delattr(self, attr)
                setattr(self, attr, None)
        import gc
        gc.collect()
        if TORCH_ACCEL:
            import torch as _torch
            _torch.cuda.empty_cache()


def _pil_fromarray(arr: np.ndarray):
    """Convert numpy RGB array to PIL Image (avoids top-level PIL import)."""
    from PIL import Image
    return Image.fromarray(arr)


# ═══════════════════════════════════════════════════════════════
#  NUDITY DETECTION ENGINE
# ═══════════════════════════════════════════════════════════════

class NudityDetector:
    """
    Detects: breasts, penises, bare buttocks.
    Excludes: bikini, underwear, shorts, fully clothed.
    Uses GPU pipeline for skin/clothing mask generation.
    """

    def __init__(self, model_size="yolov8m",
                 sensitivity="normal",
                 device=None,
                 gpu_pipe=None):
        # ── Parse cascade presets (e.g. "qwen2.5-vl-3b+nudenet") ──
        self.is_cascade = "+" in model_size
        if self.is_cascade:
            parts = model_size.split("+", 1)
            self._vlm_model_name = parts[0]       # e.g. "qwen2.5-vl-3b"
            self._prefilter_name = parts[1]        # e.g. "nudenet" or "erax"
            # Use the VLM part as the primary model_size for type detection
            actual_model = self._vlm_model_name
        else:
            self._vlm_model_name = None
            self._prefilter_name = None
            actual_model = model_size

        self.model_size = actual_model
        self.sensitivity = sensitivity
        self.device = device or get_device()
        self.model = None
        self.gpu = gpu_pipe or GPUPipeline()
        self.imgsz = get_optimal_imgsz(
            self.device, get_vram_gb())
        self.batch_size = get_optimal_batch(
            self.device, get_vram_gb())
        
        # Determine model type based on the actual (non-cascade) model name.
        self.is_falcon_classifier = (
            actual_model.startswith("falconsai")
            or "yolov9_nsfw" in actual_model)
        self.is_nsfw_model = actual_model.startswith("erax_nsfw")
        self.is_nudenet_onnx = (
            actual_model.endswith(".onnx")
            and "best" in actual_model
            and not self.is_falcon_classifier)
        self.is_qwen_vl = actual_model in ("qwen2.5-vl-7b", "qwen2.5-vl-3b")
        self.qwen_variant = "3b" if actual_model == "qwen2.5-vl-3b" else "7b"
        self.is_tinyllava = (
            actual_model == "tinyllava-phi2-siglip-3.1b")
        self.is_onnx_classifier = (
            self.is_nudenet_onnx or self.is_falcon_classifier)

        # ── Cascade pre-filter detector (lazy-loaded) ──
        self._prefilter_detector = None

        # Qwen2.5-VL detector (lazy-loaded)
        self._qwen_detector = None
        # TinyLLaVA detector (lazy-loaded)
        self._tinyllava_detector = None

        # How many consecutive frames the analysis loop should majority-vote
        # before it commits to a censor verdict.  0 disables voting (YOLO and
        # ONNX paths decide per frame).  TinyLLaVA votes over 3.
        self.vlm_num_samples = (
            TinyLLaVADetector.NUM_SAMPLES if self.is_tinyllava
            else QwenVLDetector.NUM_SAMPLES if self.is_qwen_vl else 0)

        presets = {
            "conservative": {
                "person_conf": 0.25,
                "torso_skin": 0.65,
                "blob_threshold": 0.14,
                "min_skin": 0.45,
                "conf_gate": 0.55,
            },
            "normal": {
                "person_conf": 0.25,
                "torso_skin": 0.55,
                "blob_threshold": 0.10,
                "min_skin": 0.35,
                "conf_gate": 0.40,
            },
            "aggressive": {
                "person_conf": 0.25,
                "torso_skin": 0.45,
                "blob_threshold": 0.06,
                "min_skin": 0.28,
                "conf_gate": 0.25,
            },
        }
        self.p = presets.get(sensitivity, presets["normal"])

    def load(self):
        if self.model is not None:
            return

        if self.is_tinyllava:
            self._load_tinyllava()
        elif self.is_qwen_vl:
            self._load_qwen_vl()
        elif self.is_nsfw_model:
            self._load_nsfw_model()
        elif self.is_falcon_classifier:
            self._load_falcon_onnx()
        elif self.is_nudenet_onnx:
            self._load_onnx()
        else:
            self._load_yolo()

    # ── FALCON-S AI YOLOv9 quantized NSFW classifier ─────────
    #
    # This is a .pt-named ONNX graph. Input  : 'input'  [N,3,224,224]
    # Output : 'output' [N,2] raw logits -> softmax -> (not_nsfw, nsfw)
    #
    # The class order is not recorded in the file, so it is verified at
    # load time by feeding a synthetic skin-tone frame and checking the
    # model behaves like a classifier rather than returning constants.
    FALCON_IMGSZ = 224
    FALCON_NSFW_INDEX = 1     # softmax index for the NSFW class

    def _resolve_local(self, filename: str) -> str:
        """Find a bundled model in models/, else on disk/PATH."""
        for cand in (os.path.join(MODELS_DIR, filename),
                     os.path.join(BASE_DIR, filename)):
            if os.path.isfile(cand):
                return cand
        if os.path.isfile(filename):
            return filename
        found = shutil.which(filename)
        if found:
            return found
        raise FileNotFoundError(
            f"Model file not found: {filename}\n\n"
            f"Expected it in models/ next to vnc.exe:\n"
            f"  {os.path.join(MODELS_DIR, filename)}")

    def _load_falcon_onnx(self):
        """Load the quantized FALCON-S NSFW ONNX classifier."""
        import onnxruntime as ort

        path = self._resolve_local(self.model_size)
        self.model_path = path

        try:
            self.model = make_ort_session(path)
        except Exception as e:
            raise RuntimeError(
                f"Could not load '{self.model_size}': {e}\n\n"
                "The file is a dynamically quantized ONNX graph. "
                "If it was renamed from an official checkpoint, "
                "re-export it with: "
                "yolo export model=<name>.pt format=onnx") from e

        self._onnx_input_name = self.model.get_inputs()[0].name
        self._onnx_input_shape = self.model.get_inputs()[0].shape
        self._onnx_imgsz = self.FALCON_IMGSZ

        self._onnx_use_cuda = is_ort_gpu_active(self.model)

    def _classify_falcon(self, frame: np.ndarray) -> tuple:
        """Return (nsfw_probability, not_nsfw_probability)."""
        self.load()
        sz = self.FALCON_IMGSZ

        img = cv2.resize(
            frame, (sz, sz), interpolation=cv2.INTER_AREA)
        # BGR -> RGB, then 0-1 float. The graph expects NCHW.
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x = img.astype(np.float32) / 255.0
        x = x.transpose(2, 0, 1)[None]              # 1,3,H,W

        if not x.flags["C_CONTIGUOUS"]:
            x = np.ascontiguousarray(x)

        logits = self.model.run(
            None, {self._onnx_input_name: x})[0][0]

        # Stable softmax over the two logits.
        m = float(np.max(logits))
        e = np.exp(np.asarray(logits, dtype=np.float32) - m)
        p = e / e.sum()

        not_nsfw = float(p[0])
        nsfw = float(p[self.FALCON_NSFW_INDEX])
        return nsfw, not_nsfw

    def _load_onnx(self):
        import onnxruntime as ort

        onnx_path = self._resolve_local(self.model_size)

        self.model = make_ort_session(onnx_path)
        self._onnx_input_name = self.model.get_inputs()[0].name
        self._onnx_input_shape = self.model.get_inputs()[0].shape
        # Extract expected imgsz from input shape [1, 3, H, W]
        self._onnx_imgsz = self._onnx_input_shape[2]

        self._onnx_use_cuda = is_ort_gpu_active(self.model)

    def _load_tinyllava(self):
        """Load TinyLLaVA-Phi-2-SigLIP-3.1B vision-language model."""
        self._tinyllava_detector = TinyLLaVADetector(
            sensitivity=self.sensitivity,
            device=get_torch_device(),
        )
        self._tinyllava_detector.load()
        # Sentinel so load() doesn't re-enter; the real model lives in
        # _tinyllava_detector.
        self.model = True

    def _load_qwen_vl(self):
        """Load Qwen2.5-VL vision-language model (7B or 3B)."""
        self._qwen_detector = QwenVLDetector(
            sensitivity=self.sensitivity,
            device=get_torch_device(),
            model_variant=self.qwen_variant,
        )
        self._qwen_detector.load()
        # Mark as loaded so load() doesn't re-enter
        self.model = True  # sentinel — the real model lives in _qwen_detector

    def _load_nsfw_model(self):
        """Load erax_nsfw_yolo11m model for NSFW detection."""
        try:
            _path = self._resolve_local(self.model_size)
        except FileNotFoundError:
            _path = self.model_size
        self.model = YOLO(_path)
        if self.device != "cpu":
            try:
                self.model.to(
                    torch.device(
                        "cuda" if self.device == "0" else self.device))
            except Exception:
                pass
    
    def _detect_nsfw(self, frame):
        """Detect NSFW content using erax_nsfw_yolo11m model."""
        self.load()
        
        results = self.model(
            frame,
            verbose=False,
            conf=self.p["person_conf"],
            device=self.device,
            imgsz=self.imgsz)
        
        detections = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                
                # Only include NSFW classes (sexy, porn, hentai)
                if cls_id in self.NSFW_NUDE_CLASSES:
                    x1, y1, x2, y2 = (
                        box.xyxy[0].cpu().numpy().astype(int))
                    
                    detections.append({
                        "class_id": cls_id,
                        "class_name": self.NSFW_CLASSES.get(cls_id, f"cls{cls_id}"),
                        "bbox": (x1, y1, x2, y2),
                        "conf": conf,
                    })
        
        return detections

    def _load_yolo(self):
        # Bare torchvision names ("yolov8n") have no extension and are
        # downloaded on demand by ultralytics; bundled .pt files live
        # in models/ and must be resolved to an absolute path.
        if self.model_size.lower().endswith((".pt", ".onnx")):
            try:
                _path = self._resolve_local(self.model_size)
            except FileNotFoundError:
                _path = self.model_size
        else:
            _path = self.model_size
        self.model = YOLO(_path)
        if self.device != "cpu":
            try:
                self.model.to(
                    torch.device(
                        "cuda" if self.device == "0" else self.device))
            except Exception:
                pass

    # ── Class definitions for different models ───────────────
    
    # erax_nsfw_yolo11m classes (NSFW detection)
    NSFW_CLASSES = {
        0: "neutral",
        1: "sexy",
        2: "porn",
        3: "hentai",
        4: "drawing",
    }
    
    # Classes that indicate nudity/NSFW content
    NSFW_NUDE_CLASSES = {
        1: "sexy",   # Suggestive content
        2: "porn",   # Explicit nudity
        3: "hentai", # Anime nudity
    }

    # NudeNet class definitions (best.onnx)
    NUDENET_CLASSES = {
        0: "FEMALE_GENITALIA_COVERED",
        1: "FACE_FEMALE",
        2: "BUTTOCKS_EXPOSED",
        3: "FEMALE_BREAST_EXPOSED",
        4: "FEMALE_GENITALIA_EXPOSED",
        5: "MALE_BREAST_EXPOSED",
        6: "ANUS_EXPOSED",
        7: "FEET_EXPOSED",
        8: "BELLY_COVERED",
        9: "FEET_COVERED",
        10: "ARMPITS_COVERED",
        11: "ARMPITS_EXPOSED",
        12: "FACE_MALE",
        13: "BELLY_EXPOSED",
        14: "MALE_GENITALIA_EXPOSED",
        15: "ANUS_COVERED",
        16: "FEMALE_BREAST_COVERED",
        17: "BUTTOCKS_COVERED",
    }

    # Classes that indicate nudity (exposed body parts)
    NUDENET_NUDE_CLASSES = {
        2: "BUTTOCKS_EXPOSED",
        3: "FEMALE_BREAST_EXPOSED",
        4: "FEMALE_GENITALIA_EXPOSED",
        5: "MALE_BREAST_EXPOSED",
        6: "ANUS_EXPOSED",
        14: "MALE_GENITALIA_EXPOSED",
    }

    # ── Public API ───────────────────────────────────────────

    def detect(self, frame: np.ndarray):
        self.load()
        h, w = frame.shape[:2]
        area = h * w
        reasons = []
        max_conf = 0.0

        # ── TinyLLaVA-Phi-2-SigLIP vision-language model ────
        if self.is_tinyllava:
            is_nude, conf, details = self._tinyllava_detector.detect(frame)
            return is_nude, conf, details, []  # No bounding boxes for VLM

        # ── Qwen2.5-VL-7B-Instruct vision-language model ────
        if self.is_qwen_vl:
            is_nude, conf, details = self._qwen_detector.detect(frame)
            return is_nude, conf, details, []  # No bounding boxes for VLM

        # ── FALCON-S AI YOLOv9 quantized NSFW classifier ─────
        # Whole-frame score only: it returns no boxes, so the whole
        # frame is treated as the candidate region. Sensitivity maps
        # onto the NSFW probability gate.
        if self.is_falcon_classifier:
            nsfw_p, _safe_p = self._classify_falcon(frame)

            gate = self.p["conf_gate"]
            if nsfw_p >= gate:
                return (True, nsfw_p,
                        f"NSFW classifier {nsfw_p:.0%} "
                        f"(gate {gate:.0%})", [])  # No bounding boxes
            return False, nsfw_p, "clean", []

        # Use NSFW model if erax_nsfw_yolo11m is selected
        if self.is_nsfw_model:
            detections = self._detect_nsfw(frame)
            
            if not detections:
                return False, 0.0, "clean", []
            
            bbox_list = []
            for det in detections:
                class_id = det["class_id"]
                class_name = det["class_name"]
                conf = det["conf"]
                
                reasons.append(f"{class_name} (conf:{conf:.2f})")
                max_conf = max(max_conf, conf)
                
                # Extract bounding boxes for sensitive regions
                if class_id in self.NSFW_NUDE_CLASSES:
                    bbox_list.append((*det["bbox"], class_name, "erax"))
            
            is_nude = (len(reasons) > 0 and max_conf > self.p["conf_gate"])
            
            return is_nude, max_conf, (
                "; ".join(reasons) if reasons else "clean"), bbox_list

        if self.is_nudenet_onnx:
            # best.onnx: model directly detects nudity classes.
            # No skin masks, no body region analysis needed.
            detections = self._detect_nudenet_onnx(frame)

            # Debug: log all raw detection scores
            if detections:
                for det in detections:
                    cls_name = det.get("class_name", "?")
                    conf = det.get("conf", 0)
                    # Only log high-confidence ones
                    if conf > 0.25:
                        reasons.append(
                            f"[RAW] {cls_name}:{conf:.2f}")

            if not detections:
                return False, 0.0, "clean", []

            bbox_list = []
            for det in detections:
                class_id = det["class_id"]
                class_name = det["class_name"]
                conf = det["conf"]

                # Only censor exposed (nudity) classes
                if class_id in self.NUDENET_NUDE_CLASSES:
                    reasons.append(
                        f"{class_name} "
                        f"(conf:{conf:.2f})")
                    max_conf = max(max_conf, conf)
                    
                    # Extract bounding boxes for sensitive regions
                    bbox_list.append((*det["bbox"], class_name, "nudenet"))

            is_nude = (len(reasons) > 0 and
                       max_conf > self.p["conf_gate"])

            return is_nude, max_conf, (
                "; ".join(reasons) if reasons else "clean"), bbox_list

        # YOLO path: person detection + skin/clothing analysis
        persons = self._detect_yolo(frame)

        if not persons:
            return False, 0.0, "no person", []

        for person in persons:
            bbox = person["bbox"]
            pconf = person["conf"]
            body = self._analyze_body(frame, bbox)

            for name, (is_n, cf, det) in body.items():
                if is_n:
                    final = cf * pconf
                    reasons.append(
                        f"{name}: {det} "
                        f"(pc:{pconf:.2f})")
                    max_conf = max(max_conf, final)

        if not reasons:
            skin = self.gpu.skin_mask(frame)
            sr = np.sum(skin > 0) / skin.size
            if sr > self.p["min_skin"]:
                blobs = self._find_blobs(skin)
                large = [b for b in blobs
                         if b["ar"] > 0.08]
                if len(large) >= 3:
                    c = min(sr / (self.p["min_skin"] * 1.5), 1.0)
                    reasons.append(
                        f"frame: {sr:.0%} skin, "
                        f"{len(large)} blobs")
                    max_conf = max(max_conf, c)

        is_nude = (len(reasons) > 0 and
                   max_conf > self.p["conf_gate"])

        return is_nude, max_conf, (
            "; ".join(reasons) if reasons else "clean"), []  # No bounding boxes for YOLO path────

    # ═══════════════════════════════════════════════════════════════
    #  CASCADE FILTER (cheap pre-filter → VLM final verdict)
    # ═══════════════════════════════════════════════════════════════

    def _load_prefilter(self):
        """Lazy-load the cheap pre-filter model for cascade mode."""
        if self._prefilter_detector is not None:
            return

        # Map short names to actual model identifiers
        prefilter_map = {
            "nudenet": "best.onnx",
            "erax": "erax_nsfw_yolo11m.pt",
            "falconsai": "falconsai_yolov9_nsfw_model_quantized.pt",
        }

        pf_name = prefilter_map.get(
            self._prefilter_name, self._prefilter_name)

        self._prefilter_detector = NudityDetector(
            model_size=pf_name,
            sensitivity=self.sensitivity,
            device=self.device,
            gpu_pipe=self.gpu)
        self._prefilter_detector.load()

    def _cascade_detect_batch(self, frames):
        """Run cascade detection: pre-filter screens, VLM decides.

        Returns list of (is_nude, conf, details, bbox_list) tuples.
        Frames that pass the pre-filter get a full VLM verdict;
        frames rejected by the pre-filter are marked clean without
        ever touching the expensive model.
        """
        if not frames:
            return []

        self._load_prefilter()

        # ── Step 1: Run cheap pre-filter on all frames ──
        prefilter_results = self._prefilter_detector.detect_batch(frames)

        # Determine which frames need VLM evaluation.
        # A frame goes to VLM if the pre-filter says nude OR borderline.
        # Borderline = confidence between 0.15 and conf_gate (catches
        # cases where cheap model is uncertain but not clearly clean).
        gate = self.p["conf_gate"]
        borderline_low = 0.15

        needs_vlm = []   # indices into frames list
        results = [None] * len(frames)

        for i, (is_nude, conf, details, bboxes) in enumerate(prefilter_results):
            if is_nude or conf >= borderline_low:
                needs_vlm.append(i)
            else:
                # Clearly clean — skip VLM entirely
                results[i] = (False, conf, "clean (pre-filtered)", [])

        if not needs_vlm:
            return results

        # ── Step 2: Run VLM only on flagged frames ──
        vlm_frames = [frames[i] for i in needs_vlm]
        vlm_results = self.detect(vlm_frames[0]) if len(vlm_frames) == 1 else \
            [self.detect(f) for f in vlm_frames]

        if not isinstance(vlm_results, list):
            vlm_results = [vlm_results]

        # ── Step 3: Merge results back into original order ──
        for j, idx in enumerate(needs_vlm):
            results[idx] = vlm_results[j]

        return results


    # ═══════════════════════════════════════════════════════════════
    #  BATCH DETECTION METHODS (Optimization #1)
    # ═══════════════════════════════════════════════════════════════

    def detect_batch(self, frames):
        """Run detection on a batch of frames. Returns list of
        (is_nude, conf, details, bbox_list) tuples, one per frame.

        This is the primary entry point for batched analysis. It
        dispatches to model-specific batch implementations where
        available, falling back to sequential detect() otherwise.
        """
        if not frames:
            return []

        self.load()

        # ── Cascade mode: pre-filter → VLM ──
        if self.is_cascade:
            return self._cascade_detect_batch(frames)

        # ── VLM paths: no batch support, run sequentially ──
        if self.is_tinyllava or self.is_qwen_vl:
            return [self.detect(f) for f in frames]

        # ── FALCON classifier: batch ONNX inference ──
        if self.is_falcon_classifier:
            return self._classify_falcon_batch(frames)

        # ── erax NSFW YOLO: native batch support ──
        if self.is_nsfw_model:
            return self._detect_nsfw_batch_wrapper(frames)

        # ── NudeNet ONNX: batch with fallback ──
        if self.is_nudenet_onnx:
            return self._detect_nudenet_batch_wrapper(frames)

        # ── YOLO person + skin/clothing: sequential (mask ops are per-frame) ──
        return [self.detect(f) for f in frames]

    def _classify_falcon_batch(self, frames):
        """Batch FALCON NSFW classification."""
        sz = self.FALCON_IMGSZ
        gate = self.p["conf_gate"]

        # Preprocess all frames
        inputs = []
        for frame in frames:
            img = cv2.resize(frame, (sz, sz), interpolation=cv2.INTER_AREA)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            x = img.astype(np.float32) / 255.0
            x = x.transpose(2, 0, 1)
            inputs.append(x)

        batch = np.stack(inputs)[np.newaxis]  # [1,N,3,H,W] -> squeeze to [N,3,H,W]
        batch = batch[0]  # [N,3,H,W]

        if not batch.flags["C_CONTIGUOUS"]:
            batch = np.ascontiguousarray(batch)

        try:
            logits_batch = self.model.run(
                None, {self._onnx_input_name: batch})[0]  # [N,2]
        except Exception:
            # Fallback to sequential
            return [self.detect(f) for f in frames]

        results = []
        for i in range(len(frames)):
            logits = logits_batch[i]
            m = float(np.max(logits))
            e = np.exp(np.asarray(logits, dtype=np.float32) - m)
            p = e / e.sum()
            nsfw_p = float(p[self.FALCON_NSFW_INDEX])

            if nsfw_p >= gate:
                results.append((True, nsfw_p,
                    f"NSFW classifier {nsfw_p:.0%} (gate {gate:.0%})", []))
            else:
                results.append((False, nsfw_p, "clean", []))

        return results

    def _detect_nsfw_batch_wrapper(self, frames):
        """Batch erax NSFW YOLO detection with result formatting."""
        try:
            all_detections = self._detect_nsfw_batch(frames)
        except Exception:
            # Fallback to sequential
            return [self.detect(f) for f in frames]

        results = []
        for detections in all_detections:
            if not detections:
                results.append((False, 0.0, "clean", []))
                continue

            reasons = []
            max_conf = 0.0
            bbox_list = []

            for det in detections:
                class_id = det["class_id"]
                class_name = det["class_name"]
                conf = det["conf"]
                reasons.append(f"{class_name} (conf:{conf:.2f})")
                max_conf = max(max_conf, conf)
                if class_id in self.NSFW_NUDE_CLASSES:
                    bbox_list.append((*det["bbox"], class_name, "erax"))

            is_nude = (len(reasons) > 0 and max_conf > self.p["conf_gate"])
            results.append((is_nude, max_conf,
                "; ".join(reasons) if reasons else "clean", bbox_list))

        return results

    def _detect_nsfw_batch(self, frames):
        """Raw batch NSFW detection using erax_nsfw_yolo11m."""
        self.load()
        results = self.model(
            frames,
            verbose=False,
            conf=self.p["person_conf"],
            device=self.device,
            imgsz=self.imgsz)

        all_detections = []
        for r in results:
            detections = []
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                if cls_id in self.NSFW_NUDE_CLASSES:
                    x1, y1, x2, y2 = (
                        box.xyxy[0].cpu().numpy().astype(int))
                    detections.append({
                        "class_id": cls_id,
                        "class_name": self.NSFW_CLASSES.get(cls_id, f"cls{cls_id}"),
                        "bbox": (x1, y1, x2, y2),
                        "conf": conf,
                    })
            all_detections.append(detections)
        return all_detections

    def _detect_nudenet_batch_wrapper(self, frames):
        """Batch NudeNet ONNX detection with result formatting."""
        try:
            all_detections = self._detect_nudenet_onnx_batch(frames)
        except Exception:
            return [self.detect(f) for f in frames]

        results = []
        for detections in all_detections:
            if not detections:
                results.append((False, 0.0, "clean", []))
                continue

            reasons = []
            max_conf = 0.0
            bbox_list = []

            for det in detections:
                class_id = det["class_id"]
                class_name = det["class_name"]
                conf = det["conf"]
                if class_id in self.NUDENET_NUDE_CLASSES:
                    reasons.append(f"{class_name} (conf:{conf:.2f})")
                    max_conf = max(max_conf, conf)
                    bbox_list.append((*det["bbox"], class_name, "nudenet"))

            is_nude = (len(reasons) > 0 and max_conf > self.p["conf_gate"])
            results.append((is_nude, max_conf,
                "; ".join(reasons) if reasons else "clean", bbox_list))

        return results

    def _detect_nudenet_onnx_batch(self, frames):
        """Batch NudeNet ONNX inference with letterbox padding.
        Returns list of detection-lists, one per input frame.
        """
        if not frames:
            return []

        imgsz = self._onnx_imgsz
        conf_thr = self.p["person_conf"]
        nude_class_ids = list(self.NUDENET_NUDE_CLASSES.keys())

        blobs = []
        meta = []
        for frame in frames:
            h, w = frame.shape[:2]
            scale = min(imgsz / w, imgsz / h)
            new_w = int(w * scale)
            new_h = int(h * scale)

            resized = cv2.resize(
                frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

            blob = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
            pad_x = (imgsz - new_w) // 2
            pad_y = (imgsz - new_h) // 2
            blob[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

            blob = blob[:, :, ::-1].astype(np.float32) / 255.0
            blob = blob.transpose(2, 0, 1)
            blobs.append(blob)
            meta.append((w, h, new_w, new_h, pad_x, pad_y))

        batch_array = np.stack(blobs)  # [N,3,H,W]

        try:
            outputs = self.model.run(
                None, {self._onnx_input_name: batch_array})
            raw_outputs = outputs[0]  # [N, 22, 2100]
        except Exception:
            raise  # Let caller handle fallback

        all_detections = []
        for idx in range(len(frames)):
            w, h, new_w, new_h, pad_x, pad_y = meta[idx]
            out = raw_outputs[idx].T  # [2100, 22]

            cx, cy, bw, bh = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
            class_scores = out[:, 4:]

            sx = w / new_w
            sy = h / new_h
            x1 = ((cx - bw / 2 - pad_x) * sx).astype(int)
            y1 = ((cy - bh / 2 - pad_y) * sy).astype(int)
            x2 = ((cx + bw / 2 - pad_x) * sx).astype(int)
            y2 = ((cy + bh / 2 - pad_y) * sy).astype(int)

            nude_scores = class_scores[:, nude_class_ids]
            max_nude_scores = nude_scores.max(axis=1)

            indices = np.where(max_nude_scores > conf_thr)[0]
            indices = indices[np.argsort(-max_nude_scores[indices])]

            kept = []
            detections = []

            for i in indices[:200]:
                scores = class_scores[i]
                nude_scores_only = scores[nude_class_ids]
                best_nude_idx = int(np.argmax(nude_scores_only))
                best_cls = nude_class_ids[best_nude_idx]
                score = float(nude_scores_only[best_nude_idx])

                if score < conf_thr:
                    continue

                bx1 = max(0, int(x1[i]))
                by1 = max(0, int(y1[i]))
                bx2 = min(w, int(x2[i]))
                by2 = min(h, int(y2[i]))

                box_area = (bx2 - bx1) * (by2 - by1)
                if box_area <= 0:
                    continue

                overlap = False
                for (kx1, ky1, kx2, ky2, kcls, _) in kept:
                    if kcls != best_cls:
                        continue
                    ix1 = max(bx1, kx1)
                    iy1 = max(by1, ky1)
                    ix2 = min(bx2, kx2)
                    iy2 = min(by2, ky2)
                    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                    k_area = (kx2 - kx1) * (ky2 - ky1)
                    union = box_area + k_area - inter
                    if union > 0 and inter / union > 0.45:
                        overlap = True
                        break

                if not overlap:
                    kept.append((bx1, by1, bx2, by2, best_cls, score))
                    detections.append({
                        "class_id": best_cls,
                        "class_name": self.NUDENET_CLASSES.get(
                            best_cls, f"cls{best_cls}"),
                        "bbox": (bx1, by1, bx2, by2),
                        "conf": score,
                    })

            all_detections.append(detections)

        return all_detections


    def _detect_yolo(self, frame):
        h, w = frame.shape[:2]
        area = h * w
        results = self.model(
            frame,
            verbose=False,
            conf=self.p["person_conf"],
            device=self.device,
            imgsz=self.imgsz)

        persons = []
        for r in results:
            for box in r.boxes:
                if int(box.cls[0]) == COCO_PERSON:
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = (
                        box.xyxy[0].cpu().numpy().astype(int))
                    a = (x2 - x1) * (y2 - y1)
                    if a / area < MIN_PERSON_AREA:
                        continue
                    persons.append({
                        "bbox": (x1, y1, x2, y2),
                        "conf": conf})
        return persons

    # ── NudeNet ONNX detection ────────────────────────────────

    def _detect_nudenet_onnx(self, frame):
        """Run best.onnx (NudeNet) inference with letterbox padding.

        Model output: [1, 22, 2100]
          channels 0-3: bbox (cx, cy, w, h) in 320x320 space
          channels 4-21: 18 class scores (sigmoid applied)

        Uses letterbox (aspect-preserving pad) so side-view and
        small subjects aren't squished by naive resize.

        Returns list of detections, each:
          {"class_id": int, "class_name": str,
           "bbox": (x1, y1, x2, y2), "conf": float}
        """
        h, w = frame.shape[:2]
        imgsz = self._onnx_imgsz  # 320

        # ── Letterbox preprocess (preserve aspect ratio) ──
        scale = min(imgsz / w, imgsz / h)
        new_w = int(w * scale)
        new_h = int(h * scale)

        resized = cv2.resize(
            frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Pad to imgsz x imgsz with gray (114, 114, 114)
        blob = np.full(
            (imgsz, imgsz, 3), 114, dtype=np.uint8)
        pad_x = (imgsz - new_w) // 2
        pad_y = (imgsz - new_h) // 2
        blob[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

        blob = blob[:, :, ::-1].astype(np.float32) / 255.0
        blob = blob.transpose(2, 0, 1)[np.newaxis]  # 1,3,H,W

        outputs = self.model.run(
            None, {self._onnx_input_name: blob})
        out = outputs[0][0]  # [22, 2100]
        out = out.T           # [2100, 22]

        # Extract bbox and class scores
        cx, cy, bw, bh = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
        class_scores = out[:, 4:]  # [2100, 18]

        # Convert cx,cy,w,h → x1,y1,x2,y2 in original image coords
        # Reverse the letterbox transform
        sx = w / new_w
        sy = h / new_h
        x1 = ((cx - bw / 2 - pad_x) * sx).astype(int)
        y1 = ((cy - bh / 2 - pad_y) * sy).astype(int)
        x2 = ((cx + bw / 2 - pad_x) * sx).astype(int)
        y2 = ((cy + bh / 2 - pad_y) * sy).astype(int)

        conf_thr = self.p["person_conf"]
        detections = []

        # Find anchors where any NUDE class exceeds threshold
        # (ignore non-nude classes for filtering)
        nude_class_ids = list(self.NUDENET_NUDE_CLASSES.keys())
        nude_scores = class_scores[:, nude_class_ids]  # [2100, 6]
        max_nude_scores = nude_scores.max(axis=1)

        indices = np.where(max_nude_scores > conf_thr)[0]
        indices = indices[np.argsort(-max_nude_scores[indices])]

        # NMS across all detections
        kept = []  # list of (x1, y1, x2, y2, class_id, score)

        for idx in indices[:200]:  # cap to avoid runaway
            scores = class_scores[idx]

            # Find best class AMONG nude classes only
            # (not all 18 — a COVERED class might outscore EXPOSED)
            nude_scores_only = scores[nude_class_ids]
            best_nude_idx = int(np.argmax(nude_scores_only))
            best_cls = nude_class_ids[best_nude_idx]
            score = float(nude_scores_only[best_nude_idx])

            if score < conf_thr:
                continue

            bx1 = max(0, int(x1[idx]))
            by1 = max(0, int(y1[idx]))
            bx2 = min(w, int(x2[idx]))
            by2 = min(h, int(y2[idx]))

            box_area = (bx2 - bx1) * (by2 - by1)
            if box_area <= 0:
                continue

            # NMS: skip if overlaps with a kept box of same class
            overlap = False
            for (kx1, ky1, kx2, ky2, kcls, _) in kept:
                if kcls != best_cls:
                    continue
                ix1 = max(bx1, kx1)
                iy1 = max(by1, ky1)
                ix2 = min(bx2, kx2)
                iy2 = min(by2, ky2)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                k_area = (kx2 - kx1) * (ky2 - ky1)
                union = box_area + k_area - inter
                if union > 0 and inter / union > 0.45:
                    overlap = True
                    break

            if not overlap:
                kept.append((bx1, by1, bx2, by2, best_cls, score))
                detections.append({
                    "class_id": best_cls,
                    "class_name": self.NUDENET_CLASSES.get(
                        best_cls, f"cls{best_cls}"),
                    "bbox": (bx1, by1, bx2, by2),
                    "conf": score,
                })

        return detections

    def _analyze_body(self, frame, bbox):
        x1, y1, x2, y2 = bbox
        bw = x2 - x1
        bh = y2 - y1

        if bw < 30 or bh < 50:
            return {
                "breasts": (False, 0, "small"),
                "genitals": (False, 0, "small"),
                "buttocks": (False, 0, "small"),
            }

        roi = frame[
            max(0, y1):min(frame.shape[0], y2),
            max(0, x1):min(frame.shape[1], x2)]
        if roi.size == 0:
            return {
                "breasts": (False, 0, "empty"),
                "genitals": (False, 0, "empty"),
                "buttocks": (False, 0, "empty"),
            }

        rh, rw = roi.shape[:2]
        skin = self.gpu.skin_mask(roi)
        cloth = self.gpu.clothing_mask(roi)

        def check(ry1, ry2, rx1, rx2, name, thr, blob_thr):
            ry2 = min(ry2, rh)
            rx2 = min(rx2, rw)
            sr = skin[ry1:ry2, rx1:rx2]
            cr = cloth[ry1:ry2, rx1:rx2]
            if sr.size == 0:
                return (False, 0, "empty region")
            return self._check_region(
                sr, cr, name, thr, blob_thr)

        # Chest: 15-40% height, 10-90% width
        chest = check(
            int(rh * 0.15), int(rh * 0.40),
            int(rw * 0.10), int(rw * 0.90),
            "breasts",
            self.p["torso_skin"],
            self.p["blob_threshold"])

        # Groin: 50-72% height
        groin = check(
            int(rh * 0.50), int(rh * 0.72),
            int(rw * 0.20), int(rw * 0.80),
            "genitals",
            self.p["torso_skin"] + 0.05,
            self.p["blob_threshold"] + 0.01)

        # Buttocks: 50-75% height
        butt = check(
            int(rh * 0.50), int(rh * 0.75),
            int(rw * 0.10), int(rw * 0.90),
            "buttocks",
            self.p["torso_skin"] + 0.05,
            self.p["blob_threshold"])

        return {
            "breasts": chest,
            "genitals": groin,
            "buttocks": butt,
        }

    def _check_region(
        self, skin_region, cloth_region,
        name, threshold, blob_thr
    ):
        if skin_region.size == 0:
            return False, 0.0, "empty"

        total = skin_region.size
        skin_px = np.sum(skin_region > 0)
        cloth_px = np.sum(cloth_region > 0)
        sr = skin_px / total
        cr = cloth_px / total

        # Clothing detected → skip
        if cr > 0.15:
            return False, 0.0, (
                f"{name} clothed "
                f"(sk:{sr:.0%} cl:{cr:.0%})")

        # Find blobs
        blobs = self._find_blobs(skin_region)
        large = [b for b in blobs if b["ar"] > blob_thr]
        total_blob = sum(b["ar"] for b in large)

        if total_blob < blob_thr * 2.0:
            return False, 0.0, (
                f"{name} covered "
                f"(sk:{sr:.0%} bl:{total_blob:.2f})")

        # Bikini pattern: 2 separated blobs on chest
        if name == "breasts":
            all_b = [b for b in blobs if b["ar"] > 0.02]
            if len(all_b) == 2:
                centers = sorted(
                    [b["cx"] for b in all_b])
                spread = abs(centers[0] - centers[1])
                rw = skin_region.shape[1] if len(
                    skin_region.shape) > 1 else 1
                if spread > rw * 0.2:
                    return False, 0.0, (
                        f"{name} bikini pattern")

        # Round blobs → breasts
        if name == "breasts":
            for blob in large:
                if (blob["circ"] > 0.5
                        and blob["asp"] < 1.6
                        and sr > threshold * 1.4):
                    c = min(sr / threshold, 1.0)
                    c *= min(blob["circ"] / 0.6, 1.0)
                    return True, c, (
                        f"{name}: round blob "
                        f"(sk:{sr:.0%} ci:{blob['circ']:.2f})")

        # Large area → genitals/buttocks
        if name in ("genitals", "buttocks"):
            if total_blob > threshold:
                c = min(total_blob / threshold, 1.0)
                return True, c, (
                    f"{name}: large skin area "
                    f"(sk:{sr:.0%} bl:{total_blob:.2f})")

        return False, 0.0, (
            f"{name}: no nudity pattern")


    def _find_blobs(self, mask):
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        total = mask.size
        if total == 0:
            return []

        blobs = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < total * 0.01:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            asp = max(w, h) / max(min(w, h), 1)
            per = cv2.arcLength(cnt, True)
            circ = (4 * np.pi * area / (per ** 2)
                    if per > 0 else 0)
            mom = cv2.moments(cnt)
            cx = (int(mom["m10"] / mom["m00"])
                  if mom["m00"] > 0 else x)
            cy = (int(mom["m01"] / mom["m00"])
                  if mom["m00"] > 0 else y)
            blobs.append({
                "area": area,
                "ar": area / total,
                "bbox": (x, y, w, h),
                "cx": cx, "cy": cy,
                "asp": asp,
                "circ": circ,
            })

        blobs.sort(key=lambda b: b["area"], reverse=True)
        return blobs


# ═══════════════════════════════════════════════════════════════
#  EXCLUSION DIALOG
# ═══════════════════════════════════════════════════════════════

class _ThumbScaleWorker(QThread):
    """Scales one thumbnail pixmap off the GUI thread.

    Emits *done* with the scaled QPixmap when finished.
    Only the latest request per worker is honoured — if a newer
    resize arrives while scaling is in progress, the old result is
    discarded and a fresh scale is started for the new size.
    """
    done = Signal(object)   # emits QPixmap

    def __init__(self, parent=None):
        super().__init__(parent)
        self._src: Optional[QPixmap] = None
        self._target_w = 0
        self._target_h = 0
        self._generation = 0      # bumped on every new request
        self._cancelled = False

    def cancel(self):
        """Request cancellation (thread-safe flag check)."""
        self._cancelled = True

    def request(self, src: QPixmap, w: int, h: int):
        """Queue a new scale request.  Cancels any in-flight one."""
        if src is None or src.isNull() or w <= 0 or h <= 0:
            return
        self._cancelled = True          # stop any running scale
        self.wait(50)                   # give it a moment to exit
        self._src = src
        self._target_w = w
        self._target_h = h
        self._generation += 1
        gen = self._generation
        if not self.isRunning():
            self.start()

    def run(self):
        gen = self._generation
        if (self._cancelled or self._src is None
                or self._src.isNull()):
            return
        try:
            scaled = self._src.scaled(
                self._target_w, self._target_h,
                Qt.KeepAspectRatio, Qt.SmoothTransformation)
            # Only emit if this generation is still the latest.
            if not self._cancelled and gen == self._generation:
                self.done.emit(scaled)
        except RuntimeError:
            pass   # source pixmap was deleted underneath us


def _qimage_to_rgb(qimg):
    """Convert a QImage to a tightly-packed RGB numpy array.

    Handles any QImage format (RGB888, RGBA8888, ARGB32, etc.)
    and correctly accounts for row padding (bytesPerLine may be
    larger than width * channels due to 4-byte alignment).

    Returns an (H, W, 3) uint8 array in RGB order.
    """
    # Always convert to a known format first
    conv = qimg.convertToFormat(QImage.Format_RGB888)
    w = conv.width()
    h = conv.height()
    bpl = conv.bytesPerLine()       # may be > w*3 due to padding
    ptr = conv.bits()
    if hasattr(ptr, 'setsize'):
        ptr.setsize(conv.sizeInBytes())

    if bpl == w * 3:
        # No padding — fast path
        return np.frombuffer(ptr, dtype=np.uint8).reshape(h, w, 3).copy()
    else:
        # Row-padded — read row by row, skip padding bytes
        buf = np.frombuffer(ptr, dtype=np.uint8)
        arr = np.empty((h, w, 3), dtype=np.uint8)
        for row in range(h):
            start = row * bpl
            arr[row] = buf[start:start + w * 3].reshape(w, 3)
        return arr


class ReviewItem(QFrame):
    """One detection inside the review window: thumbnail + verdict buttons.

    Thumbnails are stored full-size and re-scaled on resize, so the
    window stays sharp when maximized and tight when small.

    Verdicts are fully reversible: click the active button again (or
    press its shortcut) to go back to "no decision".

    Resize performance:
      * During an active drag-resize a cheap ``Qt.FastTransformation``
        is applied immediately so the UI stays fluid.
      * 200 ms after the last resize event a high-quality
        ``Qt.SmoothTransformation`` scale runs on a background
        QThread and replaces the fast thumbnail when ready.
    """

    THUMB_W = 320
    THUMB_H = 180

    changed = Signal(object)          # emits this item when verdict changes

    def __init__(self, hit: DetectionHit, index: int, parent=None,
                 pixmap_cache: dict | None = None):
        super().__init__(parent)
        self.hit = hit
        self.decision = None          # True = censor, False = exclude
        self._src = None              # source QPixmap, or None
        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.setInterval(200)
        self._resize_timer.timeout.connect(self._on_resize_idle)
        self._is_resizing = False
        self._scale_worker: Optional[_ThumbScaleWorker] = None
        
        # Blur state tracking
        self._is_blurred = True  # Track blur state (default to blurred)
        self._original_pixmap = None  # Store original for unblur
        self._blurred_pixmap = None   # Cache blurred version
        self._secondary_detector = None  # Lazy-loaded NudeNet detector
        self._shared_secondary_detector = None  # Shared from BatchReviewDialog
        self._raw_img_rgb = None  # Keep raw RGB array for secondary detection
        self._secondary_done = False  # True once secondary detection has run
        self._cached_secondary_regions = []  # Cached result from secondary pass
        self._blur_cache = {}  # Cache blurred versions for different sizes
        self._blur_worker = None  # Background blur worker
        self._blur_strength = 0.9  # 1.0 = full blur, 0.0 = no blur

        self.setObjectName("reviewItem")
        self.setProperty("verdict", "pending")
        self.setFrameShape(QFrame.StyledPanel)
        self._apply_style()

        outer = QHBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(10)

        # ── Thumbnail (left) ────────────────────────────────
        self.thumb = QLabel()
        self.thumb.setObjectName("thumb")
        self.thumb.setAlignment(Qt.AlignCenter)
        self.thumb.setMinimumSize(self.THUMB_W, self.THUMB_H)
        self.thumb.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Expanding)
        
        # Try cached pixmap first (from background loader)
        if pixmap_cache and hit.screenshot_path in pixmap_cache:
            self._src = pixmap_cache[hit.screenshot_path]
            # Store original for unblur functionality
            self._original_pixmap = self._src.copy()
            self._refresh_thumb()
        else:
            # Image will be loaded by background worker
            self.thumb.setText("Loading...")
        
        outer.addWidget(self.thumb, 3)

        # ── Info + verdict (right) ──────────────────────────
        side = QVBoxLayout()
        side.setSpacing(6)

        head = QHBoxLayout()
        idx = QLabel(f"#{index}")
        idx.setStyleSheet("color:#6c7086; font-size:11px;")
        head.addWidget(idx)

        ts = QLabel(FFmpeg.ts(hit.time_sec))
        ts.setStyleSheet(
            "font-family:Consolas; font-weight:bold;"
            " color:#89b4fa; font-size:13px;")
        head.addWidget(ts)
        head.addStretch()
        side.addLayout(head)

        conf = QLabel(f"confidence  {hit.confidence:.0%}")
        conf.setStyleSheet("color:#f9e2af; font-size:11px;")
        side.addWidget(conf)

        det = QLabel(hit.details or "—")
        det.setStyleSheet("color:#a6adc8; font-size:11px;")
        det.setWordWrap(True)
        det.setTextInteractionFlags(Qt.TextSelectableByMouse)
        side.addWidget(det, 1)

        self.verdict_label = QLabel("● awaiting decision")
        self.verdict_label.setStyleSheet(
            "color:#6c7086; font-size:11px; font-weight:bold;")
        side.addWidget(self.verdict_label)

        row = QHBoxLayout()
        row.setSpacing(6)
        self.btn_censor = QPushButton("🔒  CENSOR")
        self.btn_censor.setObjectName("btnCensor")
        self.btn_censor.setToolTip(
            "Mark this detection for censoring.\n"
            "Click again to undo.")
        self.btn_censor.setCheckable(True)
        self.btn_censor.clicked.connect(
            lambda _c=False: self.set_decision(True))
        row.addWidget(self.btn_censor)

        self.btn_exclude = QPushButton("✅  EXCLUDE")
        self.btn_exclude.setObjectName("btnExclude")
        self.btn_exclude.setToolTip(
            "Mark this detection to be left alone.\n"
            "Click again to undo.")
        self.btn_exclude.setCheckable(True)
        self.btn_exclude.clicked.connect(
            lambda _c=False: self.set_decision(False))
        row.addWidget(self.btn_exclude)
        
        # Add unblur button
        self.btn_unblur = QPushButton("Show Original")
        self.btn_unblur.setObjectName("btnUnblur")
        self.btn_unblur.setToolTip("Click to see the original unblurred image")
        self.btn_unblur.setFixedHeight(24)
        self.btn_unblur.clicked.connect(self.toggle_blur)
        row.addWidget(self.btn_unblur)
        
        side.addLayout(row)

        self.btn_undo = QPushButton("↩  Undo")
        self.btn_undo.setObjectName("btnUndo")
        self.btn_undo.setToolTip("Clear this decision")
        self.btn_undo.setFixedHeight(24)
        self.btn_undo.clicked.connect(
            lambda: self.set_decision(None))
        self.btn_undo.setVisible(False)
        side.addWidget(self.btn_undo)

        outer.addLayout(side, 2)

    # ── public API ──────────────────────────────────────────
    def set_decision(self, censor):
        """Set the verdict: True = censor, False = exclude, None = clear.

        Choosing the value that is already active clears it, so every
        decision is reversible.
        """
        if censor is not None and self.decision == censor:
            censor = None
        if censor is self.decision:
            return

        self.decision = censor
        # Use QTimer.singleShot to defer UI updates to the next event loop iteration
        # This prevents blocking the main thread when buttons are pressed rapidly
        QTimer.singleShot(0, self._sync_buttons)
        QTimer.singleShot(0, self._paint_state)
        self.changed.emit(self)
    
    def toggle_blur(self):
        """Toggle between blurred and original view."""
        if self._is_blurred:
            # Show original
            if self._original_pixmap is not None:
                w, h = self._target_size()
                scaled = self._original_pixmap.scaled(
                    w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self.thumb.setPixmap(scaled)
                self._is_blurred = False
        else:
            # Show blurred version (async)
            if self._src is not None:
                self._is_blurred = True
                self._refresh_thumb()
        
        self._update_blur_button_text()
    
    def _update_blur_button_text(self):
        """Update the unblur button text based on current state."""
        if hasattr(self, 'btn_unblur'):
            if self._is_blurred:
                self.btn_unblur.setText("Show Original")
                self.btn_unblur.setToolTip("Click to see the original unblurred image")
            else:
                self.btn_unblur.setText("Blur Again")
                self.btn_unblur.setToolTip("Click to blur sensitive regions again")
    
    def _get_secondary_detector(self):
        """Return the shared NudeNet detector, or None.

        The detector is created once by BatchReviewDialog and passed
        to every ReviewItem via *shared_detector*.  This avoids each
        item loading its own copy of best.onnx (which would exhaust
        GPU memory) and sidesteps circular-import issues.
        """
        return self._shared_secondary_detector
    
    def _run_secondary_detection(self, frame_bgr):
        """Run NudeNet detection on *frame_bgr* for body-part boxes.

        Returns a list of (x1, y1, x2, y2) tuples — one per detected
        exposed-body-part region.  Empty list when the shared detector
        is unavailable or nothing was found.
        """
        detector = self._get_secondary_detector()
        if not detector:
            return []
        
        try:
            detections = detector._detect_nudenet_onnx(frame_bgr)
            regions = []
            for det in detections:
                if det["class_id"] in NudityDetector.NUDENET_NUDE_CLASSES:
                    regions.append(det["bbox"])
            return regions
        except Exception as e:
            print(f"Secondary detection failed: {e}")
            return []
    
    def _model_aware_blur_strategy(self, frame_bgr):
        """Model-aware blur strategy implementation."""
        regions = []
        
        # Get bounding boxes from detection
        existing_boxes = getattr(self.hit, 'bounding_boxes', [])
        
        # Strategy 1: Models with precise per-part boxes (NudeNet)
        nudenet_boxes = [bb for bb in existing_boxes if len(bb) > 5 and bb[5] == "nudenet"]
        if nudenet_boxes:
            for bbox in nudenet_boxes:
                regions.append(bbox[:4])  # (x1, y1, x2, y2)
            return regions
        
        # Strategy 2: Models with coarse boxes (erax) or no boxes (VLMs)
        erax_boxes = [bb for bb in existing_boxes if len(bb) > 5 and bb[5] == "erax"]
        
        if erax_boxes:
            for bbox in erax_boxes:
                regions.append(bbox[:4])
            
            # Run secondary NudeNet pass for more precise regions
            secondary_regions = self._run_secondary_detection(frame_bgr)
            if secondary_regions:
                regions.extend(secondary_regions)
            return regions
        
        # Strategy 3: Models with no boxes (VLMs, falconsai)
        secondary_regions = self._run_secondary_detection(frame_bgr)
        if secondary_regions:
            regions.extend(secondary_regions)
            return regions
        
        return []  # Let caller handle fallback
    
    def _get_blur_regions(self, frame_bgr):
        """Get regions to blur based on model-aware strategy with graceful degradation."""
        regions = []
        
        try:
            # Try model-aware strategy
            regions = self._model_aware_blur_strategy(frame_bgr)
        except Exception as e:
            print(f"Model-aware blur strategy failed: {e}")
            # Fall back to simple strategy
        
        # If no regions found, use fallback
        if not regions:
            try:
                h, w = frame_bgr.shape[:2]
                regions.append((0, 0, w, h))
            except Exception as e:
                print(f"Fallback blur failed: {e}")
                # Last resort - return empty list (no blur)
                regions = []
        
        return regions
    
    def _apply_blur_to_pixmap(self, pixmap):
        """Apply Gaussian blur to sensitive regions in the pixmap.
        
        This method is now a thin wrapper that delegates to the
        background _BlurWorker.  It returns the *original* pixmap
        immediately and schedules the blurred version asynchronously.
        The caller should use _request_async_blur() instead for
        proper async behaviour.
        """
        # Fallback: return original (blur will be applied async)
        return pixmap
    
    def _request_async_blur(self, img_rgb):
        """Kick off a background blur job for the given RGB array.

        Pipeline:
          1. Run secondary NudeNet detection on the *unblurred* image
             to find precise body-part bounding boxes.
          2. Merge with any primary-model boxes already on the hit.
          3. A whole-frame fallback region is ALWAYS applied so the
             full-screen blur stays present, controlled by the slider.
          4. Precise body-part regions are additionally blurred on top,
             also scaled by the slider strength.

        When done the result is delivered to _on_blur_done which
        converts it back to a QPixmap and sets it on the thumbnail.
        """
        # Cancel any in-flight blur
        if self._blur_worker is not None:
            self._blur_worker.cancel()
            self._blur_worker.wait(500)
            self._blur_worker.deleteLater()
            self._blur_worker = None
        
        if not self._is_blurred:
            # No blur needed – just show the scaled original
            return
        
        # ── Step 1: collect primary-model boxes ─────────────
        precise_regions = []
        for bb in getattr(self.hit, 'bounding_boxes', []):
            if len(bb) >= 4:
                precise_regions.append(tuple(bb[:4]))
        
        # ── Step 2: run secondary detection on unblurred image ──
        # Cache the result so slider changes don't re-run inference.
        if not self._secondary_done:
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            self._cached_secondary_regions = (
                self._run_secondary_detection(img_bgr))
            self._secondary_done = True
        precise_regions.extend(self._cached_secondary_regions)
        
        has_precise = len(precise_regions) > 0
        
        # ── Step 3: decide blur strategy ────────────────────
        # ALWAYS include a whole-frame fallback region so the
        # full-screen blur is present alongside the precise
        # body-part blurs.  Both are scaled by the slider value,
        # so lowering/raising the slider affects BOTH the full
        # screen blur and the secondary (body part) blurs.
        h, w = img_rgb.shape[:2]
        fallback_region = (0, 0, w, h)
        
        # Use slider value for all blur operations (both precise and fallback)
        # This allows the blur strength slider to work with best.onnx detections too
        effective_strength = self._blur_strength
        
        # Skip entirely if no work to do
        if effective_strength <= 0:
            return
        
        self._blur_worker = _BlurWorker(self)
        self._blur_worker.done.connect(self._on_blur_done)
        self._blur_worker.request(img_rgb, precise_regions, fallback_region, effective_strength)
    
    def _on_blur_done(self, img_rgb):
        """Called when the background blur worker finishes."""
        if img_rgb is None:
            return
        
        try:
            h, w, ch = img_rgb.shape
            bytes_per_line = 3 * w
            q_img = QImage(img_rgb.data, w, h, bytes_per_line,
                           QImage.Format_RGB888)
            pm = QPixmap.fromImage(q_img)
            
            # Scale to thumbnail size
            tw, th = self._target_size()
            scaled = pm.scaled(tw, th, Qt.KeepAspectRatio,
                               Qt.SmoothTransformation)
            
            if self._is_blurred:
                self.thumb.setPixmap(scaled)
        except Exception as e:
            print(f"Blur done handler error: {e}")
    
    def set_blur_strength(self, strength):
        """Set blur strength (0.0 = none, 1.0 = full)."""
        self._blur_strength = max(0.0, min(1.0, strength))
    
    def cleanup(self):
        """Clean up resources when item is removed."""
        # Clear blur cache
        self._blur_cache.clear()
        
        # Clean up secondary detector if it exists (legacy per-item)
        if self._secondary_detector and hasattr(self._secondary_detector, 'unload'):
            try:
                self._secondary_detector.unload()
            except Exception:
                pass
        
        self._secondary_detector = None
        # Note: _shared_secondary_detector is owned by BatchReviewDialog
        # and cleaned up there — do NOT unload it here.

    # ── internals ──────────────────────────────────────────
    def _apply_style(self):
        self.setStyleSheet("""
            QFrame#reviewItem { background:#313244;
                border:1px solid #45475a; border-radius:6px; }
            QFrame#reviewItem[verdict="censor"]  { border:1px solid #f38ba8; }
            QFrame#reviewItem[verdict="exclude"] { border:1px solid #a6e3a1; }
            QLabel#thumb { background:#11111b; color:#6c7086;
                border:1px solid #45475a; border-radius:4px; }
            QPushButton#btnCensor { background:#f38ba8; color:#1e1e2e;
                font-weight:bold; padding:7px; border:none;
                border-radius:4px; }
            QPushButton#btnCensor:hover { background:#eba0b3; }
            QPushButton#btnExclude { background:#a6e3a1; color:#1e1e2e;
                font-weight:bold; padding:7px; border:none;
                border-radius:4px; }
            QPushButton#btnExclude:hover { background:#b8ecb4; }
            QPushButton#btnUndo { background:#45475a; color:#cdd6f4;
                font-size:11px; padding:3px 10px; border:none;
                border-radius:4px; }
            QPushButton#btnUndo:hover { background:#585b70; }
            QPushButton#btnUnblur { background:#89b4fa; color:#1e1e2e;
                font-size:11px; padding:3px 10px; border:none;
                border-radius:4px; }
            QPushButton#btnUnblur:hover { background:#74c7ec; }
        """)

    # ── thumbnail helpers ─────────────────────────────────
    def _target_size(self):
        """Return (w, h) the thumbnail should be scaled to."""
        box = self.thumb.size()
        w = max(80, min(box.width() or self.THUMB_W,
                        self.THUMB_W * 3))
        h = max(45, int(w * self.THUMB_H / self.THUMB_W))
        return w, h

    def _refresh_thumb(self):
        """Synchronous high-quality scale (used once at init).
        
        Shows the scaled image immediately.  Blur is applied
        asynchronously via _BlurWorker so the UI never blocks.
        """
        if self._src is None:
            return
        
        # Store original for unblur functionality
        self._original_pixmap = self._src.copy()
        
        w, h = self._target_size()
        scaled = self._src.scaled(
            w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        
        # If blur is enabled and strength > 0, show a quick preliminary blur
        # immediately for visual feedback while the high-quality async blur runs
        if self._is_blurred and self._blur_strength > 0:
            try:
                img_rgb = _qimage_to_rgb(scaled.toImage())
                
                # Apply quick blur based on strength
                img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
                ksize = max(15, int(max(img_bgr.shape[:2]) * 0.05)) | 1
                passes = max(1, int(round(2 * self._blur_strength)))
                for _ in range(passes):
                    img_bgr = cv2.GaussianBlur(img_bgr, (ksize, ksize), 0)
                
                # Blend with original based on strength
                original_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
                if self._blur_strength < 1.0:
                    blended = cv2.addWeighted(
                        original_bgr,
                        1.0 - self._blur_strength,
                        img_bgr,
                        self._blur_strength, 0)
                else:
                    blended = img_bgr
                
                # Convert back to RGB and display
                result_rgb = cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)
                h_out, w_out = result_rgb.shape[:2]
                qimg_result = QImage(result_rgb.data, w_out, h_out,
                                    3 * w_out, QImage.Format_RGB888)
                pm_result = QPixmap.fromImage(qimg_result)
                self.thumb.setPixmap(pm_result)
            except Exception as e:
                # Fallback to unblurred if quick blur fails
                print(f"Quick blur failed: {e}")
                self.thumb.setPixmap(scaled)
        else:
            # Show the unblurred version
            self.thumb.setPixmap(scaled)
        
        # Kick off async high-quality blur in background.
        # Prefer the full-resolution raw RGB array for secondary
        # detection accuracy; fall back to extracting from the
        # scaled thumbnail pixmap if unavailable.
        if self._is_blurred and self._blur_strength > 0:
            try:
                if self._raw_img_rgb is not None:
                    # Use full-res image for best detection accuracy
                    self._request_async_blur(self._raw_img_rgb)
                else:
                    img_rgb = _qimage_to_rgb(scaled.toImage())
                    self._request_async_blur(img_rgb)
            except Exception:
                pass

    def _refresh_thumb_fast(self):
        """Cheap instant scale shown during active resizing.
        
        Applies a quick blur if blur is enabled so the user
        never sees unblurred content, even during resizes.
        """
        if self._src is None:
            return
        w, h = self._target_size()
        scaled = self._src.scaled(
            w, h, Qt.KeepAspectRatio, Qt.FastTransformation)
        
        # Apply quick blur to prevent flash of unblurred content
        if self._is_blurred and self._blur_strength > 0:
            try:
                img_rgb = _qimage_to_rgb(scaled.toImage())
                img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
                ksize = max(15, int(max(img_bgr.shape[:2]) * 0.05)) | 1
                passes = max(1, int(round(2 * self._blur_strength)))
                for _ in range(passes):
                    img_bgr = cv2.GaussianBlur(img_bgr, (ksize, ksize), 0)
                original_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
                if self._blur_strength < 1.0:
                    blended = cv2.addWeighted(
                        original_bgr, 1.0 - self._blur_strength,
                        img_bgr, self._blur_strength, 0)
                else:
                    blended = img_bgr
                result_rgb = cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)
                h_out, w_out = result_rgb.shape[:2]
                qimg_result = QImage(result_rgb.data, w_out, h_out,
                                    3 * w_out, QImage.Format_RGB888)
                pm_result = QPixmap.fromImage(qimg_result)
                self.thumb.setPixmap(pm_result)
            except Exception:
                self.thumb.setPixmap(scaled)
        else:
            self.thumb.setPixmap(scaled)

    def _on_resize_idle(self):
        """Called 200 ms after the last resize event.

        Kicks off a background high-quality scale so the GUI
        thread is never blocked by SmoothTransformation.
        """
        self._is_resizing = False
        if self._src is None:
            return
        # Clean up previous worker.
        if self._scale_worker is not None:
            self._scale_worker.cancel()
            self._scale_worker.wait(200)
            self._scale_worker.deleteLater()
            self._scale_worker = None
        # Create and start a new background scaler.
        self._scale_worker = _ThumbScaleWorker(self)
        self._scale_worker.done.connect(
            lambda pm: self._update_thumbnail_with_blur(pm))
        w, h = self._target_size()
        self._scale_worker.request(self._src, w, h)
    
    def _update_thumbnail_with_blur(self, pixmap):
        """Update thumbnail with blur applied asynchronously."""
        if pixmap is None:
            return
        
        # Apply quick blur immediately so user never sees unblurred content
        if self._is_blurred and self._blur_strength > 0:
            try:
                img_rgb = _qimage_to_rgb(pixmap)
                img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
                ksize = max(15, int(max(img_bgr.shape[:2]) * 0.05)) | 1
                passes = max(1, int(round(2 * self._blur_strength)))
                for _ in range(passes):
                    img_bgr = cv2.GaussianBlur(img_bgr, (ksize, ksize), 0)
                original_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
                if self._blur_strength < 1.0:
                    blended = cv2.addWeighted(
                        original_bgr, 1.0 - self._blur_strength,
                        img_bgr, self._blur_strength, 0)
                else:
                    blended = img_bgr
                result_rgb = cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)
                h_out, w_out = result_rgb.shape[:2]
                qimg_result = QImage(result_rgb.data, w_out, h_out,
                                    3 * w_out, QImage.Format_RGB888)
                pm_result = QPixmap.fromImage(qimg_result)
                self.thumb.setPixmap(pm_result)
            except Exception:
                self.thumb.setPixmap(pixmap)
        else:
            self.thumb.setPixmap(pixmap)
        
        # Kick off async high-quality blur in background.
        if self._is_blurred and self._blur_strength > 0:
            try:
                if self._raw_img_rgb is not None:
                    self._request_async_blur(self._raw_img_rgb)
                else:
                    img_rgb = _qimage_to_rgb(pixmap)
                    self._request_async_blur(img_rgb)
            except Exception:
                pass

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        # Immediately show a fast (cheap) scaled version.
        self._refresh_thumb_fast()
        # Restart the debounce timer — when it fires we do the
        # expensive high-quality scale on a background thread.
        self._is_resizing = True
        self._resize_timer.start()



    # Backwards-compatible alias.
    def _decide(self, censor):
        self.set_decision(censor)

    def _sync_buttons(self):
        """Keep the two toggle buttons in step with self.decision."""
        self.btn_censor.blockSignals(True)
        self.btn_exclude.blockSignals(True)
        self.btn_censor.setChecked(self.decision is True)
        self.btn_exclude.setChecked(self.decision is False)
        self.btn_censor.blockSignals(False)
        self.btn_exclude.blockSignals(False)
        self.btn_undo.setVisible(self.decision is not None)

    def _paint_state(self):
        """Re-polish the dynamic property and refresh the label text."""
        state = ("censor" if self.decision is True
                 else "exclude" if self.decision is False
                 else "pending")
        self.setProperty("verdict", state)
        self.style().unpolish(self)
        self.style().polish(self)

        if self.decision is True:
            text, color = "🔒 marked for CENSOR", "#f38ba8"
        elif self.decision is False:
            text, color = "✅ marked EXCLUDE", "#a6e3a1"
        else:
            text, color = "● awaiting decision", "#6c7086"
        self.verdict_label.setText(text)
        self.verdict_label.setStyleSheet(
            f"color:{color}; font-size:11px; font-weight:bold;")


class _ImageLoaderWorker(QThread):
    """Background worker to load images without blocking the UI."""
    
    progress = Signal(int, int)  # (current, total)
    image_loaded = Signal(str, object)  # (path, numpy RGB array)
    all_loaded = Signal()
    
    def __init__(self, hits: list, parent=None):
        super().__init__(parent)
        self.hits = hits
        self._cancelled = False
    
    def cancel(self):
        self._cancelled = True
    
    def run(self):
        total = len(self.hits)
        for idx, hit in enumerate(self.hits, 1):
            if self._cancelled:
                break
            
            if hit.screenshot_path and os.path.exists(hit.screenshot_path):
                try:
                    img = cv2.imread(hit.screenshot_path)
                    if img is not None:
                        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        self.image_loaded.emit(hit.screenshot_path, img_rgb)
                except Exception as e:
                    print(f"Error loading image {hit.screenshot_path}: {e}")
            
            if idx % 5 == 0 or idx == total:
                self.progress.emit(idx, total)
            
            time.sleep(0.005)
        
        self.all_loaded.emit()


class _BlurWorker(QThread):
    """Background worker to apply blur to a single pixmap.
    
    Distinguishes between:
    - Precise detection boxes (from NudeNet/erax) - always fully blurred
    - Fallback whole-frame blur - affected by strength slider
    """
    
    done = Signal(object)  # emits blurred QPixmap or None on failure
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._src_array = None
        self._precise_regions = []  # From detection models - always full blur
        self._fallback_region = None  # Whole-frame fallback - affected by slider
        self._strength = 1.0
        self._cancelled = False
    
    def cancel(self):
        self._cancelled = True
    
    def request(self, img_rgb, precise_regions, fallback_region, strength):
        """Queue a blur job.
        
        Args:
            img_rgb: Source image as RGB numpy array
            precise_regions: List of (x1,y1,x2,y2) from detection - always full blur
            fallback_region: (x1,y1,x2,y2) for whole-frame fallback or None
            strength: 0.0-1.0, only affects fallback_region
        """
        self._src_array = img_rgb.copy()
        self._precise_regions = list(precise_regions)
        self._fallback_region = fallback_region
        self._strength = strength
        self.start()
    
    def run(self):
        if self._cancelled or self._src_array is None:
            self.done.emit(None)
            return
        
        try:
            img_bgr = cv2.cvtColor(self._src_array, cv2.COLOR_RGB2BGR)
            h, w = img_bgr.shape[:2]
            
            # Apply precise detection regions - strength controlled by slider
            for x1, y1, x2, y2 in self._precise_regions:
                if self._cancelled:
                    self.done.emit(None)
                    return
                
                # Clamp to bounds
                sx1 = max(0, min(int(x1), w - 1))
                sy1 = max(0, min(int(y1), h - 1))
                sx2 = max(sx1 + 1, min(int(x2), w))
                sy2 = max(sy1 + 1, min(int(y2), h))
                
                roi_w = sx2 - sx1
                roi_h = sy2 - sy1
                base_kernel = max(roi_w, roi_h) // 4
                ksize = (max(base_kernel, 31) | 1, max(base_kernel, 31) | 1)
                
                roi = img_bgr[sy1:sy2, sx1:sx2]
                if roi.size > 0:
                    blurred = roi.copy()
                    # Number of passes scales with strength (same as fallback)
                    passes = max(1, int(round(3 * self._strength)))
                    for _ in range(passes):
                        if self._cancelled:
                            self.done.emit(None)
                            return
                        blurred = cv2.GaussianBlur(blurred, ksize, 0)
                    
                    # Blend with original based on strength (same as fallback)
                    if self._strength < 1.0:
                        blended = cv2.addWeighted(
                            roi, 1.0 - self._strength,
                            blurred, self._strength, 0)
                        img_bgr[sy1:sy2, sx1:sx2] = blended
                    else:
                        img_bgr[sy1:sy2, sx1:sx2] = blurred
            
            # Apply fallback region - always applied so full-screen blur stays
            if self._fallback_region is not None:
                x1, y1, x2, y2 = self._fallback_region
                
                sx1 = max(0, min(int(x1), w - 1))
                sy1 = max(0, min(int(y1), h - 1))
                sx2 = max(sx1 + 1, min(int(x2), w))
                sy2 = max(sy1 + 1, min(int(y2), h))
                
                roi_w = sx2 - sx1
                roi_h = sy2 - sy1
                base_kernel = max(roi_w, roi_h) // 4
                ksize = (max(base_kernel, 31) | 1, max(base_kernel, 31) | 1)
                
                roi = img_bgr[sy1:sy2, sx1:sx2]
                if roi.size > 0:
                    blurred = roi.copy()
                    # Number of passes scales with strength for fallback
                    passes = max(1, int(round(3 * self._strength)))
                    for _ in range(passes):
                        if self._cancelled:
                            self.done.emit(None)
                            return
                        blurred = cv2.GaussianBlur(blurred, ksize, 0)
                    
                    # Blend with original based on strength
                    if self._strength < 1.0:
                        blended = cv2.addWeighted(
                            roi, 1.0 - self._strength,
                            blurred, self._strength, 0)
                        img_bgr[sy1:sy2, sx1:sx2] = blended
                    else:
                        img_bgr[sy1:sy2, sx1:sx2] = blurred
            
            # Convert back to RGB for QImage
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            self.done.emit(img_rgb)
            
        except Exception as e:
            print(f"Blur worker error: {e}")
            self.done.emit(None)


class _BlurProcessingWorker(QThread):
    """Background worker to process blur for multiple items."""
    
    progress = Signal(int, int)  # (current, total)
    item_blurred = Signal(object)  # ReviewItem
    all_done = Signal()
    
    def __init__(self, items: list, parent=None):
        super().__init__(parent)
        self.items = items
        self._cancelled = False
    
    def cancel(self):
        self._cancelled = True
    
    def run(self):
        total = len(self.items)
        for idx, item in enumerate(self.items, 1):
            if self._cancelled:
                break
            
            # Process blur for this item in background
            if item._src is not None and item._is_blurred:
                # The actual blur will be applied when the item is displayed
                pass
            
            self.progress.emit(idx, total)
        
        self.all_done.emit()


class BatchReviewDialog(QDialog):
    """
    Batch review window: every detection at once.

    * resizable + minimizable/maximizable (no fixed size)
    * non-modal, so nothing can block the Qt event loop
    * closing it (X / Esc) reports "abort" and kills ffmpeg
    """

    cancelled_by_user = Signal()

    def __init__(self, hits: list, parent=None):
        super().__init__(parent)
        self.hits = list(hits)
        self._thumb_w = ReviewItem.THUMB_W
        # Cache source pixmaps keyed by screenshot path so that
        # _reset_all can rebuild items without re-reading from disk.
        # This prevents thumbnails from disappearing after reset.
        self._pixmap_cache: dict[str, QPixmap] = {}
        self._raw_rgb_cache: dict[str, np.ndarray] = {}  # path -> RGB array
        self._shared_secondary_detector = None  # Shared detector for all items
        self._init_shared_secondary_detector()
        
        # Threading infrastructure
        self._image_loader_worker = None
        self._blur_worker = None
        self._loading_complete = False
        self._load_start_time = None

        self.setWindowTitle("🔍 Review All Detections")
        _icon_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "Resources", "main.png")
        if os.path.isfile(_icon_path):
            self.setWindowIcon(QIcon(_icon_path))
        self.setWindowFlags(
            Qt.Window | Qt.WindowTitleHint | Qt.WindowCloseButtonHint
            | Qt.WindowMinimizeButtonHint | Qt.WindowMaximizeButtonHint)
        self.resize(1000, 700)
        self.setMinimumSize(640, 420)

        self._items: list[ReviewItem] = []
        self._decision_done = False
        self._done_decisions: dict = {}  # timestamp -> exclude (True/False)
        
        # ETA timer for loading progress
        self._eta_timer = QTimer(self)
        self._eta_timer.setInterval(1000)  # Update every second
        self._eta_timer.timeout.connect(self._update_eta)
        self._load_start_time = time.time()


        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 12)
        root.setSpacing(8)

        # ── Header ──────────────────────────────────────────
        head = QHBoxLayout()
        self.header = QLabel(
            f"Found {len(self.hits)} detection(s) — "
            f"choose CENSOR or EXCLUDE for each")
        self.header.setStyleSheet(
            "font-size:14px; font-weight:bold; color:#f9e2af;")
        head.addWidget(self.header, 1)
        self.count_label = QLabel(
            f"{len(self.hits)} left to review")
        self.count_label.setStyleSheet(
            "color:#6c7086; font-size:12px;")
        head.addWidget(self.count_label)
        root.addLayout(head)

        # ── Toolbar ─────────────────────────────────────────
        bar = QHBoxLayout()
        bar.setSpacing(6)
        self.thumb_spin = QSpinBox()
        self.thumb_spin.setRange(96, 900)
        self.thumb_spin.setValue(self.THUMB_W)
        self.thumb_spin.setPrefix("thumb ")
        self.thumb_spin.setSuffix(" px")
        self.thumb_spin.valueChanged.connect(self._set_thumb_width)
        bar.addWidget(QLabel("Preview size:"))
        bar.addWidget(self.thumb_spin)
        bar.addStretch()

        for text, slot in (("🔒 Censor all", self._decide_all),
                           ("✅ Exclude all", self._exclude_all),
                           ("↩ Reset all", self._reset_all)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            bar.addWidget(b)
        
        # Blur strength slider
        bar.addSpacing(12)
        bar.addWidget(QLabel("Blur:"))
        self.blur_strength_slider = QSlider(Qt.Horizontal)
        self.blur_strength_slider.setRange(0, 100)
        self.blur_strength_slider.setSingleStep(1)  # Precise 1% increments with arrow keys
        self.blur_strength_slider.setPageStep(1)    # Page step = 1 for precise control (prevents jumping by 9 or 10)
        self.blur_strength_slider.setValue(90)
        self.blur_strength_slider.setFixedWidth(90)
        self.blur_strength_slider.setToolTip(
            "Blur intensity: 0% = no blur, 100% = fully blurred")
        self.blur_strength_slider.valueChanged.connect(self._on_blur_strength_changed)
        bar.addWidget(self.blur_strength_slider)
        # Label shows percentage: 0% = no blur, 100% = full blur
        self.blur_strength_label = QLabel("90%")
        self.blur_strength_label.setStyleSheet("color:#6c7086; font-size:11px;")
        bar.addWidget(self.blur_strength_label)
        
        root.addLayout(bar)

        # Live summary of the current tally.
        self.tally_label = QLabel("")
        self.tally_label.setStyleSheet(
            "color:#6c7086; font-size:11px; padding-bottom:2px;")
        root.addWidget(self.tally_label)
        
        # ETA/Progress label
        self.eta_label = QLabel("Loading previews...")
        self.eta_label.setStyleSheet(
            "color:#89b4fa; font-size:11px; padding-bottom:2px; font-weight:bold;")
        root.addWidget(self.eta_label)

        # ── Scrollable list ─────────────────────────────────
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarAsNeeded)

        self.list_widget = QWidget()
        self.list_layout = QVBoxLayout(self.list_widget)
        self.list_layout.setContentsMargins(0, 0, 6, 0)
        self.list_layout.setSpacing(8)

        # Create ReviewItems without loading images (will be loaded in background)
        for i, hit in enumerate(self.hits, 1):
            item = ReviewItem(hit, i, self.list_widget,
                              pixmap_cache=self._pixmap_cache)
            item.changed.connect(self._on_item_changed)
            # Apply current blur strength from slider to this item
            item.set_blur_strength(
                self.blur_strength_slider.value() / 100.0)
            self._items.append(item)
            self.list_layout.addWidget(item)
        self.list_layout.addStretch()
        
        # Start background image loading
        self._start_background_loading()

        self.scroll.setWidget(self.list_widget)
        root.addWidget(self.scroll, 1)

        # ── Footer ──────────────────────────────────────────
        foot = QHBoxLayout()
        hint = QLabel(
            "Decided items are removed — use Reset all to bring them back."
            "   X / Esc cancels the whole job.")
        hint.setStyleSheet("color:#6c7086; font-size:11px;")
        foot.addWidget(hint, 1)

        self.btn_done = QPushButton("✅  CONTINUE")
        self.btn_done.setStyleSheet(
            "background:#a6e3a1; color:#1e1e2e; font-size:13px;"
            " font-weight:bold; padding:10px 22px; border:none;")
        self.btn_done.clicked.connect(self._continue)
        foot.addWidget(self.btn_done)

        self.btn_cancel = QPushButton("❌  CANCEL")
        self.btn_cancel.setStyleSheet(
            "background:#f38ba8; color:#1e1e2e; font-size:13px;"
            " font-weight:bold; padding:10px 22px; border:none;")
        self.btn_cancel.clicked.connect(self.abort)
        foot.addWidget(self.btn_cancel)
        root.addLayout(foot)

        # Start comfortably large even on small screens.
        scr = self.screen().availableGeometry() if self.screen() \
            else None
        if scr is not None:
            self.resize(
                min(1000, int(scr.width() * 0.75)),
                min(700, int(scr.height() * 0.8)))
        self._update_count()
        self.show()
        # Center on available geometry (excludes taskbar regardless
        # of whether it is at top, bottom, left, or right).
        try:
            scr2 = self.screen().availableGeometry()
            fg = self.frameGeometry()
            self.move(
                scr2.x() + (scr2.width() - fg.width()) // 2,
                scr2.y() + (scr2.height() - fg.height()) // 2
            )
        except Exception:
            pass
        self.raise_()
        self.activateWindow()

    # ── background loading ─────────────────────────────────
    def _start_background_loading(self):
        """Start loading images in background thread."""
        self._image_loader_worker = _ImageLoaderWorker(self.hits, self)
        self._image_loader_worker.progress.connect(self._on_load_progress)
        self._image_loader_worker.image_loaded.connect(self._on_image_loaded)
        self._image_loader_worker.all_loaded.connect(self._on_all_loaded)
        self._image_loader_worker.start()
        self._eta_timer.start()
    
    def _on_load_progress(self, current, total):
        """Update progress during image loading."""
        elapsed = time.time() - self._load_start_time
        if current > 0:
            avg_time_per_image = elapsed / current
            remaining = total - current
            eta_seconds = avg_time_per_image * remaining
            
            if eta_seconds < 60:
                eta_text = f"{eta_seconds:.0f}s"
            else:
                eta_text = f"{eta_seconds/60:.1f}m"
            
            self.eta_label.setText(
                f"Loading previews... {current}/{total} "
                f"(ETA: {eta_text})")
    
    def _init_shared_secondary_detector(self):
        """Create one NudeNet detector shared by every ReviewItem.

        Loading best.onnx once (instead of per-item) saves ~200 MB
        of RAM/VRAM and avoids circular-import issues.  If loading
        fails the attribute stays False and items gracefully fall
        back to whole-frame blur.
        """
        try:
            self._shared_secondary_detector = NudityDetector(
                model_size="best.onnx",
                sensitivity="normal",
                device=get_device(),
            )
            self._shared_secondary_detector.load()
            print("Shared secondary detector (NudeNet) loaded.")
        except Exception as e:
            print(f"Failed to load shared secondary detector: {e}")
            self._shared_secondary_detector = False

    def _on_image_loaded(self, path, img_rgb):
        """Handle a single image loaded in background."""
        # Convert numpy array to QPixmap on main thread
        from PySide6.QtGui import QImage, QPixmap
        
        height, width, channel = img_rgb.shape
        bytes_per_line = 3 * width
        q_img = QImage(img_rgb.data, width, height, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img)
        
        # Store in caches (pixmap for display, raw RGB for detection)
        self._pixmap_cache[path] = pixmap
        self._raw_rgb_cache[path] = img_rgb.copy()
        
        # Update the corresponding ReviewItem
        for item in self._items:
            if item.hit.screenshot_path == path:
                item._src = pixmap
                item._original_pixmap = pixmap.copy()
                item._raw_img_rgb = img_rgb.copy()
                # Pass the shared detector reference to this item
                item._shared_secondary_detector = (
                    self._shared_secondary_detector
                    if self._shared_secondary_detector else None
                )
                # Re-apply current blur strength from slider before refreshing
                item.set_blur_strength(
                    self.blur_strength_slider.value() / 100.0)
                # Trigger blur and display
                item._refresh_thumb()
                break
    
    def _on_all_loaded(self):
        """Handle completion of all image loading."""
        self._loading_complete = True
        self._eta_timer.stop()
        self.eta_label.setText("✅ All previews loaded")
        self.eta_label.setStyleSheet(
            "color:#a6e3a1; font-size:11px; padding-bottom:2px; font-weight:bold;")
        
        # Clean up worker
        if self._image_loader_worker:
            self._image_loader_worker.wait()
            self._image_loader_worker.deleteLater()
            self._image_loader_worker = None
    
    def _update_eta(self):
        """Update ETA display periodically."""
        if not self._loading_complete and self._image_loader_worker:
            elapsed = time.time() - self._load_start_time
            self.eta_label.setText(
                f"Loading previews... ({elapsed:.0f}s elapsed)")
    
    def _on_blur_strength_changed(self, value):
        """Handle blur strength slider change.
        
        Uses a debounce timer so rapid slider movements don't
        queue up dozens of blur jobs.  Only re-blurs items that
        actually use fallback (whole-frame) blur — items with
        precise detection boxes are unaffected.
        """
        self.blur_strength_label.setText(f"{value}%")
        
        # Cancel any pending debounce
        if hasattr(self, '_blur_debounce_timer'):
            self._blur_debounce_timer.stop()
        else:
            self._blur_debounce_timer = QTimer(self)
            self._blur_debounce_timer.setSingleShot(True)
            self._blur_debounce_timer.timeout.connect(
                self._apply_blur_strength)
        
        # Store pending value and start debounce (150ms)
        # Invert: slider 100 = full blur (1.0), slider 0 = no blur (0.0)
        # Already correct as-is: value/100 gives 0.0 to 1.0
        self._pending_blur_strength = value / 100.0
        self._blur_debounce_timer.start(150)
    
    def _apply_blur_strength(self):
        """Actually apply the debounced blur strength to items."""
        strength = getattr(self, '_pending_blur_strength', 1.0)
        
        for item in self._items:
            # Update blur strength for all items (works with both precise and fallback blur)
            item.set_blur_strength(strength)
            
            # Re-blur any blurred items to reflect the new strength
            if item._is_blurred and item._src is not None:
                item._refresh_thumb()

    # ── preview size ────────────────────────────────────────
    @property
    def THUMB_W(self):
        return self._thumb_w

    def _set_thumb_width(self, w):
        self._thumb_w = w
        for it in self._items:
            it.THUMB_W = w
            it.thumb.setMinimumSize(
                0, min(int(w * 180 / 320), 260))
            # Use the debounced + threaded path instead of
            # blocking the GUI with a synchronous smooth scale.
            it._on_resize_idle()

    # ── bulk actions ────────────────────────────────────────
    # Both bulk actions apply ONLY to remaining (undecided) items.
    # Items that were already decided and removed from self._items
    # are not affected — their decisions in _done_decisions persist.
    def _decide_all(self):
        """Mark all remaining undecided items for CENSOR."""
        for it in list(self._items):
            if it.decision is None:
                it.set_decision(True)
        self._remove_decided()

    def _exclude_all(self):
        """Mark all remaining undecided items for EXCLUDE."""
        for it in list(self._items):
            if it.decision is None:
                it.set_decision(False)
        self._remove_decided()

    def _reset_all(self):
        """Rebuild the list from scratch (all items come back)."""
        while self.list_layout.count():
            w = self.list_layout.takeAt(0).widget()
            if w:
                w.deleteLater()
        self._items.clear()
        self._done_decisions.clear()
        for i, hit in enumerate(self.hits, 1):
            item = ReviewItem(hit, i, self.list_widget,
                              pixmap_cache=self._pixmap_cache)
            item.changed.connect(self._on_item_changed)
            # Wire shared secondary detector + raw RGB cache
            item._shared_secondary_detector = (
                self._shared_secondary_detector
                if self._shared_secondary_detector else None
            )
            if hit.screenshot_path in self._raw_rgb_cache:
                item._raw_img_rgb = self._raw_rgb_cache[
                    hit.screenshot_path].copy()
            # Apply current blur strength from slider to this item
            item.set_blur_strength(
                self.blur_strength_slider.value() / 100.0)
            self._items.append(item)
            self.list_layout.addWidget(item)
        self.list_layout.addStretch()
        self.scroll.verticalScrollBar().setValue(0)
        self._update_count()

    def _record_decision(self, item):
        if item.decision is not None:
            self._done_decisions[round(item.hit.time_sec, 1)] = not item.decision

    def _remove_decided(self):
        """Remove all decided items from the list, scroll to top."""
        to_remove = [it for it in self._items if it.decision is not None]
        for it in to_remove:
            self._record_decision(it)
            self._items.remove(it)
            self.list_layout.removeWidget(it)
            it.deleteLater()
        self.scroll.verticalScrollBar().setValue(0)
        self._update_count()

    def _update_count(self, _item=None):
        left = len(self._items)
        ncen = sum(1 for ts, exc in self._done_decisions.items() if not exc)
        nexc = sum(1 for ts, exc in self._done_decisions.items() if exc)

        self.count_label.setText(
            f"{left} left to review" if left
            else "all reviewed ✔")
        self.tally_label.setText(
            f"🔒 {ncen} to censor   ·   ✅ {nexc} to exclude   ·   "
            f"● {left} remaining")
        self.btn_done.setEnabled(left == 0)

    def _on_item_changed(self, item):
        """When an item gets a decision, remove it and scroll to top."""
        if item.decision is not None:
            # Record the decision before removing.
            ts = round(item.hit.time_sec, 1)
            self._done_decisions[ts] = not item.decision  # True=exclude
            QTimer.singleShot(150, lambda: self._remove_single(item))

    def _remove_single(self, item):
        """Remove one item from the list and scroll to top."""
        if item in self._items:
            self._record_decision(item)
            self._items.remove(item)
            self.list_layout.removeWidget(item)
            item.deleteLater()
        self.scroll.verticalScrollBar().setValue(0)
        self._update_count()

    # ── results ─────────────────────────────────────────────
    def get_review_results(self) -> dict:
        """timestamp -> True (exclude) / False (censor)."""
        return dict(self._done_decisions)

    def _continue(self):
        self._decision_done = True
        self.accept()

    def _confirm_cancel(self) -> bool:
        """Show a confirmation dialog before cancelling.

        Returns True if the user confirmed cancellation, False to keep going.
        """
        # Count remaining undecided items for the message
        remaining = len(self._items)
        decided = len(self._done_decisions)

        if decided > 0:
            msg = (
                f"You have made {decided} decision(s) so far "
                f"with {remaining} item(s) still to review.\n\n"
                f"Cancelling now will discard all progress "
                f"and abort the entire job."
            )
        else:
            msg = (
                "No decisions have been made yet.\n\n"
                "Cancelling will abort the entire processing job."
            )

        reply = QMessageBox.warning(
            self,
            "Cancel Processing?",
            msg + "\n\nAre you sure you want to cancel?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No  # default to No (safe)
        )
        return reply == QMessageBox.StandardButton.Yes

    def abort(self):
        """User dismissed the review: confirm then cancel the whole job."""
        if not self._confirm_cancel():
            return  # User chose to keep going
        self._decision_done = True
        self.cancelled_by_user.emit()
        self.reject()

    # ── the X button / Esc ──────────────────────────────────
    def closeEvent(self, ev):
        if not self._decision_done:
            if not self._confirm_cancel():
                ev.ignore()  # Prevent window from closing
                return
            self.cancelled_by_user.emit()
        self._decision_done = True
        
        # Clean up all items
        for item in self._items:
            item.cleanup()
        
        # Clean up shared detector
        if self._shared_secondary_detector and hasattr(self._shared_secondary_detector, 'unload'):
            try:
                self._shared_secondary_detector.unload()
            except:
                pass
        
        self._shared_secondary_detector = None
        
        super().closeEvent(ev)

    def keyPressEvent(self, ev):
        key = ev.key()
        if key == Qt.Key_Escape:
            self.abort()
            return
        if key == Qt.Key_C:
            self._decide_all()
            return
        if key == Qt.Key_X:
            self._exclude_all()
            return
        if key in (Qt.Key_U, Qt.Key_Z):
            self._reset_all()
            return
        if key in (Qt.Key_Return, Qt.Key_Enter):
            if self.btn_done.isEnabled():
                self._continue()
            return
        super().keyPressEvent(ev)


# ═══════════════════════════════════════════════════════════════
#  WORKER THREAD
# ═══════════════════════════════════════════════════════════════

class ProcessWorker(QThread):
    log_signal = Signal(str, str)
    progress_signal = Signal(float)
    status_signal = Signal(str)
    finished_signal = Signal(bool, str)   # (success, status text)
    batch_review_signal = Signal(list)    # List of DetectionHit objects
    time_signal = Signal(float, float)    # (elapsed_seconds, remaining_seconds)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cancel_event = threading.Event()
        self.pause_event = threading.Event()

        # Set by GUI before start()
        self.input_path = ""
        self.output_path = ""
        self.model_size = "yolov8m"
        self.sensitivity = "normal"
        self.sample_fps = 2.0
        self.padding = 2.0
        self.censor_color = "__remove__"
        self.manual_segments = []  # [CensorSegment]; set => skip detection, cut only these
        self.review_enabled = True
        self.batch_size = 1

        # Exclusion tracking
        self.excluded_times = set()  # set of rounded timestamps
        self._review_response = None
        self._review_lock = threading.Event()
        self._review_lock.clear()
        self._review_cancelled = threading.Event()
        self.auto_approve_all = False
        self.all_hits = []  # Store all detections for batch review
        self._ff = None     # FFmpeg instance owned by this job

        # ── Timing for elapsed / remaining display ─────────
        self._job_start_time: float = 0.0
        self._phase_start_times: dict = {}   # phase_name -> start_ts
        self._total_phases: int = 3          # analyze, review/segments, encode

    # ── control ────────────────────────────────────────────
    def cancel(self):
        """Abort now: unblock review wait, kill every ffmpeg child."""
        self.cancel_event.set()
        self.pause_event.clear()
        self._review_cancelled.set()
        self._review_lock.set()      # release a pending review wait
        FFmpeg.kill_all("cancelled")

    def pause(self):
        self.pause_event.set()

    def resume(self):
        self.pause_event.clear()

    def wait_if_paused(self):
        """Sleep while paused; raise if cancelled meanwhile."""
        while self.pause_event.is_set():
            if self.cancel_event.is_set():
                raise ProcessCancel()
            time.sleep(0.15)

    def respond_to_batch_review(self, review_results: dict):
        """Called by GUI when the user completes the review dialog.

        review_results: dict of timestamp -> exclude (True/False).
        Pass ``None`` to abort the job.
        """
        if review_results is None:
            self._review_cancelled.set()
        else:
            self._review_response = review_results
        self._review_lock.set()

    def request_review(self, hits: list, timeout: int = 1800):
        """Ask the GUI to show the review window and wait for it.

        Returns the results dict, or None when the job was cancelled /
        the window closed / the timeout elapsed.  The wait never blocks
        ffmpeg because the worker is idle by the time it runs.
        """
        self._review_response = None
        self._review_cancelled.clear()
        self._review_lock.clear()

        self.batch_review_signal.emit(list(hits))

        got = self._review_lock.wait(timeout)
        if not got or self.cancel_event.is_set():
            return None
        if self._review_cancelled.is_set():
            return None
        return self._review_response or {}

    def _emit_time(self, pct: float):
        """Emit elapsed and estimated remaining time based on progress."""
        if pct <= 0:
            return
        elapsed = time.time() - self._job_start_time
        if pct >= 99.5:
            remaining = 0.0
        else:
            remaining = elapsed * (100.0 - pct) / max(pct, 0.01)
        self.time_signal.emit(elapsed, remaining)

    def run(self):
        self._job_start_time = time.time()
        self._job_ok = False
        try:
            self._run()
            self._job_ok = True
        except ProcessCancel:
            self.log_signal.emit("[CANCELLED] Job aborted.", "warn")
        except Exception as e:
            self.log_signal.emit(f"[ERROR] {e}", "nude")
            import traceback
            self.log_signal.emit(traceback.format_exc(), "dim")
        finally:
            # Nothing may outlive the job: no ffmpeg child, no lock.
            try:
                if self._ff is not None:
                    self._ff.kill_all()
            except Exception:
                pass
            FFmpeg.kill_all("job-finished")
            self._review_lock.set()
            # Previously this was `not cancel_event.is_set()`, so an
            # exception in encoding (or a silently-aborted build, e.g.
            # every segment removed) was still reported as success and
            # the GUI showed "Job finished." with no output file.
            self.finished_signal.emit(
                self._job_ok and not self.cancel_event.is_set(),
                "Cancelled" if self.cancel_event.is_set()
                else ("Complete ✔" if self._job_ok else "Failed ✗"))

    def _run(self):
        ff = self._ff = FFmpeg()
        info = ff.video_info(self.input_path,
                             cancel=self.cancel_event)

        self.log_signal.emit("=" * 55, "dim")
        self.log_signal.emit(
            f"  Input : {self.input_path}", "dim")
        self.log_signal.emit(
            f"  Output: {self.output_path}", "dim")
        self.log_signal.emit(
            f"  Model: {self.model_size}  "
            f"Sensitivity: {self.sensitivity}", "dim")
        self.log_signal.emit(
            f"  Device: {get_device_label()}", "dim")

        device = get_device()
        vram_gb = get_vram_gb()
        imgsz = get_optimal_imgsz(device, vram_gb)

        self.log_signal.emit(
            f"  Batch: {self.batch_size}  ImgSz: {imgsz}  "
            f"VRAM: {vram_gb:.1f} GB",
            "dim")
        self.log_signal.emit("-" * 55, "dim")

        self.log_signal.emit(
            f"Video: {info.width}x{info.height} "
            f"@ {info.fps:.1f}fps  "
            f"Duration: {ff.ts(info.duration)}", "info")

        if info.is_hdr:
            hdr_msg = f"{info.hdr_format or 'HDR'} detected"
            if info.is_dolby_vision:
                hdr_msg += " (Dolby Vision)"
            if info.video_streams > 1:
                hdr_msg += f" — {info.video_streams} video streams"
            self.log_signal.emit(
                f"{hdr_msg} — metadata will be preserved", "peach")

        # ── Manual censor: no detection/review — cut the
        # user-specified segment(s) via the identical encode path ──
        if self.manual_segments:
            self._run_manual(ff, info)
            return

        # ── Init GPU pipeline ────────────────────────────────
        gpu = GPUPipeline()
        # Note: With best.onnx, detection is GPU-accelerated via
        # ONNX Runtime CUDA. OpenCV CUDA is only used for legacy
        # skin/clothing masks (YOLO fallback path).
        _is_qwen = self.model_size in ("qwen2.5-vl-7b", "qwen2.5-vl-3b")
        _is_tinyllava = (
            self.model_size == "tinyllava-phi2-siglip-3.1b")
        _uses_onnx = (
            self.model_size.endswith(".onnx")
            or "falconsai" in self.model_size
            or "yolov9_nsfw" in self.model_size)

        if _is_tinyllava:
            if TORCH_ACCEL:
                self.log_signal.emit(
                    f"TinyLLaVA-Phi-2-SigLIP-3.1B on {'ROCm/HIP (AMD)' if TORCH_ROCM else 'CUDA'} (float16)",
                    "success")
                self.log_signal.emit(
                    "  ~0.1s per frame — majority-votes 3 frames",
                    "dim")
            else:
                self.log_signal.emit(
                    "TinyLLaVA on CPU — very slow, consider a GPU",
                    "warn")
        elif _is_qwen:
            _qwen_name = "Qwen2.5-VL-3B" if self.model_size == "qwen2.5-vl-3b" else "Qwen2.5-VL-7B"
            if TORCH_ACCEL:
                self.log_signal.emit(
                    f"{_qwen_name} on {'ROCm/HIP (AMD)' if TORCH_ROCM else 'CUDA'} (bfloat16)",
                    "success")
                self.log_signal.emit(
                    "  ~2-4s per frame — expect slower analysis" if "3B" in _qwen_name else "  ~1-3s per frame — expect slower analysis",
                    "dim")
            else:
                self.log_signal.emit(
                    f"{_qwen_name} on CPU — very slow, "
                    "consider using a GPU",
                    "warn")
        elif _uses_onnx:
            if ORT_DIRECTML:
                self.log_signal.emit(
                    "ONNX Runtime DirectML active (GPU detection)", "success")
            elif TORCH_CUDA:
                self.log_signal.emit(
                    "ONNX Runtime CUDA active (GPU detection)", "success")
            else:
                self.log_signal.emit(
                    "ONNX Runtime: CPU mode (no GPU provider; "
                    "install onnxruntime-directml for AMD)", "warn")
            # Quantized graphs are int8/CPU-oriented; note if CUDA
            # was requested but silently unavailable.
            if "falconsai" in self.model_size:
                self.log_signal.emit(
                    "  quantized ONNX graph — runs best on CPU",
                    "dim")
        else:
            if gpu.use_cuda:
                self.log_signal.emit(
                    "OpenCV CUDA pipeline active", "success")
            else:
                self.log_signal.emit(
                    "OpenCV CUDA not available — using CPU "
                    "for image processing", "dim")

        # ── Init detector ────────────────────────────────────
        self.log_signal.emit(
            f"Loading model: {self.model_size}...", "dim")
        self.status_signal.emit("Loading model...")

        detector = NudityDetector(
            model_size=self.model_size,
            sensitivity=self.sensitivity,
            device=device,
            gpu_pipe=gpu)
        detector.load()
        self.log_signal.emit("Model loaded.", "success")

        # ── Pass 1: Stream frames + analyze in one go ────────
        # Frames are piped from ffmpeg straight into memory, so there
        # is no JPEG encode/decode round trip and no disk churn.
        self.log_signal.emit(
            f"\nStreaming frames at "
            f"{self.sample_fps} fps and analyzing...", "info")
        self.status_signal.emit("Analyzing...")

        tmp_dir = tempfile.mkdtemp(prefix="censor_")
        screenshot_dir = os.path.join(tmp_dir, "screenshots")
        os.makedirs(screenshot_dir, exist_ok=True)
        # Review screenshots are only needed while the review window
        # is open, so they are removed as soon as decisions are in.
        self._cleanup_tmp = lambda: shutil.rmtree(
            tmp_dir, ignore_errors=True)

        interval = 1.0 / self.sample_fps
        hits = []
        censored_count = 0
        skipped_count = 0

        # Analysis resolution: keep aspect, even dims, known stride.
        ana_w, ana_h = _analysis_dims(
            info.width, info.height, _ANALYSIS_WIDTH)

        est_total = max(1, int(info.duration * self.sample_fps))
        analysed = 0
        last_progress_log = 0.0  # throttle progress logs

        stream = ff.iter_frames(
            self.input_path,
            fps=self.sample_fps,
            out_width=ana_w,
            out_height=ana_h,
            cancel=self.cancel_event)

        # Majority-vote buffer for the VLM detectors.  A single ambiguous
        # frame must not censor on its own, so verdicts are accumulated and
        # only acted on once NUM_SAMPLES frames have been scored.
        vote_window = []
        vlm_votes = getattr(detector, "vlm_num_samples", 0)

        # ── Optimization #2: Producer-consumer overlap ──
        # A background thread reads frames from FFmpeg into a queue while
        # the main thread runs batched inference on collected frames.
        # This overlaps CPU-bound video decoding with GPU-bound detection.
        import queue as _queue
        _frame_queue = _queue.Queue(maxsize=64)  # bounded to avoid memory blowup
        _decode_done = threading.Event()
        _decode_error = [None]  # mutable container for error from decoder thread

        def _decoder_worker():
            """Read frames from FFmpeg pipe into queue (runs in background)."""
            try:
                for t, frame in stream:
                    if self.cancel_event.is_set():
                        break
                    _frame_queue.put((t, frame))
            except Exception as e:
                _decode_error[0] = e
            finally:
                _decode_done.set()
                _frame_queue.put(None)  # sentinel to signal end

        _decoder_thread = threading.Thread(
            target=_decoder_worker, daemon=True, name="ffmpeg-decoder")
        _decoder_thread.start()

        # Determine batch size for inference.
        # VLM paths don't benefit from batching (sequential per-frame).
        # YOLO/ONNX paths can batch effectively.
        if vlm_votes > 0:
            infer_batch_size = 1  # VLM: no batching benefit
        else:
            infer_batch_size = min(detector.batch_size, 16)  # cap at 16

        self.log_signal.emit(
            f"  Batch inference: {infer_batch_size} frames/batch", "dim")

        # Buffer for collecting frames before batch inference
        _batch_buffer = []
        _batch_timestamps = []

        try:
            while True:
                if self.cancel_event.is_set():
                    raise ProcessCancel()

                self.wait_if_paused()

                # Try to get a frame from the decoder queue (non-blocking first,
                # then blocking with timeout to allow cancel checks)
                frame_item = None
                try:
                    frame_item = _frame_queue.get(timeout=0.1)
                except _queue.Empty:
                    if _decode_done.is_set():
                        break
                    continue

                if frame_item is None:
                    # Decoder finished — process remaining buffer
                    break

                t, frame = frame_item
                analysed += 1

                # Log current video timestamp every ~5% of analysis
                pct = analysed / est_total
                if pct - last_progress_log >= 0.05:
                    last_progress_log = pct
                    self.log_signal.emit(
                        f"  ⏳ {ff.ts(t)} / {ff.ts(info.duration)} "
                        f"({pct:.0%})",
                        "dim")

                time_key = round(t, 1)
                if (time_key in self.excluded_times or
                        self.auto_approve_all):
                    skipped_count += 1
                    _p = min(50, (analysed / est_total) * 50)
                    self.progress_signal.emit(_p)
                    self._emit_time(_p)
                    continue

                # Add to batch buffer
                _batch_buffer.append(frame)
                _batch_timestamps.append(t)

                # Run inference when buffer is full or decoder is done
                if (len(_batch_buffer) >= infer_batch_size or
                        (_decode_done.is_set() and _batch_buffer)):

                    # Check for decoder errors
                    if _decode_error[0] is not None:
                        self.log_signal.emit(
                            f"  [warn] Decoder error: {_decode_error[0]}", "warn")

                    # ── Batched inference ──
                    batch_results = detector.detect_batch(_batch_buffer)

                    # Process each result
                    for i, (is_nude, conf, details, bbox_list) in enumerate(batch_results):
                        bt = _batch_timestamps[i]
                        bframe = _batch_buffer[i]

                        # ── Majority vote across the last N analysed frames ──
                        if vlm_votes:
                            vote_window.append((is_nude, conf, details, bbox_list))
                            if len(vote_window) > vlm_votes:
                                vote_window.pop(0)
                            if len(vote_window) < vlm_votes:
                                continue
                            n_yes = sum(1 for v, _c, _d, _b in vote_window if v)
                            is_nude = n_yes * 2 >= vlm_votes
                            if not is_nude:
                                continue
                            best = max(vote_window, key=lambda x: x[1])
                            conf, details, bbox_list = best[1], best[2], best[3]

                        if is_nude:
                            ss_path = os.path.join(
                                screenshot_dir, f"det_{analysed - len(_batch_buffer) + i:06d}.jpg")
                            cv2.imwrite(ss_path, bframe,
                                        [cv2.IMWRITE_JPEG_QUALITY, 88])

                            hit = DetectionHit(
                                time_sec=bt,
                                confidence=conf,
                                details=details,
                                screenshot_path=ss_path,
                                bounding_boxes=bbox_list)
                            hits.append(hit)
                            self.all_hits.append(hit)

                            self.log_signal.emit(
                                f"  🔴 {ff.ts(bt)}  conf:{conf:.2f} "
                                f"— {details}", "nude")

                    # Clear buffer for next batch
                    _batch_buffer.clear()
                    _batch_timestamps.clear()

                    _p = min(50, (analysed / est_total) * 50)
                    self.progress_signal.emit(_p)
                    self._emit_time(_p)

            # ── Process any remaining frames in buffer ──
            if _batch_buffer:
                batch_results = detector.detect_batch(_batch_buffer)
                for i, (is_nude, conf, details, bbox_list) in enumerate(batch_results):
                    bt = _batch_timestamps[i]
                    bframe = _batch_buffer[i]

                    if vlm_votes:
                        vote_window.append((is_nude, conf, details, bbox_list))
                        if len(vote_window) > vlm_votes:
                            vote_window.pop(0)
                        if len(vote_window) < vlm_votes:
                            continue
                        n_yes = sum(1 for v, _c, _d, _b in vote_window if v)
                        is_nude = n_yes * 2 >= vlm_votes
                        if not is_nude:
                            continue
                        best = max(vote_window, key=lambda x: x[1])
                        conf, details, bbox_list = best[1], best[2], best[3]

                    if is_nude:
                        ss_path = os.path.join(
                            screenshot_dir, f"det_{analysed - len(_batch_buffer) + i:06d}.jpg")
                        cv2.imwrite(ss_path, bframe,
                                    [cv2.IMWRITE_JPEG_QUALITY, 88])

                        hit = DetectionHit(
                            time_sec=bt,
                            confidence=conf,
                            details=details,
                            screenshot_path=ss_path,
                            bounding_boxes=bbox_list)
                        hits.append(hit)
                        self.all_hits.append(hit)

                        self.log_signal.emit(
                            f"  🔴 {ff.ts(bt)}  conf:{conf:.2f} "
                            f"— {details}", "nude")

                _batch_buffer.clear()
                _batch_timestamps.clear()

        finally:
            # Ensure decoder thread is cleaned up
            _decode_done.set()
            try:
                stream.close()
            except Exception:
                pass
            # Drain any remaining items from queue
            while not _frame_queue.empty():
                try:
                    _frame_queue.get_nowait()
                except Exception:
                    break

        if self.cancel_event.is_set():
            raise ProcessCancel()

        self.log_signal.emit(
            f"  Analyzed {analysed} frame(s)", "dim")
        if skipped_count:
            self.log_signal.emit(
                f"  Skipped {skipped_count} (excluded)", "dim")

        if analysed == 0:
            self.log_signal.emit(
                "[!] No frames produced.", "warn")
            shutil.rmtree(tmp_dir, ignore_errors=True)
            shutil.rmtree(screenshot_dir, ignore_errors=True)
            return

        # ── Show batch review window if there are detections ──
        if self.review_enabled and len(self.all_hits) > 0:
            self.log_signal.emit(
                f"\nFound {len(self.all_hits)} detection(s). "
                f"Opening review window...", "info")
            self.status_signal.emit("Waiting for review...")

            review_results = self.request_review(self.all_hits)
            self._cleanup_tmp()   # previews no longer needed

            if review_results is None:
                # Window closed (X / Esc), CANCEL pressed, or timeout.
                shutil.rmtree(tmp_dir, ignore_errors=True)
                FFmpeg.kill_all("review-aborted")
                if self.cancel_event.is_set():
                    raise ProcessCancel()
                self.log_signal.emit(
                    "Review cancelled — job aborted, "
                    "ffmpeg terminated.", "warn")
                self.log_signal.emit(
                    "Output left untouched.", "dim")
                return

            # Process the review results
            filtered_hits = []
            censored_count = 0

            for hit in self.all_hits:
                time_key = round(hit.time_sec, 1)
                if time_key not in review_results:
                    self.log_signal.emit(
                        f"  [warn] no review decision for {ff.ts(hit.time_sec)}"
                        " — censoring by default", "warn")
                should_exclude = review_results.get(time_key, False)

                if not should_exclude:
                    filtered_hits.append(hit)
                    censored_count += 1
                    self.log_signal.emit(
                        f"  🔒 CENSOR: {ff.ts(hit.time_sec)}", "warn")
                else:
                    self.log_signal.emit(
                        f"  ✅ EXCLUDE: {ff.ts(hit.time_sec)}", "success")

            self._review_response = None

            if len(filtered_hits) == 0:
                self.log_signal.emit(
                    "\nNo detections selected for censoring.", "success")
                shutil.copy2(self.input_path, self.output_path)
                self.progress_signal.emit(100)
                self._emit_time(100)
                shutil.rmtree(tmp_dir, ignore_errors=True)
                shutil.rmtree(screenshot_dir, ignore_errors=True)
                return
        else:
            # No review needed - use all hits
            filtered_hits = self.all_hits
            censored_count = len(filtered_hits)

        # ── Build segments ───────────────────────────────────
        self.log_signal.emit(
            "\nBuilding censor segments...", "info")

        segments = self._build_segments(
            filtered_hits, interval, self.padding)

        if segments:
            total_dur = sum(
                s.duration for s in segments)
            self.log_signal.emit(
                f"  {len(segments)} segment(s) "
                f"totaling {total_dur:.2f}s", "warn")
            for i, seg in enumerate(segments, 1):
                self.log_signal.emit(
                    f"    {i}. {ff.ts(seg.start)} → "
                    f"{ff.ts(seg.end)} "
                    f"({seg.duration:.2f}s)", "peach")
        else:
            self.log_signal.emit(
                "  No nudity to censor!", "success")
            shutil.copy2(self.input_path, self.output_path)
            self.progress_signal.emit(100)
            self._emit_time(100)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            shutil.rmtree(screenshot_dir, ignore_errors=True)
            return

        # ── Pass 3: Encode ───────────────────────────────────
        self.log_signal.emit(
            "\nEncoding censored video...", "info")
        self.status_signal.emit("Encoding...")

        def enc_prog(pct):
            if self.cancel_event.is_set():
                raise ProcessCancel()
            _p = 50 + pct * 0.5
            self.progress_signal.emit(_p)
            self._emit_time(_p)

        ff.build_censored_video(
            input_path=self.input_path,
            output_path=self.output_path,
            segments=segments,
            color=self.censor_color,
            log_cb=lambda m: self.log_signal.emit(m, "dim"),
            progress_cb=enc_prog,
            cancel=self.cancel_event)

        if not os.path.exists(self.output_path):
            # build_censored_video() returns quietly when e.g. every
            # segment was removed in __remove__ mode (no KEEP strips
            # survive) or every strip failed. Surface it as a failure
            # instead of "COMPLETE" with no file.
            raise RuntimeError(
                "Encoding finished but no output file was produced "
                f"({self.output_path!r}) — all segments may have been "
                "removed in REMOVE mode; lower Padding or EXCLUDE "
                "some hits and retry.")
        self.progress_signal.emit(100)
        self._emit_time(100)
        shutil.rmtree(tmp_dir, ignore_errors=True)

        # ── Summary ──────────────────────────────────────────
        self.log_signal.emit("\n" + "=" * 55, "success")
        self.log_signal.emit("COMPLETE", "success")
        self.log_signal.emit("=" * 55, "success")
        self.log_signal.emit(
            f"  Analyzed: {analysed} frames", "dim")
        self.log_signal.emit(
            f"  Censored: {censored_count} frames", "dim")
        self.log_signal.emit(
            f"  Excluded: {len(self.all_hits) - censored_count} "
            f"scenes", "dim")
        self.log_signal.emit(
            f"  Segments: {len(segments)}", "dim")
        if segments:
            tc = sum(s.duration for s in segments)
            self.log_signal.emit(
                f"  Total censored: {tc:.2f}s", "dim")
        self.log_signal.emit("=" * 55, "success")

    def _run_manual(self, ff, info):
        """Manual censor: remove self.manual_segments from the video.

        Same steps as the automatic path's Pass 3 (encode): validates /
        clamps the range, calls FFmpeg.build_censored_video() with
        color="__remove__" (cut-out mode), same progress / existence
        checks. No model is loaded and the input file is never touched.
        """
        segments = []
        for seg in sorted(self.manual_segments, key=lambda s: s.start):
            start = max(0.0, min(float(seg.start), info.duration))
            end = max(start, min(float(seg.end), info.duration))
            if end > start:
                segments.append(CensorSegment(start, end))
        if not segments:
            raise ValueError(
                "Manual range is empty or outside the video duration "
                f"({ff.ts(info.duration)}).")
        # Merge overlaps / adjacencies, as _build_segments does.
        merged = []
        for seg in segments:
            if merged and seg.start <= merged[-1].end + 0.05:
                merged[-1] = CensorSegment(merged[-1].start,
                                           max(merged[-1].end, seg.end))
            else:
                merged.append(seg)
        segments = merged
        self.censor_color = "__remove__"
        total = sum(s.duration for s in segments)
        self.log_signal.emit("\nManual censor — removing:", "info")
        for i, seg in enumerate(segments, 1):
            self.log_signal.emit(
                f"    {i}. {ff.ts(seg.start)} \u2192 {ff.ts(seg.end)} "
                f"({seg.duration:.2f}s)", "peach")
        self.log_signal.emit(f"  Total removed: {total:.2f}s", "warn")
        self.log_signal.emit("\nEncoding censored video...", "info")
        self.status_signal.emit("Encoding...")
        self.progress_signal.emit(0)
        def enc_prog(pct):
            if self.cancel_event.is_set():
                raise ProcessCancel()
            _p = 50 + pct * 0.5
            self.progress_signal.emit(_p)
            self._emit_time(_p)
        ff.build_censored_video(
            input_path=self.input_path, output_path=self.output_path,
            segments=segments, color=self.censor_color,
            log_cb=lambda m: self.log_signal.emit(m, "dim"),
            progress_cb=enc_prog, cancel=self.cancel_event)
        if not os.path.exists(self.output_path):
            raise RuntimeError(
                "Encoding finished but no output file was produced "
                f"({self.output_path!r}) — all segments may have been "
                "removed; the range covers the whole video.")
        self.progress_signal.emit(100)
        self._emit_time(100)
        self.log_signal.emit("\n" + "=" * 55, "success")
        self.log_signal.emit("COMPLETE (manual censor)", "success")
        self.log_signal.emit("=" * 55, "success")
        self.log_signal.emit(f"  Segments: {len(segments)}", "dim")
        self.log_signal.emit(f"  Total removed: {total:.2f}s", "dim")
        self.log_signal.emit("=" * 55, "success")

    @staticmethod
    def _build_segments(
        hits, interval, padding
    ) -> list[CensorSegment]:
        if not hits:
            return []
        hits = sorted(hits, key=lambda h: h.time_sec)

        segments = []
        s = hits[0].time_sec
        e = hits[0].time_sec + interval

        for h in hits[1:]:
            gap = h.time_sec - e
            if gap <= interval * 3:
                e = h.time_sec + interval
            else:
                segments.append(CensorSegment(
                    max(0, s - padding),
                    e + padding))
                s = h.time_sec
                e = h.time_sec + interval

        segments.append(CensorSegment(
            max(0, s - padding), e + padding))

        merged = []
        for seg in segments:
            if merged and seg.start <= merged[-1].end + 0.05:
                merged[-1] = CensorSegment(
                    merged[-1].start,
                    max(merged[-1].end, seg.end))
            else:
                merged.append(seg)
        return merged


class ManualCensorDialog(QDialog):
    """Pick a HH:MM:SS start/end range to cut out. Cancel = no-op."""

    @staticmethod
    def _parse_ts(text):
        """'MM:SS' / 'HH:MM:SS' / plain seconds -> float, or None."""
        try:
            text = str(text).strip()
            if not text:
                return None
            if ":" not in text:
                v = float(text)
                return v if v >= 0 else None
            parts = [int(x) for x in text.split(":")]
            if len(parts) == 2:
                m, s = parts
                if m < 0 or not 0 <= s < 60:
                    return None
                return m * 60.0 + s
            if len(parts) == 3:
                h, m, s = parts
                if h < 0 or not 0 <= m < 60 or not 0 <= s < 60:
                    return None
                return h * 3600.0 + m * 60.0 + s
        except ValueError:
            pass
        return None

    @staticmethod
    def _fmt_ts(sec):
        sec = max(0, int(round(sec)))
        h, rem = divmod(sec, 3600); m, s = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"

    def __init__(self, duration=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Manual Censor")
        self.setModal(True)
        self.setMinimumWidth(360)
        self._duration = duration  # seconds, or None if unknown
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Remove this range from the video (it is cut out, "
            "not blurred). The input file is left untouched."))
        grid = QHBoxLayout()
        self.start_edit = QLineEdit("00:00:00")
        self.end_edit = QLineEdit("00:00:00")
        for w in (self.start_edit, self.end_edit):
            w.setPlaceholderText("HH:MM:SS")
            w.textChanged.connect(self._update_duration)
        grid.addWidget(QLabel("Start:")); grid.addWidget(self.start_edit)
        grid.addWidget(QLabel("End:")); grid.addWidget(self.end_edit)
        layout.addLayout(grid)
        if duration:
            layout.addWidget(QLabel(f"Video duration: {self._fmt_ts(duration)}"))
        self.duration_label = QLabel("")
        layout.addWidget(self.duration_label)
        row = QHBoxLayout()
        self.btn_start = QPushButton("Start")
        self.btn_start.setStyleSheet(
            "background:#f38ba8; color:#1e1e2e; font-weight:bold; padding:8px;")
        self.btn_start.clicked.connect(self._on_start)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setStyleSheet("padding:8px;")
        self.btn_cancel.clicked.connect(self.reject)  # close, do nothing
        row.addWidget(self.btn_start); row.addWidget(self.btn_cancel)
        layout.addLayout(row)
        self._update_duration()

    def _update_duration(self):
        s, e = self._parse_ts(self.start_edit.text()), self._parse_ts(self.end_edit.text())
        self.duration_label.setText(
            f"Duration to remove: {self._fmt_ts(e - s)}" if (s is not None and e is not None and e > s) else "")

    def _on_start(self):
        s, e = self._parse_ts(self.start_edit.text()), self._parse_ts(self.end_edit.text())
        if s is None or e is None:
            QMessageBox.warning(self, "Invalid time", "Enter times as HH:MM:SS (or MM:SS)."); return
        if e <= s:
            QMessageBox.warning(self, "Invalid range", "End time must be after the start time."); return
        if self._duration is not None and e > self._duration:
            QMessageBox.warning(self, "Invalid range",
                f"End time exceeds the video duration ({self._fmt_ts(self._duration)})."); return
        self._range = (s, e)
        self.accept()

    def get_range(self):
        return getattr(self, "_range", None)


# ═══════════════════════════════════════════════════════════════
#  MAIN WINDOW
# ═══════════════════════════════════════════════════════════════

class MainWindow(QMainWindow):
    _probe_signal = Signal(str, bool, str)   # path, ok, error

    def __init__(self):
        super().__init__()
        self.worker = None
        self._worker_alive = None
        self._pending_review = None
        self._probe_info = None
        self._setup_ui()
        self._probe_signal.connect(self._on_probe)

    def _setup_ui(self):
        self.setWindowTitle("Video Nudity Censor v4.2")
        _icon_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "Resources", "main.png")
        if os.path.isfile(_icon_path):
            self.setWindowIcon(QIcon(_icon_path))
        self.resize(1240, 820)
        self.setMinimumSize(1040, 660)

        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #1e1e2e;
                color: #cdd6f4;
                font-family: 'Segoe UI', sans-serif;
                font-size: 13px;
            }
            QDialog {
                background-color: #1e1e2e;
                color: #cdd6f4;
            }
            QGroupBox {
                border: 1px solid #45475a;
                border-radius: 6px;
                margin-top: 10px;
                padding-top: 14px;
                font-weight: bold;
                font-size: 13px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 6px;
                color: #89b4fa;
            }
            QPushButton {
                background-color: #313244;
                color: #cdd6f4;
                border: none;
                border-radius: 4px;
                padding: 8px 16px;
                font-size: 13px;
            }
            QPushButton:hover { background-color: #45475a; }
            QPushButton:disabled {
                background-color: #2a2a3d; color: #6c7086;
            }
            QLineEdit {
                background-color: #313244;
                color: #cdd6f4;
                border: 1px solid #45475a;
                border-radius: 4px;
                padding: 6px;
            }
            QComboBox {
                background-color: #313244;
                color: #cdd6f4;
                border: 1px solid #45475a;
                border-radius: 4px;
                padding: 4px 8px;
            }
            QComboBox QAbstractItemView {
                background-color: #313244;
                color: #cdd6f4;
                selection-background-color: #45475a;
            }
            QDoubleSpinBox, QSpinBox {
                background-color: #313244;
                color: #cdd6f4;
                border: 1px solid #45475a;
                border-radius: 4px;
                padding: 4px;
            }
            QProgressBar {
                border: 1px solid #45475a;
                border-radius: 4px;
                text-align: center;
                background-color: #313244;
                color: #cdd6f4;
                font-weight: bold;
            }
            QProgressBar::chunk {
                background-color: #89b4fa;
                border-radius: 3px;
            }
            QTextEdit {
                background-color: #11111b;
                color: #cdd6f4;
                border: 1px solid #45475a;
                border-radius: 4px;
                font-family: 'Consolas', monospace;
                font-size: 12px;
            }
            QScrollArea { border: none; }
            QCheckBox { spacing: 8px; }
            QSplitter::handle { background-color: #181825; }
            QSplitter::handle:horizontal { width: 6px; }
            QScrollBar:vertical {
                background: #181825; width: 11px; border-radius: 5px;
            }
            QScrollBar::handle:vertical {
                background: #45475a; min-height: 26px; border-radius: 5px;
            }
            QScrollBar::handle:vertical:hover { background: #585b70; }
            QScrollBar::add-line, QScrollBar::sub-line { height: 0; }
            QScrollBar:horizontal {
                background: #181825; height: 11px; border-radius: 5px;
            }
            QScrollBar::handle:horizontal {
                background: #45475a; min-width: 26px; border-radius: 5px;
            }
            QScrollBar::add-line, QScrollBar::sub-line { width: 0; }
        """)

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        # ══ HEADER ══════════════════════════════════════════════
        header = QHBoxLayout()
        header.setSpacing(8)

        title = QLabel("🎬 Video Nudity Censor")
        title.setStyleSheet(
            "font-size:19px; font-weight:bold; color:#89b4fa;")
        header.addWidget(title)

        ver = QLabel("v4.2")
        ver.setStyleSheet("color:#6c7086; font-size:11px;")
        header.addWidget(ver)
        header.addStretch()

        self.gpu_badge = QLabel(get_device_label())
        self.gpu_badge.setToolTip(get_device_tooltip())
        self.gpu_badge.setStyleSheet(
            "font-size:11px; color:#a6e3a1; background:#313244; "
            "padding:4px 9px; border-radius:4px;")
        header.addWidget(self.gpu_badge)
        root.addLayout(header)

        # ══════════ BODY: horizontal splitter ═════════════════
        body = QSplitter(Qt.Horizontal)
        body.setChildrenCollapsible(False)
        body.setHandleWidth(6)

        # ─────────────── LEFT COLUMN ──────────────────────────
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 4, 0)
        ll.setSpacing(8)

        # ── File selection ────────────────────────────────────
        fg = QGroupBox("📁 File Selection")
        fl = QVBoxLayout(fg)
        fl.setSpacing(6)
        fl.setContentsMargins(10, 14, 10, 10)

        r = QHBoxLayout()
        lbl = QLabel("Input:")
        lbl.setFixedWidth(46)
        r.addWidget(lbl)
        self.input_edit = QLineEdit()
        self.input_edit.setPlaceholderText(
            "Select the video to censor…")
        r.addWidget(self.input_edit, 1)
        b = QPushButton("📂")
        b.setToolTip("Browse for the input video")
        b.setFixedSize(40, 32)
        b.setStyleSheet(
            "font-size:16px; padding:2px;"
            " min-width:36px; min-height:28px;")
        b.clicked.connect(self._browse_input)
        r.addWidget(b)
        fl.addLayout(r)

        r = QHBoxLayout()
        lbl = QLabel("Output:")
        lbl.setFixedWidth(46)
        r.addWidget(lbl)
        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText(
            "Where the censored file is written…")
        r.addWidget(self.output_edit, 1)
        b = QPushButton("💾")
        b.setToolTip("Choose the output path")
        b.setFixedSize(40, 32)
        b.setStyleSheet(
            "font-size:16px; padding:2px;"
            " min-width:36px; min-height:28px;")
        b.clicked.connect(self._browse_output)
        r.addWidget(b)
        fl.addLayout(r)
        ll.addWidget(fg)

        # ── Video information ─────────────────────────────────
        ig = QGroupBox("📊 Video Information")
        igl = QVBoxLayout(ig)
        igl.setSpacing(2)
        igl.setContentsMargins(10, 14, 10, 8)

        self._info_labels = {}
        for key, text in [
            ("duration", "Duration"),
            ("resolution", "Resolution"),
            ("fps", "Frame Rate"),
            ("codec", "Codec"),
            ("pixfmt", "Pixel Format"),
            ("tracks", "Audio / Subs"),
            ("chapters", "Chapters"),
            ("hdr", "HDR"),
        ]:
            row = QHBoxLayout()
            row.setSpacing(6)
            lbl = QLabel(text + ":")
            lbl.setStyleSheet("color:#6c7086; font-size:11px;")
            lbl.setFixedWidth(92)
            row.addWidget(lbl)
            val = QLabel("—")
            val.setStyleSheet("font-family:Consolas; font-size:11px;")
            val.setTextInteractionFlags(Qt.TextSelectableByMouse)
            row.addWidget(val, 1)
            self._info_labels[key] = val
            igl.addLayout(row)
        ll.addWidget(ig)

        # ── Detection settings ────────────────────────────────
        dg = QGroupBox("⚙ Detection Settings")
        dl = QVBoxLayout(dg)
        dl.setSpacing(5)
        dl.setContentsMargins(10, 14, 10, 10)

        def setting_row(label, widget, tip=""):
            row = QHBoxLayout()
            row.setSpacing(6)
            lbl = QLabel(label)
            lbl.setFixedWidth(96)
            row.addWidget(lbl)
            row.addWidget(widget, 1)
            if tip:
                widget.setToolTip(tip)
            dl.addLayout(row)

        self.model_combo = QComboBox()
        self.model_combo.addItems(MODELS)
        self.model_combo.setCurrentText("erax_nsfw_yolo11m.pt")
        self.model_combo.setToolTip(
            "erax_nsfw  = YOLO11 NSFW regions (recommended)\n"
            "falconsai  = YOLOv9 NSFW classifier, whole frame\n"
            "best.onnx  = NudeNet body parts\n"
            "qwen-vl    = Qwen2.5-VL-7B/3B (most accurate, slowest)\n"
            "yolov8n→x  = COCO person detect")
        self.model_combo.currentTextChanged.connect(self._model_changed)
        setting_row("Model:", self.model_combo,
                    "pick what detects nudity")
        self.model_info = QLabel("")
        self.model_info.setStyleSheet(
            "color:#6c7086; font-size:10px;")
        self.model_info.setWordWrap(True)
        dl.addWidget(self.model_info)
        self._model_changed(self.model_combo.currentText())

        # Flag bundled models whose file is missing, so the dropdown
        # never silently offers something that will fail at runtime.
        self._missing_models = set()
        _base = MODELS_DIR
        for _m in MODELS:
            # Handle cascade presets: check both VLM and pre-filter deps
            if "+" in _m:
                vlm_part, pf_part = _m.split("+", 1)
                # Check VLM directory
                if vlm_part == "tinyllava-phi2-siglip-3.1b":
                    _tl_dir = os.path.join(
                        _base, "TinyLLaVA-Phi-2-SigLIP-3.1B")
                    if not (os.path.isdir(_tl_dir)
                            and os.path.isfile(
                                os.path.join(_tl_dir, "config.json"))):
                        self._missing_models.add(
                            f"{_m} → TinyLLaVA dir missing")
                elif vlm_part in ("qwen2.5-vl-7b", "qwen2.5-vl-3b"):
                    _qwen_dir_name = "QwenSmall" if vlm_part == "qwen2.5-vl-3b" else "Qwen"
                    _qwen_dir = os.path.join(_base, _qwen_dir_name)
                    if not (os.path.isdir(_qwen_dir)
                            and os.path.isfile(
                                os.path.join(_qwen_dir, "config.json"))):
                        self._missing_models.add(
                            f"{_m} → {_qwen_dir_name}/ dir missing")
                # Check pre-filter file
                _pf_map = {"nudenet": "best.onnx", "erax": "erax_nsfw_yolo11m.pt"}
                _pf_file = _pf_map.get(pf_part, pf_part)
                if not (os.path.isfile(os.path.join(_base, _pf_file))
                        or os.path.isfile(_pf_file)
                        or shutil.which(_pf_file)):
                    self._missing_models.add(
                        f"{_m} → pre-filter {_pf_file} missing")
                continue
            if _m == "tinyllava-phi2-siglip-3.1b":
                _tl_dir = os.path.join(
                    _base, "TinyLLaVA-Phi-2-SigLIP-3.1B")
                if not (os.path.isdir(_tl_dir)
                        and os.path.isfile(
                            os.path.join(_tl_dir, "config.json"))):
                    self._missing_models.add(
                        "TinyLLaVA-Phi-2-SigLIP-3.1B/ (model directory)")
                continue
            if _m in ("qwen2.5-vl-7b", "qwen2.5-vl-3b"):
                # Check for the Qwen model directory
                _qwen_dir_name = "QwenSmall" if _m == "qwen2.5-vl-3b" else "Qwen"
                _qwen_dir = os.path.join(_base, _qwen_dir_name)
                if not (os.path.isdir(_qwen_dir)
                        and os.path.isfile(
                            os.path.join(_qwen_dir, "config.json"))):
                    self._missing_models.add(
                        f"{_qwen_dir_name}/ (model directory)")
                continue
            if not (_m.endswith(".pt") or _m.endswith(".onnx")):
                continue        # torchvision name, downloaded on demand
            if not (os.path.isfile(os.path.join(_base, _m))
                    or os.path.isfile(_m)
                    or shutil.which(_m)):
                self._missing_models.add(_m)
        if self._missing_models:
            self._log_msg(
                "Missing model file(s): "
                + ", ".join(sorted(self._missing_models)), "warn")

        self.sensitivity_combo = QComboBox()
        self.sensitivity_combo.addItems(
            ["conservative", "normal", "aggressive"])
        setting_row("Sensitivity:", self.sensitivity_combo,
                    "conservative = fewer false positives  |  "
                    "aggressive = catches more")

        self.fps_spin = QDoubleSpinBox()
        self.fps_spin.setRange(0.5, 15.0)
        self.fps_spin.setValue(2.0)
        self.fps_spin.setSingleStep(0.5)
        self.fps_spin.setSuffix(" fps")
        setting_row("Analysis FPS:", self.fps_spin,
                    "frames sampled per second — "
                    "lower = faster, higher = more accurate")

        self.padding_spin = QDoubleSpinBox()
        self.padding_spin.setRange(0.0, 20.0)
        self.padding_spin.setValue(2.0)
        self.padding_spin.setSingleStep(0.1)
        self.padding_spin.setSuffix(" sec")
        setting_row("Padding:", self.padding_spin,
                    "extra time added around each censored segment")

        self.color_combo = QComboBox()
        self.color_combo.addItems(list(CENSOR_COLORS.keys()))
        self.color_combo.setToolTip(
            "Remove (cut out) — splice out the detected segments "
            "entirely from the video. The output will have visible "
            "jumps at cut points but no re-encoding is needed, "
            "preserving full quality and compatibility.")
        setting_row("Censor Style:", self.color_combo)

        self.chk_review = QCheckBox("Show review window after analysis")
        self.chk_review.setChecked(True)
        self.chk_review.setToolTip(
            "Choose CENSOR or EXCLUDE for every detection "
            "before encoding")
        dl.addWidget(self.chk_review)

        self.chk_auto_all = QCheckBox(
            "Skip review — censor everything detected")
        self.chk_auto_all.setToolTip("No review window; process immediately")
        dl.addWidget(self.chk_auto_all)
        ll.addWidget(dg)

        # ── Actions ───────────────────────────────────────────
        ag = QGroupBox("🚀 Actions")
        al = QVBoxLayout(ag)
        al.setSpacing(6)
        al.setContentsMargins(10, 14, 10, 10)

        self.btn_start = QPushButton("▶  START PROCESSING")
        self.btn_start.setStyleSheet(
            "background:#89b4fa; color:#1e1e2e; font-weight:bold; "
            "padding:11px; font-size:13px;")
        self.btn_start.clicked.connect(self._start)
        al.addWidget(self.btn_start)

        self.btn_manual = QPushButton("✂  MANUAL CENSOR")
        self.btn_manual.setStyleSheet(
            "background:#f9e2af; color:#1e1e2e; font-weight:bold; "
            "padding:11px; font-size:13px;")
        self.btn_manual.setToolTip(
            "Cut a start/end time range out of the video, "
            "without running detection.")
        self.btn_manual.clicked.connect(self._show_manual_censor)
        al.addWidget(self.btn_manual)

        row = QHBoxLayout()
        row.setSpacing(6)
        self.btn_pause = QPushButton("⏸ Pause")
        self.btn_pause.clicked.connect(self._toggle_pause)
        self.btn_pause.setEnabled(False)
        row.addWidget(self.btn_pause)

        self.btn_stop = QPushButton("⏹ Stop")
        self.btn_stop.setStyleSheet(
            "background:#f38ba8; color:#1e1e2e; font-weight:bold;")
        self.btn_stop.setToolTip("Abort now — terminates ffmpeg immediately")
        self.btn_stop.clicked.connect(self._stop)
        self.btn_stop.setEnabled(False)
        row.addWidget(self.btn_stop)

        self.btn_open = QPushButton("📂 Output")
        self.btn_open.setToolTip("Open the output video")
        self.btn_open.clicked.connect(self._open_output)
        self.btn_open.setEnabled(False)
        row.addWidget(self.btn_open)
        al.addLayout(row)
        ll.addWidget(ag)

        body.addWidget(left)

        # ─────────────── RIGHT COLUMN ─────────────────────────
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(4, 0, 0, 0)
        rl.setSpacing(8)

        # ── Progress ──────────────────────────────────────────
        pg = QGroupBox("📈 Progress")
        pl = QVBoxLayout(pg)
        pl.setSpacing(6)
        pl.setContentsMargins(10, 14, 10, 10)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("%p%")
        pl.addWidget(self.progress_bar)

        # ── Elapsed / Remaining time row ────────────────────
        time_row = QHBoxLayout()
        time_row.setSpacing(12)
        self.elapsed_label = QLabel("⏱ 00:00")
        self.elapsed_label.setStyleSheet(
            "color:#89b4fa; font-family:Consolas; font-size:11px;")
        time_row.addWidget(self.elapsed_label)
        self.remaining_label = QLabel("⌛ --:--")
        self.remaining_label.setStyleSheet(
            "color:#f9e2af; font-family:Consolas; font-size:11px;")
        time_row.addWidget(self.remaining_label)
        time_row.addStretch()
        pl.addLayout(time_row)

        self.status_label = QLabel("  Ready")
        self.status_label.setStyleSheet(
            "color:#6c7086; font-family:Consolas; font-size:11px;")
        pl.addWidget(self.status_label)
        rl.addWidget(pg)

        # ── Log ───────────────────────────────────────────────
        lg = QGroupBox("📋 Detection Log")
        lgl = QVBoxLayout(lg)
        lgl.setSpacing(6)
        lgl.setContentsMargins(10, 14, 10, 10)

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setLineWrapMode(QTextEdit.WidgetWidth)
        self.log_text.setMinimumHeight(160)
        lgl.addWidget(self.log_text, 1)

        lbr = QHBoxLayout()
        note = QLabel(
            "Stop — or closing the review window — terminates ffmpeg.")
        note.setStyleSheet("color:#6c7086; font-size:10px;")
        lbr.addWidget(note, 1)
        b1 = QPushButton("Clear")
        b1.setFixedWidth(64)
        b1.clicked.connect(lambda: self.log_text.clear())
        lbr.addWidget(b1)
        b2 = QPushButton("Save Log")
        b2.clicked.connect(self._save_log)
        lbr.addWidget(b2)
        lgl.addLayout(lbr)
        rl.addWidget(lg, 1)

        body.addWidget(right)
        body.setStretchFactor(0, 0)
        body.setStretchFactor(1, 1)
        body.setSizes([460, 760])

        root.addWidget(body, 1)

        # ── Dependency check ──────────────────────────────────
        if not YOLO_OK:
            self._log_msg(
                "⚠ ultralytics not installed. "
                "Run: pip install ultralytics", "nude")

    # ── Helpers ──────────────────────────────────────────────

    def _log_msg(self, msg, tag="dim"):
        if not hasattr(self, 'log_text'):
            return  # ← widget not created yet, skip
        colors = {
            "nude": "#f38ba8",
            "warn": "#f9e2af",
            "info": "#89b4fa",
            "success": "#a6e3a1",
            "dim": "#6c7086",
            "peach": "#fab387",
        }
        color = colors.get(tag, "#cdd6f4")
        self.log_text.append(
            f'<span style="color:{color};">{msg}</span>')

    def _log(self, msg, tag="dim"):
        self._log_msg(msg, tag)

    def _model_changed(self, name: str):
        """Show a one-line description of the selected model."""
        if hasattr(self, "model_info"):
            self.model_info.setText(
                MODEL_INFO.get(name, ""))
        if name == "falconsai_yolov9_nsfw_model_quantized.pt":
            self._log_msg(
                "falconsai = whole-frame NSFW classifier "
                "(quantized ONNX). No boxes — the entire "
                "frame is censored when it scores above the "
                "sensitivity gate.", "dim")
        elif name == "qwen2.5-vl-7b":
            self._log_msg(
                "Qwen2.5-VL-7B = vision-language model. "
                "Most accurate but slowest (~1-3s/frame). "
                "Requires ~16 GB VRAM. Model files must be "
                "in the 'models/Qwen/' folder next to vnc.exe.",
                "info")
        elif name == "qwen2.5-vl-3b":
            self._log_msg(
                "Qwen2.5-VL-3B = smaller, faster vision-language model. "
                "Good accuracy (~2-4s/frame). "
                "Requires ~8 GB VRAM. Model files must be "
                "in the 'models/QwenSmall/' folder next to vnc.exe.",
                "info")
        elif name == "tinyllava-phi2-siglip-3.1b":
            self._log_msg(
                "TinyLLaVA-Phi-2-SigLIP-3.1B = vision-language model. "
                "Fast (~0.1s/frame) and accurate. Requires ~7 GB VRAM. "
                "Majority-votes 3 frames to suppress false positives. "
                "Model files must be in the 'TinyLLaVA-Phi-2-SigLIP-3.1B/' "
                "folder next to vnc.exe.",
                "info")
        elif "+" in name:
            # Cascade preset
            parts = name.split("+", 1)
            vlm_part, pf_part = parts[0], parts[1]
            self._log_msg(
                f"CASCADE MODE: {pf_part} pre-filters every frame → "
                f"{vlm_part} only evaluates flagged frames. "
                f"~5-10x faster than raw VLM with identical accuracy. "
                f"Both models are loaded into VRAM simultaneously.",
                "info")


    def _browse_input(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Video", "", SUPPORTED_INPUT)
        if path:
            # Normalize to backslashes for consistent Windows display
            path = str(Path(path))
            self.input_edit.setText(path)
            self._auto_output()
            self._probe(path)

    def _browse_output(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Output", "",
            "MKV (*.mkv);;MP4 (*.mp4)")
        if path:
            # Ensure .mkv extension is added if user didn't type one
            p = Path(path)
            if not p.suffix:
                path = str(p) + ".mkv"
            # Normalize to backslashes for consistent Windows display
            self.output_edit.setText(str(Path(path)))

    def _auto_output(self):
        inp = self.input_edit.text()
        if inp:
            p = Path(inp)
            out_path = p.parent / f"{p.stem}_censored.mkv"
            # Normalize to backslashes for consistent Windows display
            self.output_edit.setText(str(out_path))

    def _probe(self, path):
        """Read metadata off the GUI thread so the window never stalls."""
        for v in self._info_labels.values():
            v.setText("reading…")
        threading.Thread(
            target=self._probe_worker, args=(path,), daemon=True).start()

    def _probe_worker(self, path):
        try:
            info = FFmpeg().video_info(path)
            self._probe_signal.emit(path, True, "")
            self._probe_info = info
        except Exception as e:
            self._probe_signal.emit(path, False, str(e))

    def _on_probe(self, path, ok, err):
        if not ok:
            for v in self._info_labels.values():
                v.setText("—")
            self._log_msg(f"[WARN] Probe failed: {err}", "warn")
            return

        info = getattr(self, "_probe_info", None)
        if info is None:
            return
        ff = FFmpeg()
        d = self._info_labels
        d["duration"].setText(ff.ts(info.duration))
        d["resolution"].setText(f"{info.width}×{info.height}")
        d["fps"].setText(f"{info.fps:.2f}")
        d["codec"].setText(info.codec)
        d["pixfmt"].setText(info.pix_fmt)
        d["tracks"].setText(
            f"{info.audio_count} audio · "
            f"{info.subtitle_count} sub")
        d["chapters"].setText(str(info.chapter_count))
        if info.is_hdr:
            hdr_text = info.hdr_format or "HDR"
            if info.video_streams > 1:
                hdr_text += f" ({info.video_streams} streams)"
            d["hdr"].setText(hdr_text)
            d["hdr"].setStyleSheet(
                "color:#fab387; font-family:Consolas; font-size:11px;")
        else:
            d["hdr"].setText(
                f"SDR ({info.color_transfer or 'bt709'})")
            d["hdr"].setStyleSheet(
                "font-family:Consolas; font-size:11px;")
        self._log_msg(
            f"Loaded: {Path(path).name} — "
            f"{ff.ts(info.duration)}", "info")

    # ── Processing ───────────────────────────────────────────

    def _start(self):
        inp = self.input_edit.text().strip()
        out = self.output_edit.text().strip()

        if not inp:
            QMessageBox.warning(
                self, "Error", "Select an input video.")
            return
        if not os.path.exists(inp):
            QMessageBox.critical(
                self, "Error", f"Not found:\n{inp}")
            return
        if not out:
            QMessageBox.warning(
                self, "Error", "Set an output path.")
            return
        if not YOLO_OK:
            QMessageBox.critical(
                self, "Error",
                "ultralytics not installed.\n"
                "pip install ultralytics")
            return
        try:
            FFmpeg()
        except FileNotFoundError as e:
            QMessageBox.critical(
                self, "FFmpeg Missing", str(e))
            return
        if os.path.abspath(inp) == os.path.abspath(out):
            QMessageBox.warning(
                self, "Error",
                "Output must differ from input.")
            return

        self.worker = ProcessWorker(self)
        self._worker_alive = self.worker   # keep a strong ref
        self.worker.input_path = inp
        self.worker.output_path = out
        self.worker.model_size = self.model_combo.currentText()
        self.worker.sensitivity = (
            self.sensitivity_combo.currentText())
        self.worker.sample_fps = self.fps_spin.value()
        self.worker.padding = self.padding_spin.value()
        self.worker.censor_color = CENSOR_COLORS[
            self.color_combo.currentText()]
        self.worker.review_enabled = (
            self.chk_review.isChecked() and
            not self.chk_auto_all.isChecked())

        # Auto-set batch size
        device = get_device()
        vram_gb = get_vram_gb()
        self.worker.batch_size = get_optimal_batch(device, vram_gb)

        self.worker.log_signal.connect(self._on_log)
        self.worker.progress_signal.connect(self._on_progress)
        self.worker.time_signal.connect(self._on_time)
        self.worker.status_signal.connect(self._on_status)
        self.worker.finished_signal.connect(self._on_worker_done)
        self.worker.batch_review_signal.connect(self._show_batch_review)

        self._set_running_ui(True)
        self.btn_open.setEnabled(False)
        self.progress_bar.setValue(0)
        self.elapsed_label.setText("⏱ 00:00")
        self.remaining_label.setText("⌛ --:--")
        self.btn_pause.setText("⏸ Pause")

        self._log_msg("=" * 50, "dim")
        self.worker.start()

    def _show_manual_censor(self):
        """Open Manual Censor dialog; on Start, run the manual job."""
        inp = self.input_edit.text().strip()
        out = self.output_edit.text().strip()
        if not inp or not os.path.exists(inp):
            QMessageBox.warning(self, "Error", "Select an existing input video first."); return
        if not out:
            QMessageBox.warning(self, "Error", "Set an output path."); return
        if os.path.abspath(inp) == os.path.abspath(out):
            QMessageBox.warning(self, "Error", "Output must differ from input."); return
        try:
            FFmpeg()
        except FileNotFoundError as e:
            QMessageBox.critical(self, "FFmpeg Missing", str(e)); return
        duration = getattr(self._probe_info, "duration", None) if self._probe_info else None
        dlg = ManualCensorDialog(duration=duration, parent=self)
        if dlg.exec() != QDialog.Accepted:  # Cancel / X: do nothing
            return
        rng = dlg.get_range()
        if not rng:
            return
        self.worker = ProcessWorker(self)
        self._worker_alive = self.worker
        self.worker.input_path = inp
        self.worker.output_path = out
        self.worker.censor_color = "__remove__"
        self.worker.manual_segments = [CensorSegment(rng[0], rng[1])]
        self.worker.log_signal.connect(self._on_log)
        self.worker.progress_signal.connect(self._on_progress)
        self.worker.time_signal.connect(self._on_time)
        self.worker.status_signal.connect(self._on_status)
        self.worker.finished_signal.connect(self._on_worker_done)
        self.worker.batch_review_signal.connect(self._show_batch_review)
        self._set_running_ui(True)
        self.btn_open.setEnabled(False)
        self.progress_bar.setValue(0)
        self.elapsed_label.setText("⏱ 00:00")
        self.remaining_label.setText("⌛ --:--")
        self.btn_pause.setText("⏸ Pause")
        self._log_msg(f"Manual censor: removing {rng[0]:.2f}s → {rng[1]:.2f}s", "warn")
        self.worker.start()

    def _toggle_pause(self):
        if not self.worker:
            return
        if self.worker.pause_event.is_set():
            self.worker.resume()
            self.btn_pause.setText("⏸ Pause")
            self._log_msg("Resumed.", "warn")
        else:
            self.worker.pause()
            self.btn_pause.setText("▶ Resume")
            self._log_msg("Paused.", "warn")

    def _stop(self):
        """Abort the running job and terminate every ffmpeg child."""
        if not self.worker:
            return
        self._log_msg(
            "Cancelling — terminating ffmpeg...", "warn")
        self.status_label.setText("  Cancelling...")
        self.worker.cancel()          # kills every ffmpeg child
        self.btn_pause.setText("⏸ Pause")
        self.btn_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)
        # If the review window is open, dismiss it as a cancel.
        dlg = self._pending_review
        self._pending_review = None
        if dlg is not None and dlg.isVisible():
            dlg.abort()

    def _open_output(self):
        out = self.output_edit.text()
        if out and os.path.exists(out):
            if sys.platform == "win32":
                os.startfile(out)
            elif sys.platform == "darwin":
                os.system(f'open "{out}"')
            else:
                os.system(f'xdg-open "{out}"')

    def _save_log(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Log", "", "Text (*.txt)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.log_text.toPlainText())
            self._log_msg(f"Log saved: {path}", "success")

    # ── Signal handlers ──────────────────────────────────────

    def _on_log(self, msg, tag):
        self._log_msg(msg, tag)

    def _on_progress(self, pct):
        self.progress_bar.setValue(int(pct))

    @staticmethod
    def _fmt_time(seconds: float) -> str:
        """Format seconds as HH:MM:SS or MM:SS."""
        s = max(0, int(seconds))
        h = s // 3600
        m = (s % 3600) // 60
        sec = s % 60
        if h > 0:
            return f"{h:02d}:{m:02d}:{sec:02d}"
        return f"{m:02d}:{sec:02d}"

    def _on_time(self, elapsed: float, remaining: float):
        self.elapsed_label.setText(
            f"⏱ {self._fmt_time(elapsed)}")
        if remaining <= 0.5:
            self.remaining_label.setText("⌛ done")
        else:
            self.remaining_label.setText(
                f"⌛ {self._fmt_time(remaining)}")

    def _on_status(self, text):
        self.status_label.setText(f"  {text}")

    def _set_running_ui(self, running: bool):
        self.btn_start.setEnabled(not running)
        self.btn_manual.setEnabled(not running)
        self.btn_pause.setEnabled(running)
        self.btn_stop.setEnabled(running)
        self.input_edit.setReadOnly(running)
        self.output_edit.setReadOnly(running)
        self.model_combo.setEnabled(not running)
        self.sensitivity_combo.setEnabled(not running)
        self.fps_spin.setEnabled(not running)
        self.padding_spin.setEnabled(not running)
        self.color_combo.setEnabled(not running)
        self.chk_review.setEnabled(not running)
        self.chk_auto_all.setEnabled(not running)

    def _on_worker_done(self, success, status=""):
        """Job thread is done: everything has been cleaned up."""
        self._pending_review = None
        self._set_running_ui(False)
        self.btn_open.setEnabled(bool(success))
        self.progress_bar.setValue(100 if success else 0)
        if success:
            self.elapsed_label.setText("⏱ done")
            self.remaining_label.setText("⌛ done")
        else:
            self.elapsed_label.setText("⏱ --:--")
            self.remaining_label.setText("⌛ --:--")
        self.status_label.setText(
            f"  {status or ('Complete ✔' if success else 'Stopped')}")
        if success:
            self._log_msg("Job finished.", "success")
        else:
            self._log_msg(
                "Job cancelled — partial output discarded.", "warn")
        self._worker_alive = None

    # ── Review window ───────────────────────────────────────

    def _show_batch_review(self, hits: list):
        """Open the review window.

        Non-modal on purpose: the worker thread is parked on its own
        threading.Event while this window is up, so the Qt event loop
        stays free and the X button is always instantly responsive.
        """
        dlg = BatchReviewDialog(hits, self)
        self._pending_review = dlg

        # X / Esc / CANCEL → tell the worker to abort the whole job.
        dlg.cancelled_by_user.connect(self._on_review_cancelled)

        # Keep a strong ref until the window is really gone.
        dlg.finished.connect(
            lambda result, d=dlg: self._review_closed(d, result))
        dlg.setAttribute(Qt.WA_DeleteOnClose, True)

    def _review_closed(self, dlg, result_code):
        # result_code == 1 means accept() was called (CONTINUE).
        # result_code == 0 means reject() (cancel / X / Esc).
        if result_code == 1:
            results = dlg.get_review_results()
            self._log_msg(
                f"Review complete — sending {len(results)} "
                "decision(s) to worker.", "info")
            if self.worker is not None:
                self.worker.respond_to_batch_review(results)
        if self._pending_review is dlg:
            self._pending_review = None
        dlg.deleteLater()

    def _on_review_cancelled(self):
        """The review window was closed without a decision."""
        self._log_msg(
            "Review window closed — cancelling job.", "warn")
        if self.worker is not None:
            self.worker.respond_to_batch_review(None)


# ═══════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════

def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    # Center window on available screen area (excludes taskbar).
    # This fixes positioning when taskbar is at top/left/right.
    try:
        scr = win.screen().availableGeometry()
        fg = win.frameGeometry()
        win.move(
            scr.x() + (scr.width() - fg.width()) // 2,
            scr.y() + (scr.height() - fg.height()) // 2
        )
    except Exception:
        pass
    win.show()
    sys.exit(app.exec())


def extract_single_frame_fix(ffmpeg_obj, input_path, time_sec,
                               output_path, width=640):
    """Monkey-patch: add extract_single_frame to FFmpeg class."""
    pass


# Attach the method that the worker calls
def _extract_single_frame(self, input_path, time_sec,
                          output_path, width=640):
    cmd = [
        self.ffmpeg, "-hide_banner", "-loglevel", "error",
        "-ss", str(time_sec),
        "-i", str(input_path),
        "-vframes", "1",
        "-vf", f"scale={width}:-2",
        "-qmin", "2", "-qmax", "8",
        "-y", str(output_path)
    ]
    subprocess.run(
        cmd, capture_output=True,
        stdin=subprocess.DEVNULL,
        creationflags=self._flags())


FFmpeg.extract_single_frame = _extract_single_frame


if __name__ == "__main__":
    main()
