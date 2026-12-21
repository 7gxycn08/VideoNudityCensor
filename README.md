# Video Nudity Censor v4.2

<img width="640" height="480" alt="image" src="https://github.com/user-attachments/assets/d2a1bf6a-89c2-41f0-95cf-ba3d1e60b683" />

GPU-accelerated automated nudity detection and censorship for video files with interactive review and quality-preserving output.

## What's new in v4.2

- **Cascade detection presets** — a cheap pre-filter (NudeNet or erax) screens every frame and only flagged/borderline frames reach a slow VLM, giving ~5–10× faster VLM analysis with identical final accuracy (see [Cascade Models](#cascade-models)).
- **Batched, producer–consumer analysis** — a background FFmpeg decoder thread feeds a bounded frame queue while the main thread runs batched inference (`detect_batch`), overlapping CPU decoding with GPU detection. YOLO/ONNX batch sizes are chosen from available VRAM (capped at 16 in the analysis worker).
- **Voice-aligned subtitle remapping** — subtitles are no longer remapped from measured strip durations alone. After concatenation, audio from the original and output is compared with a voice-activity-detection (VAD) energy-envelope cross-correlation, drift is corrected when needed, and the remapped tracks are muxed back into the finished file.
- **Blur strength slider fixed** — the slider now controls *both* the whole-frame blur and precise body-part blurs (previously precise regions were always at full strength and ignored the slider). A whole-frame blur is always applied, with precise regions blurred on top. Slider steps are now 1% for both arrow-key and page keys, and changing it re-blurs every item.
- **UI responsiveness** — review-item button presses defer UI refreshes via `QTimer.singleShot(0, …)` so rapid clicking no longer blocks the main thread.
- **Manual Censor** — cut a start/end time range (`HH:MM:SS`) out of a video without running detection. It reuses the same strip/encode pipeline as automatic removal, including measured strip durations and voice-aligned subtitle remapping; Cancel leaves the input untouched.
- **AMD support** — ROCm/HIP PyTorch is detected as a GPU backend, ONNX runs via DirectML (`onnxruntime-directml`) on AMD/Windows, and re-encoding uses AMF hardware encoders where available. On launch the app auto-switches the `.venv` between `onnxruntime-gpu` and `onnxruntime-directml` to match the detected GPU.
- **Models under `models/`** — bundled single-file models live in `models/*.pt` / `*.onnx`, multi-file models in `models/Qwen/`, `models/QwenSmall/` and `models/TinyLLaVA-Phi-2-SigLIP-3.1B/`.
- **Fixes** — job success is only reported when encoding actually produced an output file; review decisions are recorded even when a dialog closes early; segments are clamped to the video duration; per-track subtitle codec selection (ASS vs. SubRip) is handled correctly.

## Features

- **Multiple Detection Models**: YOLOv8 (person detection), NudeNet ONNX (body parts), YOLO11 NSFW, Qwen2.5-VL (7B/3B vision-language models), TinyLLaVA-Phi-2-SigLIP — plus six **cascade presets** combining a fast pre-filter with a VLM verdict
- **GPU Acceleration**: CUDA (NVIDIA), ROCm/HIP (AMD PyTorch), and DirectML (AMD/Intel ONNX) support for PyTorch/ONNX Runtime, with automatic CPU fallback
- **Batched Inference**: Native batch paths for erax YOLO, NudeNet ONNX (letterboxed, with IoU-0.45 NMS), and the FALCON classifier; VRAM-aware batch sizing; producer–consumer decoding/inference overlap
- **Interactive Review**: Batch review dialog to approve/exclude each detection before encoding, with async, model-aware blur previews
- **Quality Preservation**: Strip-based processing keeps clean segments untouched; hardware-accelerated encoding (NVENC on NVIDIA, AMF on AMD) when available
- **Manual Censor**: Cut any `HH:MM:SS` start/end range out of a video without detection — same strip encoding, subtitle extraction, and voice-aligned subtitle remapping as automatic removal
- **HDR Support**: Preserves HDR metadata (HDR10, HLG, Dolby Vision) and multi-stream videos
- **Manual Censor**: `ManualCensorDialog` (HH:MM:SS start/end) feeding `ProcessWorker._run_manual()`, which skips detection and calls the same `FFmpeg.build_censored_video()` REMOVE pipeline
- **Voice-Aligned Subtitles**: VAD cross-correlation of original vs. output audio corrects subtitle drift after cutting; all text subtitle tracks are remapped and muxed back in
- **Smart Blurring**: Model-aware blur strategies with precise body-part detection for preview thumbnails, both layers scaled by one strength slider

## Requirements

```bash
pip install PySide6 opencv-python ultralytics numpy Pillow torch onnxruntime-gpu  # NVIDIA
# AMD/Windows (DirectML for ONNX):  pip install onnxruntime-directml
```

**System Dependencies:**
- FFmpeg (must be on PATH)
- NVIDIA GPU (CUDA, recommended) or AMD GPU (ROCm PyTorch / DirectML ONNX / AMF encoding); falls back to CPU
- Windows 10/11 or Linux

## Usage

```bash
python vnc.py
```

### Workflow

1. **Select Input Video**: Browse for the video file to censor
2. **Choose Detection Model**: Pick from available models (default: erax_nsfw_yolo11m.pt), including cascade presets such as `qwen2.5-vl-3b+nudenet`
3. **Configure Settings**:
   - Sensitivity: conservative / normal / aggressive
   - Analysis FPS: frames sampled per second (0.5–15 fps)
   - Padding: extra time around censored segments
4. **Start Processing**: Analyze video and detect nudity
5. **Review Detections** (optional): Approve or exclude each detection with blurred previews
6. **Encode Output**: Censored segments are removed; clean parts preserved, then subtitles are voice-aligned and muxed in

### Manual Censor

1. Select an input video and output path as usual.
2. Click **✂ MANUAL CENSOR** and enter a start and end time (`HH:MM:SS`; `MM:SS` and plain seconds also work).
3. **Start** cuts exactly that range out; **Cancel** closes the dialog and changes nothing. No model is loaded and no detection or review is run — the range is encoded through the same `build_censored_video` REMOVE path, so subtitles after the cut are remapped via the measured-strip-duration + voice-alignment steps.

## Detection Models

| Model | Type | Speed | Accuracy | VRAM |
|-------|------|-------|----------|------|
| erax_nsfw_yolo11m.pt | YOLO11 NSFW regions | Fast | Good | 2–4 GB |
| best.onnx (NudeNet) | Body part detection | Fast | Excellent | 2 GB |
| falconsai_yolov9_nsfw | Whole-frame classifier | Very fast | Fair | 1 GB |
| yolov8n/s/m/l/x | COCO person + skin analysis | Medium | Variable | 2–6 GB |
| qwen2.5-vl-3b | Vision-language model | Slow (~2–4 s/frame) | Excellent | 8 GB |
| qwen2.5-vl-7b | Vision-language model | Very slow (~1–3 s/frame) | Best | 16 GB |
| tinyllava-phi2-siglip-3.1b | Vision-language model | Medium (~0.1 s/frame) | Very good | 7 GB |

### Cascade Models

Cascade presets use the `vlm+prefilter` syntax. The pre-filter runs on every frame; only frames the pre-filter flags (or rates borderline, confidence ≥ 0.15) go to the VLM for the final verdict. Clearly clean frames never touch the VLM. Both models are loaded into VRAM simultaneously, so budget for the VLM *plus* the pre-filter.

| Cascade preset | Pre-filter → Final verdict | Notes |
|----------------|---------------------------|-------|
| `qwen2.5-vl-3b+nudenet` | NudeNet (~4 ms) → Qwen2.5-VL-3B | ~5–10× faster than raw Qwen-3B |
| `qwen2.5-vl-7b+nudenet` | NudeNet → Qwen2.5-VL-7B | Best accuracy, significantly faster than raw 7B |
| `tinyllava-phi2-siglip-3.1b+nudenet` | NudeNet → TinyLLaVA | ~5–10× faster than raw TinyLLaVA |
| `qwen2.5-vl-3b+erax` | erax NSFW YOLO (~10 ms) → Qwen2.5-VL-3B | Good balance of speed and recall |
| `qwen2.5-vl-7b+erax` | erax → Qwen2.5-VL-7B | Best accuracy with erax pre-filtering |
| `tinyllava-phi2-siglip-3.1b+erax` | erax → TinyLLaVA | Fast pre-filter, VLM verdict |

## Architecture

### Core Components

- **NudityDetector**: Unified detection interface supporting all models, including lazy-loaded cascade pre-filters and a `detect_batch()` entry point that dispatches to model-specific batch implementations (sequential fallback where batching doesn't help, e.g. VLMs and YOLOv8 person/skin analysis)
- **GPUPipeline**: CUDA-accelerated skin/clothing mask generation
- **FFmpeg**: Video I/O, frame streaming, strip building, encoding, subtitle extraction/remuxing, and PCM audio extraction for voice alignment
- **ProcessWorker**: Background thread for analysis and encoding; during analysis a daemon `ffmpeg-decoder` thread produces frames into a bounded queue (max 64) while the worker consumes them in batches
- **BatchReviewDialog**: Interactive review window with async blur previews (`_BlurWorker` / `_BlurProcessingWorker` threads)

### Processing Pipeline

1. **Analysis Phase**: A background decoder thread streams frames from FFmpeg at the configured FPS into a queue; the worker accumulates batches (up to 16 frames for YOLO/ONNX, 1 for VLMs) and runs `detect_batch`
2. **Majority Voting** (VLMs): Sample 3 consecutive frames, require 2+ votes to censor
3. **Review Phase** (optional): Show blurred thumbnails for manual approval/exclusion
4. **Segment Building**: Merge nearby detections with configurable padding
5. **Encoding Phase**: Build video strips (censored/removed/clean), concatenate with stream copy or re-encode
6. **Voice Alignment & Subtitle Muxing**: Extract audio from original and output, cross-correlate energy envelopes, correct the strip-duration time map if drift > 0.5 s, remap all subtitle tracks, and mux them into the finished output

### Censoring Modes

- **Remove (cut out)**: Splice out detected segments entirely (no re-encoding, preserves quality). This is currently the only mode offered in the GUI.

## Key Features Explained

### Strip-Based Processing
Instead of re-encoding the entire video, only censored segments are processed. Clean segments are extracted as-is and concatenated losslessly when possible, preserving original quality and reducing encode time.

### Model-Aware Blur Strategy
Preview thumbnails use intelligent blur regions:
- **Whole-frame blur is always applied** (slider-controlled), so no preview is left unblurred
- **NudeNet/erax**: Precise body-part bounding boxes are additionally blurred on top
- **VLMs**: Secondary NudeNet pass for precise regions
- The slider (0% = no blur, 100% = full blur, default 90%) scales *both* layers: precise regions use `round(3 × strength)` Gaussian passes and are blended with the original by strength, and moving it re-blurs all reviewed items (debounced by 150 ms)

### Hardware Encoding
Automatically selects NVENC hardware encoders (h264_nvenc, hevc_nvenc) on CUDA, or AMF encoders (h264_amf, hevc_amf, av1_amf) on AMD/ROCm, after verifying the encoder exists in the installed FFmpeg build. Falls back to software encoders (libx264, libx265) with automatic retry on failure. On launch, the app detects the GPU and swaps the `.venv` between `onnxruntime-gpu` and `onnxruntime-directml` if needed (set `VNC_AUTO_SWITCH_DONE=1` to suppress).

### Voice-Aligned Subtitle Remapping
The v4.2 pipeline extracts mono 16 kHz PCM audio from both the source and the concatenated output, computes normalized RMS energy envelopes (50 ms windows, 10 ms hop), and finds the global offset by cross-correlation. If the voice-derived offset disagrees with the measured-strip-duration map by more than 0.5 s, the map is progressively corrected; otherwise the measured map is trusted. Files with no usable audio, very short audio (< 5 s), or low-confidence correlation fall back safely to the measured-duration map. Remapped ASS tracks are skipped for MP4/MOV containers, which cannot hold them.

## Configuration

Settings are controlled via the GUI:
- **Model**: Detection model selection, including cascade presets
- **Sensitivity**: Detection threshold (conservative → aggressive)
- **Analysis FPS**: Sampling rate (lower = faster, higher = more accurate)
- **Padding**: Extra time added around censored segments (0–20 seconds)
- **Review Window**: Enable/disable manual review before encoding
- **Blur Strength**: Preview blur intensity (0–100%, default 90%); controls both whole-frame and precise-region blur

## Performance Tips

- **Fastest**: falconsai_yolov9_nsfw (whole-frame classifier, no bounding boxes), or a cascade preset if you need VLM accuracy
- **Best Accuracy**: qwen2.5-vl-7b or best.onnx (NudeNet)
- **Balanced**: erax_nsfw_yolo11m.pt (default) or tinyllava-phi2-siglip-3.1b
- **VLM accuracy without the wait**: `qwen2.5-vl-7b+nudenet` / `qwen2.5-vl-3b+erax` cascades — the pre-filter skips most frames before the VLM runs
- **Batching**: YOLO/ONNX models process up to 16 frames per inference call with decoding overlapped; batch size scales with VRAM (≥ 20 GB: 32, ≥ 12 GB: 16, ≥ 8 GB: 8, ≥ 6 GB: 4, ≥ 4 GB: 2 — worker caps at 16). VLMs run one frame at a time
- **Lower Analysis FPS**: Reduces analysis time but may miss short scenes
- **Higher Padding**: Adds safety margin around detections

## Known Limitations

- VLM models (Qwen, TinyLLaVA) are significantly slower than YOLO/ONNX models; cascades help but still load both models into VRAM
- CPU-only mode is very slow for VLM models, and batching gives no benefit there (batch size 1)
- Very large videos (>10 GB) may require extended analysis time
- Voice-aligned subtitle remapping needs extractable audio and falls back to measured strip durations when audio is missing, too short, or unreliable; subtitle synchronization still depends on that fallback map in those cases

## Troubleshooting

**FFmpeg not found**: Install system FFmpeg and ensure it's on PATH
```bash
# Windows
winget install Gyan.FFmpeg

# Ubuntu/Debian
sudo apt install ffmpeg

# macOS
brew install ffmpeg
```

**CUDA errors**: Ensure CUDA toolkit matches PyTorch version, or run in CPU mode (slower)

**Out of memory**: Use smaller models (yolov8n instead of yolov8x) or reduce analysis FPS; for cascades, drop to a `+nudenet` or `+erax` pre-filter with the 3B VLM instead of 7B

## License

MIT

## Acknowledgments

- Detection models: Ultralytics YOLO, NudeNet, Qwen-VL, TinyLLaVA
- GPU acceleration: CUDA, OpenCV CUDA, ONNX Runtime, PyTorch
- Video processing: FFmpeg
- GUI framework: PySide6 (Qt for Python)
