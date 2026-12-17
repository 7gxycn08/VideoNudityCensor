# Video Nudity Censor v4.1

<img width="640" height="480" alt="image" src="https://github.com/user-attachments/assets/d2a1bf6a-89c2-41f0-95cf-ba3d1e60b683" />

GPU-accelerated automated nudity detection and censorship for video files with interactive review and quality-preserving output.

## Features

- **Multiple Detection Models**: YOLOv8 (person detection), NudeNet ONNX (body parts), YOLO11 NSFW, Qwen2.5-VL (7B/3B vision-language models), TinyLLaVA-Phi-2-SigLIP
- **GPU Acceleration**: CUDA support for OpenCV, PyTorch, and ONNX Runtime with automatic CPU fallback
- **Interactive Review**: Batch review dialog to approve/exclude each detection before encoding
- **Quality Preservation**: Strip-based processing keeps clean segments untouched; hardware-accelerated encoding (NVENC) when available
- **HDR Support**: Preserves HDR metadata (HDR10, HLG, Dolby Vision) and multi-stream videos
- **Smart Blurring**: Model-aware blur strategies with precise body-part detection for preview thumbnails

## Requirements

```bash
pip install PySide6 opencv-python ultralytics numpy Pillow torch onnxruntime-gpu
```

**System Dependencies:**
- FFmpeg (must be on PATH)
- CUDA-capable NVIDIA GPU (recommended, falls back to CPU)
- Windows 10/11 or Linux

## Usage

```bash
python vnc.py
```

### Workflow

1. **Select Input Video**: Browse for the video file to censor
2. **Choose Detection Model**: Pick from available models (default: erax_nsfw_yolo11m.pt)
3. **Configure Settings**:
   - Sensitivity: conservative / normal / aggressive
   - Analysis FPS: frames sampled per second (0.5-15 fps)
   - Padding: extra time around censored segments
4. **Start Processing**: Analyze video and detect nudity
5. **Review Detections** (optional): Approve or exclude each detection with blurred previews
6. **Encode Output**: Censored segments are removed; clean parts preserved

## Detection Models

| Model | Type | Speed | Accuracy | VRAM |
|-------|------|-------|----------|------|
| erax_nsfw_yolo11m.pt | YOLO11 NSFW regions | Fast | Good | 2-4 GB |
| best.onnx (NudeNet) | Body part detection | Fast | Excellent | 2 GB |
| falconsai_yolov9_nsfw | Whole-frame classifier | Very fast | Fair | 1 GB |
| yolov8n/s/m/l/x | COCO person + skin analysis | Medium | Variable | 2-6 GB |
| qwen2.5-vl-3b | Vision-language model | Slow (~2-4s/frame) | Excellent | 8 GB |
| qwen2.5-vl-7b | Vision-language model | Very slow (~1-3s/frame) | Best | 16 GB |
| tinyllava-phi2-siglip-3.1b | Vision-language model | Medium (~0.1s/frame) | Very good | 7 GB |

## Architecture

### Core Components

- **NudityDetector**: Unified detection interface supporting all models
- **GPUPipeline**: CUDA-accelerated skin/clothing mask generation
- **FFmpeg**: Video I/O, frame streaming, strip building, and encoding
- **ProcessWorker**: Background thread for analysis and encoding
- **BatchReviewDialog**: Interactive review window with async blur previews

### Processing Pipeline

1. **Analysis Phase**: Stream frames at configured FPS, run detection model
2. **Majority Voting** (VLMs): Sample 3 consecutive frames, require 2+ votes to censor
3. **Review Phase** (optional): Show blurred thumbnails for manual approval/exclusion
4. **Segment Building**: Merge nearby detections with configurable padding
5. **Encoding Phase**: Build video strips (censored/removed/clean), concat with stream copy or re-encode

### Censoring Modes

- **Remove (cut out)**: Splice out detected segments entirely (no re-encoding, preserves quality)
- Future modes: black bar, white bar, solid color overlay

## Key Features Explained

### Strip-Based Processing
Instead of re-encoding the entire video, only censored segments are processed. Clean segments are extracted as-is and concatenated losslessly when possible, preserving original quality and reducing encode time.

### Model-Aware Blur Strategy
Preview thumbnails use intelligent blur regions:
- **NudeNet/erax**: Precise body-part bounding boxes (always fully blurred)
- **VLMs**: Secondary NudeNet pass for precise regions
- **Fallback**: Whole-frame blur with adjustable strength slider

### Hardware Encoding
Automatically selects NVENC hardware encoders (h264_nvenc, hevc_nvenc) when CUDA is available. Falls back to software encoders (libx264, libx265) with automatic retry on failure.

## Configuration

Settings are controlled via the GUI:
- **Model**: Detection model selection
- **Sensitivity**: Detection threshold (conservative → aggressive)
- **Analysis FPS**: Sampling rate (lower = faster, higher = more accurate)
- **Padding**: Extra time added around censored segments (0-5 seconds)
- **Review Window**: Enable/disable manual review before encoding

## Performance Tips

- **Fastest**: falconsai_yolov9_nsfw (whole-frame classifier, no bounding boxes)
- **Best Accuracy**: qwen2.5-vl-7b or best.onnx (NudeNet)
- **Balanced**: erax_nsfw_yolo11m.pt (default) or tinyllava-phi2-siglip-3.1b
- **Lower Analysis FPS**: Reduces analysis time but may miss short scenes
- **Higher Padding**: Adds safety margin around detections

## Known Limitations

- VLM models (Qwen, TinyLLaVA) are significantly slower than YOLO/ONNX models
- CPU-only mode is very slow for VLM models
- Very large videos (>10 GB) may require extended analysis time
- Subtitle synchronization requires remapping when segments are removed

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

**Out of memory**: Use smaller models (yolov8n instead of yolov8x) or reduce analysis FPS

## License

MIT

## Acknowledgments

- Detection models: Ultralytics YOLO, NudeNet, Qwen-VL, TinyLLaVA
- GPU acceleration: CUDA, OpenCV CUDA, ONNX Runtime, PyTorch
- Video processing: FFmpeg
- GUI framework: PySide6 (Qt for Python)

---



