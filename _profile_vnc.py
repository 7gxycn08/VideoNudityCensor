"""
Profile vnc.py detection bottlenecks on your hardware.
Run with: .venv\Scripts\python.exe _profile_vnc.py
"""
import sys, os, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")

import numpy as np
import cv2
import torch

# Synthetic test frame at analysis resolution
FRAME_W, FRAME_H = 480, 270
frame = np.random.randint(0, 255, (FRAME_H, FRAME_W, 3), dtype=np.uint8)
device = "0" if torch.cuda.is_available() else "cpu"

print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB")
print()

WARMUP = 5
RUNS = 30

def bench(fn, warmup=WARMUP, runs=RUNS):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return np.mean(times)*1000, np.min(times)*1000, np.max(times)*1000

# ── 1. erax_nsfw YOLO ──
from ultralytics import YOLO
t0 = time.perf_counter()
model_erax = YOLO("erax_nsfw_yolo11m.pt")
if device != "cpu": model_erax.to(torch.device("cuda"))
load_ms = (time.perf_counter()-t0)*1000
mean, mn, mx = bench(lambda: model_erax(frame, verbose=False, conf=0.25, device=device, imgsz=640))
print(f"erax_nsfw YOLO    | load:{load_ms:.0f}ms | infer: {mean:.1f}ms avg, {mn:.1f}min, {mx:.1f}max")

# ── 2. NudeNet ONNX ──
import onnxruntime as ort
providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"]
t0 = time.perf_counter()
sess_nude = ort.InferenceSession("best.onnx", providers=providers)
load_ms = (time.perf_counter()-t0)*1000
input_name = sess_nude.get_inputs()[0].name

imgsz = 320
scale = min(imgsz/FRAME_W, imgsz/FRAME_H)
nw, nh = int(FRAME_W*scale), int(FRAME_H*scale)
resized = cv2.resize(frame, (nw, nh))
blob_base = np.full((imgsz,imgsz,3), 114, dtype=np.uint8)
px, py = (imgsz-nw)//2, (imgsz-nh)//2
blob_base[py:py+nh, px:px+nw] = resized
blob_f = blob_base[:,:,::-1].astype(np.float32)/255.0
blob_nchw = blob_f.transpose(2,0,1)[np.newaxis]

mean, mn, mx = bench(lambda: sess_nude.run(None, {input_name: blob_nchw}))
print(f"NudeNet ONNX      | load:{load_ms:.0f}ms | infer: {mean:.1f}ms avg, {mn:.1f}min, {mx:.1f}max")

# Test batched ONNX
try:
    blob_batch = np.concatenate([blob_nchw]*8, axis=0)
    sess_b = ort.InferenceSession("best.onnx", providers=providers)
    sess_b.run(None, {input_name: blob_batch})  # verify it works
    mean_b, _, _ = bench(lambda: sess_b.run(None, {input_name: blob_batch}), warmup=3, runs=10)
    print(f"  └─ batch=8         |          | infer: {mean_b:.1f}ms total ({mean_b/8:.1f}ms/frame)")
except Exception as e:
    print(f"  └─ batch=8 FAILED: {e}")

# ── 3. FALCON classifier ──
t0 = time.perf_counter()
sess_falcon = ort.InferenceSession("falconsai_yolov9_nsfw_model_quantized.pt", providers=providers)
load_ms = (time.perf_counter()-t0)*1000
f_in = sess_falcon.get_inputs()[0].name
img224 = cv2.cvtColor(cv2.resize(frame,(224,224)), cv2.COLOR_BGR2RGB).astype(np.float32)/255.0
img224 = img224.transpose(2,0,1)[np.newaxis]
mean, mn, mx = bench(lambda: sess_falcon.run(None, {f_in: img224}))
print(f"FALCON ONNX       | load:{load_ms:.0f}ms | infer: {mean:.1f}ms avg, {mn:.1f}min, {mx:.1f}max")

# ── 4. YOLOv8m person detection ──
t0 = time.perf_counter()
model_v8 = YOLO("yolov8m.pt")
if device != "cpu": model_v8.to(torch.device("cuda"))
load_ms = (time.perf_counter()-t0)*1000
mean, mn, mx = bench(lambda: model_v8(frame, verbose=False, conf=0.25, device=device, imgsz=640))
print(f"yolov8m COCO      | load:{load_ms:.0f}ms | infer: {mean:.1f}ms avg, {mn:.1f}min, {mx:.1f}max")

# ── 5. Batch YOLO test ──
batch_frames = [frame]*8
t0 = time.perf_counter()
for f in batch_frames:
    model_erax(f, verbose=False, conf=0.25, device=device, imgsz=640)
t_seq = time.perf_counter()-t0

t0 = time.perf_counter()
model_erax(batch_frames, verbose=False, conf=0.25, device=device, imgsz=640)
t_batch = time.perf_counter()-t0

print(f"\nBatch YOLO (erax):")
print(f"  8x sequential: {t_seq*1000:.1f}ms ({t_seq/8*1000:.1f}ms/frame)")
print(f"  8x batched:    {t_batch*1000:.1f}ms ({t_batch/8*1000:.1f}ms/frame)")
print(f"  Speedup:       {t_seq/t_batch:.2f}x")

# ── 6. Skin/clothing masks ──
from vnc import GPUPipeline
gpu = GPUPipeline()
print(f"\nGPUPipeline CUDA: {gpu.use_cuda}")
mean, mn, _ = bench(lambda: gpu.skin_mask(frame))
print(f"skin_mask:        {mean:.2f}ms avg")
mean, mn, _ = bench(lambda: gpu.clothing_mask(frame))
print(f"clothing_mask:    {mean:.2f}ms avg")

# ── 7. TinyLLaVA (if available) ──
tl_dir = "TinyLLaVA-Phi-2-SigLIP-3.1B"
if os.path.isdir(tl_dir):
    from vnc import TinyLLaVADetector
    t0 = time.perf_counter()
    tl = TinyLLaVADetector(device="cuda:0" if torch.cuda.is_available() else "cpu")
    tl.load()
    load_ms = (time.perf_counter()-t0)*1000
    mean, mn, mx = bench(lambda: tl.detect(frame), warmup=3, runs=10)
    print(f"\nTinyLLaVA 3.1B     | load:{load_ms:.0f}ms | infer: {mean:.1f}ms avg, {mn:.1f}min")
    print(f"  With 3-frame vote: ~{mean*3:.0f}ms per decision")

# ── 8. Qwen2.5-VL-3B (if available) ──
qw_dir = "QwenSmall"
if os.path.isdir(qw_dir):
    from vnc import QwenVLDetector
    t0 = time.perf_counter()
    qw = QwenVLDetector(device="cuda:0" if torch.cuda.is_available() else "cpu", model_variant="3b")
    qw.load()
    load_ms = (time.perf_counter()-t0)*1000
    mean, mn, mx = bench(lambda: qw.detect(frame), warmup=2, runs=5)
    print(f"\nQwen2.5-VL-3B      | load:{load_ms:.0f}ms | infer: {mean:.1f}ms avg, {mn:.1f}min")

# ── VRAM summary ──
if torch.cuda.is_available():
    print(f"\nVRAM used: {torch.cuda.memory_allocated()/1024**3:.2f} GB alloc, {torch.cuda.memory_reserved()/1024**3:.2f} GB reserved")

print("\nDone. Paste these results back for tailored recommendations.")
