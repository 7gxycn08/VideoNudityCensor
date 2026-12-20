
import sys, os, time
os.chdir(r"D:\Backup\backup\CensorScript")
sys.path.insert(0, ".")

import numpy as np
import cv2
import torch

frame = np.random.randint(0, 255, (270, 480, 3), dtype=np.uint8)

print("=== VLM Detection Profiling ===\n")

# ── TinyLLaVA ──
from vnc import TinyLLaVADetector
t0 = time.perf_counter()
tl = TinyLLaVADetector(sensitivity="normal", device="cuda:0" if torch.cuda.is_available() else "cpu")
tl.load()
t_load_tl = time.perf_counter() - t0
print(f"TinyLLaVA load: {t_load_tl:.2f}s")

# Warmup
from PIL import Image
rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
pil_img = Image.fromarray(rgb)
for _ in range(3):
    tl.detect(frame)

times_tl = []
for _ in range(10):
    t0 = time.perf_counter()
    is_nude, conf, details = tl.detect(frame)
    times_tl.append(time.perf_counter() - t0)
print(f"TinyLLaVA infer: mean={np.mean(times_tl)*1000:.1f}ms, min={np.min(times_tl)*1000:.1f}ms, max={np.max(times_tl)*1000:.1f}ms")
print(f"  -> With NUM_SAMPLES=3 majority vote: ~{np.mean(times_tl)*3*1000:.0f}ms per decision")

# ── Qwen2.5-VL-3B ──
from vnc import QwenVLDetector
t0 = time.perf_counter()
qw = QwenVLDetector(sensitivity="normal", device="cuda:0" if torch.cuda.is_available() else "cpu", model_variant="3b")
qw.load()
t_load_qw = time.perf_counter() - t0
print(f"\nQwen2.5-VL-3B load: {t_load_qw:.2f}s")

# Warmup  
for _ in range(2):
    qw.detect(frame)

times_qw = []
for _ in range(5):
    t0 = time.perf_counter()
    is_nude, conf, details = qw.detect(frame)
    times_qw.append(time.perf_counter() - t0)
print(f"Qwen2.5-VL-3B infer: mean={np.mean(times_qw)*1000:.1f}ms, min={np.min(times_qw)*1000:.1f}ms, max={np.max(times_qw)*1000:.1f}ms")

# Check VRAM usage
if torch.cuda.is_available():
    print(f"\nVRAM after loading all models: {torch.cuda.memory_allocated()/1024**3:.2f} GB allocated, {torch.cuda.memory_reserved()/1024**3:.2f} GB reserved")

print("\n=== Batch Inference Test ===")
# Test if YOLO supports batch inference for speedup
from ultralytics import YOLO
model = YOLO("erax_nsfw_yolo11m.pt")
if torch.cuda.is_available():
    model.to(torch.device("cuda"))

# Single frame
batch_frames = [frame] * 8
t0 = time.perf_counter()
results_single = []
for f in batch_frames:
    r = model(f, verbose=False, conf=0.25, device="0", imgsz=640)
    results_single.append(r)
t_single = time.perf_counter() - t0

# Batched (ultralytics supports list input)
t0 = time.perf_counter()
results_batch = model(batch_frames, verbose=False, conf=0.25, device="0", imgsz=640)
t_batch = time.perf_counter() - t0

print(f"8 frames sequential: {t_single*1000:.1f}ms ({t_single/8*1000:.1f}ms/frame)")
print(f"8 frames batched:    {t_batch*1000:.1f}ms ({t_batch/8*1000:.1f}ms/frame)")
print(f"Speedup: {t_single/t_batch:.2f}x")

# Test with larger batch
batch_frames_16 = [frame] * 16
t0 = time.perf_counter()
results_16 = model(batch_frames_16, verbose=False, conf=0.25, device="0", imgsz=640)
t_batch16 = time.perf_counter() - t0
print(f"16 frames batched:   {t_batch16*1000:.1f}ms ({t_batch16/16*1000:.1f}ms/frame)")

# Test ONNX batch inference
import onnxruntime as ort
sess = ort.InferenceSession("best.onnx", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
input_name = sess.get_inputs()[0].name

# Single
blob_single = blob  # already prepared above... let me recreate
imgsz = 320
scale = min(imgsz / 480, imgsz / 270)
new_w, new_h = int(480 * scale), int(270 * scale)
resized = cv2.resize(frame, (new_w, new_h))
blob_base = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
pad_x = (imgsz - new_w) // 2
pad_y = (imgsz - new_h) // 2
blob_base[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = resized
blob_f = blob_base[:, :, ::-1].astype(np.float32) / 255.0
blob_nchw = blob_f.transpose(2, 0, 1)[np.newaxis]

t0 = time.perf_counter()
for _ in range(8):
    sess.run(None, {input_name: blob_nchw})
t_onnx_single = time.perf_counter() - t0

# Batched ONNX (need to check if model supports dynamic batch)
print(f"\nNudeNet ONNX 8x sequential: {t_onnx_single*1000:.1f}ms ({t_onnx_single/8*1000:.1f}ms/frame)")

# Try dynamic batch
try:
    blob_batch = np.stack([blob_nchw[0]] * 8)[np.newaxis]  # wrong shape, try proper
    blob_batch = np.concatenate([blob_nchw] * 8, axis=0)   # [8, 3, 320, 320]
    sess2 = ort.InferenceSession("best.onnx", providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                                  provider_options=[{"device_id": 0}])
    out = sess2.run(None, {input_name: blob_batch})
    print(f"NudeNet ONNX batch=8 works! Output shape: {out[0].shape}")
    
    t0 = time.perf_counter()
    for _ in range(5):
        sess2.run(None, {input_name: blob_batch})
    t_onnx_batch = time.perf_counter() - t0
    print(f"NudeNet ONNX 8x batched: {t_onnx_batch*1000:.1f}ms ({t_onnx_batch/5/8*1000:.1f}ms/frame)")
    print(f"ONNX batch speedup: {(t_onnx_single/8) / (t_onnx_batch/5/8):.2f}x")
except Exception as e:
    print(f"NudeNet ONNX batch failed: {e}")
