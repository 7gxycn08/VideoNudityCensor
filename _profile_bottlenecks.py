
import sys, os, time
os.chdir(r"D:\Backup\backup\CensorScript")
sys.path.insert(0, ".")

import numpy as np
import cv2

# Create a synthetic test frame at analysis resolution (480px wide)
frame = np.random.randint(0, 255, (270, 480, 3), dtype=np.uint8)

print("=== Profiling detection paths ===\n")

from ultralytics import YOLO
import torch

device = "0" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

# Test erax_nsfw model
t0 = time.perf_counter()
model_erax = YOLO("erax_nsfw_yolo11m.pt")
if device != "cpu":
    model_erax.to(torch.device("cuda"))
t_load = time.perf_counter() - t0
print(f"\nerax_nsfw load: {t_load:.2f}s")

# Warmup
for _ in range(5):
    model_erax(frame, verbose=False, conf=0.25, device=device, imgsz=640)

# Timed runs
times = []
for _ in range(30):
    t0 = time.perf_counter()
    results = model_erax(frame, verbose=False, conf=0.25, device=device, imgsz=640)
    times.append(time.perf_counter() - t0)
print(f"erax_nsfw infer: mean={np.mean(times)*1000:.1f}ms, min={np.min(times)*1000:.1f}ms, max={np.max(times)*1000:.1f}ms")

# Test NudeNet ONNX
import onnxruntime as ort
t0 = time.perf_counter()
providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"]
sess_nude = ort.InferenceSession("best.onnx", providers=providers)
t_load_onnx = time.perf_counter() - t0
print(f"\nNudeNet ONNX load: {t_load_onnx:.2f}s")
print(f"NudeNet providers: {sess_nude.get_providers()}")

input_name = sess_nude.get_inputs()[0].name
input_shape = sess_nude.get_inputs()[0].shape
print(f"NudeNet input: {input_name} shape={input_shape}")

# Prepare blob
imgsz = 320
scale = min(imgsz / 480, imgsz / 270)
new_w, new_h = int(480 * scale), int(270 * scale)
resized = cv2.resize(frame, (new_w, new_h))
blob = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
pad_x = (imgsz - new_w) // 2
pad_y = (imgsz - new_h) // 2
blob[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = resized
blob = blob[:, :, ::-1].astype(np.float32) / 255.0
blob = blob.transpose(2, 0, 1)[np.newaxis]

# Warmup
for _ in range(5):
    sess_nude.run(None, {input_name: blob})

times_onnx = []
for _ in range(30):
    t0 = time.perf_counter()
    outputs = sess_nude.run(None, {input_name: blob})
    times_onnx.append(time.perf_counter() - t0)
print(f"NudeNet ONNX infer: mean={np.mean(times_onnx)*1000:.1f}ms, min={np.min(times_onnx)*1000:.1f}ms")

# Test falconsai classifier
t0 = time.perf_counter()
sess_falcon = ort.InferenceSession("falconsai_yolov9_nsfw_model_quantized.pt", providers=providers)
t_load_falcon = time.perf_counter() - t0
print(f"\nFALCON ONNX load: {t_load_falcon:.2f}s")
print(f"FALCON providers: {sess_falcon.get_providers()}")

f_input_name = sess_falcon.get_inputs()[0].name
f_input_shape = sess_falcon.get_inputs()[0].shape
print(f"FALCON input shape: {f_input_shape}")

# Prepare 224x224 input
sz = 224
img224 = cv2.resize(frame, (sz, sz))
img224 = cv2.cvtColor(img224, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
img224 = img224.transpose(2, 0, 1)[np.newaxis]

for _ in range(5):
    sess_falcon.run(None, {f_input_name: img224})

times_falcon = []
for _ in range(30):
    t0 = time.perf_counter()
    sess_falcon.run(None, {f_input_name: img224})
    times_falcon.append(time.perf_counter() - t0)
print(f"FALCON infer: mean={np.mean(times_falcon)*1000:.1f}ms, min={np.min(times_falcon)*1000:.1f}ms")

# Test YOLOv8m (COCO person detection)
t0 = time.perf_counter()
model_v8 = YOLO("yolov8m.pt")
if device != "cpu":
    model_v8.to(torch.device("cuda"))
t_load_v8 = time.perf_counter() - t0
print(f"\nyolov8m load: {t_load_v8:.2f}s")

for _ in range(5):
    model_v8(frame, verbose=False, conf=0.25, device=device, imgsz=640)

times_v8 = []
for _ in range(30):
    t0 = time.perf_counter()
    model_v8(frame, verbose=False, conf=0.25, device=device, imgsz=640)
    times_v8.append(time.perf_counter() - t0)
print(f"yolov8m infer: mean={np.mean(times_v8)*1000:.1f}ms, min={np.min(times_v8)*1000:.1f}ms")

# Test skin mask computation
from vnc import GPUPipeline
gpu = GPUPipeline()
print(f"\nGPUPipeline CUDA: {gpu.use_cuda}")

# Warmup
for _ in range(5):
    gpu.skin_mask(frame)
    
times_skin = []
for _ in range(30):
    t0 = time.perf_counter()
    gpu.skin_mask(frame)
    times_skin.append(time.perf_counter() - t0)
print(f"skin_mask: mean={np.mean(times_skin)*1000:.2f}ms, min={np.min(times_skin)*1000:.2f}ms")

for _ in range(5):
    gpu.clothing_mask(frame)
times_cloth = []
for _ in range(30):
    t0 = time.perf_counter()
    gpu.clothing_mask(frame)
    times_cloth.append(time.perf_counter() - t0)
print(f"clothing_mask: mean={np.mean(times_cloth)*1000:.2f}ms, min={np.min(times_cloth)*1000:.2f}ms")

# Test ffmpeg frame extraction overhead  
import subprocess
print("\n=== FFmpeg pipe test ===")
# Just measure the overhead of spawning and reading one frame
t0 = time.perf_counter()
proc = subprocess.Popen(
    ["ffmpeg", "-hide_banner", "-loglevel", "error", 
     "-f", "lavfi", "-i", f"color=c=red:s=480x270:d=1:r=2",
     "-vf", "fps=2,scale=480:270:flags=bilinear,format=rgb24",
     "-f", "rawvideo", "-threads", "0", "pipe:1"],
    stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL)
buf = proc.stdout.read(480*270*3)
t_pipe = time.perf_counter() - t0
proc.kill()
print(f"FFmpeg pipe spawn+1frame: {t_pipe*1000:.1f}ms")

print("\n=== Summary ===")
print(f"All models running on {'GPU' if torch.cuda.is_available() else 'CPU'}")
print(f"Analysis resolution: 480x270 (from _ANALYSIS_WIDTH=480)")
