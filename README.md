# TRT Inference Bench (ONNX → TensorRT Converter MVP)

A lean, C++/CMake project that turns **ONNX** models into **TensorRT** serialized engines (`.plan`) with deterministic cache keys, atomic writes, and a minimal CLI. Built for **WSL/Linux** first; works on native Ubuntu too.

> tl;dr: `convert --onnx model.onnx --engine-dir build/engines --precision fp16 --dyn 640x640 --batch 1`

---

## Why this exists

- Reproducible, fast engine builds
- Deterministic engine names (no cache collisions)
- C++ for the hot path, minimal deps
- Clear metadata of what was built

---

## Implemented (MVP)

- **Converter library** (`trt_converter`)
  - ONNX parse via TensorRT ONNX parser (explicit-batch)
  - Handles **CHW** and **NCHW** (batch fixed to 1 for NCHW)
  - One optimization profile (min/opt/max) — often all equal for dev
  - **FP32/FP16** build; TF32 toggle
  - Deterministic engine key (ONNX hash + TRT ver + SM + precision + shape + batch)
  - Atomic write `.plan` + `.meta.json`
  - Per-engine file lock to avoid double builds
- **CLI**: optional `convert` app
- **Unit tests**: key + hash (GoogleTest via FetchContent)
- **CMake**: system TensorRT or `TRT_DIR` tarball

> ONNX hashing currently uses **FNV-1a 64-bit**. TODO: switch to **SHA-256** (OpenSSL).

---

## Layout
```
.
├─ include/
│  └─ trt/
│     ├─ Converter.hpp
│     └─ Logger.hpp
├─ src/
│  ├─ Converter.cpp
│  └─ convert_main.cpp        # optional
├─ tests/
│  ├─ test_engine_key.cpp
│  └─ test_onnx_hash.cpp
├─ build/                     # ignored
├─ models/                    # ignored
├─ out/                       # ignored
└─ CMakeLists.txt
```

---

## Prereqs

### GPU / CUDA
- NVIDIA GPU (tested: **RTX 3060 Ti / sm_86**)
- CUDA Toolkit (e.g., 12.x). `nvcc --version` should work.

### TensorRT
**System packages (Ubuntu):**
```bash
sudo apt update
sudo apt install -y libnvinfer-dev libnvonnxparsers-dev libnvinfer-plugin-dev
```

**Tarball:**
```bash
export TRT_DIR=$HOME/opt/TensorRT-10.13.x
export LD_LIBRARY_PATH="$TRT_DIR/lib:$LD_LIBRARY_PATH"
```

CMake detects system paths; if `TRT_DIR` is set, it uses that.

### (Optional) SHA-256
```bash
sudo apt install -y libssl-dev
```

---

## Build
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

---

## Usage
```bash
./build/convert   --onnx models/yolov5n.onnx   --engine-dir build/engines   --precision fp16   --dyn 640x640   --batch 1
```
Outputs:
```
build/engines/<engine-key>.plan
build/engines/<engine-key>.meta.json
```

Engine key:
```
<onnxHash>__trt<ver>__sm<sm>__<precision>__dyn<WxH>__bs<B>
```

---

## Inspect engines
```bash
trtexec --loadEngine build/engines/<engine>.plan         --shapes input.1:1x3x640x640         --dumpProfile --dumpLayerInfo --separateProfileRun         --exportTimes out/times.json         --exportProfile out/profile.json         --exportLayerInfo out/layers.json         --verbose
```
Optional:
```bash
polygraphy inspect engine build/engines/<engine>.plan --show layers --show tactics
```

---

## Troubleshooting
- **Dims/profile mismatch** → Ensure only H/W are set; N=1 for NCHW
- **Parser errors** → Re-export with `opset<=20`, `dynamic=True`, `simplify=True`
- **Engine incompatible GPU** → Engines are arch-specific (e.g., sm_86 vs sm_75)
- **Low utilization during build** → Normal; use timing cache & tight profiles
- **WSL slowness** → Keep files in Linux FS, not `/mnt/c`

---

## Roadmap
- Timing cache load/save
- SHA-256 hashing
- Inference app + YOLO postproc
- Benchmark CLI
- INT8 calibrator/QAT
- ModelManager (cache/compat policy)

---

## License
MIT
