#!/usr/bin/env bash
# Initializes a TensorRT C++ project layout inside an **already-cloned** git repo.
# Usage:
#   ./init_trt_layout.sh            # create files/dirs if missing
#   ./init_trt_layout.sh --force    # overwrite existing files
#
# This script does NOT run `git init`. Run it from the repo root.
set -euo pipefail

FORCE=0
if [[ "${1:-}" == "--force" ]]; then
  FORCE=1
fi

# sanity: are we in a git repo?
if [[ ! -d ".git" ]]; then
  echo "[x] This directory doesn't look like a git repo ('.git' missing). Aborting." >&2
  exit 1
fi

say()  { printf "\033[1;32m[+] %s\033[0m\n" "$*"; }
warn() { printf "\033[1;33m[!] %s\033[0m\n" "$*"; }

write_file() {
  local path="$1"; shift
  local content="$*"
  if [[ -e "$path" && $FORCE -eq 0 ]]; then
    warn "skip (exists): $path"
    return 0
  fi
  mkdir -p "$(dirname "$path")"
  printf "%s" "$content" > "$path"
  say "wrote: $path"
}

mkkeep() {
  local dir="$1"
  mkdir -p "$dir"
  # Track empty directories with .gitkeep
  if [[ ! -e "$dir/.gitkeep" ]]; then
    printf "" > "$dir/.gitkeep"
    say "touch: $dir/.gitkeep"
  fi
}

# Create directories
mkkeep "include"
mkkeep "src"
mkkeep "models"
mkkeep "data"
mkdir -p "env" "build" "out"

# .gitignore (create or overwrite with --force)
read -r -d '' GITIGNORE << 'EOF'
# local env
env/trt-env.sh

# build + caches + outputs
build/
out/
cache/
*.plan
*.engine
*.cache
*.timing
*.log

# models/binaries
models/*.onnx
models/*.pth
*.zip
*.tar.gz

# CMake
CMakeFiles/
CMakeCache.txt
cmake-build-*/

# IDE
.vscode/
.idea/
EOF
write_file ".gitignore" "$GITIGNORE"

# env template
read -r -d '' ENVEX << 'EOF'
# copy to env/trt-env.sh and edit; DO NOT COMMIT trt-env.sh
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"

# Where you unpacked the TensorRT tarball
export TRT_DIR="$HOME/opt/TensorRT-<version>"
export LD_LIBRARY_PATH="$TRT_DIR/lib:$LD_LIBRARY_PATH"
export CPATH="$TRT_DIR/include:$CPATH"
EOF
write_file "env/trt-env.example" "$ENVEX"

# CMakeLists.txt (stub)
read -r -d '' CMAKE << 'EOF'
cmake_minimum_required(VERSION 3.20)
project(trt_yolo_bench LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# TODO: add TensorRT/CUDA find logic and targets once code exists.
# add_executable(convert src/convert_main.cpp)
# add_executable(infer   src/infer_main.cpp)
# add_executable(bench   src/bench_main.cpp)
EOF
write_file "CMakeLists.txt" "$CMAKE"

# README.md (minimal starter; overwrite only with --force)
read -r -d '' README << 'EOF'
# <project-name>

Minimal C++ (CMake) scaffold for an ONNX → TensorRT pipeline.
This repo assumes WSL2/Ubuntu 22.04 (or native Ubuntu).

## Quickstart
```bash
# copy env template, edit paths, and activate
cp env/trt-env.example env/trt-env.sh
$EDITOR env/trt-env.sh
source env/trt-env.sh

# configure & build
mkdir -p build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Layout
```
.
├─ env/
│  ├─ trt-env.example        # template (commit)
│  └─ trt-env.sh             # your local copy (ignored)
├─ include/                  # headers
├─ src/                      # C++ sources
├─ models/                   # put .onnx here (ignored)
├─ data/                     # images / calib sets (ignored)
├─ build/                    # cmake build dir (ignored)
├─ out/                      # outputs (ignored)
├─ CMakeLists.txt
└─ README.md
```
EOF
write_file "README.md" "$README"

say "Done."
echo "Next:"
echo "  cp env/trt-env.example env/trt-env.sh && \$EDITOR env/trt-env.sh && source env/trt-env.sh"
echo "  mkdir -p build && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j"

