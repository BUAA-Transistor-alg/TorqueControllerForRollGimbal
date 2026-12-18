#!/bin/bash
# 在脚本所在目录（项目根目录）建立 build，按固定编译参数配置并编译。
# 从任意工作目录调用都构建到项目根目录下的 build。
set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_DIR}"

mkdir -p build
cd build

cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -mavx2 -mtune=native -ffp-contract=off -fno-math-errno -funroll-loops" \
  -DCMAKE_EXE_LINKER_FLAGS="-ffp-contract=off" \
  -DCMAKE_SHARED_LINKER_FLAGS="-ffp-contract=off"

make -j"$(nproc)"
