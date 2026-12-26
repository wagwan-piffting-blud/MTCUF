#!/usr/bin/env bash
# Build mtcuf/libmtcuf.so from src/ (CUDA evidence kernel + OpenMP decoder) on Linux.
# CUDA: apt packages cuda-nvcc-13-5 + cuda-cudart-dev-13-5 + libcublas-dev-13-5 (mt_maxima_tc's matrix products) from
# NVIDIA's repo. Override CUDA_PATH_MTCUF / MTCUF_ARCH
# (default sm_89 = RTX 40xx). The library is linked beside its final name and renamed into place, so processes
# that have the old one loaded keep running.
set -euo pipefail
cd "$(dirname "$0")"
CUDA="${CUDA_PATH_MTCUF:-/usr/local/cuda-13.5}"
ARCH="${MTCUF_ARCH:-sm_89}"
mkdir -p obj/linux
CFLAGS="-O2 -mavx2 -mfma -fPIC -fopenmp -fvisibility=hidden -Wall -Wextra"
gcc $CFLAGS -c src/mtcuf_core.c -o obj/linux/mtcuf_core.o
gcc $CFLAGS -c src/mtcuf_frame.c -o obj/linux/mtcuf_frame.o
# per-thread default streams: the decoder's chunk threads (and their copies) overlap on the GPU instead of queueing
"$CUDA/bin/nvcc" -c -O3 -arch="$ARCH" --default-stream per-thread -Xcompiler -fPIC -o obj/linux/mtcuf_gpu.o src/mtcuf_gpu.cu
g++ -shared -fopenmp -o mtcuf/libmtcuf.so.new obj/linux/mtcuf_core.o obj/linux/mtcuf_frame.o obj/linux/mtcuf_gpu.o \
    -L"$CUDA/lib64" -Wl,-rpath,"$CUDA/lib64" -lcudart -lcublas -lm
mv -f mtcuf/libmtcuf.so.new mtcuf/libmtcuf.so
echo "built $(pwd)/mtcuf/libmtcuf.so"
