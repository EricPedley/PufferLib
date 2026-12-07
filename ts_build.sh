#!/bin/bash
# Build the tailsitter trainer: nvcc -O3 (its default -O2 overrides the host flags: 3x slower physics)
cd "$(dirname "$0")"
source local/env.sh
NVCC_OPT_LEVEL=-O3 NVCC_EXTRA="-DPUF_SMALL_ACTION_INIT -Xcompiler=-O3,-march=native,-fno-math-errno,-fno-trapping-math ${NVCC_EXTRA_MORE:-}" \
    ./build.sh ${1:-tailsitter} ${@:2} 2>&1 | grep -E "error|Built"
