#!/bin/bash
# ts_smooth/abl.sh NAME LIB INIT [extra]: the hold-end ablation recipe (from wp64w_sm30, --smooth 30)
cd ~/code/PufferLib5
N=$1; L=$2; I=$3; shift 3
TAILSITTER_COURSES=ocean/tailsitter/courses/train300.dat systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 \
  ~/code/PufferLib-tailsitter/.venv/bin/python ts_distill_wp.py --teacher ts_logs/ft_westim_gen.bin --init $I \
  --lib $L --wind-est 1 --course-mode 2 --p-hover 0.3 --iters 200 --beta0 0.3 --beta-iters 30 --lr 1e-3 --smooth 30 \
  --out ts_smooth/$N.bin "$@" > ts_smooth/$N.log 2>&1
