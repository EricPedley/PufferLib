#!/bin/bash
# ts_smooth/run.sh NAME [extra ts_distill_wp args]: fine-tune wp64w_gen with the same recipe (+ extras)
cd ~/code/PufferLib5
N=$1; shift
TAILSITTER_COURSES=ocean/tailsitter/courses/train300.dat systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 \
  ~/code/PufferLib-tailsitter/.venv/bin/python ts_distill_wp.py --teacher ts_logs/ft_westim_gen.bin --init ts_distill5/wp64w_gen.bin \
  --lib ${LIB:-ts_distill5/libdistill_wp6.so} --wind-est 1 --course-mode 2 --p-hover 0.3 --iters 100 --beta0 0.3 --beta-iters 20 --lr 1e-3 \
  --out ts_smooth/$N.bin "$@" > ts_smooth/$N.log 2>&1
