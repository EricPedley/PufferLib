#!/bin/bash
# per-factor robustness at one scale: ts_bench/factors.sh KIND SCALE EPISODES [policy args...]
kind=$1; scale=$2; eps=$3; shift 3
cd /home/miller/code/flap_simulation
for fac in model delay wind force noise; do
  XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" PYTHONPATH=. JAX_PLATFORMS=cpu \
    uv run python -m sim.rl.puffer.bench --only $kind --episodes $eps --scale $scale --workers 4 --factors $fac "$@" 2>&1 \
    | grep "@" | sed "s/^/$fac: /"
done
