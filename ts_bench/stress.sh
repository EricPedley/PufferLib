#!/bin/bash
# beyond the training distribution: ts_bench/stress.sh NAME KIND [policy args...]
name=$1; kind=$2; shift 2
cd /home/miller/code/flap_simulation
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" PYTHONPATH=. JAX_PLATFORMS=cpu
uv run python -m sim.rl.puffer.bench --only $kind --episodes 24 --workers 12 --seed0 100 --scale 1.25 1.5 --factors model,delay,wind,force --out /home/miller/code/PufferLib-tailsitter/ts_bench/stress_${name}.json "$@" 2>&1 | grep "@" | sed 's/^/true-state  /'
