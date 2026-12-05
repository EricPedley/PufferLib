#!/bin/bash
# Held-out benchmark (seeds 100..): ts_bench/final_bench.sh NAME KIND EPISODES WORKERS [policy args...]
name=$1; kind=$2; eps=$3; w=$4; shift 4
P=/home/miller/code/PufferLib-tailsitter
cd /home/miller/code/flap_simulation
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" PYTHONPATH=. JAX_PLATFORMS=cpu
common="--only $kind --episodes $eps --workers $w --seed0 100 $*"
uv run python -m sim.rl.puffer.bench $common --scale 0 0.5 0.75 1.0 --factors model,delay,wind,force --out $P/ts_bench/final_${name}_truestate.json 2>&1 | grep "@" | sed 's/^/true-state  /'
uv run python -m sim.rl.puffer.bench $common --scale 0.5 0.75 1.0 --out $P/ts_bench/final_${name}_full.json 2>&1 | grep "@" | sed 's/^/full+noise  /'
