#!/bin/bash
# Bench a finished run (sweep trial or train) on the JAX plant:
#   ts_bench/bench_run.sh RUN_ID [EPISODES] [WORKERS]
# nominal; true state (model, delay, wind, force) at 0.5 / 1.0; full (with sensor noise) at 0.5 / 1.0
run=$1; eps=${2:-12}; w=${3:-4}
P=/home/miller/code/PufferLib-tailsitter
ck=$(ls -t $P/checkpoints/tailsitter/$run/*.bin | head -1)
read hid lay ael apwm < <(python3 -c "
import json; d=json.load(open('$P/logs/tailsitter/$run.json'))
print(d['policy']['hidden_size'], d['policy']['num_layers'], d['env']['act_el'], d['env']['act_pwm'])")
out=$P/ts_bench/$run
ln -sfn "$ck" $out.bin; ck=$out.bin
cd /home/miller/code/flap_simulation
common="--only rnn --policy $ck --hidden $hid --layers $lay --act-el $ael --act-pwm $apwm --episodes $eps --workers $w"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" PYTHONPATH=. JAX_PLATFORMS=cpu
echo "run $run  ($ck, hidden $hid layers $lay act_el $ael act_pwm $apwm)"
uv run python -m sim.rl.puffer.bench $common --scale 0 0.5 1.0 --factors model,delay,wind,force --out ${out}_truestate.json 2>&1 | grep "@" | sed 's/^/true-state  /'
uv run python -m sim.rl.puffer.bench $common --scale 0.5 1.0 --out ${out}_full.json 2>&1 | grep "@" | sed 's/^/full+noise  /'
