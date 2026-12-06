#!/bin/bash
# Survival-first tracking policy: is the wind limit drift or a hard limit?
# Fine-tune track_wind with episodes ending only on a ground strike (lap 10 m
# up), a spin (> 30 rad/s) or > 30 m from the reference; a weak, wide pull to
# the path (pos_scale 3 m) and mostly an alive reward; no attitude-tracking
# term; wind up to 8 m/s steady and 3.5 m/s gust std.  Then the physical wind
# bench.  Memory-capped like ts_wind.sh.
set -e
cd "$(dirname "$0")"
P=$PWD
F=/home/miller/code/flap_simulation
CAP="systemd-run --user --scope -p MemoryMax=${MEMMAX:-8G} -p MemorySwapMax=0 -q"
STEPS=${STEPS:-400000000}
WORKERS=${WORKERS:-5}
source .venv/bin/activate
steps=${@:-1 2}
for s in $steps; do case $s in
1)
    NVCC_EXTRA="-DRESET_STATE_ON_DONE" ENV_CFLAGS="-O3 -march=native -fno-math-errno -fno-trapping-math" \
        ./local/build.sh tailsitter --float 2>&1 | grep -E " error|Built"
    $CAP ./ts_train.sh track_surv --train.total-timesteps $STEPS --train.learning-rate 0.002 \
        --env.dr-start 0.5 --env.dr-ramp-steps 30000 \
        --env.wind-steady-max 8.0 --env.gust-std-max 3.5 --env.gust-tau-min 0.1 --env.gust-tau-max 0.6 \
        --env.ground 10.0 --env.max-pos-err 30.0 --env.w-alive 0.6 --env.w-pos 0.2 --env.pos-scale 3.0 \
        --env.w-vel 0.1 --env.w-att 0.0 --load-model-path $P/ts_bench/track_wind.bin ${EXTRA_TRAIN:-}
    ln -sfn "$(ls -t $P/checkpoints/tailsitter/*/*.bin | head -1)" ts_bench/track_surv.bin
    ;;
2)
    (cd $F && XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" PYTHONPATH=. JAX_PLATFORMS=cpu \
        $CAP uv run python -m sim.rl.puffer.wind_stress --physical --grid hard --episodes 8 --workers $WORKERS \
        --kinds indi,student_wind,track_surv --pol track_surv=$P/ts_bench/track_surv.bin \
        --pol student_wind=$P/ts_distill/student_wind.bin --out $P/ts_bench/wind_surv.json) | tee ts_bench/wind_surv.log
    ;;
esac; done
