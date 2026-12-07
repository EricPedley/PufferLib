#!/bin/bash
# The oracle-wind survival policy: the tracking env with TS_WIND_OBS (the true
# wind now and 0.25 / 0.5 / 1 s ahead), episodes ending only on a ground strike
# (lap 10 m up, as the physical eval), a spin or 30 m off; mostly an alive
# reward; wind up to WIND m/s steady and GUST m/s gust std.  Fine-tuned from
# track_surv, its encoder padded with zero columns for the 12 new inputs.
# Then the physical wind bench (climb + hard grids).  Memory-capped.
set -e
cd "$(dirname "$0")"
P=$PWD
F=/home/miller/code/flap_simulation
CAP="systemd-run --user --scope -p MemoryMax=${MEMMAX:-8G} -p MemorySwapMax=0 -q"
STEPS=${STEPS:-600000000}
WIND=${WIND:-8.0}
GUST=${GUST:-4.0}
INIT=${INIT:-$P/ts_bench/track_surv_w64.bin}
NAME=${NAME:-track_oracle}
WORKERS=${WORKERS:-5}
source .venv/bin/activate
for s in ${@:-1 2}; do case $s in
1)
    NVCC_EXTRA="-DRESET_STATE_ON_DONE" ENV_CFLAGS="-O3 -march=native -fno-math-errno -fno-trapping-math -DTS_WIND_OBS" \
        ./local/build.sh tailsitter --float 2>&1 | grep -E " error|Built"
    $CAP ./ts_train.sh $NAME --train.total-timesteps $STEPS --train.learning-rate 0.002 \
        --env.dr-start 0.5 --env.dr-ramp-steps 30000 \
        --env.wind-steady-max $WIND --env.gust-std-max $GUST --env.gust-tau-min 0.1 --env.gust-tau-max 0.6 \
        --env.ground 10.0 --env.max-pos-err 30.0 --env.w-alive 0.6 --env.w-pos 0.2 --env.pos-scale 3.0 \
        --env.w-vel 0.1 --env.w-att 0.0 --load-model-path $INIT ${EXTRA_TRAIN:-}
    ln -sfn "$(ls -t $P/checkpoints/tailsitter/*/*.bin | head -1)" ts_bench/$NAME.bin
    ;;
2)
    for G in climb hard; do
        (cd $F && XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" PYTHONPATH=. JAX_PLATFORMS=cpu \
            $CAP uv run python -m sim.rl.puffer.wind_stress --physical --grid $G --episodes 8 --workers $WORKERS \
            --kinds indi_wf,trackw_o --pol trackw_o=$P/ts_bench/$NAME.bin \
            --out $P/ts_bench/${NAME}_$G.json) 2>&1 | grep -vi warn | tee ts_bench/${NAME}_$G.log
    done
    ;;
esac; done
