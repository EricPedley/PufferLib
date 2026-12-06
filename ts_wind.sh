#!/bin/bash
# Wind-hardened policies, end to end (docs/controllers.md §5e follow-up):
#   1. fine-tune the tracking policy (final600) in ocean/tailsitter with the wide
#      wind model (wind.h): steady up to WIND m/s, gust std up to GUST m/s,
#      tau 0.1-0.6 s, ramped in with the randomization from DR_START
#   2. wind_stress: INDI vs the old and new tracking policy
#   3. DAgger the new tracking policy into the waypoint student (from student3)
#      in the same wind
#   4. wind_stress: everything
# Memory: every step runs in a systemd scope with MemoryMax (bench workers are
# ~1.2 GB each; see the cap-parallel-bench-ram memory note).
#
#   ./ts_wind.sh [STEP...]        (default: 1 2 3 4; e.g. ./ts_wind.sh 3 4)
set -e
cd "$(dirname "$0")"
P=$PWD
F=/home/miller/code/flap_simulation
WIND=${WIND:-5.0}          # max steady horizontal wind, m/s
GUST=${GUST:-1.5}          # max OU gust std per axis, m/s
DR_START=${DR_START:-0.5}
STEPS_TRACK=${STEPS_TRACK:-400000000}
WORKERS=${WORKERS:-6}
THREADS=${THREADS:-14}         # OpenMP threads for the distillation envs
EPISODES=${EPISODES:-12}
GRID=${GRID:-all}                  # wind_stress grid for the main bench
MIXED=${MIXED:-1}                  # 0: skip the mixed steady+gust bench
EXTRA_TRAIN=${EXTRA_TRAIN:-}       # e.g. "--vec.total-agents 1024 --vec.num-threads 4" for a smoke test
DISTILL_ARGS=${DISTILL_ARGS:-}     # e.g. "--n 256 --T 64 --iters 1 --grad-steps 1 --batch 64"
CAP="systemd-run --user --scope -p MemoryMax=${MEMMAX:-8G} -p MemorySwapMax=0 -q"
WINDARGS="--env.wind-steady-max $WIND --env.gust-std-max $GUST --env.gust-tau-min 0.1 --env.gust-tau-max 0.6"
FLAGS_NVCC="-DRESET_STATE_ON_DONE"
FLAGS_ENV="-O3 -march=native -fno-math-errno -fno-trapping-math"
BENCH="env XLA_FLAGS=--xla_cpu_multi_thread_eigen=false\ intra_op_parallelism_threads=1 PYTHONPATH=. JAX_PLATFORMS=cpu"
steps=${@:-1 2 3 4}
mkdir -p ts_logs ts_bench
source .venv/bin/activate

latest_ckpt() {   # newest checkpoint of env $1 (by file time: a short run writes no log json)
    ls -t $P/checkpoints/$1/*/*.bin | head -1
}

for s in $steps; do case $s in
1)
    echo "== 1: tracking policy, fine-tuned in wind (steady <= $WIND, gust <= $GUST m/s)"
    NVCC_EXTRA="$FLAGS_NVCC" ENV_CFLAGS="$FLAGS_ENV" ./local/build.sh tailsitter --float 2>&1 | grep -E " error|Built"
    $CAP ./ts_train.sh track_wind --train.total-timesteps $STEPS_TRACK --train.learning-rate 0.002 \
        --env.dr-start $DR_START --env.dr-ramp-steps 30000 $WINDARGS --load-model-path $P/ts_bench/final600.bin $EXTRA_TRAIN
    ln -sfn "$(latest_ckpt tailsitter)" ts_bench/track_wind.bin
    ;;
2)
    echo "== 2: wind stress, tracking"
    (cd $F && eval $CAP $BENCH uv run python -m sim.rl.puffer.wind_stress --grid $GRID --episodes $EPISODES --workers $WORKERS \
        --kinds indi,track,track_wind --pol track_wind=$P/ts_bench/track_wind.bin \
        --out $P/ts_bench/wind_track.json) | tee ts_bench/wind_track.log
    [ "$MIXED" = 1 ] && (cd $F && eval $CAP $BENCH uv run python -m sim.rl.puffer.wind_stress --grid mixed --episodes $EPISODES --workers $WORKERS \
        --kinds indi,track,track_wind --pol track_wind=$P/ts_bench/track_wind.bin) | tee -a ts_bench/wind_track.log
    ;;
3)
    echo "== 3: DAgger the wind teacher into the waypoint student"
    clang $FLAGS_ENV -fopenmp -shared -fPIC -o ts_distill/libdistill.so ocean/tailsitter_wp/distill_lib.c -lm
    OMP_NUM_THREADS=$THREADS $CAP python -u ts_distill/distill.py --teacher $P/ts_bench/track_wind.bin \
        --init ts_distill/student3.bin --beta0 0.6 --beta-iters 25 --iters 120 \
        --wind-steady $WIND --gust-max $GUST --tau-min 0.1 --tau-max 0.6 \
        --out ts_distill/student_wind.bin $DISTILL_ARGS | tee ts_logs/distill_wind.log
    ;;
4)
    echo "== 4: wind stress, everything"
    (cd $F && eval $CAP $BENCH uv run python -m sim.rl.puffer.wind_stress --grid $GRID --episodes $EPISODES --workers $WORKERS \
        --kinds indi,track_wind,student,student_wind \
        --pol track_wind=$P/ts_bench/track_wind.bin --pol student_wind=$P/ts_distill/student_wind.bin \
        --out $P/ts_bench/wind_all.json) | tee ts_bench/wind_all.log
    [ "$MIXED" = 1 ] && (cd $F && eval $CAP $BENCH uv run python -m sim.rl.puffer.wind_stress --grid mixed --episodes $EPISODES --workers $WORKERS \
        --kinds indi,track_wind,student_wind \
        --pol track_wind=$P/ts_bench/track_wind.bin --pol student_wind=$P/ts_distill/student_wind.bin) \
        | tee -a ts_bench/wind_all.log
    ;;
esac; done
