#!/bin/bash
# Protein sweep of oracle-wind survival fine-tunes (config/tailsitter.ini [sweep]).
# eval_episodes=0: score = end-of-training perf (5.0's in-process eval after GPU-env
# training reports every episode crashed while ./puffer eval of the same checkpoint
# does not -- unresolved; select finalists with ts_evalw.sh)
#   ts_sweep.sh NAME INIT.bin [BIN] [extra overrides]
cd "$(dirname "$0")"
name=$1; init=$2; bin=${3:-puffer_gpu_w4}; shift 3
source local/env.sh
mkdir -p ts_logs
exec systemd-run --user --scope -p MemoryMax=${MEMMAX:-8G} -p MemorySwapMax=0 -q stdbuf -oL ./$bin sweep \
    --vec.total_agents=16384 --vec.num_buffers=1 --base.eval_episodes=0 \
    --env.dr_start=1.0 --env.ref_sync=1 \
    --env.wind_steady_max=${WIND:-8.0} --env.gust_std_max=${GUST:-4.0} --env.gust_tau_min=0.1 --env.gust_tau_max=0.6 \
    --env.ground=10.0 --env.max_pos_err=30.0 --env.w_att=0.0 \
    --env.w_alive=0.6 --env.w_pos=0.2 --env.pos_scale=3.0 --env.w_vel=0.1 \
    --train.total_timesteps=300000000 --train.learning_rate=0.002 \
    --base.load_model_path=$init "$@" > ts_logs/$name.log 2>&1
