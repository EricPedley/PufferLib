#!/bin/bash
# The oracle-wind survival policy on the GPU env: TS_WIND_OBS (true wind now and
# 0.25/0.5/1 s ahead), episodes end only on a ground strike (lap 10 m up), a
# spin or 30 m off; mostly an alive reward; wind up to WIND steady / GUST gust std.
#   ts_oracle5.sh NAME INIT.bin [STEPS] [extra --section.key=value ...]
cd "$(dirname "$0")"
name=$1; init=$2; steps=${3:-1000000000}; shift 3
source local/env.sh
mkdir -p ts_logs
exec systemd-run --user --scope -p MemoryMax=${MEMMAX:-8G} -p MemorySwapMax=0 -q stdbuf -oL ./${BIN:-puffer_gpu_w} train \
    --vec.total_agents=16384 --vec.num_buffers=1 --train.total_timesteps=$steps --train.learning_rate=0.002 \
    --env.dr_start=0.5 --env.dr_ramp_steps=30000 \
    --env.wind_steady_max=${WIND:-8.0} --env.gust_std_max=${GUST:-4.0} --env.gust_tau_min=0.1 --env.gust_tau_max=0.6 \
    --env.ground=10.0 --env.max_pos_err=30.0 --env.w_alive=0.6 --env.w_pos=0.2 --env.pos_scale=3.0 \
    --env.w_vel=0.1 --env.w_att=0.0 --base.load_model_path=$init "$@" > ts_logs/$name.log 2>&1
