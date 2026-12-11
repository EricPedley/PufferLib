#!/bin/bash
# Protein sweep of the gate-racing PPO fine-tune (TS_GATE build, warm-started from the distilled
# student): score = perf = (gates within 2 m - 10 x crashes) per 10 s flown (tailsitter.cu puf_log).
# The ranges are set here, not in config/tailsitter.ini (whose [sweep.*] are the tracking env's).
#   ts_gate_sweep.sh NAME INIT.bin [MAX_RUNS] [extra overrides]
cd "$(dirname "$0")"
name=$1; init=$2; runs=${3:-24}; shift 3
source local/env.sh
mkdir -p ts_logs
S() { printf -- "--sweep.%s.distribution=%s --sweep.%s.min=%s --sweep.%s.max=%s --sweep.%s.scale=%s " $1 $2 $1 $3 $1 $4 $1 $5; }
exec systemd-run --user --scope -p MemoryMax=${MEMMAX:-8G} -p MemorySwapMax=0 -q stdbuf -oL ./${BIN:-puffer_gate} sweep \
    --sweep.metric=perf --sweep.goal=maximize --sweep.max_runs=$runs \
    --sweep.only=train.total_timesteps,train.learning_rate,train.ent_coef,train.gamma,train.gae_lambda,train.clip_coef,train.replay_ratio,train.vf_coef,env.w_pos,env.w_alive,env.crash_penalty,env.w_rate,env.w_da \
    $(S train.total_timesteps log_normal 1e8 6e8 time) \
    $(S train.learning_rate log_normal 0.0001 0.0015 0.5) \
    $(S train.ent_coef log_normal 0.000001 0.001 auto) \
    $(S train.gamma logit_normal 0.995 0.9995 auto) \
    $(S train.gae_lambda logit_normal 0.95 0.998 auto) \
    $(S env.w_pos uniform 0.02 0.3 auto) \
    $(S env.w_alive uniform 0.2 2.0 auto) \
    $(S env.crash_penalty uniform 0.5 5.0 auto) \
    $(S env.w_rate uniform 0.0 0.001 auto) \
    $(S env.w_da uniform 0.0 0.1 auto) \
    --base.load_model_path=$init --base.eval_episodes=0 \
    --vec.total_agents=16384 --vec.num_buffers=1 --policy.hidden_size=64 --policy.num_layers=2 \
    --train.total_timesteps=300000000 --train.learning_rate=0.0003 --train.gamma=0.998 --train.gae_lambda=0.995 \
    --env.course_mode=1 --env.p_start_zero=0.3 --env.ins=1 --env.ins_scale=2.0 --env.oracle=0 --env.wind_est=1 \
    --env.wind_model=1 --env.w20_max=3.0 --env.wind_pow=1.0 --env.ground=10.0 --env.ground_max=50.0 \
    --env.ref_sync=1 --env.max_steps=5000 --env.dr_start=1.0 \
    --env.w_pos=0.1 --env.w_alive=1.0 --env.crash_penalty=2.0 --env.w_rate=0.0001 --env.w_da=0.02 \
    --env.w_vel=0.0 --env.w_att=0.0 --env.w_act=0.0 "$@" > ts_logs/$name.log 2>&1
