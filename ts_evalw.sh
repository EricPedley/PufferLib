#!/bin/bash
# eval a checkpoint on the GPU env under the oracle/survival training conditions:
#   ts_evalw.sh MODEL.bin [BIN] [extra overrides]  -> perf (survived - 0.2 rms), crash
cd "$(dirname "$0")"
source local/env.sh
m=$1; bin=${2:-puffer_gpu_w4}; shift; shift
./$bin eval "$m" --headless --vec.total_agents=4096 --base.eval_episodes=4096 \
    --env.wind_steady_max=${WIND:-8.0} --env.gust_std_max=${GUST:-4.0} --env.gust_tau_min=0.1 --env.gust_tau_max=0.6 \
    --env.ground=10.0 --env.max_pos_err=30.0 --env.ref_sync=1 --env.dr_start=1.0 "$@" 2>&1 \
    | sed 's/\x1b\[[0-9;]*[mH]//g' | python3 -c '
import re, sys
d = {}
for line in sys.stdin:
    for k, v in re.findall(r"(\w+)\s+(-?[\d.]+)(?=\s)", line):
        d[k] = v
print("perf", d.get("perf"), "crash", d.get("crash"), "rms_surv", d.get("rms_err_survived"))'
