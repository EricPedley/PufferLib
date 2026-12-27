#!/bin/bash
# The unattended job: run.py (again after a crash, it resumes), DONE for the laptop's guard, and the
# instance stopping itself when the laptop has not ended it by then (HOURS + 1 h at the latest).
#   job.sh TRIALS TRIAL_STEPS FINAL_STEPS SWEEP_HOURS HOURS
cd /root/PufferLib5; source local/env.sh
stop_self() { curl -s -o /root/stop.out -w '%{http_code}' -X PUT -H "Authorization: Bearer $CONTAINER_API_KEY" -H 'Content-Type: application/json' \
  -d '{"state":"stopped"}' "https://console.vast.ai/api/v0/instances/$CONTAINER_ID/"; }
( sleep $(python3 -c "print(int(($5+0.5)*3600))"); while :; do stop_self; sleep 60; done ) &
for k in 1 2 3; do
  python3 ts_cloud/joint/${JOB_PY:-run.py} "$@" >> /root/run.out 2>&1; tail -40 /root/run.out > /root/out/run_tail.txt
  python3 -c "import json,sys; sys.exit(0 if json.load(open('/root/out/state.json'))['final'] else 1)" && break; sleep 20
done
touch /root/out/DONE
sleep 3600; while :; do stop_self; sleep 60; done
