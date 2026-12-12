#!/bin/bash
# Start a job on the cheapest working interruptible RTX 4090 (vast.ai): uploads JOB.env as
# job.env, then tries offers in bid order -- skipping Hong Kong / mainland China hosts, whose
# access to the Ubuntu mirrors and S3 failed -- and keeps the first that starts AND gets through
# its apt stage within 4 min (some hosts have no working network).  Prints the instance id.
#   BUCKET=my-bucket ts_cloud/launch.sh ts_cloud/jobs/JOB.env job_train.sh [label] [max $/h]
# Watch: vastai logs ID --tail 50 | grep '\[run'.  Results: ts_cloud/fetch.py.  Stop: vastai destroy instance ID -y
cd "$(dirname "$0")/.."
: "${BUCKET:?set BUCKET}"
env=$1; job=$2; label=${3:-pl5}; cap=${4:-0.30}
REGION=$(aws configure get region)
BASE=https://$BUCKET.s3.$REGION.amazonaws.com/pl5
aws s3 cp "$env" s3://$BUCKET/pl5/job.env --only-show-errors || exit 1
ARGS="apt-get update -qq && apt-get install -y -qq curl ca-certificates >/dev/null && curl -s $BASE/$job | BASE=$BASE bash"
for id_bid in $(vastai search offers "gpu_name=RTX_4090 num_gpus=1 reliability>0.98 rentable=true cuda_vers>=12.8 inet_down>400 disk_space>=30 cpu_cores_effective>=8" -i -o 'min_bid' --raw 2>/dev/null | python3 -c "
import json, sys
d = [o for o in json.load(sys.stdin) if o.get('min_bid') and o['min_bid'] < $cap and not any(x in (o.get('geolocation') or '') for x in ('Hong Kong', 'China', 'CN', 'HK'))]
print(' '.join(f\"{o['id']}:{o['min_bid'] * 1.1:.3f}\" for o in sorted(d, key=lambda o: o['min_bid'])[:6]))"); do
  id=${id_bid%:*}; bid=${id_bid#*:}; echo "trying offer $id at \$$bid/h" >&2
  inst=$(vastai create instance $id --image nvidia/cuda:12.8.1-devel-ubuntu22.04 --disk 30 --bid_price $bid --label $label --raw \
         --args bash -c "$ARGS" 2>&1 | python3 -c "import json, sys; print(json.load(sys.stdin).get('new_contract', ''))" 2>/dev/null)
  [ -n "$inst" ] || continue
  if timeout 150 bash -c "until vastai show instance $inst --raw 2>/dev/null | python3 -c \"import json, sys; sys.exit(0 if json.load(sys.stdin).get('cur_state') == 'running' else 1)\"; do sleep 15; done" &&
     timeout 240 bash -c "until vastai logs $inst --tail 50 2>/dev/null | grep -q 'apt done'; do sleep 15; done"; then
    echo $inst; exit 0
  fi
  echo "  instance $inst did not start or has no network: destroying" >&2
  vastai destroy instance $inst -y >/dev/null 2>&1
done
echo "no offer worked" >&2; exit 1
