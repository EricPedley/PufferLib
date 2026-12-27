#!/bin/bash
# way.sh TAG DRIFT ROOT...: way_cases on each root, two at a time (after whatever fresh.sh is still flying)
cd "$(dirname "$0")"; while pgrep -f "[f]resh.sh" >/dev/null; do sleep 5; done
tag=$1; export SIM_GPS_DRIFT=$2; shift 2
for r in "$@"; do sed "s/^/$r $tag/" way_cases; done | xargs -P 2 -L1 bash -c 'SIM_GPS_SEED=$((RANDOM%900+1)) ; export SIM_GPS_SEED=$((10#${1: -2}+40)); echo "$0 $1 $(./sitl/runway.sh $0 "$@")"' | sort
