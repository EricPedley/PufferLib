#!/bin/bash
# upset.sh: RTH (odd seeds) and the lap (even) switched on out of hard acro, 70 m up; then fast starts away from the target
cd "$(dirname "$0")"; export SIM_GPS_DRIFT=1
for r in c1n c3n; do for s in $(seq 1 14); do k=rth; [ $((s%2)) = 0 ] && k=lap; echo "$r u$(printf %02d $s) $k --at=$((40-s*5)),70,$((s*4-30)) --acro $((3+s%4)) --seed 3$s --dur 28"; done; done | xargs -P 2 -L1 bash -c 'export SIM_GPS_SEED=$((10#${1: -2}+90)); echo "$0 $1 $(./sitl/runway.sh $0 "$@")"' | sort
