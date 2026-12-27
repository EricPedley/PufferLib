#!/bin/bash
cd "$(dirname "$0")"; S=/tmp/claude-1000/s/200508768918/scratchpad; export SIM_GPS_DRIFT=1
{ for r in c3n c1n; do
  for s in 2 4 8 10 12 14; do echo "$r v$(printf %02d $s) lap --at=$((40-s*5)),70,$((s*4-30)) --acro $((3+s%4)) --seed 3$s --dur 50"; done
  sed "s/^/$r c/" way_cases; done; } | xargs -P 2 -L1 bash -c 'export SIM_GPS_SEED=$((10#${1: -2}+90)); echo "$0 $1 $(./sitl/runway.sh $0 "$@")"' | sort
cd ~/code/PufferLib5
for sd in 5000 6000 7000; do for p in c1 c3; do echo $sd $p; done; done | xargs -P 2 -L1 bash -c 'echo "== $0 $1 $(EST=1 GROUND=4 SEED=$0 nice -n 15 '$S'/gate_low ts_logs/joint/out_low/policies/$1.bin ts_cloud/joint/course_lap.f64 19 1 200 4 1 1 | cut -c1-260)"'
