#!/bin/bash
# decide.sh: c3 against c1 on the new firmware: way home with GPS drift, 24 low laps each with it, low far starts
cd "$(dirname "$0")"
grep "^r" way_cases > /tmp/claude-1000/s/200508768918/scratchpad/rcases
for r in c1n c3n; do sed "s/^/$r b/" way_cases | grep " br"; for s in 1 2 3 4 5 6 7 8; do echo "$r blow$s lap --at=$((40+s*3)),6,$((45-s*8)) --height 8 --seed 2$s"; done; done | xargs -P 2 -L1 bash -c 'export SIM_GPS_SEED=$((10#${1: -1}+70)); echo "$0 $1 $(./sitl/runway.sh $0 "$@")"' | sort
for r in c1n c3n; do ./low.sh $r p1h5s 5 1 $(seq 201 224); done
cd ~/code/wing_optimization; nice uv run --offline python ~/code/PufferLib5/ts_logs/joint/fw/sum_low.py p1h5s c1n c3n
