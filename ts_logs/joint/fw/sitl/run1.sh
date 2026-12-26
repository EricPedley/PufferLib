#!/bin/bash
# run1.sh ROOT TAG acro|flight [SIM_FLIGHT or -] args...   (real firmware code, the FC's slice timing)
J=/home/forge/code/PufferLib5/ts_logs/joint/fw; W=/home/forge/code/wing_optimization; cd $W
n=$1; tag=$2; kind=$3; sf=$4; shift 4
[ "$sf" != - ] && export SIM_FLIGHT=$sf
export RNN_UNIT_US=$W/sim/fc/selftest/joint_unit_us.txt SIMITL_ROOT=$J/roots/$n PYTHONPATH=$W TS_PUFFER5=/home/forge/code/PufferLib5 OMP_NUM_THREADS=1
[ $kind = flight ] && export SITL_FLIGHT_NPZ=$J/sitl/$tag.$n.npz
x=(); [ $kind = acro ] && x=(--jobs 1 --save $J/sitl/$tag.$n)
( time nice -n 15 timeout 400 unshare -rn sh -c 'ip link set lo up; exec "$@"' _ uv run --offline --with websocket-client python $J/sitl/locked.py sitl_$kind "${x[@]}" "$@" ) > $J/sitl/$tag.$n.txt 2>&1
