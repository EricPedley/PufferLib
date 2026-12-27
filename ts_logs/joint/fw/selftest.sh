#!/bin/bash
# selftest.sh ROOT record|run : the on-FC self-test's recording for these weights, and its replay against SITL
J="$(cd "$(dirname "$0")" && pwd)"; cd ~/code/wing_optimization; mkdir -p $J/rec
export SIMITL_ROOT=$J/roots/$1 PYTHONPATH=$PWD:$J/sitl; X="--rec $J/rec/joint_$1.bin"; [ $2 = record ] && X="$X --then-acro 6 ${RTH:+--then-rth $RTH}" || X="$X --sitl"
nice -n 15 unshare -rn sh -c 'ip link set lo up; exec "$@"' _ uv run --offline --with websocket-client python -c "
import sys,os
from sim.rl.puffer import bench as B
B.DATA=os.path.join(B.PUFFER5,'ocean/tailsitter/tailsitter.dat')
from sim.fc import rnn_selftest as R
sys.argv=['rnn_selftest']+sys.argv[1:]; R.main()" $2 $X
