#!/bin/bash
# runway.sh ROOT TAG args...: sim.fc.home_way_sitl as run1.sh flies the rest
J=/home/forge/code/PufferLib5/ts_logs/joint/fw; W=/home/forge/code/wing_optimization; cd $W
n=$1; tag=$2; shift 2
export SIM_FLIGHT=${SF:-0.020,0.008,1.9,0.67,-0.0000025,0.00009,0.00003,-0.00001} SITL_WING=$J/sitl/wing_v115.json
export RNN_UNIT_US=$W/sim/fc/selftest/joint_unit_us.txt SIMITL_ROOT=$J/roots/$n PYTHONPATH=$W TS_PUFFER5=/home/forge/code/PufferLib5 OMP_NUM_THREADS=1
export SITL_FLIGHT_NPZ=$J/sitl/$tag.$n.npz
nice -n 15 timeout 400 unshare -rn sh -c 'ip link set lo up; exec "$@"' _ uv run --offline --with websocket-client python - "$@" > $J/sitl/$tag.$n.txt 2>&1 <<'P'
import sys, runpy
src = open('/home/forge/code/PufferLib5/ts_logs/joint/fw/sitl/locked.py').read().split("m = sys.argv.pop(1)")[0]
exec(src)
runpy.run_module('sim.fc.home_way_sitl', run_name='__main__')
P
tail -1 $J/sitl/$tag.$n.txt
