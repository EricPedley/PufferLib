#!/bin/bash
# low.sh ROOT TAG HEIGHT DRIFT SEEDS...: the course at HEIGHT m, each seed its own wind and GPS error (DRIFT x the M10's), two at a time
cd "$(dirname "$0")/sitl"; r=$1; tag=$2; h=$3; export SIM_GPS_DRIFT=$4; shift 4
FL=0.020,0.008,1.9,0.67,-0.0000025,0.00009,0.00003,-0.00001
printf '%s\n' "$@" | xargs -P 2 -I{} sh -c 'SIM_GPS_SEED={} SITL_WING=$PWD/wing_v115.json ./run1.sh '$r' '$tag'{} flight '$FL' --w20 4 --wind-dir $(({}*77%360)) --seed {} --height '$h' --stay '${STAY:-3}
