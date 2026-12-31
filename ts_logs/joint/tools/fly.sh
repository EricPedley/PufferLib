#!/bin/bash
# fly.sh RUN SL_FROM SL_TO ACRO_FROM ACRO_TO: the run's last policy on the firmware: calm laps sl*, acro m-s*, two flights at a time
S=/tmp/claude-1000/s/183054271043/scratchpad; T=$(dirname "$(readlink -f "$0")"); J=~/code/PufferLib5/ts_logs/joint/fw; r=$1
[ -d $J/roots/s$r ] || $T/mkroot.sh $r >> $S/fly.log 2>&1
[ $4 -le $5 ] && $T/acro_fw.sh $4 $5 s$r > /dev/null 2>&1
[ $2 -le $3 ] && (cd $J; STAY=20 nice -n 15 ./low.sh s$r sl 5 0 $(seq $2 $3)) > /dev/null 2>&1
echo "$(date +%T) done $*" >> $S/fly.log
