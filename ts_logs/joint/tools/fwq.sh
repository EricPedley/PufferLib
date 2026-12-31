#!/bin/bash
# fwq.sh: takes "RUN sn|sd|acro" lines from fwq.txt one after another: that run's firmware flights (12 each), two at a time; ends at "quit"
S=/tmp/claude-1000/s/183054271043/scratchpad; J=~/code/PufferLib5/ts_logs/joint/fw; Q=$S/fwq.txt; touch $Q
while :; do
  l=$(head -1 $Q); [ -z "$l" ] && { sleep 10; continue; }; sed -i 1d $Q; [ "$l" = quit ] && exit; set -- $l
  [ -e ~/code/PufferLib5-scratch/ts_logs/joint/scratch/$1/END ] && [ ! -d $J/roots/s$1 ] && $S/mkroot.sh $1 >> $S/fwq.log 2>&1
  case $2 in sn) (cd $J; nice -n 15 ./low.sh s$1 sn 5 0 $(seq 1 12));; sd) (cd $J; nice -n 15 ./low.sh s$1 sd 5 1 $(seq 1 12));; acro) nice -n 15 $S/acro_fw.sh 2 13 s$1;; esac > /dev/null 2>&1
  echo "$(date +%T) done $l" >> $S/fwq.log
done
