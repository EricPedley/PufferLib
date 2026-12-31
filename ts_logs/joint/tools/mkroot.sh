#!/bin/bash
# mkroot.sh RUN[@M]...: the run's last checkpoint (or the one near M million steps) into the firmware simulator as root s<RUN>
J=~/code/PufferLib5/ts_logs/joint/fw; S=/tmp/claude-1000/s/183054271043/scratchpad; cd ~/code/wing_optimization
for x in "$@"; do r=${x%@*}; P=$(ls ~/code/PufferLib5-scratch/ts_logs/joint/scratch/$r/policies/*.bin | tail -1)
  PYTHONPATH=$PWD nice -n 15 uv run --offline python ~/code/PufferLib5/ts_cloud/joint/export_fw.py $P $J/rnn_policy_data_jF3.c $S/$r.c 2>&1 | tail -1; nice -n 15 $J/sitl_root.sh s$r $S/$r.c 2>&1 | tail -2; done
