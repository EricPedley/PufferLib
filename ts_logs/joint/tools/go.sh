#!/bin/bash
# go.sh RUN STEPS k=v...: queue one run (the machine takes it when idle)
F=~/code/PufferLib5-scratch/ts_logs/joint/fleet; [ -s $F/queue ] && grep -q . $F/queue && { echo "queue not empty: $(cat $F/queue)"; exit 1; }; echo "$*" > $F/queue; echo "queued $1"
