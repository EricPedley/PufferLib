#!/bin/bash
# usage: ts_train.sh LOGNAME [--section.key=value ...]   (memory-capped, unbuffered log)
cd "$(dirname "$0")"
source local/env.sh
name=$1; shift
mkdir -p ts_logs
exec systemd-run --user --scope -p MemoryMax=${MEMMAX:-8G} -p MemorySwapMax=0 -q stdbuf -oL ./puffer train "$@" > ts_logs/$name.log 2>&1
