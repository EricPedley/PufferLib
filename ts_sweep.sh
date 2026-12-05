#!/bin/bash
# usage: ts_sweep.sh LOGNAME [puffer args...]
cd "$(dirname "$0")"
source .venv/bin/activate
name=$1; shift
mkdir -p ts_logs
PYTHONUNBUFFERED=1 exec ./local/puffer sweep tailsitter "$@" > ts_logs/$name.log 2>&1
