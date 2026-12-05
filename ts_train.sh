#!/bin/bash
# usage: ts_train.sh LOGNAME [puffer args...]   (runs from the repo root, unbuffered)
cd "$(dirname "$0")"
source .venv/bin/activate
name=$1; shift
mkdir -p ts_logs
PYTHONUNBUFFERED=1 exec ./local/puffer train ${TS_ENV:-tailsitter} "$@" > ts_logs/$name.log 2>&1
