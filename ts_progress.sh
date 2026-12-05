#!/bin/bash
# usage: ts_progress.sh LOGNAME [every]  -- steps, SPS, episode length, crash, rms, score
f="$(dirname "$0")/ts_logs/$1.log"; every=${2:-5}
sed 's/\x1b\[[0-9;]*[mH]//g' "$f" | grep -E "^│  (Steps|score|episode_length|rms_err) " | sed 's/│//g' \
 | awk '/Steps/{s=$2} /score/{sc=$2} /episode_length/{el=$2; cr=$4} /rms_err /{print s, "score", sc, "len", el, "crash", cr, "rms", $2, "rms_surv", $4}' \
 | awk -v e=$every 'NR%e==0'
