#!/bin/bash
# usage: ts_progress_wp.sh LOGNAME [every] -- one line per dashboard refresh
f="$(dirname "$0")/ts_logs/$1.log"; every=${2:-5}
sed 's/\x1b\[[0-9;]*[mH]//g' "$f" | python3 -c '
import re, sys
keys = ["Steps", "score", "crash", "miss", "gates", "lap_time", "laps", "gate_err", "speed", "crash_gate", "dr"]
cur, n, every = {}, 0, int(sys.argv[1])
for line in sys.stdin:
    for k, v in re.findall(r"(\w+)\s+(-?[\d.]+[KMB]?)(?=\s)", line):
        if k in keys: cur[k] = v
    if "dr " in line and "speed" in cur:
        n += 1
        if n % every == 0: print("  ".join(k + " " + cur.get(k, "-") for k in keys))
' $every
