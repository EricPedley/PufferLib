#!/bin/bash
# usage: ts_progress.sh LOGNAME [every]
f="$(dirname "$0")/ts_logs/$1.log"; every=${2:-5}
sed 's/\x1b\[[0-9;]*[mH]//g' "$f" | python3 -c '
import re, sys
keys = ["Steps", "SPS", "perf", "crash", "rms_err_survived", "episode_length", "dr"]
cur, n, every = {}, 0, int(sys.argv[1])
for line in sys.stdin:
    for k, v in re.findall(r"(\w+)\s+(-?[\d.]+[KMB]?)(?=\s)", line):
        if k in keys: cur[k] = v
    if line.strip().startswith("│ dr") or " dr " in line:
        n += 1
        if n % every == 0: print("  ".join(k + " " + cur.get(k, "-") for k in keys))
' $every
