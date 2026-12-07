#!/bin/bash
# INDI hill-climb on the failing wind conditions: ts_bench/climb.sh TAG GRID EPISODES "KINDS" [--indi NAME=JSON ...]
tag=$1; grid=$2; eps=$3; kinds=$4; shift 4
cd /home/miller/code/flap_simulation
XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" PYTHONPATH=. JAX_PLATFORMS=cpu \
  systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 -q uv run python -m sim.rl.puffer.wind_stress \
  --physical --grid $grid --episodes $eps --workers 5 --kinds $kinds "$@" \
  --out /home/miller/code/PufferLib-tailsitter/ts_bench/climb_$tag.json 2>&1 | grep -vi warn > /home/miller/code/PufferLib-tailsitter/ts_bench/climb_$tag.log
python3 - "$tag" <<'PY'
import json, sys, numpy as np, collections
d = json.load(open(f"/home/miller/code/PufferLib-tailsitter/ts_bench/climb_{sys.argv[1]}.json"))
by = collections.defaultdict(list)
for r in d["rows"]:
    by[r["kind"]].append(r)
conds = sorted({(r["wind"], r["gust"], r["tau"]) for r in d["rows"]})
print("kind".ljust(12), "total", " ".join(f"{w:g}/{g:g}/{t:g}".rjust(9) for w, g, t in conds), "  mean dev (survivors)")
for k, rs in by.items():
    per = [sum(x["failed"] for x in rs if (x["wind"], x["gust"], x["tau"]) == c) for c in conds]
    ok = [x["dev_mean"] for x in rs if not x["failed"]]
    print(k.ljust(12), f"{sum(per):3d}/{len(rs):3d}", " ".join(f"{p:9d}" for p in per), f"  {np.mean(ok):.2f}" if ok else "")
PY
