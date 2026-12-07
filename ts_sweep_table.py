"""Rank sweep trials: python3 ts_sweep_table.py SWEEP_LOG  (scores from the sweep's log, params from logs/tailsitter)"""
import glob, os, re, sys
log = open(sys.argv[1], errors="ignore").read()
runs = {int(m.group(1)): float(m.group(2)) for m in re.finditer(r"sweep run=(\d+) score=(-?[\d.]+)", log)}
keys = ["train.learning_rate", "train.ent_coef", "train.gamma", "train.gae_lambda", "train.clip_coef",
        "train.replay_ratio", "train.vf_coef", "env.w_alive", "env.w_pos", "env.pos_scale", "env.w_vel",
        "env.w_rate", "env.w_da"]
ids = re.findall(r"run_id = (sweep_\d+)_\d+", log) or []
inis = sorted(glob.glob("logs/tailsitter/sweep_*_*.ini"), key=os.path.getmtime)
by_n = {}
for f in inis:
    n = int(f.rsplit("_", 1)[1][:-4])
    sec, d = None, {}
    for line in open(f):
        line = line.strip()
        if line.startswith("["):
            sec = line[1:-1]
        elif "=" in line and sec:
            k, v = [t.strip() for t in line.split("=", 1)]
            d[f"{sec}.{k}"] = v
    by_n[n] = (f, d)
print("run  score   " + " ".join(k.split(".")[1][:8].rjust(8) for k in keys))
for n, sc in sorted(runs.items(), key=lambda t: -t[1]):
    d = by_n.get(n, (None, {}))[1]
    print(f"{n:3d} {sc:7.3f}  " + " ".join(f"{float(d.get(k, 'nan')):8.4g}" for k in keys) + f"  {by_n.get(n, ('?',))[0]}")
