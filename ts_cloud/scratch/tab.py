"""tab.py [PREFIX...]: a line per run -- its last evaluation -- and the mean of the seeds (runs named alike but for the last letter)"""
import collections, json, os, sys
D = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/ts_logs/joint/scratch/"
K = [("clean", "clean", 100), ("crashed", "crash", 100), ("stuck1", "stuck1", 100), ("crash_start", "start", 100), ("crash_mid", "mid", 100), ("crash_end", "end", 100), ("lap_s", "lap s", 1), ("miss_p50", "miss", 1), ("miss_p90", "p90", 1),
     ("hold_m", "hold m", 1), ("hold_full", "full", 100), ("acro_err", "acro", 1), ("acro_lost", "lost", 100)]
print(f"{'run':12s}{'Mstep':>6s}{'M/s':>6s}" + "".join(f"{h:>8s}" for _, h, _ in K)); G = collections.defaultdict(list)
row = lambda n, s, v, e: print(f"{n:12s}{s:6.0f}{v:6.2f}" + "".join(f"{e.get(k, 0) * m:8.{0 if m == 100 else 1 if k in ('lap_s', 'acro_err') else 2}f}" for k, _, m in K))
for n in sorted(os.listdir(D)):
    if not any(n.startswith(p) for p in sys.argv[1:]) or not os.path.exists(D + n + "/evals.jsonl"): continue
    E = [json.loads(l) for l in open(D + n + "/evals.jsonl") if l.endswith("}\n")]
    if os.path.exists(D + n + "/again.json"): E.append({**E[-1], **json.load(open(D + n + "/again.json"))})
    if not E or "clean" not in E[-1]: continue
    T = [json.loads(l) for l in open(D + n + "/train.jsonl").readlines()[-2:-1]]; e = E[-1]; v = T[0]["SPS"] / 1e6 if T else 0
    row(n + ("" if os.path.exists(D + n + "/END") else " .."), e["agent_steps"] / 1e6, v, e)
    if os.path.exists(D + n + "/END"): G[n[:-1]].append((e["agent_steps"] / 1e6, v, e))
print()
for g, r in G.items():
    if len(r) > 1: row(f"{g}* ({len(r)})", sum(x[0] for x in r) / len(r), sum(x[1] for x in r) / len(r), {k: sum(x[2].get(k, 0) for x in r) / len(r) for k, _, _ in K})
print("fm4         20000        " + "      85      11       5       0       6    12.1    0.45    1.31    0.63       7    46.7       0")
