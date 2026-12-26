"""A trained joint checkpoint into a copy of the flashed firmware's sources: only the network's int8 weights and
their scales change in flight/rnn_policy_data.c, every other constant stays as flown.
    PYTHONPATH=~/code/wing_optimization uv run python export_fw.py POLICY.bin BASE_rnn_policy_data.c OUT_rnn_policy_data.c"""
import re, sys, os
import numpy as np
from sim.rl.puffer import export_bf as X
from sim.rl.puffer.check_bf_joint import load_policy
pol, base, out = sys.argv[1:4]
n = os.path.getsize(pol) // 4
bc = {63076: 5, 62596: 0}[n]
p = load_policy(pol, 71, bc, 96)
class P: We, Wl, Wd = p["We"], p["Wl"], p["Wd"]
new = X.weight_arrays(P, True)
src = open(base).read()
pat = r"const (?:float|int8_t) (rnn_W\w+)\[(\d+)\][^=]*= \{.*?\};\n"
blocks = {m.group(1): m for m in re.finditer(pat, new, re.S)}
seen = []
def sub(m):
    b = blocks[m.group(1)]
    assert b.group(2) == m.group(2), (m.group(1), m.group(2), b.group(2))
    seen.append(m.group(1)); return b.group(0)
res = re.sub(pat, sub, src, flags=re.S)
assert sorted(seen) == sorted(blocks) and len(seen) == 6, seen
res = re.sub(r"from \S+ \(joint\)", f"from {os.path.basename(pol)} (joint)", res, count=1)
open(out, "w").write(res)
print("wrote", out, "from", pol, "| replaced", ", ".join(seen))
