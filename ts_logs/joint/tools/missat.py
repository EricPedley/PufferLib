"""missat.py RUN...: the miss gate by gate in the policy's own frame (100 laps): inside the turn (+) or out, over (+) or under, and the speed there"""
import os, re, subprocess, sys, numpy as np
from concurrent.futures import ThreadPoolExecutor
os.environ['EVX'] = 'fit'; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from bench import path, R, B
W = np.fromfile(R + '/ts_cloud/joint/course_lap.f64').reshape(-1, 3); W = W - W[0]; S = '/tmp/claude-1000/s/183054271043/scratchpad/ms'
def one(a):
    f = f'{S}{a[1]}.txt'; subprocess.run(['nice', '-n', '15', f'{B}/gate_fit', a[0], R + '/ts_cloud/joint/course_lap.f64', '19', '1', '20', '4', '1', '1'], cwd=R, env={**os.environ, 'SEED': str(a[1]), 'GROUND': '4', 'EST': '1', 'TRAJ': f}, capture_output=True); T = np.loadtxt(f); os.unlink(f); O = []
    for e in range(20):
        t = T[T[:, 0] == e]; g = t[:, 19].astype(int)
        for k in np.flatnonzero(np.diff(g) > 0):
            q = g[k]
            if not 1 <= q <= 17: continue
            d = W[q + 1] - W[q - 1]; d = d / np.linalg.norm(d); v0, v1 = W[q] - W[q - 1], W[q + 1] - W[q]; c = v0[2] * v1[0] - v0[0] * v1[2]; side = np.array([d[2], 0, -d[0]]) * np.sign(c if abs(c) > 1e-6 else 1)
            p, pn = t[k, 2:5], t[k + 1, 2:5]; a0, a1 = (p - W[q]) @ d, (pn - W[q]) @ d; s = np.clip(-a0 / (a1 - a0 + 1e-9), 0, 1); m = p + s * (pn - p) - W[q]; O.append([q, m @ side, m[1], np.linalg.norm(m), np.linalg.norm(t[k, 5:8])])
    return O
R_ = {}
for r in sys.argv[1:]:
    with ThreadPoolExecutor(2) as ex: R_[r] = np.array(sum(ex.map(one, [(path(r), s) for s in range(9001, 9006)]), []))
print('gate: ' + ' | '.join(f'{r:^28s}' for r in R_) + '\n      ' + ' | '.join(' side   height  miss  speed   ' for _ in R_))
for q in range(1, 18): print(f'{q:4d}: ' + ' | '.join('{:+5.2f}  {:+5.2f}   {:.2f}  {:5.1f}   '.format(*np.median(a[a[:, 0] == q][:, 1:], 0)) for a in R_.values()))
