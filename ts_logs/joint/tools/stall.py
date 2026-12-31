"""stall.py RUN...: laps not finished in the training simulator (300 laps, 48 s each): at which gate they hang, how fast, and where they hover in the gate's own axes (along the course, inside the bend, up)"""
import collections, os, re, subprocess, sys, numpy as np
from concurrent.futures import ThreadPoolExecutor
os.environ['EVX'] = 'fit'; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from bench import path, R, B
W = np.fromfile(R + '/ts_cloud/joint/course_lap.f64').reshape(-1, 3); W = W - W[0]
def one(a):
    f = f'/tmp/claude-1000/s/183054271043/scratchpad/st{os.path.basename(a[0])}{a[1]}.txt'
    o = subprocess.run(['nice', '-n', '15', f'{B}/gate_fit', a[0], R + '/ts_cloud/joint/course_lap.f64', '19', '1', '20', '4', '1', '1'], cwd=R, env={**os.environ, 'SEED': str(a[1]), 'GROUND': '4', 'EST': '1', 'PER': '1', 'LEN': '30', 'TRAJ': f}, capture_output=True, text=True).stdout
    L = [(int(x), int(d), int(c), int(g)) for x, d, c, g in re.findall(r'^LAP (\d+) done (\d) crashed (\d) gate (\d+)', o, re.M)]; O = []
    if any(not d and not c for _, d, c, _ in L):
        T = np.loadtxt(f)
        for x, d, c, g in L:
            if d or c: continue
            t = T[T[:, 0] == x][-250:]; k = min(int(t[-1, 19]), len(W) - 1); q = W[min(k + 1, len(W) - 1)] - W[k - 1]; q = q / np.linalg.norm(q); s = np.array([q[2], 0, -q[0]]); e = t[:, 2:5] - W[k]
            O.append((k, np.linalg.norm(t[:, 5:8], axis=1).mean(), *(np.median(e @ v) for v in (q, s, np.array([0, 1., 0])))))
    if os.path.exists(f): os.unlink(f)
    return O
for r in sys.argv[1:]:
    with ThreadPoolExecutor(2) as ex: L = sum(ex.map(one, [(path(r), s) for s in range(9001, 9016)]), [])
    print(r, len(L), 'of 300 hang; by gate', dict(collections.Counter(x[0] for x in L)))
    for x in L[:6]: print('    gate %d, speed %.1f, from the gate: along %+.2f side %+.2f up %+.2f m' % x)
