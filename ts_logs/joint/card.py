"""card.py ROOT[=RUN]...: every firmware score of a policy beside fm4's (root sfm4), on the flights flown by both: laps in calm GPS (sl*)
and with its drift (se*), the hover from 4 to 12 s after the arrival, acro (m-s*).  '+' better than fm4, '-' not.   Fly them with STAY=20 fw/low.sh ROOT sl|se and fw/sitl/run1.sh (acro)."""
import glob, os, re, sys, numpy as np
J = os.path.expanduser('~/code/PufferLib5/ts_logs/joint/fw/sitl/')


def lap(f):
    d = dict(np.load(f)); on = d['dbg4'].astype(int) % 10 == 1
    if on.sum() < 100: return None
    W = d['W']; N = len(W); P = np.c_[d['posx'], d['posy'], d['posz']][on]; t = d['t'][on]; t = t - t[0]; g = d['dbg5'][on].astype(int); w = np.c_[d['wx'], d['wy'], d['wz']][on]
    k0 = np.argmax(g < 5); D = np.linalg.norm(P - W[-1], axis=1); best = None
    for o in range(6):                      # the firmware's counter includes the gates it put on the way to the start
        m = [np.linalg.norm(P[k0 + c[0] + 1] - W[q]) for q in range(1, N - 1) for c in [np.flatnonzero((g[k0:-1] == q + o) & (g[k0 + 1:] > q + o))] if len(c)]
        if len(m) > 5 and (best is None or np.median(m) < np.median(best[1])): best = (o, m)
    o, m = best or (0, []); e = np.flatnonzero((g >= N - 1 + o) & (D < 1.5) & (np.arange(len(g)) > k0 + 50)); r = dict(miss=m, ground=float(P[:, 1].min() < .3), there=float(len(e) > 0), full=float(g.max() >= N - 1 + o))
    if len(e):
        e = e[0]; h = np.flatnonzero((t >= t[e] + 4) & (t < t[e] + 12)); r.update(t=t[e])
        if len(h) < 2 or np.ptp(t[h]) < 5: return r             # (not flown for long enough after it)
        mo = np.c_[d['m0'], d['m1']][on]
        r.update(hold=np.median(D[h]), hover=np.abs(np.diff(mo[h], axis=0)).sum(0).mean() / np.ptp(t[h]), race=np.abs(np.diff(mo[:e], axis=0)).sum(0).mean() / np.ptp(t[:e]), wr=np.sqrt((w[:e] ** 2).sum(1).mean()), wh=np.sqrt((w[h] ** 2).sum(1).mean()))
    return r


def laps(tag, r):
    L = {}
    for f in glob.glob(f'{J}{tag}[0-9]*.{r}.npz'):
        x = lap(f)
        if x: L[int(re.search(tag + r'(\d+)\.', f)[1])] = x
    return L


def acro(r):
    A = {}
    for f in glob.glob(f'{J}m-s*.{r}.txt'):
        t = open(f).read(); m = re.findall(r'^test \d RNN ACRO: err roll\s+([\d.]+) pitch\s+([\d.]+) yaw\s+([\d.]+)', t, re.M)
        if len(m) == 2: A[int(re.search(r'm-s(\d+)\.', f)[1])] = np.array(m, float)
    return A


R = ['sfm4'] + sys.argv[1:]
for tag, name in (('sl', 'calm GPS'), ('se', 'GPS drift')):
    X = {r: laps(tag, r) for r in R}; S = sorted(set.intersection(*[set(X[r]) for r in R]))
    if not S: continue
    q = lambda r, k, f: f([X[r][s][k] for s in S if k in X[r][s]]); M = lambda r: np.concatenate([X[r][s]['miss'] for s in S])
    print(f'{name}, {len(S)} laps'); F = [('not at the finish', lambda r: len(S) - q(r, 'there', sum)), ('ground hits', lambda r: q(r, 'ground', sum)), ('miss typical m', lambda r: np.percentile(M(r), 50)), ('miss worst tenth m', lambda r: np.percentile(M(r), 90)),
        ('hold m', lambda r: q(r, 'hold', np.median)), ('hover motors /s', lambda r: q(r, 'hover', np.median)), ('hover turning rad/s', lambda r: q(r, 'wh', np.median)), ('lap turning rad/s', lambda r: q(r, 'wr', np.median)), ('(lap motors /s)', lambda r: q(r, 'race', np.median)), ('(lap time s)', lambda r: q(r, 't', np.median)), ('(slowest lap s)', lambda r: q(r, 't', max))]
    print(f"  {'':22s}" + ''.join(f'{r:>10s}' for r in R))
    for n, f in F: v = [f(r) for r in R]; print(f'  {n:22s}{v[0]:10.2f}' + ''.join(f"{x:9.2f}{'+' if x < v[0] else '=' if x == v[0] else '-'}" for x in v[1:]))
X = {r: acro(r) for r in R}; S = sorted(set.intersection(*[set(X[r]) for r in R]))
if S:
    print(f'acro, {2 * len(S)} tests, mean error deg/s'); v0 = np.concatenate([X['sfm4'][s] for s in S])
    for i, n in ((None, 'all axes'), (0, 'roll'), (1, 'pitch'), (2, 'yaw')):
        c = []
        for r in R: v = np.concatenate([X[r][s] for s in S]); c.append(v.mean() if i is None else v[:, i].mean())
        print(f'  {n:22s}{c[0]:10.2f}' + ''.join(f"{x:9.2f}{'+' if x < c[0] else '-'}" for x in c[1:]))
