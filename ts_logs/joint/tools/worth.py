"""worth.py RUN...: what leaving the start is worth to the trainer, from laps flown in the training simulator: the discounted pay of the lap (gates, progress, time, crashes; the waypoints' own discount, PUF_GAMMA2 in setup.sh; without the hold after it) against that of hovering there"""
import json, os, re, subprocess, sys, numpy as np
from concurrent.futures import ThreadPoolExecutor
os.environ['EVX'] = 'fit'; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from bench import path, R, B
W = np.fromfile(R + '/ts_cloud/joint/course_lap.f64').reshape(-1, 3); W = W - W[0]; DT = float(os.environ.get('DT', .02)); G = float(os.environ.get('GAMMA', .9975))
def one(a):
    f = f'/tmp/claude-1000/s/183054271043/scratchpad/wo{os.path.basename(a[0])}{a[1]}.txt'
    o = subprocess.run(['nice', '-n', '15', f'{B}/gate_fit', a[0], R + '/ts_cloud/joint/course_lap.f64', '19', '1', '20', '4', '1', '1'], cwd=R, env={**os.environ, 'SEED': str(a[1]), 'GROUND': '4', 'EST': '1', 'PER': '1', 'TRAJ': f}, capture_output=True, text=True).stdout
    T = np.loadtxt(f); os.unlink(f); C = {int(x): (int(c), int(g)) for x, d, c, g in re.findall(r'^LAP (\d+) done (\d) crashed (\d) gate (\d+)', o, re.M)}; O = []
    for e in range(20):
        t = T[T[:, 0] == e]; g = t[:, 19].astype(int); k = np.flatnonzero(np.diff(g) > 0); m = []
        t0 = None
        for q in k:
            if not 1 <= g[q] <= 17: continue
            if t0 is None: t0 = t[q, 1] - .7               # (0.7 s from the hover to gate 1)
            d = W[g[q] + 1] - W[g[q] - 1]; d = d / np.linalg.norm(d); a0, a1 = (t[q, 2:5] - W[g[q]]) @ d, (t[q + 1, 2:5] - W[g[q]]) @ d; s = np.clip(-a0 / (a1 - a0 + 1e-9), 0, 1)
            m.append((t[q, 1] - t0, np.linalg.norm(t[q, 2:5] + s * (t[q + 1, 2:5] - t[q, 2:5]) - W[g[q]])))
        if t0 is None: continue
        O.append((m, t[-1, 1] - t0 if C.get(e, (0, 0))[0] else None))
    return O
for r in sys.argv[1:]:
    c = json.load(open(f'{R}/ts_logs/joint/scratch/{r}/config.json')); se, fl, wt, cr, wa = c['env.gate_soft_end'], float(c['x.TS_GATE_FLOOR']), float(c['x.TS_W_TIME']), c['env.crash_penalty'], c['env.w_alive']; wp = float(os.environ.get('WPOS', c['env.w_pos']))
    with ThreadPoolExecutor(2) as ex: L = sum(ex.map(one, [(path(r), s) for s in range(9001, 9006)]), [])
    y = lambda t: G ** (t / DT); gate = np.mean([sum(y(t) * wa * max(1 - m / se, fl) for t, m in l) for l, _ in L]); crash = np.mean([0 if x is None else -cr * y(x) for _, x in L]); wait = -wt * DT / (1 - G); leg = np.linalg.norm(np.diff(W, axis=0), axis=1); prog = np.mean([sum(wp * leg[i] * y(.5 * (t + (l[i - 1][0] if i else 0))) for i, (t, _) in enumerate(l)) for l, _ in L]); end = np.mean([l[-1][0] for l, _ in L])
    print(f'{r:6s} gate {se} m floor {fl:g} time {wt:g}/s crash {cr:g} | leaving: gates {gate:+.2f} crashes {crash:+.2f} progress ({wp:g} a metre) {prog:+.2f} time {wait:+.2f} = {gate + crash + prog + wait:+.2f} | staying {wait:+.2f} | gate by gate: ' + ' '.join(f'{np.median([l[i][0] for l, _ in L if len(l) > i]):.1f}s {np.median([l[i][1] for l, _ in L if len(l) > i]):.2f}m {np.mean([y(l[i][0]) * wa * max(1 - l[i][1] / se, fl) for l, _ in L if len(l) > i]):+.2f},' for i in range(6)))
