"""approach.py RUN...: the lap as the firmware starts it: hovering 5.5 m from the start (8 directions), to the start, then the course; training simulator, 240 laps of 45 s. Laps that hang: still at the first three course gates at the end, not crashed.  WIPE=N: the network's memory cleared every N evaluator steps (250 a second)"""
import os, re, subprocess, sys, tempfile, numpy as np
from concurrent.futures import ThreadPoolExecutor
os.environ.setdefault('EVX', 'fit'); X = 'gate_' + os.environ['EVX']; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from bench import path, R, B
W = np.fromfile(R + '/ts_cloud/joint/course_lap.f64').reshape(-1, 3); F = []
for k in range(8):
    a = k * np.pi / 4; f = tempfile.mktemp(suffix='.f64'); np.vstack([W[0] + [5.5 * np.cos(a), -.4, 5.5 * np.sin(a)], W]).tofile(f); F.append(f)
def one(a):
    o = subprocess.run(['nice', '-n', '15', f'{B}/{X}', a[0], a[1], str(a[3]), '1', '30', '4', '1', '1'], cwd=R, env={**os.environ, 'SEED': str(a[2]), 'GROUND': '4', 'EST': '1', 'PER': '1', 'LEN': '45'}, capture_output=True, text=True).stdout
    return [(int(d), int(c), int(g)) for d, c, g in re.findall(r'^LAP \d+ done (\d) crashed (\d) gate (\d+)', o, re.M)]
for r in sys.argv[1:]:
    with ThreadPoolExecutor(3) as ex: L = sum(ex.map(one, [(path(r), f, 9100 + i, 20) for i, f in enumerate(F)]), []); P = sum(ex.map(one, [(path(r), R + '/ts_cloud/joint/course_lap.f64', 9100 + i, 19) for i in range(8)]), [])
    h = lambda L, n: sum(not d and not c and g <= n for d, c, g in L); print(f'{r:6s} hang: with the approach {h(L, 4):3d} of {len(L)}, started at the start {h(P, 3):3d} of {len(P)} | crashed {sum(c for _, c, _ in L)}, {sum(c for _, c, _ in P)}', flush=True)
for f in F: os.unlink(f)
