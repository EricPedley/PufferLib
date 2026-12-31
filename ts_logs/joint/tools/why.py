"""why.py POLICY...: which airframe draws go with a restless hover in the training simulator (240 laps, no compute delay): correlation of log turning with each, and the restless share in the lower/middle/upper third"""
import os, re, subprocess, sys, numpy as np
from concurrent.futures import ThreadPoolExecutor
os.environ['EVX'] = 'fit'; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from bench import path, R, B
F = ('tw', 'servo', 'delay', 'kroll', 'kpitch', 'kelev', 'mass', 'w20')
def one(a):
    o = subprocess.run(['nice', '-n', '15', f'{B}/gate_fit', a[0], R + '/ts_cloud/joint/course_lap.f64', '19', '1', '20', '4', '1', '1'], cwd=R, env={**os.environ, 'SEED': str(a[1]), 'GROUND': '4', 'EST': '1', 'PER': '1', 'CARD': '1', 'LEN': '34'}, capture_output=True, text=True).stdout
    c = {int(e): [float(x) for x in r.split()[1::2]] for e, r in re.findall(r'^CARD (\d+) (.*)$', o, re.M)}; X = []
    for l in re.findall(r'^LAP .*$', o, re.M):
        v = dict(re.findall(r'(\w+) (-?[\d.]+)', l.split('|')[0])); e = int(v['LAP'])
        if e in c: X.append([float(v[f]) for f in F] + [c[e][5], c[e][3], c[e][1]])
    return X
for p in sys.argv[1:]:
    with ThreadPoolExecutor(2) as ex: a = np.array(sum(ex.map(one, [(path(p), s) for s in range(9001, 9013)]), []))
    y = np.log(a[:, 8]); print(f'{p}: {len(a)} hovers, restless {(a[:, 8] > 1).mean():.0%}')
    for i, f in enumerate(F):
        q = np.quantile(a[:, i], [1 / 3, 2 / 3]); g = np.digitize(a[:, i], q); print(f'   {f:7s} r {np.corrcoef(a[:, i], y)[0, 1]:+.2f}  restless ' + ' / '.join(f'{(a[g == k, 8] > 1).mean():4.0%}' for k in range(3)) + f'   turning ' + ' / '.join(f'{np.median(a[g == k, 8]):.2f}' for k in range(3)) + f'   (thirds at {q[0]:.3g}, {q[1]:.3g})')
