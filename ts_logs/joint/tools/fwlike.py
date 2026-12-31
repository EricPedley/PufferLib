"""fwlike.py POLICY...: the hover on training-simulator laps like the firmware's: wind 3.2-5 m/s at 20 ft, pitch power 0.55-0.8, a quick servo; medians"""
import os, re, subprocess, sys, numpy as np
from concurrent.futures import ThreadPoolExecutor
os.environ['EVX'] = 'fit'; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from bench import path, R, B
def one(a):
    o = subprocess.run(['nice', '-n', '15', f'{B}/gate_fit', a[0], R + '/ts_cloud/joint/course_lap.f64', '19', '1', '20', '5', '1', '1'], cwd=R, env={**os.environ, 'SEED': str(a[1]), 'GROUND': '4', 'EST': '1', 'PER': '1', 'CARD': '1', 'LEN': '34'}, capture_output=True, text=True).stdout
    c = {int(e): [float(x) for x in r.split()[1::2]] for e, r in re.findall(r'^CARD (\d+) (.*)$', o, re.M)}; X = []
    for l in re.findall(r'^LAP .*$', o, re.M):
        v = {k: float(x) for k, x in re.findall(r'(\w+) (-?[\d.]+)', l.split('|')[0])}; e = int(v['LAP'])
        if e in c and v['w20'] > 3.2 and .55 < v['kpitch'] < .8: X.append(c[e])
    return X
fw = {'fm4': (.55, .44, .38), 'YR1a': (.39, .55, .15), 'YT1b': (.79, .41, .38), 'YV1a': (.68, .47, .39), 'ZB1': (.61, .58, .20), 'ZB2': (.88, .99, .27)}
for p in sys.argv[1:]:
    with ThreadPoolExecutor(2) as ex: a = np.array(sum(ex.map(one, [(path(p), s) for s in range(7001, 7019)]), []))
    f = fw.get(p, (float('nan'),) * 3); m = np.median(a, 0); print(f'{p:5s} {len(a):3d} laps | turning {m[5]:.2f} (firmware {f[0]:.2f}) | hold {m[1]:.2f} ({f[1]:.2f}) | wander {m[3]:.2f} | motors {m[6]:.2f} ({f[2]:.2f}) | restless {(a[:, 5] > 1).mean():.0%}', flush=True)
