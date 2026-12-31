"""dly.py ENV=V[,V..] POLICY...: the settled hover in the training simulator with an environment variable of gate_cpu.c varied: share of laps turning above 1 rad/s, typical, worst tenth"""
import sys, os, re, subprocess, numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from bench import path, R, B, X
k, v = sys.argv[1].split('='); ps = sys.argv[2:]; W = os.environ.get('W20', '4')
def one(a):
    p, x, s = a; o = subprocess.run(['nice', '-n', '15', f'{B}/gate_{X}', path(p), R + '/ts_cloud/joint/course_lap.f64', '19', '1', '20', W, '1', '1'], env={**os.environ, 'SEED': str(s), 'GROUND': os.environ.get('GROUND', '4'), 'EST': '1', 'PER': '1', 'CARD': '1', 'LEN': '34', k: x}, capture_output=True, text=True).stdout
    return [[float(q) for q in m.split()[1::2]] for m in re.findall(r'^CARD \d+ (.*)$', o, re.M)], o.count('crashed 1')
with ThreadPoolExecutor(2) as ex:
    for p in ps:
        for x in v.split(','):
            A = list(ex.map(one, [(p, x, s) for s in range(1, 7)])); a = np.array([q for r, _ in A for q in r]); w = a[:, 5]
            print(f'{k}={x:5s} {p:6s} hover turning {np.median(w):.2f}, worst tenth {np.percentile(w, 90):.2f}, above 1 rad/s {(w > 1).mean():4.0%} | wander {np.median(a[:, 3]):.2f}/{np.percentile(a[:, 3], 90):.2f} | hold {np.median(a[:, 1]):.2f}/{np.percentile(a[:, 1], 90):.2f} | crashes {sum(c for _, c in A)} of 120', flush=True)
