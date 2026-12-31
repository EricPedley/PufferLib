"""nomyaw.py RUN...: acro in the training simulator on the nominal airframe (randomization 0) beside the randomized ones: the yaw error's median and mean, and its signed mean while the yaw stick rests; 96 flights of 10 s"""
import os, subprocess, sys, tempfile, numpy as np
from concurrent.futures import ThreadPoolExecutor
os.environ.setdefault('EVX', 'fit'); X = 'jc_' + os.environ['EVX']; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from bench import path, R, B
def one(a):
    f = tempfile.mktemp(); subprocess.run(['nice', '-n', '15', f'{B}/{X}', a[0], f, '48', str(a[2]), '0', '10'], cwd=R, check=True, env={**os.environ, 'SEED': str(a[1])}); d = np.fromfile(f, 'f4').reshape(48, -1, 11); os.unlink(f); return d
print('            nominal: median  mean  at rest |e|, signed   | spread of the signed error over flights || randomized: median  mean  at rest')
for r in sys.argv[1:]:
    with ThreadPoolExecutor(3) as ex: D = list(ex.map(one, [(path(r), s, dr) for dr in (0, 1) for s in (31, 32)]))
    o = []
    for d in (np.concatenate(D[:2]), np.concatenate(D[2:])):
        d = d[:, 250:]; e = np.degrees(d[..., 3] - d[..., 6]); ok = d[..., 10] == 0; rest = ok & (np.abs(d[..., 6]) < .1) & (np.hypot(d[..., 1] - d[..., 4], d[..., 2] - d[..., 5]) < .7); b = np.array([x[s].mean() for x, s in zip(e, rest) if s.sum() > 100])
        o.append((np.median(np.abs(e[ok])), np.abs(e[ok]).mean(), np.abs(e[rest]).mean(), e[rest].mean(), b.std()))
    a, c = o; print(f'{r:8s}             {a[0]:.2f}  {a[1]:.2f}  {a[2]:.2f}  {a[3]:+.2f}  | {a[4]:.2f} ||  {c[0]:.2f}  {c[1]:.2f}  {c[2]:.2f} {c[3]:+.2f} | {c[4]:.2f}')
