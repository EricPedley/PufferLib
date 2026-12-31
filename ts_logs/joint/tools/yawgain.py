"""yawgain.py ROOT...: firmware acro (seeds 2-7): how hard a policy pushes back on yaw (motor difference per rad/s of yaw error, fitted on its own flights while the sticks rest) against the yaw error it leaves"""
import sys, os, glob, numpy as np
os.environ.setdefault("SIMITL_ROOT", "/home/forge/code/PufferLib5/ts_logs/joint/fw/roots/jF3"); sys.path.insert(0, os.path.expanduser('~/code/wing_optimization'))
from sim.rl.puffer import sitl_acro as A, sitl_flight as F
J = os.path.expanduser('~/code/PufferLib5/ts_logs/joint/fw/sitl/'); X = []
for r in sys.argv[1:]:
    Q = []
    for f in sorted(f for f in glob.glob(f'{J}m-s*.{r}.f0.csv') if int(os.path.basename(f).split('.')[0][3:]) <= 7):
        d = F.parse_log(open(f).read()); w = A.body_rates(d); st = d['dbg4'].astype(int); on = (st % 10 == 1) & (st // 1000 == 1)
        om = np.radians(np.vstack([A.man_rate(d['rc0']), -A.man_rate(d['rc1']), A.man_rate(d['rc3'])]).T); e = (w - om)[on]; Q.append(np.c_[e, om[on], (d['m0'] - d['m1'])[on], (d['m0'] + d['m1'])[on]])
    a = np.concatenate(Q); s = (np.abs(a[:, 5]) < .3) & (np.hypot(a[:, 0], a[:, 1]) < .7) & (np.abs(a[:, 2]) < .2)
    P = np.c_[a[s, :3], a[s, 3:6], a[s, 7], np.ones(s.sum())]; k, *_ = np.linalg.lstsq(P, a[s, 6], rcond=None); res = a[s, 6] - P @ k; y = np.degrees(a[:, 2])
    g = -k[2]; X.append((abs(g), np.abs(y).mean(), np.degrees(np.abs(a[s, 2])).mean()))
    print(f'{r:6s} gain {g:+.3f} (motor difference per rad/s), fit r2 {1 - res.var() / a[s, 6].var():.2f}; yaw error all {np.abs(y).mean():.2f}, at rest {np.degrees(np.abs(a[s, 2])).mean():.2f}, its mean there {np.degrees(a[s, 2]).mean():+.2f} deg/s; motor difference mean {a[s, 6].mean():+.3f} sd {a[s, 6].std():.3f}')
X = np.array(X); print('correlation of the gain with the yaw error: all %.2f, at rest %.2f' % (np.corrcoef(X[:, 0], X[:, 1])[0, 1], np.corrcoef(X[:, 0], X[:, 2])[0, 1]))
