"""yawspec.py ROOT...: firmware acro (seeds 2-7), sticks at rest in yaw: the yaw error's size by frequency band (deg/s rms), and what it goes with (throttle, airspeed, roll and pitch rates)"""
import sys, os, glob, numpy as np
os.environ.setdefault("SIMITL_ROOT", "/home/forge/code/PufferLib5/ts_logs/joint/fw/roots/jF3"); sys.path.insert(0, os.path.expanduser('~/code/wing_optimization'))
from sim.rl.puffer import sitl_acro as A, sitl_flight as F
J = os.path.expanduser('~/code/PufferLib5/ts_logs/joint/fw/sitl/'); B = [(0, .5), (.5, 1.5), (1.5, 3), (3, 6), (6, 12), (12, 25)]
print('rms by band, Hz:       ' + '  '.join(f'{a:g}-{b:g}' for a, b in B) + ' | mean |error|: throttle under .35, .35-.65, over | slow (<8 m/s), fast | roll/pitch still (<30 deg/s), moving (30-120), hard (>120) and their shares of the time | yaw stick still, moving')
Y = []
for r in sys.argv[1:]:
    S = np.zeros(len(B)); n = 0; Q = []
    for f in sorted(f for f in glob.glob(f'{J}m-s*.{r}.f0.csv') if int(os.path.basename(f).split('.')[0][3:]) <= 7):
        d = F.parse_log(open(f).read()); w = np.degrees(A.body_rates(d)); st = d['dbg4'].astype(int); on = np.flatnonzero((st % 10 == 1) & (st // 1000 == 1)); dt = np.median(np.diff(d['ts']))
        om = np.vstack([A.man_rate(d['rc0']), -A.man_rate(d['rc1']), A.man_rate(d['rc3'])]).T; e = w - om; V = np.sqrt(d['vx'] ** 2 + d['vy'] ** 2 + d['vz'] ** 2); N = int(2 / dt)
        for k in range(on[0], on[-1] - N, N // 2):
            s = slice(k, k + N); x = e[s, 2]
            if np.ptp(om[s, 2]) > 6 or (st[s] % 10 != 1).any(): continue
            P = np.abs(np.fft.rfft((x) * np.hanning(N))) ** 2; fr = np.fft.rfftfreq(N, dt); P /= (np.hanning(N) ** 2).sum() * N; P[1:] *= 2
            S += [P[(fr >= a) & (fr < b)].sum() for a, b in B]; n += 1
        Q.append(np.c_[np.abs(e[on, 2]), d['rc2'][on], V[on], np.hypot(w[on, 0], w[on, 1]), np.abs(om[on, 2])][::5])
    q = np.concatenate(Q); t = q[:, 1]; t = (t - t.min()) / np.ptp(t); m = lambda s: q[s, 0].mean() if s.sum() > 50 else float('nan'); h = q[:, 3]
    print(f'{r:6s} ({n:3d} windows)    ' + '  '.join(f'{x:5.2f}' for x in np.sqrt(S / max(n, 1))) + f' | {m(t < .35):.2f} {m((t >= .35) & (t < .65)):.2f} {m(t >= .65):.2f} | {m(q[:, 2] < 8):.2f} {m(q[:, 2] >= 8):.2f} | {m(h < 30):.2f} {m((h >= 30) & (h < 120)):.2f} {m(h >= 120):.2f} ({(h < 30).mean():.2f} {((h >= 30) & (h < 120)).mean():.2f} {(h >= 120).mean():.2f}) | {m(q[:, 4] < 3):.2f} {m(q[:, 4] >= 3):.2f}')
