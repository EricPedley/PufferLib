"""holdx.py ROOT...: the firmware's settled hover (4-12 s after the arrival, laps sl*): the distance split in a steady offset and a wander, the offset along/across the wind, up, and along the wing's nose"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); a = sys.argv[1:]; sys.argv = ['x']
g = {}; exec(open(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/card.py').read().split("R = ['sfm4']")[0], g); J = g['J']; import glob, re
for r in a:
    Q = []
    for f in sorted(glob.glob(f'{J}sl[0-9]*.{r}.npz')):
        x = g['lap'](f)
        if not x or 'hold' not in x: continue
        d = dict(np.load(f)); on = d['dbg4'].astype(int) % 10 == 1; P = np.c_[d['posx'], d['posy'], d['posz']][on] - d['W'][-1]; t = d['t'][on]; t = t - t[0]; h = (t >= x['t'] + 4) & (t < x['t'] + 12); p = P[h]; o = p.mean(0)
        w = np.array([d['windx'][on][h].mean(), 0, d['windz'][on][h].mean()]); W = np.linalg.norm(w); u = w / max(W, 1e-6); c = np.array([-u[2], 0, u[0]])
        Q.append([x['hold'], np.linalg.norm(o), np.sqrt(((p - o) ** 2).sum(1).mean()), o @ u, o @ c, o[1], W, x['wh'], x['hover']])
    Q = np.array(Q); m = np.median(Q, 0)
    print(f"{r:7s} {len(Q):2d} laps | hold {m[0]:.2f} = steady {m[1]:.2f}, wander {m[2]:.2f} | offset downwind {m[3]:+.2f} (sd {Q[:,3].std():.2f}) across {m[4]:+.2f} ({Q[:,4].std():.2f}) up {m[5]:+.2f} ({Q[:,5].std():.2f}) | wind {m[6]:.1f} | hold vs wind r {np.corrcoef(Q[:,0],Q[:,6])[0,1]:+.2f}, hold vs turning r {np.corrcoef(Q[:,0],Q[:,7])[0,1]:+.2f}")
