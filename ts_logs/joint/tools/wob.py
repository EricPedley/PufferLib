"""wob.py ROOT...: the firmware's settled hover, each lap: turn rate per axis, its main frequency, wander, wind; worst laps last"""
import os, sys, glob, re, numpy as np
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); a = sys.argv[1:]; g = {}; exec(open(D + '/card.py').read().split("R = ['sfm4']")[0], g); J = g['J']
for r in a:
    Q = []
    for f in glob.glob(f'{J}sl[0-9]*.{r}.npz'):
        x = g['lap'](f)
        if not x or 'wh' not in x: continue
        d = dict(np.load(f)); on = d['dbg4'].astype(int) % 10 == 1; t = d['t'][on]; t = t - t[0]; h = (t >= x['t'] + 4) & (t < x['t'] + 12); w = np.c_[d['wx'], d['wy'], d['wz']][on][h]; P = (np.c_[d['posx'], d['posy'], d['posz']][on] - d['W'][-1])[h]; dt = np.median(np.diff(t))
        F = np.fft.rfftfreq(len(w), dt); A = np.abs(np.fft.rfft((w - w.mean(0)) * np.hanning(len(w))[:, None], axis=0)) ** 2; pk = [F[1:][A[1:, i].argmax()] for i in range(3)]
        lowf = [A[(F > 0) & (F < 1.0), i].sum() / A[1:, i].sum() for i in range(3)]
        Q.append((x['wh'], int(re.search(r'sl(\d+)', f)[1]), *np.sqrt((w ** 2).mean(0)), *pk, *lowf, np.sqrt(((P - P.mean(0)) ** 2).sum(1).mean()), np.hypot(d['windx'][on][h].mean(), d['windz'][on][h].mean())))
    Q.sort(); print(f'{r}: turning, seed | rms x y z | main Hz x y z | share under 1 Hz x y z | wander m, wind   ({len(Q)} laps, dt {dt*1e3:.0f} ms)')
    for q in Q[::6] + Q[-4:]: print('  ' + ' '.join(f'{v:6.2f}' for v in q))
