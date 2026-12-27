"""sum_low.py TAG ROOT...: sitl/TAG*.ROOT.npz -- laps flown, the true miss at each gate, the lowest point, the hold"""
import glob, os, sys
import numpy as np
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sitl"))
for r in sys.argv[2:]:
    M, V, low, hold, sec, gates, n, bad, thr, dp = [], [], [], [], [], [], 0, 0, [], []
    for f in sorted(glob.glob(f"{sys.argv[1]}*.{r}.npz")):
        d = dict(np.load(f)); on = d["dbg4"].astype(int) % 10 == 1
        if on.sum() < 100:
            continue                                    # never engaged: the pilot's fault, not the policy's
        n += 1; W = d["W"]; P = np.c_[d["posx"], d["posy"], d["posz"]][on]; t = d["t"][on]; N = len(W); g = 1; got = 0
        nr = []
        for i in range(N):
            ip, j = (N - 2 if i == 0 else i - 1), (1 if i == N - 1 else i + 1); v = W[j] - W[ip]
            if np.linalg.norm(v) < 1e-6: v = W[i] - W[ip]
            nr.append(v / np.linalg.norm(v))
        end = None
        for k in range(len(P) - 1):
            s0, s1 = (P[k] - W[g]) @ nr[g], (P[k + 1] - W[g]) @ nr[g]
            if s0 < 0 <= s1:
                c = P[k] + (-s0 / (s1 - s0)) * (P[k + 1] - P[k]) - W[g]; M.append(np.linalg.norm(c)); V.append(c[1]); got += 1
                if g == N - 1: end = k; break
                g += 1
                for _ in range(2):
                    if g >= N - 1 or (P[k + 1] - W[g]) @ nr[g] < 0 or np.linalg.norm(P[k + 1] - W[g]) > 4: break
                    g += 1
        low.append(P[:, 1].min()); gates.append(got); bad += P[:, 1].min() < 0.3
        if end is not None:
            sec.append(t[end] - t[0]); H = slice(min(end + 100, len(P) - 60), None); hold.append((P[H] - W[-1])[:, 1].mean())
            m = np.c_[d["m0"], d["m1"]][on][H]; thr.append((m > .97).mean()); dp.append(np.abs(np.diff(m, axis=0)).sum(0).mean() / np.ptp(t[H]))
    if not n: print(r, "no laps"); continue
    p = lambda x, q: np.percentile(x, q) if len(x) else float("nan")
    print(f"{r:14s} {n} laps, finished {len(sec)}, hit the ground {bad} | miss p50 {p(M,50):.2f} p90 {p(M,90):.2f} max {max(M):.1f}, height err p5 {p(V,5):+.2f} p50 {p(V,50):+.2f} | {p(sec,50):.1f} s "
          f"| lowest: worst {min(low):.1f} p25 {p(low,25):.1f} | hold height {p(hold,50):+.2f} (worst {min(hold, default=0):+.2f}), full {np.mean(thr or [0]):.0%}, |dPWM| {np.mean(dp or [0]):.2f}/s")
