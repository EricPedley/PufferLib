"""hang.py ROOT...: firmware laps that never reach the finish: the counter's gate at the end, and where the airframe hovers in the axes of course gate 1 and of the start (along the course, sideways, up)"""
import sys, numpy as np
J = '/home/forge/code/PufferLib5/ts_logs/joint/fw/sitl/'
exec(open(__file__.replace('tools/hang.py', 'card.py')).read().split("R = ['sfm4']")[0])
for r in sys.argv[1:]:
    L = laps('sl', r); print(r, len(L), 'laps')
    for k in sorted(L):
        d = dict(np.load(f'{J}sl{k}.{r}.npz')); on = d['dbg4'].astype(int) % 10 == 1; W = d['W']; P = np.c_[d['posx'], d['posy'], d['posz']][on]; t = d['t'][on]; t = t - t[0]; g = d['dbg5'][on].astype(int); V = np.linalg.norm(np.gradient(P, axis=0) / np.gradient(t)[:, None], axis=1)
        # the longest stay on one gate before the last
        c = np.flatnonzero(np.diff(g)) + 1; b = np.r_[0, c, len(g)]; s = [(t[b[i + 1] - 1] - t[b[i]], g[b[i]], b[i], b[i + 1]) for i in range(len(b) - 1) if g[b[i]] < g.max() or not L[k]['there']]
        if not s: continue
        x = max(s)
        if x[0] < 5: continue
        q = W[2] - W[0]; q = q / np.linalg.norm(q); sd = np.array([q[2], 0, -q[0]]); e = P[x[2]:x[3]] - W[1]; e = e[len(e) // 3:]
        print(f"  lap {k}: {x[0]:.0f} s at counter {x[1]} of {g.max()}, speed {np.median(V[x[2]:x[3]]):.1f}; from gate 1 along {np.median(e @ q):+.2f} side {np.median(e @ sd):+.2f} up {np.median(e[:, 1]):+.2f} | to the start {np.median(np.linalg.norm(P[x[2]:x[3]] - W[0], axis=1)):.1f} m | counters {g[b[:-1]][:8]}")
