"""sum_fw.py TAG ROOT...: firmware laps (fw/sitl/TAG*.ROOT.npz) by the firmware's own gate counter (dbg5): the true miss where it counts a gate, the time until it hovers at the finish"""
import glob,os,sys,numpy as np
os.chdir(os.path.expanduser('~/code/PufferLib5/ts_logs/joint/fw/sitl'))
for r in sys.argv[2:]:
    M,T,H,B,R,V,DP,n=[],[],[],0,[],[],[],0
    for f in sorted(glob.glob(f'{sys.argv[1]}*.{r}.npz')):
        d=dict(np.load(f)); on=d['dbg4'].astype(int)%10==1
        if on.sum()<100: continue
        n+=1; W=d['W']; N=len(W); P=np.c_[d['posx'],d['posy'],d['posz']][on]; t=d['t'][on]; t=t-t[0]; g=d['dbg5'][on].astype(int); w=np.c_[d['wx'],d['wy'],d['wz']][on]
        k0=np.argmax(g<5); D=np.linalg.norm(P-W[-1],axis=1); B+=P[:,1].min()<.3
        best=None
        for o in range(0,6):                    # the counter includes the gates the firmware put on the way to the start
            m=[]
            for q in range(1,N-1):
                c=np.flatnonzero((g[k0:-1]==q+o)&(g[k0+1:]>q+o))
                if len(c): m.append(np.linalg.norm(P[k0+c[0]+1]-W[q]))
            if len(m)>5 and (best is None or np.median(m)<np.median(best[1])): best=(o,m)
        o,m=best or (0,[]); M+=m
        e=np.flatnonzero((g>=N-1+o)&(D<1.5)&(np.arange(len(g))>k0+50))
        if len(e): e=e[0]; T.append(t[e]); h=slice(min(e+100,len(P)-60),None); H.append(np.median(D[h])); m=np.c_[d['m0'],d['m1']][on][h]; DP.append(np.abs(np.diff(m,axis=0)).sum(0).mean()/np.ptp(t[h])); V.append(np.sqrt((w[:e]**2).sum(1).mean())); R.append(np.sqrt((w[h]**2).sum(1).mean()))
    p=lambda x,q: np.percentile(x,q) if len(x) else float('nan')
    print(f'{r:7s} {n} laps: at the finish {len(T)}, hit the ground {B} | {p(T,50):4.1f} s (worst {p(T,100):4.1f}) | miss p50 {p(M,50):.2f} p90 {p(M,90):.2f} | hold {p(H,50):.2f} m | angular rate race {p(V,50):.2f} hover {p(R,50):.2f} rad/s | hover motors {p(DP,50):.2f}/s',flush=True)
