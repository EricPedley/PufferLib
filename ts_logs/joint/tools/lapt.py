"""lapt.py ROOT SEED [T0]: a firmware lap each 0.5 s: gate, state, position, distance to finish, speed, rates, motors, elevons"""
import sys,os,numpy as np
d=dict(np.load(os.path.expanduser(f'~/code/PufferLib5/ts_logs/joint/fw/sitl/sn{sys.argv[2]}.{sys.argv[1]}.npz'))); on=d['dbg4'].astype(int)%10==1; W=d['W']; t=d['t']; t0=t[on][0]; T0=float(sys.argv[3]) if len(sys.argv)>3 else 0
print('W',W.round(1).tolist()); print(sorted(d)[:60])
k=np.flatnonzero((t>=t0+T0)&(t<=t[on][-1]+.1)); n=max(1,int(.5/np.median(np.diff(t))))
for i in k[::n]:
    p=np.array([d['posx'][i],d['posy'][i],d['posz'][i]]); v=np.array([d['vx'][i],d['vy'][i],d['vz'][i]]); w=np.array([d['wx'][i],d['wy'][i],d['wz'][i]])
    print(f"{t[i]-t0:5.1f} g{int(d['dbg5'][i]):2d} s{int(d['dbg4'][i])} pos {p.round(1)} toF {np.linalg.norm(p-W[-1]):5.1f} V {np.linalg.norm(v):4.1f} w {w.round(1)} m {d['m0'][i]:.2f} {d['m1'][i]:.2f}")
