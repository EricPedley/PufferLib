"""yawx.py ROOT...: firmware acro (seeds 2-13): the yaw error's steady part (0.5 s mean) and fast part, while roll/pitch sticks move and rest"""
import sys,os,glob,numpy as np
os.environ.setdefault("SIMITL_ROOT","/home/forge/code/PufferLib5/ts_logs/joint/fw/roots/jF3"); sys.path.insert(0,os.path.expanduser('~/code/wing_optimization'))
from sim.rl.puffer import sitl_acro as A, sitl_flight as F
J=os.path.expanduser('~/code/PufferLib5/ts_logs/joint/fw/sitl/')
for r in sys.argv[1:]:
    Q=[]
    for f in sorted([f for f in glob.glob(f'{J}m-s*.{r}.f0.csv') if int(os.path.basename(f).split('.')[0][3:]) <= 7]):
        d=F.parse_log(open(f).read()); w=np.degrees(A.body_rates(d)); ts=d['ts']; dt=np.median(np.diff(ts)); st=d['dbg4'].astype(int); on=(st%10==1)&(st//1000==1)
        om=np.vstack([A.man_rate(d['rc0']),-A.man_rate(d['rc1']),A.man_rate(d['rc3'])]).T; e=(w-om)[on]; n=int(.5/dt); s=np.convolve(e[:,2],np.ones(n)/n,'same'); q=np.hypot(e[:,0],e[:,1]); V=np.sqrt(d['vx']**2+d['vy']**2+d['vz']**2)[on]
        Q.append(np.c_[np.abs(e[:,2]),np.abs(s),np.abs(e[:,2]-s),q,np.abs(om[on][:,2]),V,e[:,2],w[on][:,0]][::10])
    a=np.concatenate(Q); hi=a[:,3]>60; print(f"{r:7s} |yaw err| {a[:,0].mean():.2f} (median {np.median(a[:,0]):.2f}) slow part {a[:,1].mean():.2f} fast part {a[:,2].mean():.2f} | roll/pitch off by >60: {a[hi,0].mean():.2f}, else {a[~hi,0].mean():.2f} | yaw stick >20: {a[a[:,4]>20,0].mean():.2f}, still {a[a[:,4]<=20,0].mean():.2f} | below 8 m/s {a[a[:,5]<8,0].mean():.2f}, above {a[a[:,5]>=8,0].mean():.2f} | bias {a[:,6].mean():+.2f}")
