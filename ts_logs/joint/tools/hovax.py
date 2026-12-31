"""hovax.py ROOT...: settled hover on the firmware per lap: rms turn rate per axis, and its share above 1 Hz"""
import sys,glob,re,os,numpy as np
J=os.path.expanduser('~/code/PufferLib5/ts_logs/joint/fw/sitl/')
for r in sys.argv[1:]:
    R=[]
    for f in sorted(glob.glob(f'{J}sn[0-9]*.{r}.npz')):
        d=dict(np.load(f)); on=d['dbg4'].astype(int)%10==1; W=d['W']; P=np.c_[d['posx'],d['posy'],d['posz']][on]; t=d['t'][on]; w=np.c_[d['wx'],d['wy'],d['wz']][on]; k=t>t[-1]-8
        if np.linalg.norm(P[k]-W[-1],axis=1).max()>4: continue
        q=w[k]; n=max(1,int(round(1/np.median(np.diff(t))))); sm=np.array([np.convolve(q[:,i],np.ones(n)/n,'same') for i in range(3)]).T
        R.append(np.r_[np.sqrt((q**2).mean(0)),np.sqrt(((q-sm)**2).mean(0)),np.sqrt((q**2).sum(1).mean())])
    R=np.array(R); m=np.median(R,0); print(f'{r:8s} {len(R):2d} laps | rms x {m[0]:.2f} y {m[1]:.2f} z {m[2]:.2f} | faster than 1 Hz x {m[3]:.2f} y {m[4]:.2f} z {m[5]:.2f} | all: median {m[6]:.2f}, each {np.sort(R[:,6]).round(2).tolist()}')
