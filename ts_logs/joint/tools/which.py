"""which.py ROOT TAG: per firmware lap: the gate reached, the distance from the finish at the end, the time there"""
import sys,os,glob,re,numpy as np
J=os.path.expanduser('~/code/PufferLib5/ts_logs/joint/fw/sitl/')
for f in sorted(glob.glob(f'{J}{sys.argv[2]}[0-9]*.{sys.argv[1]}.npz'),key=lambda f:int(re.search(sys.argv[2]+r'(\d+)',f)[1])):
    d=dict(np.load(f)); on=d['dbg4'].astype(int)%10==1; W=d['W']; P=np.c_[d['posx'],d['posy'],d['posz']][on]; t=d['t'][on]; g=d['dbg5'][on].astype(int); D=np.linalg.norm(P-W[-1],axis=1); m=np.flatnonzero(g>=len(W)-1)
    print(re.search(sys.argv[2]+r'\d+',f)[0],f'gate {g[-1]:2d} of {len(W)}, end {D[-1]:5.1f} m from the finish, flight {t[-1]-t[0]:4.1f} s, at last gate {t[m[0]]-t[0] if len(m) else float("nan"):.1f} s, wind {np.linalg.norm([d["windx"][on].mean(),d["windz"][on].mean()]):.1f}')
