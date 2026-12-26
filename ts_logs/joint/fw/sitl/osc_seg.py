"""osc_seg.py LOG.csv...: over every RNN ACRO / BF acro segment of the logs: mean |rate error|, 5.5-12 Hz and 12-25 Hz rate rms, elevon-command step"""
import sys, os, re, numpy as np
os.environ.setdefault("SIMITL_ROOT", "/home/forge/code/PufferLib5/ts_logs/joint/fw/roots/jF3")
from sim.rl.puffer import sitl_acro as A, sitl_flight as F
for f in sys.argv[1:]:
    d=F.parse_log(open(f).read()); w=np.degrees(A.body_rates(d)); ts=d["ts"]; dt=np.median(np.diff(ts))
    om=np.vstack([A.man_rate(d["rc0"]),-A.man_rate(d["rc1"]),A.man_rate(d["rc3"])]).T
    st=d["dbg4"].astype(int); on=(st%10==1)&(st//1000==1); e=np.diff(np.r_[0,on.astype(int),0]); a,b=np.where(e==1)[0],np.where(e==-1)[0]
    for i,j in zip(a,b):
        s=slice(i+int(.3/dt),j); g=w[s]; 
        if len(g)<200: continue
        h=(g-g.mean(0))*np.hanning(len(g))[:,None]*1.633; G=np.abs(np.fft.rfft(h,axis=0))**2*2/len(g)**2; fr=np.fft.rfftfreq(len(g),dt)
        B=lambda lo,hi:np.sqrt(G[(fr>=lo)&(fr<hi)].sum(0))
        er=np.abs(w[s]-om[s]).mean(0)
        print(f"{os.path.basename(f):22s} t{ts[i]:6.1f}+{ts[j-1]-ts[i]:.1f}s err r/p/y {er[0]:5.1f} {er[1]:5.1f} {er[2]:4.1f} | 5.5-12Hz roll {B(5.5,12)[0]:5.1f} pitch {B(5.5,12)[1]:5.1f} | 12-25Hz roll {B(12,25)[0]:4.1f} pitch {B(12,25)[1]:4.1f} | max|roll| {np.abs(g[:,0]).max():4.0f}")
