"""seg.py ROOT TAG [t0 t1 step]: an acro segment's roll/pitch/yaw rate vs setpoint and elevons; the spectrum."""
import sys, os, numpy as np
os.environ.setdefault("SIMITL_ROOT", "/home/forge/code/PufferLib5/ts_logs/joint/fw/roots/jF3")
from sim.rl.puffer import sitl_acro as A, sitl_flight as F
f=sys.argv[1]; d=F.parse_log(open(f).read())
if len(sys.argv)<3: print(list(d))
w=np.degrees(A.body_rates(d)); ts=d["ts"]; dt=np.median(np.diff(ts))
om=np.vstack([A.man_rate(d["rc0"]),-A.man_rate(d["rc1"]),A.man_rate(d["rc3"])]).T
st=d["dbg4"].astype(int); on=(st%10==1)&(st//1000==1)
i=np.where(on)[0]; print("RNN ACRO", ts[i[0]].round(2), ts[i[-1]].round(2))
el=[k for k in d if k.lower().startswith("el")]; 
for j in range(i[0], i[-1], int(float(sys.argv[2]) / dt) if len(sys.argv)>2 else 60):
    print(f"{ts[j]-ts[i[0]]:5.2f}  roll {w[j,0]:6.0f}/{om[j,0]:5.0f} pitch {w[j,1]:6.0f}/{om[j,1]:5.0f} yaw {w[j,2]:5.0f}/{om[j,2]:4.0f}  el "+" ".join(f"{d[k][j]:6.1f}" for k in el[:2])+f"  thr {d['rc2'][j]:.2f} V {d['V'][j] if 'V' in d else float('nan'):.1f}")
s=slice(i[0]+int(.5/dt), i[-1]); g=w[s]-om[s]; g=(g-g.mean(0))*np.hanning(len(g))[:,None]*1.633
G=np.abs(np.fft.rfft(g,axis=0))**2*2/len(g)**2; fr=np.fft.rfftfreq(len(g),dt)
for lo,hi in((0,2),(2,5.5),(5.5,12),(12,25),(25,60)): print(lo,hi,"Hz rate error rms",np.sqrt(G[(fr>=lo)&(fr<hi)].sum(0)).round(1))
