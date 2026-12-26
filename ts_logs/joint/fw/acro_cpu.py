"""acro_cpu.py EPISODES POLICY.bin...: the acro task on the CPU plant, same pilots and airframes for each policy"""
import sys, subprocess, numpy as np, os
F=os.path.dirname(os.path.abspath(__file__)); ne=int(sys.argv[1])
for exe in ("jc","jco"):
    for p in sys.argv[2:]:
        o=f"{F}/_{exe}_{os.path.basename(p)}.f32"; subprocess.check_call(["nice","-n","15",f"{F}/{exe}",p,o,str(ne),"1","0","10"])
        d=np.fromfile(o,"f4").reshape(ne,-1,11); os.unlink(o)
        g,s=np.degrees(d[:,125:,1:4]),np.degrees(d[:,125:,4:7]); e=np.abs(g-s); ep=e.mean(1); dead=d[:,-1,10]>.5
        h=(g-s); G=np.abs(np.fft.rfft((h-h.mean(1,keepdims=True))*np.hanning(h.shape[1])[None,:,None]*1.633,axis=1))**2*2/h.shape[1]**2; fr=np.fft.rfftfreq(h.shape[1],.004)
        b=np.sqrt(G[:,(fr>=5.5)&(fr<12)].sum(1))
        print(f"{'flight-matched' if exe=='jc' else 'old airframe  '} {os.path.basename(p):18s} mean err r/p/y {ep.mean(0).round(1)} median {np.median(ep,0).round(1)} p90 {np.percentile(ep,90,axis=0).round(1)} | time with roll err>150: {(e[...,0]>150).mean():.3f} | 5.5-12Hz roll med {np.median(b[:,0]):.1f} p90 {np.percentile(b[:,0],90):.1f} | lost {dead.mean():.2f}")
