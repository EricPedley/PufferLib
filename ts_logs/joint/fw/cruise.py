"""cruise.py POLICY.bin...: the elevon commands' and the simulated surfaces' spectrum in cruise, sticks at rest, flight-matched airframes"""
import sys, subprocess, numpy as np, os
F=os.path.dirname(os.path.abspath(__file__)); ne=16
def one(p):
    o=f"{F}/_c_{os.path.basename(p)}.f32"; subprocess.check_call(["nice","-n","15",f"{F}/jcf",p,o,str(ne),"1","1","6"])
    d=np.fromfile(o,"f4").reshape(ne,-1,11)[:,375:]; os.unlink(o)
    x=d[:,:,7:9]; n=x.shape[1]; X=np.fft.rfft((x-x.mean(1,keepdims=True))*np.hanning(n)[None,:,None]*1.633,axis=1); fr=np.fft.rfftfreq(n,.004)
    P=np.abs(X)**2*2/n**2; L=P/(1+(2*np.pi*fr*.02)**2)[None,:,None]
    print(os.path.basename(p),"rms deg, median (p90) over episodes")
    for lo,hi in((.7,5.5),(5.5,12),(12,30),(30,62)):
        k=(fr>=lo)&(fr<hi); c=np.sqrt(P[:,k].sum(1)).max(1); s=np.sqrt(L[:,k].sum(1)).max(1)
        print(f"   {lo:4}-{hi:4} Hz  command {np.median(c):5.2f} ({np.percentile(c,90):5.2f})   surface after a 20 ms servo {np.median(s):5.2f} ({np.percentile(s,90):5.2f})")
for p in sys.argv[1:]: one(p)
