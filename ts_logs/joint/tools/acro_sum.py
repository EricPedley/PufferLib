"""acro_sum.py ROOT...: firmware acro error over the seeds flown by all of them; the paired difference from the first"""
import re,glob,sys,os,numpy as np
J=os.path.expanduser('~/code/PufferLib5/ts_logs/joint/fw/sitl/'); D={}
for r in sys.argv[1:]:
    for f in glob.glob(f'{J}m-s*.{r}.txt'):
        t=open(f).read(); s=int(re.search(r'm-s(\d+)\.',f)[1]); m=re.findall(r'^test \d RNN ACRO: err roll\s+([\d.]+) pitch\s+([\d.]+) yaw\s+([\d.]+)',t,re.M); b=re.search(r'^mean   BF acro : roll\s+([\d.]+) pitch\s+([\d.]+) yaw\s+([\d.]+)',t,re.M)
        if len(m)==2: D[r,s]=(np.array(m,float),np.array(b.groups(),float),'GROUND' in t)
S=sorted(set.intersection(*[{s for q,s in D if q==r} for r in sys.argv[1:]])); print('flights',S)
R0=None
for r in sys.argv[1:]:
    e=np.concatenate([D[r,s][0] for s in S]); g=sum(D[r,s][2] for s in S); m=e.mean(1); R0=m if R0 is None else R0; d=m-R0
    print(f"{r:8s} roll {e[:,0].mean():5.1f} pitch {e[:,1].mean():5.1f} yaw {e[:,2].mean():4.1f} | mean {m.mean():5.1f} median test {np.median(m):5.1f} deg/s | against {sys.argv[1]}: {d.mean():+5.1f} +- {d.std(ddof=1)/len(d)**.5:.1f}, better in {(d<0).sum()} of {len(d)} | ground {g} | Betaflight {np.mean([D[r,s][1].mean() for s in S]):.1f}")
