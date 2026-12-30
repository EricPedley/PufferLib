"""paired.py ROOT...: each firmware score minus fm4's on the same lap (or acro test): median, 95 % bootstrap interval, laps better"""
import os,re,sys,numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
roots=sys.argv[1:]; s=open('card.py').read(); i=s.index("R = ['sfm4']"); g={}; sys.argv=['x']; exec(s[:i],g)
rng=np.random.default_rng(0)
def show(n,d,higher=False):
    d=np.array([x for x in d if np.isfinite(x)]); b=np.median(rng.choice(d,(4000,len(d))),1); lo,hi=np.percentile(b,[2.5,97.5]); print(f'   {n:16s} {np.median(d):+.2f} [{lo:+.2f}, {hi:+.2f}]  better in {(d<0).sum()} of {len(d)}   {"better" if hi<0 else "worse" if lo>0 else "no clear difference"}')
for r in roots:
    for tag in ('sl','se'):
        A,B=g['laps'](tag,'sfm4'),g['laps'](tag,r); S=sorted(set(A)&set(B))
        if len(S)<10: continue
        print(r,tag,len(S),'laps; not at the finish: fm4',sum(A[k]['there']==0 for k in S),'this',sum(B[k]['there']==0 for k in S))
        for k,n in (('hold','hold m'),('hover','hover motors'),('wh','hover turning'),('wr','lap turning'),('race','lap motors'),('t','lap time')): show(n,[B[q][k]-A[q][k] for q in S if k in A[q] and k in B[q]])
        show('miss (lap median)',[np.median(B[q]['miss'])-np.median(A[q]['miss']) for q in S if len(A[q]['miss']) and len(B[q]['miss'])])
    A,B=g['acro']('sfm4'),g['acro'](r); S=sorted(set(A)&set(B)); e=np.concatenate([B[k]-A[k] for k in S]); print(r,'acro',len(e),'tests')
    for i,n in enumerate(('roll','pitch','yaw')): show(n,e[:,i])
    show('all axes',e.mean(1))
