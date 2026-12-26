import sys, numpy as np
for f in sys.argv[1:]:
    d=np.load(f); t=d["ts"]; st=d["dbg4"].astype(int); on=(st%10==1)&((st//1000)%10==0); i=np.where(on)[0]
    y=d["posy"][i]; k=i[np.argmin(y)]; v=np.gradient(np.c_[d["posx"],d["posy"],d["posz"]],t,axis=0)
    print(f.split("/")[-1],"lowest",y.min().round(1),"at",(t[k]-t[i[0]]).round(1),"s of",(t[i[-1]]-t[i[0]]).round(1),"ground first",(t[i][d["ground"][i]>0][:1]-t[i[0]]).round(1))
    for j in range(k-150,min(k+26,len(t)),12):
        w=np.degrees(np.sqrt(d["wx"][j]**2+d["wy"][j]**2+d["wz"][j]**2))
        print(f"   {t[j]-t[i[0]]:5.2f}s y {d['posy'][j]:5.1f} vy {v[j,1]:5.1f} speed {np.linalg.norm(v[j]):5.1f} nose-up {d['r12'][j]:5.2f} rate {w:4.0f} mot {d[M[0]][j]:.2f} {d[M[1]][j]:.2f}" if (M:=[c for c in d.files if c.lower().startswith('m')][:2]) else "")
