import numpy as np, sys
for f in sys.argv[1:]:
    t=np.loadtxt(f)
    for ep in np.unique(t[:,0]):
        a=t[t[:,0]==ep]
        if a[-1,1]>25.9: continue
        b=a[-76::15]; w,x,y,z=b[:,8:12].T; up=2*(x*y+w*z)
        print(f"t {a[-1,1]:4.1f} gate {int(a[-1,19]):2d} {'hold' if a[-1,20] else 'race'} | height",b[:,3].round(1),'| speed',np.linalg.norm(b[:,5:8],axis=1).round(0),'| climb',b[:,6].round(0),'| nose up',up.round(1),'| pwm',b[:,17:19].mean(1).round(2))
