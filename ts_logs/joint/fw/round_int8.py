"""round_int8.py IN.bin OUT.bin: the checkpoint with its weights rounded as the firmware's int8 rows (127 steps to each row's peak), as floats"""
import sys, numpy as np
w=np.fromfile(sys.argv[1],"f4"); nin={63076:76,62596:71}[len(w)]; off=0
for i,s in enumerate([(96,nin),(5,96),(4,),(288,96),(288,96)]):
    off=(off+3)//4*4; n=int(np.prod(s)); a=w[off:off+n].reshape(s)
    if i!=2:
        m=a[:,:71] if i==0 else a; q=np.abs(m).max(1,keepdims=True)/127; m[:]=np.rint(m/q)*q
    off+=n
w.tofile(sys.argv[2])
