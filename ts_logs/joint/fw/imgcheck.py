"""imgcheck.py NEW.hex FLOWN.hex WEIGHTS.c FLOWN_WEIGHTS.c"""
import sys,re,numpy as np
sys.argv0=sys.argv[:]
def load(p):
    m={};b=0
    for l in open(p):
        l=l.strip(); n=int(l[1:3],16);a=int(l[3:7],16);t=int(l[7:9],16);r=bytes.fromhex(l[1:]); assert sum(r)&255==0
        if t==4:b=int.from_bytes(r[4:-1],'big')<<16
        elif t==2:b=int.from_bytes(r[4:-1],'big')<<4
        elif t==0:
            for i,x in enumerate(r[4:-1]): m[b+a+i]=x
    return m
def img(m): return bytes(m.get(k,255) for k in range(0x08000000,max(m)+1))
def arrays(c):
    o={}
    for t,n,v in re.findall(r"const (float|int8_t) (rnn_W\w+)\[\d+\][^=]*= \{(.*?)\};",open(c).read(),re.S):
        o[n]=np.array([float(x.strip().rstrip('f')) for x in v.split(',') if x.strip()],dtype='f4' if t=='float' else 'i1').tobytes()
    return o
new,old=load(sys.argv[1]),load(sys.argv[2]); N,O=img(new),img(old); W,V=arrays(sys.argv[3]),arrays(sys.argv[4])
print("range new",hex(min(new)),hex(max(new)),"flown",hex(min(old)),hex(max(old)),"in protected 08004000-08006000:",sum(0x08004000<=k<0x08006000 for k in new))
for n in W: print(n,len(W[n]),"at",hex(0x08000000+N.find(W[n])) if W[n] in N else "MISSING","| flown weights in flown image",V[n] in O,"same address",N.find(W[n])==O.find(V[n]))
for s in (b"rnn_selftest",b"RNN: engaged",b"waypoint",b"c1b6966",b"0f8569d",b"BETAFPVG473_WING"): print(s.decode(),"new",s in N,"flown",s in O)
# mask weights, then compare everything else
def mask(I,A):
    for n in A:
        i=I.find(A[n]); I=I[:i]+b"\0"*len(A[n])+I[i+len(A[n]):]
    return I
a,b=mask(N,W),mask(O,V); d=[i for i in range(min(len(a),len(b))) if a[i]!=b[i]]
print("outside the weights: differing bytes",len(d),"length",len(a),len(b))
if d:
    runs=[];s=e=d[0]
    for k in d[1:]+[1<<40]:
        if k-e>16: runs.append((s,e)); s=k
        e=k
    print(len(runs),"runs")
    for s,e in runs[:15]: print(hex(0x08000000+s),e-s+1,b[max(0,s-6):e+7][:60],"->",a[max(0,s-6):e+7][:60])
