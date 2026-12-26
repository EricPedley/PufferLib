import sys
def load(p):
    m={};b=0
    for l in open(p):
        l=l.strip(); n=int(l[1:3],16);a=int(l[3:7],16);t=int(l[7:9],16);d=bytes.fromhex(l[9:9+2*n])
        if t==4:b=int.from_bytes(d,'big')<<16
        elif t==2:b=int.from_bytes(d,'big')<<4
        elif t==0:
            for i,x in enumerate(d): m[b+a+i]=x
    return m
a,b=load(sys.argv[1]),load(sys.argv[2])
print(len(a),len(b),"only a",len(a.keys()-b.keys()),"only b",len(b.keys()-a.keys()))
d=sorted(k for k in a.keys()&b.keys() if a[k]!=b[k]); print("differing bytes",len(d))
if d:
    s=e=d[0]
    r=[]
    for k in d[1:]+[1<<40]:
        if k-e>16: r.append((s,e)); s=k
        e=k
    print(len(r),"runs")
    for s,e in r[:12]:
        f=lambda m:bytes(m.get(k,0) for k in range(s-8,e+9)); print(hex(s),e-s+1,f(a)[:60],f(b)[:60])
