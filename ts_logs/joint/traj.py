import sys, numpy as np
P=np.fromfile('/home/forge/code/PufferLib5-scratch/ts_cloud/joint/course_lap.f64').reshape(-1,3); P=P-[P[0,0],P[0,1],P[0,2]]
for n in sys.argv[1:]:
    t=np.loadtxt(n); R=[]; tl=[]; sp=[]; osc=[]; roll=[]; crash=[]
    for ep in np.unique(t[:,0]):
        a=t[t[:,0]==ep]; race=a[a[:,20]==0]; hold=a[a[:,20]==1]
        for g in range(1,len(P)):
            k=np.where(race[:,19]==g)[0]
            if len(k)<2 or k[-1]+1>=len(a): continue
            q=a[k[-1],2:5]; d=q-P[g]; w=P[min(g+1,len(P)-1)]-P[g-1]; w=w/(np.linalg.norm(w)+1e-9); d=d-d@w*w; side=np.cross(w,[0,1,0])
            R.append([g,np.linalg.norm(d),d[1],d@side])
        sp.append(np.linalg.norm(race[:,5:8],axis=1).mean()); 
        if a[-1,1]<25.9: crash.append((round(a[-1,1],1),int(a[-1,19]),'holding' if a[-1,20] else 'racing',round(float(a[-1,3]),1),round(float(np.linalg.norm(a[-1,5:8])),1)))
        h=race; 
        if len(h)>100:
            osc.append([np.abs(np.diff(h[:,15])).mean(),np.abs(np.diff(h[:,17])).mean(),h[:,17:19].mean(),(h[:,17:19]>.97).mean()])
    R=np.array(R); print(n.split('/')[-2:],'speed %.1f'%np.mean(sp),'| elevon step %.1f deg, pwm step %.3f, mean pwm %.2f, at full %.0f%%'%(*np.mean(osc,0)[:3],100*np.mean(osc,0)[3]),'| crashes (t, gate, phase, height, speed)',crash)
    print('   gate  '+' '.join(f'{g:5d}' for g in range(1,len(P))))
    for j,nm in ((1,'miss'),(2,'vert'),(3,'side')): print(f'   {nm:5s} '+' '.join(f'{np.median(R[R[:,0]==g,j]):5.1f}' if (R[:,0]==g).any() else '    -' for g in range(1,len(P))))
print('   gap   '+' '.join(f'{np.linalg.norm(P[g]-P[g-1]):5.1f}' for g in range(1,len(P))))
