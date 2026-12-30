import numpy as np
from pm7.integrated.r538.bridge import bridge
from pm7.integrated.r529.scale import unit,local,patches
def collect(y,b,a):
    maps=[]
    for p,q,h in [(0,96,1),(0,96,3),(96,192,1),(96,192,3),(192,240,1)]:
        total=np.zeros((8,28,28));n=np.zeros(8)
        for j in range(p,q):
            total[b[j]]+=a[j]*(y[4*j+h]-y[4*j])
            n[b[j]]+=1
        maps.append((total/np.maximum(1,n[:,None,None])).reshape(8,-1))
    return np.stack(maps)
def relay(m):
    A,B,C,D,X=m
    mid=bridge(A,B,X)
    U,V=np.vstack([A,C]),np.vstack([B,D])
    shared=bridge(U,V,X)
    return np.stack([bridge(C,D,mid),bridge(C,D,X),bridge(U,V,shared),bridge(np.roll(C,1,axis=0),D,mid)]),np.stack([mid,shared])
def sensory(y,k,b,a,m):
    for _,_,bank in unit(y[:960],1,1,k,0):pass
    for t in range(963,1152,4):
        if t%24==23:continue
        current=np.clip(y[t]-a[t//4]*m[:,b[t//4]].reshape(-1,28,28),0,1)
        x,*features=patches(np.concatenate([y[t-1:t],current]))
        yield t,current,np.stack([local(x,v,f,bank)[0] for v,f in zip(current,features)])
