import numpy as np
from itertools import combinations
from pm7.integrated.r589.stack import fit,unit,emit
pairs=list(combinations(range(4),2))
def subset(idx,d,t,y):
    a=idx[idx+d<=t]
    return a[np.isfinite(y[a+d,0])]
def screen(x,P):
    s=np.einsum('bid,idj->bij',x,P)
    for i,j in pairs:
        yield np.c_[np.ones(len(x)),x[:,i],x[:,j],(s[:,i,:,None]*s[:,j,None,:]).reshape(len(x),64)]
def select(features,idx,t,Y):
    costs=[]
    for f in features:
        for lag in [1,6]:
            a,b=[subset(u,lag,t,Y[:,0]) for u in (idx[:-512],idx[-512:])]
            p=f[b]@fit(f[a],Y[a+lag].reshape(-1,24))
            costs.append(np.mean((p.reshape(-1,2,12)-Y[b+lag])**2,(0,2)))
    return np.array(costs).argmin(0),costs
def local(x,Y,R,idx,t,opts):
    result=[]
    for j,o in enumerate(opts):
        d=(1,6)[o%2];a=subset(idx,d,t,Y[:,j]);i,p=pairs[o//2]
        m=unit(x[a][:,[i,p]],Y[a+d,j],R[j])
        result.append(emit(x[t:t+512][:,[i,p]],m)[0])
    return np.stack(result,1)
def far(F,H,y,R,idx,t,m,lag,valid=False):
    a=subset(idx[:-512] if valid else idx,lag,t,y)
    b=subset(idx[-512:],lag,t,y) if valid else np.arange(t,t+512)
    if m:
        model=unit(H[a],y[a+lag],R)
        out=emit(H[b],model)[0]
    else:out=F[b]@fit(F[a],y[a+lag])
    if valid:return np.mean((out-y[b+lag])**2)
    stale=emit(H[b-1],model)[0] if m else out
    return out,stale
def wire(x,Y,y,R,P,dom,known):
    features=list(screen(x,P))
    F=np.c_[np.ones(len(x)),x.reshape(len(x),-1)]
    A=np.abs(x).reshape(-1,512,48).mean(1)
    H=np.zeros_like(Y);fixed=H.copy();spec=H.copy()
    for t in range(0,len(x),512):
        current=t//512
        ids=np.argsort(np.linalg.norm(A[:current]-np.abs(x[t]).ravel(),axis=1))[:24]
        a=(np.sort(ids)[:,None]*512+np.arange(512)).ravel()
        same=np.flatnonzero(dom[:t]==dom[t])[-12288:]
        b=slice(t,t+512)
        if current<2:
            yield t,np.zeros((512,8,2)),None
            continue
        o,near=select(features,a,t,Y)
        H[b]=local(x,Y,R,a,t,o)
        fixed[b]=local(x,Y,R,a,t,[1,11])
        if len(same)>=1024:
            spec[b]=local(x,Y,R,same,t,[2*i+int(dom[t]) for i in known])
        costs=[far(F,H,y,R[2],a,t,i,d,True) for i in [0,1] for d in [2,18]]
        best=np.argmin(costs);q=np.argmin(costs[:2]);p=np.argmin(costs[2:])
        direct=far(F,H,y,R[2],a,t,0,[2,18][q])[0]
        rec,late=far(F,H,y,R[2],a,t,1,[2,18][p])
        cum=np.argmin([far(F,H,y,R[2],np.arange(t),t,0,d,True) for d in [2,18]])
        cumulative=far(F,H,y,R[2],np.arange(t),t,0,[2,18][cum])[0]
        tree=far(F,fixed,y,R[2],a,t,1,18)[0]
        sp=far(F,spec,y,R[2],same,t,dom[t],18 if dom[t] else 2)[0] if len(same)>=1024 else np.zeros_like(rec)
        z=rec if best>=2 else direct
        out=np.stack([z,direct,rec,cumulative,tree,sp,late if best>=2 else direct,np.zeros_like(z)],1)
        yield t,out,dict(options=o,correct=[2*i+int(dom[t]) for i in known],near=near,costs=costs,best=best,blocks=np.sort(ids),share=np.mean(dom[a]==dom[t]),messages=H[b],special=spec[b],fixed=fixed[b],previous=H[t-1])
