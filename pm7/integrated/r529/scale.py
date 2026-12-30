import numpy as np
from pm7.integrated.r525.preserve import add
from pm7.integrated.r524.spatial import patches
def pool(x):
    n=x.shape[-1]//2
    return x.reshape(*x.shape[:-2],n,2,n,2).mean((-1,-3))
def local(X,Y,F,B):
    n=Y.shape[0]
    err=(X@B.T-Y.reshape(-1,1))**2
    a=err.reshape(n,n,-1)
    for axis in (0,1):
        s=a.take(np.arange(-4,n+3)%n,axis=axis).cumsum(axis)
        a=s.take(np.arange(7,n+7),axis=axis)-s.take(np.arange(n),axis=axis)
    choices=a.reshape(n*n,-1).round(11).argmin(1)
    return np.clip((F*B[choices]).sum(1).reshape(n,n),0,1),choices
def unit(x,lag,step,k,level):
    r=np.random.default_rng([529,k,level,1])
    n=x.shape[-1];b=n//7
    bank=np.empty((0,9));history=[]
    for i in range(0,len(x),step):
        if i<lag:
            yield x[i],None,None;continue
        a,f=patches(x[[i-lag,i]])
        pairs=np.column_stack([a,x[i].ravel()]).reshape(b,7,b,7,10).transpose(0,2,1,3,4).reshape(-1,49,10)
        g=pairs.transpose(0,2,1)@pairs
        ok=np.flatnonzero(g[:,:9,:9].trace(axis1=1,axis2=2)>0)
        if len(ok):
            h=g[r.choice(ok)]
            w=np.linalg.solve(h[:9,:9]+np.eye(9),h[:9,9])
            history.append(h.flatten());history=history[-128:]
            bank=add(bank,w,np.array(history))
        if len(bank):
            out,c=local(a,x[i],f,bank)
            yield out,c,bank
        else:yield x[i],None,None
def network(y,k):
    fast=list(unit(y,1,1,k,0))
    mp=pool(np.array([a[0] for a in fast])[::2]);mid=list(unit(mp,1,1,k,1))
    up=pool(np.array([a[0] for a in mid])[::2]);hi=list(unit(up,1,1,k,2))
    raw=[y,pool(y),pool(pool(y))]
    direct=[fast]+[list(unit(raw[i],2**(i+1)-1,2**i,k,i)) for i in (1,2)]
    short=[fast]+[list(unit(raw[i],2**i,2**i,k,i)) for i in (1,2)]
    for t in np.arange(0,len(y),24)[:,None].__add__(np.array([4,8,12,16])).ravel():
        f,c,B=fast[t];roll=[f]
        for j in range(6):
            roll.append(np.clip((patches(roll[-1][None])[0]*B[c]).sum(1).reshape(28,28),0,1))
        levels=[]
        for i,(seq,v) in enumerate(zip([fast,mid,hi],[y,mp,up])):
            s=2**i;h=2*s-1;j=t//s
            projected=roll[h-1]
            for _ in range(i):projected=pool(projected)
            arms=[seq[j],direct[i][j],short[i][j]]
            p=np.stack([a[0] for a in arms]+[raw[i][t],projected])
            levels.append((p,raw[i][t+h],v[j],v[j-1],arms))
        yield int(t),levels
