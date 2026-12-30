"""Reduced-rank predictors of future observations and update signals."""
import numpy as np
from .channel_v1 import means,scale,fit

def objectives(g,y,idx):
    result=[]
    for length,shift in [(8,8),(64,128)]:
        pieces=[]
        for v in [y,g]:
            values=means(v,length,idx+shift)
            norm,mu,sd=scale(values,len(idx))
            pieces.append((norm[:,1:]/np.sqrt(v.shape[1]),mu,sd*np.sqrt(v.shape[1])))
        result.append(pieces)
    return result

def select(g,y,idx,seed):
    x,m,s=scale(means(g,8,idx),len(idx));x=x[:,1:]
    groups=objectives(g,y,idx)
    a,b=[np.column_stack([p[0] for p in group]) for group in groups]
    both=np.column_stack([a,b])
    def reduce(z,k):
        w=fit(x,z)
        predicted=w.T@(x.T@x)@w
        v=np.linalg.eigh(predicted)[1][:,::-1][:,:k]
        return w@v,v
    u,v=reduce(a,4);h,j=reduce(both,4);p,q=reduce(b,2)
    r,t=reduce(np.random.default_rng(seed).permutation(both),4)
    maps=[u,h,np.column_stack([u[:,:2],p]),r]
    bases=[np.vstack([v,np.zeros_like(v)]),j,np.block([[v[:,:2],np.zeros_like(q)],[np.zeros_like(q),q]]),t]
    return [w/s[:,None] for w in maps],m,groups,bases
