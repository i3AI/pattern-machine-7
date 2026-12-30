"""Chunked update of predictive_v1 moments with optional learning context."""
import numpy as np
from .predictive_v1 import State

def moments(x,a,g,context=None,h=16):
    s=State(x.shape[1],g.shape[1],h)
    past=x[:-h]
    s.C+=past.T@past
    target=[]
    for i in range(1,h+1):
        ix=slice(i,len(past)+i)
        contrast=a[:-h,None]*g[ix]
        v=[x[ix],contrast]
        if context is not None:
            v.append((contrast[:,:,None]*context[:-h,None,:]).reshape(len(past),-1))
        target.append(np.column_stack(v))
    s.B=past.T@np.column_stack(target)
    return s

def predictive(s,r):
    e,q=np.linalg.eigh(s.C)
    w=(q/np.sqrt(e))@q.T
    # Left singular directions via the smaller symmetric product.
    b=w@s.B
    _,v=np.linalg.eigh(b@b.T)
    return w@v[:,-1:-r-1:-1]

def update(x,a,g,context):
    s=moments(x,a,g,context)
    frame=predictive(s,4)
    return frame/np.sqrt(((x@frame)**2).mean(0))
