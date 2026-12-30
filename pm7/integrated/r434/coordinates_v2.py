"""Whiten overlapping measurements and match changing axes by direction."""
import numpy as np
from .coordinates_v1 import discover

def match(v,old):
    def unit(a):return a/np.linalg.norm(a,axis=0)
    dot=unit(v).T@unit(old)
    out=np.empty_like(old)
    for _ in range(len(dot)):
        i,j=np.unravel_index(abs(dot).argmax(),dot.shape)
        out[:,j]=v[:,i]*(1 if dot[i,j]>=0 else -1)
        dot[i,:]=0;dot[:,j]=0
    return out

def update(x,y,old):
    flat=y.reshape(-1,8)
    w,u=np.linalg.eigh(flat.T@flat/len(flat))
    a=(u/np.sqrt(w+.001))@u.T
    inp=x.copy();inp[:,:,1:]=x[:,:,1:]@a
    v,s,weights=discover(inp,y@a)
    return [match(a@v,old[0]),match(a@s,old[1])],dict(x=inp[-1,0],pred=inp[-1,0]@weights[-1],actual=y[-1,0]@a,w=weights[-1])
