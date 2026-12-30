"""Vectorized evaluation. Each new forecast uses only completed intervals."""
import numpy as np
from ..r438.response import states,rows

def schedule(x,y,w,ends):
    out=np.zeros_like(y)
    for i,(a,b) in enumerate(zip(ends,ends[1:])):
        end=ends[i+2] if i+2<len(ends) else len(y)
        s,_=states(x[a:b],y[a:b])
        out[b:end]=x[b:end,1:]@(rows(s)@w)
    return out

def mix(p,y):
    err=((p-y)**2).reshape(len(p),-1,8,8).mean(2)
    loss=np.ones_like(err[:,0])
    weights=[]
    for e in err.transpose(1,0,2):
        g=np.exp(-12*(loss-loss.min(0)))
        weights.append(g/g.sum(0))
        loss=.9*loss+.1*e
    g=np.stack(weights,axis=1)
    return (p*g.repeat(8,axis=1)).sum(0),g
