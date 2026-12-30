"""Fit fixed, equal-width projections from local experience."""
import numpy as np
from .streaming_v1 import Predictor,training

def directions(g,y,start,cut,width,seed):
    x=g[:cut]
    current=np.linalg.eigh(np.cov(x.T))[1][:,::-1][:,:width]
    model=Predictor(g.shape[1],y.shape[1],width)
    rng=np.random.default_rng(seed)
    for i in range(start,cut-128,4096):
        ids=np.arange(i,min(cut-128,i+4096),8)
        model.add(*training(g,y,ids+rng.integers(0,8,len(ids))))
    mu,mz,sz,_,future,_,basis=model.refresh()
    random=np.linalg.qr(rng.normal(size=current.shape))[0]
    k=width//2
    return [current,future,np.column_stack([future[:,:k],current[:,:k]]),
            np.column_stack([future[:,:k],random[:,:k]]),random,np.eye(g.shape[1])],(mu,mz,sz,basis)
