"""Reapply local regression to a spatial field of predictive messages."""
import numpy as np
from .spatial_v1 import neighbors,history,ridge

def surround(x):
    return np.concatenate([np.roll(x,-i,axis=1) for i in range(-2,3)],axis=2)

def regress(h,y,stop):
    return ridge(h[1:stop].reshape(-1,h.shape[-1]),y[1:stop].reshape(-1,y.shape[-1]))

def forecast(z,bank,stop=2048):
    # t indexes the transition from z[t] to z[t+1].
    x=neighbors(z[:-1]);y=z[1:]
    p=x@bank.T
    err=(p-y[:,:,None])**2
    a=np.exp(-(err-err.min(2,keepdims=True))/.02)
    a/=a.sum(2,keepdims=True)
    b=a@bank
    assert np.allclose((b*x).sum(-1),(a*p).sum(-1))
    def upper(msg):
        h=surround(msg[:-1])
        fit=ridge(h[:stop-1].reshape(-1,h.shape[-1]),msg[1:stop].reshape(-1,msg.shape[-1]))
        return h[stop-1:]@fit
    behavior=upper(b)
    slot=upper(a)@bank
    prev=b[stop-1:-1]
    smooth=surround(prev).reshape(*prev.shape[:2],5,3).mean(2)
    def readout(m):return (m*x[stop:]).sum(2)
    shared=np.take_along_axis(p[stop:],history(err)[stop:].sum(2).argmin(2)[:,:,None],axis=2)[:,:,0]
    h=surround(np.stack([z[:-1],np.roll(z[:-1],1,axis=0)],axis=2))
    direct=(h[stop:]@regress(h,y[:,:,None],stop))[:,:,0]
    offset=min(range(-2,3),key=lambda i:np.mean((np.roll(b[:stop-1],-i,axis=1)-b[1:stop])**2))
    return np.stack([readout(behavior),readout(slot),readout(prev),readout(smooth),
                     shared,direct,readout(np.roll(prev,-offset,axis=1))],axis=1),offset,prev,behavior
