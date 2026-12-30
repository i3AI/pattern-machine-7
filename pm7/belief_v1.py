"""Predict measurements under alternative states before reconciling them."""
import numpy as np
from .infer_v2 import Evidence

def prototypes(rows,basis):
    e=Evidence();e.observe(rows[:,:-1],rows[:,-1])
    v=e.infer(basis)[0]
    c=v[np.linspace(0,len(v)-1,8,dtype=int)].copy()
    for _ in range(8):
        j=((v[:,None]-c)**2).sum(2).argmin(1)
        for k in range(len(c)):
            if np.any(j==k):c[k]=v[j==k].mean(0)
    return c

def reconcile(x,residual,c):
    forecasts=x@c.T
    l=-.5*((forecasts-residual[:,None])/.35)**2
    likelihood=np.exp(l-l.max(1,keepdims=True))
    fresh=likelihood/likelihood.sum(1,keepdims=True)
    # Row vectors multiply transition and observation matrices in temporal order.
    n=len(c)
    step=(.95*np.eye(n)+.05/n)[None,:,:]*likelihood[:,None,:]
    stride=1
    while stride<len(x):
        prod=step[:-stride]@step[stride:]
        step[stride:]=prod/prod.sum((1,2),keepdims=True)
        stride*=2
    p=step.sum(1)
    p/=p.sum(1,keepdims=True)
    prior=np.vstack([np.ones(n)/n,.95*p[:-1]+.05/n])
    return p@c,fresh@c,forecasts,p,fresh,prior
