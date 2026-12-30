"""Role-free local pair statistics. Indices refer only to observed order."""
import numpy as np
from .address_v1 import private
from .channel_v1 import means

def edges(z,rng):
    a,b=np.triu_indices(z.shape[1],1)
    p=z[:,a]*z[:,b]
    early=p[:2048]-p[:2048].mean(0)
    scores=(early[1:]*early[:-1]).mean(0)
    return p,np.column_stack([a,b]),scores,[np.argsort(-scores)[:12],rng.permutation(len(a))[:12],np.arange(len(a))]

def project(p,ids):
    g=p[:,ids]
    mu,basis=private(g[2048:],2048)
    h=np.zeros((len(g),2))
    h[7:]=(means(g,8,np.arange(7,len(g)))-mu)@basis
    return h,mu,basis

