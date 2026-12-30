"""Alternate probes of a learned plane with exogenous trial energy."""
import numpy as np

def choose(x,basis):
    if basis is None:return x
    length=np.linalg.norm(x,axis=1)*np.where(x[:,0]<0,-1,1)
    return length[:,None]*basis[:,np.arange(len(x))%2].T
