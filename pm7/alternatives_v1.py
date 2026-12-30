"""A stored linear response as a function of the command."""
import numpy as np
from .common_v1 import products,augment
from .phase_v1 import fit

def coefficients(u):
    return u.reshape(9,5,-1).reshape(9,-1)

def late(p,q,u,mode):
    x=p.reshape(-1,9,5)
    sensor=x[:,:,-1]
    action=x[:,-1,:]
    if mode=='Alternatives':
        code=sensor@coefficients(u)
        assert np.allclose(np.einsum('na,nak->nk',action,code.reshape(len(p),5,-1)),p@u)
    elif mode=='Compress':
        v=np.linalg.svd(coefficients(u)[:-1],full_matrices=False)[0][:,:4]
        code=sensor[:,:-1]@v
    elif mode=='Random':code=sensor[:,:-1]@u
    else:code=sensor[:,:-1]
    return products(products(augment(code),action),q),code

def regress(x,y,z):
    # Drop columns identically zero during fit. Dual solve for wide designs.
    live=np.any(x!=0,axis=0)
    x=x[:,live];z=z[:,live]
    if x.shape[1]>len(x):
        return (z@x.T)@np.linalg.solve(x@x.T+.001*len(x)*np.eye(len(x)),y)
    return z@fit(x,y)
