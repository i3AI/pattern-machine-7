"""Factor the response surface measured only by the remote receiver."""
import numpy as np
from .phase_v1 import fit

def augment(x):return np.column_stack([x,np.ones(len(x))])

def products(a,b):return (a[:,:,None]*b[:,None,:]).reshape(len(a),-1)

def remote(source,room,y):
    w=fit(products(source,room),y)
    matrix=w.reshape(source.shape[1],room.shape[1])
    u,s,v=np.linalg.svd(matrix,full_matrices=False)
    assert np.allclose((u*s)@v,matrix)
    return u[:,:2],w
