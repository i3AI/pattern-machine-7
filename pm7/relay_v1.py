"""A pair of action response readers sharing a sensory projection."""
import numpy as np
from .response_v1 import Response,basis,bind,fit

class Unit:
    def __init__(self,x,action,target,projection=None):
        rows=[Response(x.shape[1]) for _ in range(2)]
        for i,r in enumerate(rows):r.add(x,action,target[:,i])
        self.U=basis(rows) if projection is None else projection
        self.W=np.stack([r.solve(self.U) for r in rows],1)
    def __call__(self,x,action):
        return bind(x@self.U,action)@self.W

def tensor(x,z,f,local):
    return np.column_stack([bind(bind(x,z)[:,:-1],f),bind(z,local).reshape(len(x),9,3)[:,:,:2].reshape(len(x),18)])
