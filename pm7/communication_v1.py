"""Select an outgoing projection from a later receiver update."""
import numpy as np
from .phase_v1 import fit
from .residual_v1 import updates

def direction(g,y):
    w=fit(g,y)
    return w/max(np.linalg.norm(w),1e-12)

def learn(g,remote,rng):
    mean=g.mean(0)
    z=g-mean
    m=z[:-1].T@z[1:]
    basis=np.linalg.eigh(m+m.T)[1][:,-2:][:,::-1]
    a=z[:-1];b=remote[1:]
    return mean,basis,direction(a,b),direction(a,rng.permutation(b)),basis@direction(a@basis,b)
