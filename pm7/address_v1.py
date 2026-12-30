"""One frozen scalar projection per receiving unit."""
import numpy as np
from .phase_v1 import fit

def private(g,end):
    mu=g[:end].mean(0)
    x=g[:end]-mu
    c=x[:-1].T@x[1:]
    basis=np.linalg.eigh(c+c.T)[1][:,-2:][:,::-1]
    return mu,basis

class Links:
    def __init__(self):
        self.routes={}
    def register(self,name,x,error_signal):
        w=fit(x,error_signal)
        self.routes[name]=w/max(np.linalg.norm(w),1e-12)
    def send(self,name,x):
        return (x@self.routes[name])[:,None]
