"""Same average response and persistent update at either scale."""
import numpy as np
from .phase_v1 import fit
from .residual_v1 import directions,message,updates

class Layer:
    def __init__(self,practice,discovery,rng):
        self.w=fit(*practice)
        x,y=discovery
        self.params=directions(x,y-x@self.w,rng)
    def __call__(self,x,y):
        return message(x,y-x@self.w,self.params)[:,0]
    def raw(self,x,y):
        return updates(x,y-x@self.w)-self.params[0]

def transitions(z):
    return np.column_stack([z[:-1],np.ones(len(z)-1)]),z[1:,None]
