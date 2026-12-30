"""Reconstruction from experiment 405 protocol. Unique name to avoid context_v1 collisions."""
import numpy as np
from .hierarchy_v1 import Unit

def design(last,motion,context):
    local=np.tile(last,(len(motion),1))
    elapsed=np.arange(1,len(local)+1)[:,None]/len(local)
    x=np.column_stack([local,local*elapsed])
    if context is None:return x
    return np.column_stack([x,motion,(motion[:,:,None]*context).reshape(len(local),-1)])

class Context:
    def __init__(self,x,y):
        self.scale=np.maximum(1e-6,np.sqrt((x*x).mean(0)))
        self.map=Unit(x.shape[1],y.shape[1],1)
        self.update(x,y)
    def predict(self,x):
        return (x/self.scale)@self.map.w
    def update(self,x,y):
        self.map.observe(x/self.scale,y)
