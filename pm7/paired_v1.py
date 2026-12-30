"""Two continuously learning sensory banks and a one-way forecast."""
import numpy as np
from .hierarchy_v1 import Unit

class Bank:
    def __init__(self,d,m):
        self.low=[Unit(d,m,1) for _ in range(8)]
        self.top=Unit(4,4,2)
        self.tail=np.zeros((7,2))

    def step(self,x,y):
        r=[u.observe(a,b) for u,a,b in zip(self.low,x,y)]
        z=np.column_stack([v[0].reshape(64,-1).mean(1) for v in r])
        m,_,_,p=self.top.observe(z[:,:4],z[:,4:])
        h=np.vstack([self.tail,m])
        self.tail=h[-7:].copy()
        return np.lib.stride_tricks.sliding_window_view(h,8,axis=0).mean(2),z,p,np.stack([v[3].reshape(64,-1,y.shape[-1]) for v in r],1)

class Bridge:
    def __init__(self):
        self.unit=Unit(2,2,1)
    def learn(self,x,y):
        self.unit.observe(x,y)
    def predict(self,x):
        return x@self.unit.w
