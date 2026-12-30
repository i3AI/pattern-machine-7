"""Route from a sensor prefix and refit in a bounded memory."""
import numpy as np
from .phase_v1 import Phase,fit
origins=np.arange(64,234)
delays=np.array([1,16])
assert origins[-1]+delays[-1]+6==255
def bias(x):
    return np.column_stack([x,np.ones(len(x))])

class Store:
    def __init__(self,capacity=16):
        self.capacity=capacity
        self.blocks=[]
    def add(self,x,y):
        self.blocks=(self.blocks+[(x.copy(),y.copy())])[-self.capacity:]
    def mismatch(self,prefix):
        x=np.stack([a for a,_ in self.blocks])
        w=fit(bias(x[:,:-1].reshape(-1,8)),x[:,1:].reshape(-1,8))
        return np.mean((bias(prefix[:-1])@w-prefix[1:])**2,axis=1)
    def forecasts(self,x,both=False):
        if not self.blocks:
            return np.zeros((len(origins),3 if both else 1,2,2)),np.zeros((len(origins),2))
        past=np.vstack([a for a,_ in self.blocks])
        t=np.concatenate([origins+i*256 for i in range(len(self.blocks))])
        target=np.vstack([b for _,b in self.blocks])[t[:,None]+delays].reshape(len(t),4)
        low=Phase(past,4)
        high=Phase(low.read(past),2)
        def features(a,i):
            raw=a[i[:,None]+np.arange(-7,1)].reshape(len(i),64)
            h=high.read(low.read(a[i]))
            return [np.column_stack([raw,h]),raw,h]
        train=features(past,t)
        test=features(x,origins)
        p=[bias(a)@fit(bias(b),target) for a,b in zip(test,train[:3 if both else 1])]
        return np.stack(p,1).reshape(len(origins),len(p),2,2),test[2]

def route(stores,prefix):
    assert prefix.shape==(64,8)
    if not stores[0].blocks:return 0
    err=stores[0].mismatch(prefix)
    if stores[1].blocks:return int(stores[1].mismatch(prefix).mean()<err.mean())
    fresh=fit(bias(prefix[:31]),prefix[1:32])
    base=np.mean((bias(prefix[32:-1])@fresh-prefix[33:])**2)
    return int(err[32:].mean()>2*base)
