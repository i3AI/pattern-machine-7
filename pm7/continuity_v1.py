"""Causal block refits for a stack of Phase units with optional frame alignment."""
from copy import deepcopy
import numpy as np
from .phase_v1 import Phase

def refresh(previous,x,width,align):
    current=Phase(x,width)
    if align and previous is not None:
        old=previous.read(x[-512:])
        new=current.read(x[-512:])
        u,_,v=np.linalg.svd(new.T@old)
        r=u@v
        assert np.linalg.norm(new@r-old)<=np.linalg.norm(new-old)+1e-9
        current.W=current.W@r
        for name in ('forward','reverse'):
            g=getattr(current,name)
            transform=r.T@g@r
            assert np.allclose(new@g@r,current.read(x[-512:])@transform)
            setattr(current,name,transform)
    return current

class Continuous:
    def __init__(self,mode):
        self.mode=mode
        self.history=np.empty((0,4))
        self.low=self.high=None
    def update(self,past):
        assert 1024<=len(past)<=2048
        self.low=refresh(self.low,past,4,self.mode!='raw')
        if len(self.history)>=1024:
            context=self.low.read(past) if self.mode=='replay' else self.history
            self.high=refresh(self.high,context,2,self.mode!='raw')
    def encode(self,x):
        return self.high.read(self.low.read(x))
    def emit(self,x):
        a=self.low.read(x)
        self.history=np.vstack((self.history,a))[-2048:].copy()
        if self.high is not None:return self.high.read(a)
    def freeze(self):
        return deepcopy(self)
