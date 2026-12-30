"""Continuity from the previous tick's predictions."""
import numpy as np
from .conditional_v1 import Reader

def align(x,target):
    u,_,v=np.linalg.svd(x.T@target)
    return u@v

class Anticipate:
    def __init__(self,x,n,mode):
        self.n=n
        self.mode=mode
        self.reader=Reader()
        self.reader.update(x[:-1,:n].reshape(-1,8),x[1:,:n].reshape(-1,8))
        self.previous=x[-1]
    def predict(self,transition=None):
        if self.mode=='TrueMotion':return self.previous@transition
        return self.reader.predict(self.previous)
    def observe(self,x,pred,known=None):
        n=self.n
        if self.mode=='Fixed':state=x
        elif self.mode=='Known':state=x@known
        else:
            target=self.previous if self.mode=='Adjacent' else pred
            state=x@align(x[:n],target[:n])
        if self.mode not in ('Locked','TrueMotion'):
            self.reader.update(self.previous[:n],state[:n])
        self.previous=state
        return state
