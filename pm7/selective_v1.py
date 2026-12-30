"""Calibrate remote evidence on delayed reference messages before task practice."""
import numpy as np
from .phase_v1 import fit

class Selective:
    def __init__(self,past,remote,delay=8):
        self.delay=delay
        first=past[:-1:delay,None,:]
        clean=past[1:]
        self.decay=np.clip((first*clean.reshape(len(first),delay,-1)).sum((0,2))/(first**2).sum(),0,1)
        local=self.local(past)
        d=remote-local
        self.scalar=np.clip((d*(clean-local)).sum()/max((d*d).sum(),1e-10),0,1)
        self.matrix=fit(d,clean-local)
        self.joint=fit(np.column_stack([local,remote]),clean)
    def local(self,past):
        return (past[:-1:self.delay,None,:]*self.decay[None,:,None]).reshape(-1,past.shape[-1])
    def predict(self,past,remote):
        local=self.local(past)
        d=remote-local
        return np.stack([local+d@self.matrix,local+self.scalar*d,local,remote,
                         np.column_stack([local,remote])@self.joint],axis=1)
