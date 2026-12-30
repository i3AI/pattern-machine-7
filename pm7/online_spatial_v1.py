"""Persistent competitive local predictors with per-site transition buffers."""
import numpy as np
from .spatial_v1 import Bank,ridge,neighbors,history

class OnlineSpatial:
    def __init__(self):
        self.bank=Bank('grow',3)
        self.bank.cross=np.zeros((8,3,1))
        self.skipped=0
        self.total=0

    def update(self,x,y):
        bank=self.bank
        for h,v in zip(x.transpose(1,0,2),y.T):
            self.total+=1
            if bank.size:
                losses=((h@bank.maps()[:,:,0].T-v[:,None])**2).mean(0)
                if losses.min()<=.02:
                    bank.learn(h,v[:,None])
                    continue
            if bank.size==bank.capacity or np.mean((h@ridge(h,v[:,None])[:,0]-v)**2)>.02:
                self.skipped+=1
                continue
            bank.learn(h,v[:,None])

    def predict(self,x,h,v):
        if not self.bank.size:return x[:,:,1]
        w=self.bank.maps()[:,:,0]
        cost=((h@w.T-v)**2).sum(2)
        return (x*w[cost.argmin(2)]).sum(-1)
