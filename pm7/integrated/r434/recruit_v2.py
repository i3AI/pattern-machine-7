"""Delayed rule recruitment with an independent two-block validation window."""
from collections import deque
import numpy as np
from .context_v1 import Rule

def fit(blocks,m):
    rule=Rule(9,m)
    for x,y,*_ in blocks:rule.add(x.T@x,x.T@y,len(x))
    return rule

class Bank:
    def __init__(self,capacity,m):
        self.m=m
        self.models=[Rule(9,m)];self.capacity=capacity
        self.loss=np.zeros(1);self.history=deque(maxlen=4);self.age=0
    def predict(self,x):
        weights=np.exp(-128*(self.loss-self.loss.min()))
        self.alpha=weights/weights.sum()
        self.pred=np.stack([x@m.w for m in self.models])
        self.fast=x@fit(list(self.history)[-2:],self.m).w
        return np.einsum('i,ijk->jk',self.alpha,self.pred),self.pred[self.loss.argmin()],self.fast
    def learn(self,x,y):
        power=(y*y).mean()+1e-9
        self.loss=((self.pred-y)**2).mean((1,2))/power
        self.history.append((x,y,self.loss.min(),power));self.age+=1
        check=np.zeros(2);admit=False
        if self.age>=4 and len(self.models)<self.capacity:
            blocks=list(self.history)
            proposal=fit(blocks[:2],self.m)
            losses=np.array([((a@proposal.w-b)**2).mean()/p for a,b,_,p in blocks[2:]])
            check=np.array([v[2] for v in blocks[2:]])-losses
            if min(check)>=.01:
                self.models.append(fit(blocks,self.m));self.age=0;admit=True
                self.loss=np.r_[self.loss,losses[-1]]
        live=((self.fast-y)**2).mean()/power
        win=-1
        if not admit and self.loss.min()-live<.01:
            win=int(self.loss.argmin());self.models[win].add(x.T@x,x.T@y,len(x))
        return np.r_[len(self.models),win,admit,check,live,self.loss.min()]
