"""Causal fusion of forecasts arriving at different delays."""
from collections import deque
import numpy as np
from .horizons_v1 import Ridge,features

class Delay:
    def __init__(self,n,d,h):
        self.model=Ridge(n,d,8)
        self.queue=deque(maxlen=h)
        self.h=h
        self.errors=np.ones((n,8))

    def arrive(self,x,seen):
        if len(self.queue)<self.h:return np.zeros_like(x)
        a,p=self.queue.popleft()
        self.errors+=.02*seen*((x-p)**2-self.errors)
        self.model.last=a*seen
        self.model.advance(a,x)
        return p

    def issue(self,a):
        p=self.model.read(a)
        self.queue.append((a,p))
        return p

class Delays:
    def __init__(self,n,pooled=False):
        self.lags=[1,8] if pooled else [1,4,8]
        self.units=[Delay(n,33 if pooled else 17,h) for h in self.lags]
        self.past=deque([np.zeros((n,8)) for _ in range(8)],maxlen=8)
        self.pooled=pooled
        self.age=np.full(n,8,int)

    def step(self,x,seen,boundary=None):
        p=np.stack([u.arrive(x,seen) for u in self.units],1)
        if self.pooled:
            z=np.where(seen,x,p[:,0])
        else:
            n=len(x)//4
            self.age+=1
            self.age[boundary]=0
            allowed=self.age[:,None,None]>=np.array(self.lags)[None,:,None]
            weights=allowed/(.0001+np.stack([u.errors for u in self.units],1))
            weights[n:2*n]=np.array([1,0,0])[None,:,None]
            weights[2*n:3*n]=1
            weights/=weights.sum(1,keepdims=True).clip(1e-12)
            z=np.where(seen,x,(p*weights).sum(1))
        out=[]
        for u in self.units:
            if self.pooled:
                a=features(z,self.past[-1],self.past[-4],self.past[-8])
            else:
                a=features(z,self.past[-u.h]*(self.age[:,None]>=u.h))
            out.append(u.issue(a))
        self.past.append(z)
        return np.stack((out[0],out[-1]),1),z
