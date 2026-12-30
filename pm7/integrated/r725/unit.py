import numpy as np
from pm7.integrated.r721.unit import Ridge
class Agent:
    def __init__(self,j):
        self.j=j
        self.fast=Ridge(12,1);self.coarse=Ridge(12,6);self.fine=Ridge(12,6)
    def issue(self,x):
        self.c=self.coarse.fit();self.f=self.fine.fit()
        return x@np.column_stack([self.fast.fit(),self.c if self.j==1 else self.f])
    def learn(self,x,y,r=None,truth=None):
        for a,b in zip(x,y):self.fast.add(a[None],b.reshape(1,1))
        if r is None or self.j==5:return None
        if self.j in [0,1]:
            s=np.sqrt(len(x))
            self.coarse.add(x.sum(0,keepdims=True)/s,r.sum(0,keepdims=True)/s)
            if self.j==1:return None
        if self.j in [0,2]:
            z=x@(self.c if self.j==0 else self.f)
            ids=((z[:,None]-r[None])**2).sum(2).argmin(1)
        elif self.j==3:ids=np.arange(len(x))
        else:ids=truth
        self.fine.add(x,r[ids])
        return ids
