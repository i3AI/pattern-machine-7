"""Persistent wrapper for Factors, with optional raw, completed-example rehearsal."""
import numpy as np
from .factors_v1 import Factors

class Lifetime:
    def __init__(self,initial,mode='live',seed=0):
        self.net=Factors(initial,'adaptive')
        self.gram=np.tile(np.eye(8),(2,1,1))
        self.t=0
        self.mode=mode
        self.rng=np.random.default_rng([seed,331])
        self.pool=[]
        self.count=0

    def step(self,x,a,g):
        if self.t:
            e,v=np.linalg.eigh(self.gram/self.t)
            white=(v/np.sqrt(e[:,None,:]))@v.transpose(0,2,1)
        else:white=self.gram.copy()
        if self.t>=128:
            ix=np.arange(64)
            assert x.shape[1]==144 and len(g)==80
            y=(a[ix,None,None]*g[ix[:,None]+np.arange(1,17)]).reshape(64,32)
            batch=(x[:,ix]@white,x[:,ix+1],y)
            if self.count>=64:
                if self.mode=='twice':self.net.step(*batch)
                if self.mode=='replay':
                    older=[self.pool[j] for j in self.rng.choice(len(self.pool),64,replace=False)]
                    old,future,targets=zip(*older)
                    self.net.step(np.stack(old,1)@white,np.stack(future,1),np.stack(targets))
            self.net.step(*batch)
            if self.mode=='replay':
                for i in ix:
                    j=self.count if self.count<1024 else self.rng.integers(self.count+1)
                    if j<1024:
                        entry=(x[:,i].copy(),x[:,i+1].copy(),y[i].copy())
                        if j==self.count:self.pool.append(entry)
                        else:self.pool[j]=entry
                    self.count+=1
                assert len(self.pool)==min(self.count,1024)
            else:self.count+=64
        current=x[:,-64:]
        z,s,p=self.net.read(current@white)
        self.gram+=current.transpose(0,2,1)@current
        self.t+=64
        return z,s,p.reshape(64,16,2).sum(1)
