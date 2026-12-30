"""Two rates of the same online regression, connected by forecasts on a basis."""
import numpy as np
from .horizons_v1 import Ridge,features

class Panel:
    def __init__(self,n):
        self.n=n
        self.fast=Ridge(n*16,4,4)
        self.slow=[Ridge(n,17,16) for _ in range(6)]

    def step(self,name,x,y,true,boundary):
        # A sparse update of only the observed local predictors.
        i=16*np.arange(self.n)+name
        unit=Ridge(self.n,4,4)
        unit.inv=self.fast.inv[i]
        unit.weights=self.fast.weights[i]
        for a,b in zip(x.transpose(1,0,2),y.transpose(1,0,2)):
            unit.last=a
            unit.advance(a,b)
        self.fast.inv[i]=unit.inv
        self.fast.weights[i]=unit.weights
        panel=unit.weights.clip(-1,1).reshape(self.n,16)
        observation=(x.transpose(0,2,1)@y*4/3).reshape(self.n,16)
        real=true.reshape(self.n,16)
        if boundary:self.slow[-1]=Ridge(self.n,17,16)
        inputs=[panel,panel,np.eye(16)[name],observation,real,panel]
        targets=[panel,observation,observation,observation,real,panel]
        maps=[m.advance(features(a),b) for m,a,b in zip(self.slow,inputs,targets)]
        return np.stack(maps+[panel],1).reshape(self.n,7,4,4)
