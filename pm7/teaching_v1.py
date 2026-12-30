"""Two signed feedback coordinates from a bilinear receiver."""
import numpy as np
from .conditional_v1 import bind
from .phase_v1 import fit,expand

def bias(x):
    return np.column_stack([x,np.ones(len(x))])

class Teaching:
    def __init__(self,seed,mode):
        self.rng=np.random.default_rng([seed,351,1])
        self.mode=mode
        self.encoder=self.rng.normal(0,.1,(8,2))
        self.reader=self.rng.normal(0,.1,(3,3))
    def forward(self,x,f):
        action=bias(np.zeros_like(f) if self.mode=='Blind' else f)
        state=bias(x@self.encoder)
        return action,state,((action@self.reader)*state).sum(1),action@self.reader[:,:2]
    def update(self,x,cache,y):
        a,z,p,jac=cache
        err=p-y
        message=jac*err[:,None]
        if self.mode=='Shuffle':
            message=message[self.rng.permutation(len(y))]
        self.reader-=.08*(a.T@(err[:,None]*z))/len(y)
        self.encoder-=.08*(x.T@message)/len(y)

def readout(z,f,y,train,test):
    def features(i):return bind(expand(f[i]),z[i])
    return features(test)@fit(features(train),y[train])
