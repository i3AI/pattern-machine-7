"""Identical online operations with a caller-defined time step."""
import numpy as np

class Ridge:
    def __init__(self,n,d,k):
        self.inv=np.tile(np.eye(d),(n,1,1))
        self.weights=np.zeros((n,d,k))
        self.last=None
    def advance(self,x,target):
        if self.last is not None:
            h=self.last
            v=self.inv@h[:,:,None]
            gain=v/(1+h[:,None]@v)
            self.weights+=gain@(target[:,None]-h[:,None]@self.weights)
            self.inv-=gain@v.transpose(0,2,1)
        self.last=x
        return self.read(x)
    def read(self,x):
        return (x[:,None]@self.weights)[:,0].clip(-1,1)

def features(*args):
    return np.column_stack((*args,np.ones(len(args[0]))))

class Horizon:
    def __init__(self,n,c=8):
        self.private=Ridge(n*c,3,1)
        self.wide=Ridge(n,2*c+1,c)
        self.previous=np.zeros((n,c))
        self.errors=np.ones((n,2,c))
        self.parts=None
    def step(self,message,target):
        if self.parts is not None:
            self.errors+=.02*((self.parts-target[:,None])**2-self.errors)
        e=self.errors+.0001
        weight=e[:,0]/e.sum(1)
        local=self.private.advance(features(message.ravel(),self.previous.ravel()),target.reshape(-1,1)).reshape(target.shape)
        wide=self.wide.advance(features(message,self.previous),target)
        self.parts=np.stack((local,wide),1)
        self.previous=message.copy()
        return local+weight*(wide-local),weight

    def rollout(self,x,prev,steps):
        for _ in range(steps):
            x,prev=self.wide.read(features(x,prev)),x
        return x
