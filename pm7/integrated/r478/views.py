import numpy as np
from collections import deque

class ObservedFit:
    def __init__(self,width):
        self.P=np.tile(np.eye(width),(8,1,1))
        self.w=np.zeros((8,width))
    def predict(self,x):return self.w@x
    def teach(self,x,y):
        ok=np.isfinite(y)
        z=self.P@x
        gain=z/(1+z@x)[:,None]
        gain[~ok]=0
        self.w+=gain*np.where(ok,y-self.predict(x),0)[:,None]
        self.P-=gain[:,:,None]*z[:,None,:]

class Views:
    def __init__(self):
        self.learn=ObservedFit(16);self.noise=ObservedFit(16)
        self.sum=np.zeros(8);self.n=np.zeros(8,int)
    def step(self,y,x,u,exact):
        ok=np.isfinite(y)
        avg=self.sum/np.maximum(1,self.n)
        out=np.where(ok,y,np.stack([self.learn.predict(x),avg,self.noise.predict(u),exact]))
        self.sum[ok]+=y[ok];self.n+=ok
        self.learn.teach(x,y);self.noise.teach(u,y)
        return out,avg

class Flat:
    def __init__(self):
        self.buf=deque(maxlen=19);self.heads=[ObservedFit(64) for _ in range(3)]
    def step(self,state,y):
        self.buf.append(state);a=np.array(self.buf)
        out=[]
        for h,head in zip([2,6,11],self.heads):
            if len(a)>=8+h:head.teach(a[-8-h:-h].ravel(),y)
            out.append(head.predict(a[-8:].ravel()) if len(a)>=8 else np.zeros(8))
        return np.stack([*out,out[1]])
