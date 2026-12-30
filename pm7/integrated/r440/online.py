import numpy as np
from ..r438.response import states,rows
from ..r434.network import inputs
from ..r434.recruit_v2 import fit

class Choice:
    def __init__(self,n):
        self.loss=np.ones((n,8))
    def issue(self,p):
        a=np.exp(-12*(self.loss-self.loss.min(0)))
        self.g=a/a.sum(0)
        return (p*self.g[:,None]).sum(0)
    def learn(self,p,y):
        self.loss=.9*self.loss+.1*((p-y)**2).mean(1)

class Online:
    def __init__(self,net,w):
        self.net=net
        self.w=w.copy()
        self.inner,self.base,self.full=map(Choice,[13,3,4])
        self.maps=np.zeros((13,8,8))
        self.x=np.empty((0,9));self.y=np.empty((0,8))
        self.t=0
        self.plans=[(d,k) for d in (32,64,128) for k in range(0,d,d//4)]
        net.fast.reader.events.clear()

    def block(self,y):
        c=self.net.fast
        x=inputs(c.previous,y)
        fast=c.issue(x)
        recent=x@fit(list(c.reader.bank.history)[-2:],8).w
        log=[]
        for i in range(0,64,8):
            h=x[i:i+8];truth=y[i:i+8]
            p=h[:,1:]@self.maps
            adaptive=self.inner.issue(p)
            q=np.stack([fast[i:i+8],recent[i:i+8],p[-1],adaptive])
            base=self.base.issue(q[:3]);full=self.full.issue(q)
            pred=np.stack([*q,q.mean(0),base,full])
            log.append((pred,p,self.inner.g,self.base.g,self.full.g))
            self.inner.learn(p,truth);self.base.learn(q[:3],truth);self.full.learn(q,truth)
            self.t+=8
            self.x=np.vstack([self.x,h])[-128:].copy()
            self.y=np.vstack([self.y,truth])[-128:].copy()
            for j,(d,k) in enumerate(self.plans):
                if self.t>=d+k and (self.t-k)%d==0:
                    self.maps[j]=rows(states(self.x[-d:],self.y[-d:])[0])@self.w
        _,_,_,s,_=self.net.trial(y)
        assert abs(s[1]-((fast-y)**2).mean())<1e-10
        c.reader.events.clear()
        return x,log
