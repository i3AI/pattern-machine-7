import numpy as np
from pm7.integrated.r751.unit import Unit,Belief
def frame(C):
    d,V=np.linalg.eigh(C);R=(V*np.sqrt(d.clip(0)))@V.T
    return R,np.linalg.pinv(R,rcond=1e-8)
class Transition:
    def __init__(self,F,mode,k,transform):
        self.F=F;self.mode=mode;self.R,self.inv=transform
        self.r=np.random.default_rng([752,k,1])
        self.prev=[];self.cuts=[];self.hyp=None;self.count=0
        self.clear()
    def clear(self):
        self.P=np.eye(72);self.W=np.zeros((72,72))
    def update(self,b,t):
        h=self.R@b
        if self.prev:
            x=self.prev[-1] if self.mode!='Shuffle' else self.prev[self.r.integers(len(self.prev))]
            v=self.P@x;d=.5+x@v;e=h-x@self.W
            d0=.5+x@x
            if self.mode!='Static' and .5*(e@e/d-h@h/d0+np.log(d/d0))>np.log(16):
                self.cuts.append(t);self.clear();v=x;d=d0;e=h
            self.W+=np.outer(v,e)/d
            self.P-=np.outer(v,v)/d
        self.prev=(self.prev+[h])[-48:]
        self.hyp=Belief(self.F)
        self.hyp.b=b.copy() if self.mode=='Copy' else self.inv@(h@self.W)
    def issue(self,X,fast,ordinary):
        if self.hyp is None:return ordinary,0.
        ll=[fast.live.log,fast.other.log,self.hyp.log]
        w=np.exp(ll-np.max(ll));w/=w.sum()
        return ordinary+w[2]*(X@self.hyp.b-ordinary),w[2]
class Pair:
    def __init__(self,F,C,mode,methods,k,T):
        self.fast=Unit(F,C,mode)
        self.top=[Transition(F,m,k,T) for m in methods]
    def check(self):
        if len(self.fast.cuts)>self.top[0].count:
            for h in self.top:
                h.update(self.fast.memory[-1],self.fast.cuts[-1]);h.count+=1
    def issue(self,X,t,change):
        p,_,_=self.fast.issue(X,t,change)
        self.check()
        return p,[h.issue(X,self.fast,p) for h in self.top]
    def learn(self,X,Y,t):
        self.fast.learn(X,Y,t)
        self.check()
        for h in self.top:
            if h.hyp is not None:h.hyp.step(X,Y)

