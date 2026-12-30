from collections import deque
import numpy as np
from ..r462.recall import fit,merge
from ..r469.loop import Loop

class EventStore:
    def __init__(self,ch,policy):
        self.bank=list(ch.bank);self.policy=policy
        self.pairs=deque(maxlen=34)
        self.pending=None;self.count=0
    def stored(self):return [w for s,w in self.bank]
    def begin(self):
        self.pending=None
        if len(self.pairs)==34:
            x,y=map(np.stack,zip(*self.pairs))
            u=x[:-2];t=y[:-2];stat=(u.T@u,u.T@t,len(u))
            self.count+=1
            self.pending=(stat,fit(stat),x[-2:],y[-2:])
        self.pairs.clear()
    def add(self,x,y):
        self.pairs.append((x,y))
        if self.pending is None or len(self.pairs)!=2:return None
        stat,w,u,t=self.pending;self.pending=None
        if self.policy=='Cross':u,t=map(np.stack,zip(*self.pairs))
        reference=np.stack([np.zeros_like(w),*self.stored()])
        margin=((u@reference-t)**2).mean(2).min(0)-((u@w-t)**2).mean(1)
        if self.policy=='Once':ok=True
        elif self.policy=='Sparse':ok=self.count%4==1
        else:ok=bool(margin.min()>=.01)
        merged=None
        if ok:
            merged=merge(self.bank)
            self.bank.append((stat,w))
        return self.count,ok,margin,merged

class EventLoop(Loop):
    def observe(self,x,y,boundary=None):
        before=self.unit.w[0]
        mass=self.unit.observe(y)[0]
        if mass>.5:
            self.anchor=before
            self.store.begin()
        if self.anchor is None:return mass,None,None
        pair=x@self.anchor
        return mass,pair,self.store.add(pair,y)
