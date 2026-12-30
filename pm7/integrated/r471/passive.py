import numpy as np
from ..r470.consolidation import EventLoop, EventStore
from ..r468.belief import Belief

class Passive:
    def __init__(self,loop,first):
        self.loop=loop
        self.last=first
    def predict(self):
        return self.loop.predict(self.last)
    def observe(self,next_reading):
        event=self.loop.observe(self.last,next_reading)
        self.last=next_reading
        return event

class DirectStore(EventStore):
    def __init__(self,ch):
        super().__init__(ch,'Once')
        z=np.zeros((8,8))
        self.bank=[((z,z,0),z)]*6
    def add(self,x,y):
        # Empty slots have zero merge cost. Avoid a singular empty + empty solve.
        if self.pending is not None and len(self.pairs)==1 and self.bank[0][0][2]==0:
            self.pairs.append((x,y))
            stat,w,*_=self.pending
            self.pending=None
            del self.bank[0]
            self.bank.append((stat,w))
            return self.count,True,None,None
        return super().add(x,y)

class DirectBelief(Belief):
    def predict(self,x):
        proposals=np.concatenate([self.w,np.zeros((1,8,8)),self.maps])
        cov=np.concatenate([self.c,self.prior])
        prior=np.r_[self.p*(51/52),np.full(len(self.prior),1/(52*len(self.prior)))]
        out=x@proposals
        z=cov@x;v=.04+z@x
        self.pending=proposals,cov,prior,out,z,v
        return prior@out

class Direct(EventLoop):
    def __init__(self,ch):
        super().__init__(DirectStore(ch),'Direct')
        self.unit=DirectBelief(self.maps(),1)
    def observe(self,x,y):
        mass=self.unit.observe(y)[0]
        if mass>.5:
            self.anchor=True
            self.store.begin()
        if self.anchor is None:return mass,None,None
        return mass,x,self.store.add(x,y)
