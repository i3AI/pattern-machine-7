import numpy as np
from pm7.integrated.r751.unit import Unit,Belief,kernel
from pm7.integrated.r753.unit import Actor

class VectorBelief(Belief):
    # The scalar covariance is identical for all outputs. No joint log score needed here.
    def step(self,X,y):
        v=self.P@X.T
        gain=v/(.5+(X@v).item())
        self.b+=gain@(y-X@self.b)
        self.P-=gain@v.T
        self.P=(self.P+self.P.T)/2

class Transition(Unit):
    def __init__(self,F,C,name,events):
        super().__init__(F,C,{'Clock':'Window','Told':'Told'}.get(name,'Infer'))
        self.slow=VectorBelief(C)
        self.slow.b=np.zeros_like(C)
        self.name=name;self.events=events
    def reset(self,t):
        x=self.live.b.copy()
        if self.memory and self.name not in ('Pool','Copy'):
            a,b=self.memory[-1],x
            if self.name=='Reverse':a,b=b,a
            self.slow.step(a[None],b[None])
        super().reset(t)
        self.other.b=x.copy() if self.name=='Copy' else x@self.slow.b
        self.events.append(t)

class Control(Actor):
    def __init__(self,F,C,name,events):
        self.name=name;self.unit=Transition(F,C,name,events)

