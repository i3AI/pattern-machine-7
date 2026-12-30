import numpy as np
from pm7.integrated.r757.unit import Control,VectorBelief
def make(C):
    b=VectorBelief(C);b.b=np.zeros_like(C);return b
class Life:
    def __init__(self,F,C,events):
        self.actor=Control(F,C,'Forward',events)
        self.C=C;self.split=[make(C),make(C)];self.reverse=make(C);self.phase=-1
    def step(self,t,z,y,noise,phase):
        a,p,w=self.actor.choose(t,z,None)
        ix=(np.arange(8),0,a[:,0])
        self.actor.learn(t,z[ix],y[ix]+noise)
        b=self.actor.unit;m=b.memory
        if phase!=self.phase:
            self.phase=phase;self.fresh=make(self.C);self.enter=t;self.last=None
        special=self.split[phase%2]
        if b.cuts and b.cuts[-1]==t:
            if len(m)>1:self.reverse.step(m[-1][None],m[-2][None])
            if (b.cuts[-2] if len(b.cuts)>1 else 0)>=self.enter:
                if self.last is not None:
                    for q in (self.fresh,special):q.step(self.last[None],m[-1][None])
                self.last=m[-1]
        x=b.live.b
        B=np.stack([x@b.slow.b,x,x*0,x@self.fresh.b,x@special.b,x@self.reverse.b])
        return a,p,w,B@z[-1,1].T

