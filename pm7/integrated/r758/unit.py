import numpy as np
from pm7.integrated.r757.unit import Control,VectorBelief
class Reader:
    def __init__(self,F,C,events):
        self.actor=Control(F,C,'Forward',events)
        self.back=VectorBelief(C);self.direct=VectorBelief(C)
        self.back.b=np.zeros_like(C);self.direct.b=np.zeros_like(C)
    def step(self,t,z,y,noise):
        a,p,w=self.actor.choose(t,z,None)
        ix=(np.arange(8),0,a[:,0])
        self.actor.learn(t,z[ix],y[ix]+noise)
        b=self.actor.unit;m=b.memory
        if b.cuts and b.cuts[-1]==t:
            if len(m)>=2:self.back.step(m[-1][None],m[-2][None])
            if len(m)>=3:self.direct.step(m[-3][None],m[-1][None])
        return p,a,w
    def read(self,Z,fee):
        b=self.actor.unit;x=b.live.b
        f=x@b.slow.b;r=x@self.back.b
        one=[f,f,x,-x,x*0,r]
        two=[f@b.slow.b,x@self.direct.b,x,-x,x*0,r@self.back.b]
        return np.stack([one,two])@Z.T-fee

