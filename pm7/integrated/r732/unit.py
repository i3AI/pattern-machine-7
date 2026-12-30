import numpy as np
from pm7.integrated.r731.unit import System,Unit,forecast
class Chain:
    def __init__(self,w,h):
        self.base=System(0,w,h)
        self.named=[Unit(w[i],h[i],[]) for i in (0,4)]
        self.pooled=Unit(w[0],h[0],[])
        self.roles=[0,0]
    def learn(self,i,x,p,y,z):
        self.roles[i]=self.base.learn(i,x,p,y,z)
        for a,b,c in zip(x,y,z):
            self.named[i].learn(a,c if i else b)
            self.pooled.learn(a,c)
    def issue(self,x,states,true):
        a,b=self.roles
        motor=forecast(self.base.agent.slots[a],x)
        named=forecast(self.named[0],x)
        pooled=forecast(self.pooled,x)
        def link(j,z):return np.concatenate([np.broadcast_to(states[j,:,None,:],z.shape),z],-1)
        direct=self.base.high[b][1]
        values=[forecast(direct,link(0,motor)),forecast(self.named[1],link(1,named)),forecast(self.pooled,link(2,pooled)),
                forecast(direct,x),forecast(direct,link(4,np.roll(motor,1,-1))),forecast(self.base.agent.slots[b],link(5,motor)),
                forecast(direct,link(6,true)),np.zeros_like(motor)]
        return np.stack(values,1),np.stack([motor,named,pooled],1)
