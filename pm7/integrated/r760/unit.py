import numpy as np
from pm7.integrated.r759.unit import Life as Base,make
def key(z):
    x=z[:,0].reshape(-1,72)
    a=np.r_[(x*x).mean(0),(x[:,1:]*x[:,:-1]).mean(0)]
    return a/max(1e-12,np.linalg.norm(a))
def expand(x,c):
    return np.r_[c*x,np.sqrt(1-c*c)*x]
class Life(Base):
    def __init__(self,F,C,events,k):
        super().__init__(F,C,events)
        self.maps=[make(np.kron(np.eye(2),C)) for _ in range(2)]
        for b in self.maps:b.b=b.b[:,:72]
        self.r=np.random.default_rng([760,k,2]);self.previous=None;self.lastkey=None
    def step(self,t,z,y,noise,phase):
        a,p,w,v=super().step(t,z,y,noise,phase)
        h=key(z)
        if t==0:self.anchor=h
        c=[np.clip(h@self.anchor,-1,1),np.cos(self.r.uniform(0,np.pi/2))]
        b=self.actor.unit
        if b.cuts and b.cuts[-1]==t:
            x=b.memory[-1]
            if self.previous is not None:
                for q,r in zip(self.maps,self.previous):q.step(r[None],x[None])
            self.previous=[expand(x,i) for i in self.lastkey]
        self.lastkey=c
        u,r=[expand(b.live.b,i)@q.b@z[-1,1].T for q,i in zip(self.maps,c)]
        return a,p,w,np.stack([u,v[0],r,v[3],v[4],v[1]])

