import numpy as np
from pm7.integrated.r641.correct import Ties,sufficient,solve,posterior
class Map:
    def __init__(self,n=128):
        self.P=np.eye(n);self.W=np.zeros_like(self.P)
    def add(self,x,y):
        v=self.P@x
        k=v/(1+x@v)
        self.P-=np.outer(k,v)
        self.W+=np.outer(k,y-x@self.W)
class Machine:
    def __init__(self,refs):
        self.ties=[Ties(256,r) for r in refs]
        self.maps={(a,b,h):Map() for a in range(2) for b in range(2) for h in [1,2,8,9]}
        self.hist=[]
    def direct(self,d,h):
        if not self.hist:return np.zeros(128)
        a,z=self.hist[-1]
        return z@self.maps[a,d,h].W
    def correct(self,a,x,I,y):
        mask=self.ties[a].routing()[0]
        S=mask[:,I].astype(float)@sufficient(x[I],y)
        prior=self.direct(a,1).reshape(32,4)
        raw=posterior(S,np.zeros_like(prior),.25)[0]
        conditioned=posterior(S,prior,.0025)[0]
        return np.stack([.9*conditioned+.1*raw,prior,raw]).reshape(3,128)
    def forecast(self,a,d,v,Q):
        mask,i,ok=self.ties[d].routing()
        now=v if a==d else np.tile(self.direct(d,1),(3,1))
        out=[now,v@self.maps[a,d,1].W,v@self.maps[a,d,8].W]
        direct=np.stack([self.direct(d,h) for h in (1,2,9)])
        states=np.concatenate([np.stack(out),direct[:,None],np.zeros_like(direct[:,None])],1)
        return (states.reshape(3,5,32,4)[:,:,i]*Q[:,None]).sum(3)*ok,states
    def learn(self,a,x,y):
        links=self.ties[a]
        z=solve(links.routing()[0].astype(float)@sufficient(x,y)).ravel()
        for h in (1,2,8,9):
            if len(self.hist)>=h:
                b,old=self.hist[-h]
                self.maps[b,a,h].add(old,z)
        self.hist=(self.hist+[(a,z)])[-9:]
        links.update(x,y)
        return z
