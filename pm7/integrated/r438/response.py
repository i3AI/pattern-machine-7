"""Predict the fast learner's conditional response and ground it in new readings."""
import numpy as np
from ..r434.network import Clock,Rule,inputs
from ..r434.recruit_v2 import fit
from ..r435.network import Reliability

def states(x,y):
    return fit([(x,y)],8).w[1:],x[:,1:].T@y/len(y)

def rows(m):
    return np.column_stack([np.ones(8),m])

class Response:
    def __init__(self,net):
        self.net=net
        self.s,self.c=states(*net.fast.reader.bank.history[-1][:2])
        self.upper=Clock()
        self.raw=Clock()
        self.flat=Rule(9,8)
        self.trust=[Reliability() for _ in range(3)]

    def step(self,y,record=False):
        u,v=rows(self.s),rows(self.c)
        maps=[self.upper.issue(u),self.raw.issue(v),u@self.flat.w]
        x=inputs(self.net.fast.previous,y)
        # Frozen block maps applied row by row with the last real reading.
        p=self.net.fast.issue(x)
        candidates=[x[:,1:]@m for m in maps]
        f=np.broadcast_to(p,(3,64,8))
        blends=[];weights=[]
        for g,b in zip(self.trust,candidates):
            z,w=g.combine(f,b)
            blends.append(z[0]);weights.append(w[0])
        outputs=np.stack([p,x[:,1:]@self.s,*candidates,*blends])
        s,c=states(x,y)
        targets=[s,c,s]
        demo=None
        if record:
            demo=dict(x=x[0],target=y[0],states=[u,v],maps=maps,truth=[s,c],
                      forecasts=outputs[:,0],weights=weights)
        for g,b in zip(self.trust,candidates):g.update(f,b,y)
        self.upper.observe(s);self.raw.observe(c)
        self.flat.add(u.T@u,u.T@s,8)
        self.s,self.c=s,c
        _,_,_,scores,_=self.net.trial(y)
        losses=((outputs-y)**2).mean((1,2))
        assert abs(losses[0]-scores[1])<1e-10
        return losses,((np.stack(maps)-targets)**2).mean((1,2)),np.mean(weights,1),demo
