import numpy as np
from collections import deque
from ..r440.online import Choice
from ..r438.response import rows,states
from ..r434.network import inputs,Rule

class Reuse:
    def __init__(self,library,t,last,first):
        self.library=library
        self.aligned=t.T@library@t
        self.trust=[Choice(n) for n in (5,2,5)]
        self.history=deque(maxlen=4)
        self.s=states(inputs(last,first),first)[0]
        self.last=first[-1]
    def block(self,y):
        h=inputs(self.last,y)
        local=Rule(9,8)
        for a,b in self.history:local.add(a.T@a,a.T@b,8)
        p=h[:,1:]@self.s
        candidates=p@np.stack([*self.aligned,local.w[1:],np.zeros((8,8)),*self.library])
        out=[];weights=[]
        for i in range(0,64,8):
            q=candidates[:,i:i+8]
            options=[q[:5],q[3:5],q[[5,6,7,3,4]]]
            result=[g.issue(a) for g,a in zip(self.trust,options)]
            out.append(np.stack([*q,*result]))
            weights.append([g.g for g in self.trust])
            for g,a in zip(self.trust,options):g.learn(a,y[i:i+8])
        s=states(h,y)[0]
        self.history.append((rows(self.s),s))
        demo=dict(x=h[0,1:],s=self.s,local=local.w[1:],weights=weights[0],target=y[0],pred=out[0][:,0])
        self.s=s;self.last=y[-1]
        return np.concatenate(out,axis=1),np.stack([w[0] for w in weights]),demo
