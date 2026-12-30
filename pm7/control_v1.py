"""Map a goal in displacement coordinates through an estimated command response."""
import numpy as np
from .response_v1 import Response,bind,fit

def invert(b,target):
    return np.linalg.solve(b@b.T+.001*np.eye(2),b@target)

class Control:
    def __init__(self,mode):
        self.mode=mode
        self.buffer=np.zeros((128,6))
    def update(self,t,y,a,nexty):
        if self.mode=='Frozen' and t>=256:return
        self.buffer[t%128]=np.r_[y,a,nexty]
        if t<255 or (t+1)%8:return
        x,f,z=np.hsplit(self.buffer,3)
        if self.mode=='Linear':
            self.W=fit(np.column_stack([x,f,np.ones(128)]),z)
            self.B=self.W[2:4]
        else:
            weights=[]
            for col in z.T:
                r=Response(2)
                r.add(x,f,col)
                weights.append(r.solve(np.eye(2)))
            self.W=np.column_stack(weights)
            self.B=self.W[6:8]
    def choose(self,y,goal):
        if self.mode=='Linear':
            b=self.B
            base=y@self.W[:2]+self.W[4]
        else:
            w=(np.r_[y,1.]@self.W.reshape(3,6)).reshape(3,2)
            b=w[:2];base=w[2]
        estimate=invert(self.B,y)
        cmd=invert(b,goal@self.B-base)
        cmd/=max(1,2*np.linalg.norm(cmd))
        return estimate,cmd,base+cmd@b
