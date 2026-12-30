import numpy as np
from collections import deque
from ..r475.joint import Joint
from ..r474.time import counts

class Partial:
    def __init__(self,ch):
        self.models=[Joint(ch,k) for k in ['Live','Live','Frozen','Local']]
        self.done=deque(maxlen=24)
        self.n=0
    def step(self,x):
        seen=np.isfinite(x)
        if self.n:
            overlap=seen&(self.k>0)
            distance=np.sum((self.avg[overlap]-x[overlap])**2/(.04*(1+1/self.k[overlap])))
        if not self.n or distance>24:
            if self.n:
                self.done.append(self.n)
                for m,v in zip(self.models,self.states()):m.close(v)
            self.n=0;self.k=np.zeros(8,int);self.avg=np.zeros(8)
            self.w=np.stack([m.matrix() for m in self.models])
            self.prior=np.stack([np.zeros(8) if m.last is None else m.last@w for m,w in zip(self.models,self.w)])
        self.n+=1;self.k+=seen
        self.avg[seen]+=(x[seen]-self.avg[seen])/self.k[seen]
    def states(self):
        # Joint, Measured, Frozen and Local. Output shares all training with Measured.
        filled=np.where(self.k>0,self.avg,self.prior)
        return [filled[0],self.avg.copy(),filled[2],filled[3]]
    def forecast(self):
        a,b,c,d=self.states()
        states=np.stack([a,np.where(self.k>0,self.avg,self.prior[1]),b,c,d])
        W=self.w[[0,1,1,2,3]]
        out=[states]
        for _ in range(11):out.append(np.einsum('ij,ijk->ik',out[-1],W))
        p=counts(list(self.done),self.n)[[2,6,11]]
        return np.concatenate([np.einsum('hn,nmk->hmk',p,out),out[1][None],states[None]])
