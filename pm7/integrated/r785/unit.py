import numpy as np
from pm7.integrated.r783.unit import Unit

class Reader(Unit):
    def forecasts(self,x,mask):
        self.v=super().forecasts(x,mask)
        return self.v

class Controls:
    def __init__(self):
        self.latest=np.zeros(16);self.total=np.zeros(16);self.n=np.zeros(16)
        self.gram=np.zeros((3,16,33,33));self.b=np.zeros((3,33,16));self.last=np.zeros(16)
    def step(self,a,values):
        x=np.zeros((64,16));m=np.zeros_like(x)
        x[np.arange(64)[:,None],a]=values;m[np.arange(64)[:,None],a]=1
        X=np.column_stack([np.vstack([self.last,x[:-1]]),x,np.ones(64)])
        self.last=x[-1]
        flat=[]
        for j,d in enumerate([1,2,4]):
            B=np.linalg.solve(self.gram[j]+.5*np.eye(33),self.b[j].T[:,:,None])[:,:,0].T
            flat.append((X@B).clip(0,1))
            A=X[:-d]
            self.gram[j]+=A.T@(m[d:].T[:,:,None]*A)
            self.b[j]+=A.T@x[d:]
        latest=[];means=[]
        for z,o in zip(x,m):
            self.total+=z;self.n+=o
            self.latest=np.where(o,z,self.latest)
            latest.append(self.latest);means.append(self.total/np.maximum(self.n,1))
        return np.stack(flat,1),np.array(latest),np.array(means)

def decide(forecast,W):
    payoff=forecast@W.transpose(0,2,1)
    return payoff,payoff.argmax(2)
