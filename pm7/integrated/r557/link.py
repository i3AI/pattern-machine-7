import numpy as np
from pm7.integrated.r546.unit import Unit
class Link:
    def __init__(self,f,o):
        self.fast=Unit(np.zeros((1,f,o)))
        self.g=np.eye(f);self.h=np.zeros((f,o));self.slow=self.h.copy()
        self.loss=np.full(2,.01)
    def weight(self):
        r=self.loss+1e-8
        return r[1]/r.sum()
    def maps(self):
        a=self.weight();f=self.fast.w[0];s=self.slow
        return np.stack([a*f+(1-a)*s,f,s,.5*(s+f)])
    def observe(self,x,y):
        ticket=self.fast.issue(x[None,None],np.zeros((1,1,len(y))))
        self.loss=.9*self.loss+.1*((np.vstack([ticket[2][0,0],x@self.slow])-y)**2).mean(1)
        self.fast.observe(ticket,y[None,None])
        self.g+=np.outer(x,x);self.h+=np.outer(x,y)
        self.slow=np.linalg.solve(self.g+.1*self.fast.eye,self.h)
def train(X,Y):
    link=Link(X.shape[1],Y.shape[1])
    for x,y in zip(X,Y):link.observe(x,y)
    return link.maps(),link.weight()
def stream(y,m,j):
    link=Link(8,16)
    prev=None
    for t in range(1,len(y)-1):
        if prev is not None and m[t,j]:link.observe(prev,y[t,j])
        prev=None
        if m[t-1,1-j] and m[t,1-j]:
            prev=y[t-1:t+1,1-j].reshape(8,4).mean(1)
            yield t,prev,prev@link.maps(),link.weight()

