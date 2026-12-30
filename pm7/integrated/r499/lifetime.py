import numpy as np
from pm7.integrated.r497.bank import Bank

class Lifetime:
    def __init__(self,n):
        self.n=n
        self.model=Bank(2*n,np.arange(2*n))
    def tick(self,x,a,y):
        n=self.n
        self.model.base.s.B[n:]=np.eye(8)
        out,w,_=self.model.tick(*[np.tile(v,(2,1)) for v in (x,a,y)])
        self.model.base.s.B[n:]=np.eye(8)
        return out[5,:n],out[2,:n],out[1,:n],out[5,n:],w[0,0,:n]
