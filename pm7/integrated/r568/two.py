import numpy as np
from pm7.integrated.r560.project import solve
class Second:
    def __init__(self,w,f,n):
        self.proj=[w,np.eye(32),f]
        self.maps=[np.zeros((32,8)) for _ in range(3)]
        self.direct=np.zeros((n,8))
        self.g=np.zeros((32,32));self.h=np.zeros((32,8))
    def observe(self,x,i,s,y):
        self.g+=np.outer(x,x);self.h+=np.outer(x,y)
        self.direct[i]=s*y/2.1 # each button sampled once
        self.maps=[p@solve(p.T@self.g@p,p.T@self.h) for p in self.proj]
    def predict(self,j,x,true):
        if j==5:return true
        b=x@self.maps[j] if j<3 else self.direct if j==3 else 0*self.direct
        return np.column_stack([x@self.proj[0],b])

