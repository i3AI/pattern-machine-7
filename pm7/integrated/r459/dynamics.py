import numpy as np
from ..r434.context_v1 import Rule

def bias(x):return np.column_stack((x,np.ones(len(x))))

def fit(x,a):
    maps=[]
    for k in range(3):
        u=bias(x[:-1][a==k]);y=x[1:][a==k]
        r=Rule(u.shape[1],y.shape[1]);r.add(u.T@u,u.T@y,len(u))
        maps.append(r.w)
    return np.stack(maps)

def step(x,w,k):
    y=np.empty((len(x),w.shape[2]))
    for j in range(3):y[k==j]=x[k==j]@w[j]
    return y

def closest(x,refs):
    return ((x[:,None]-refs)**2).sum(-1).argmin(1)

class Table:
    def __init__(self,x,a):
        self.refs,c=np.unique(x,axis=0,return_inverse=True)
        c=c.ravel();n=len(self.refs)
        self.dest=np.zeros((n,3),int)
        for i in range(n):
            for j in range(3):
                nexts=c[1:][(c[:-1]==i)&(a==j)]
                self.dest[i,j]=np.bincount(nexts).argmax() if len(nexts) else i
    def step(self,x,k):return self.refs[self.dest[closest(x,self.refs),k]]
