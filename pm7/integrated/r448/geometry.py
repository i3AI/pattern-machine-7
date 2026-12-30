import numpy as np
from ..r438.response import states
from ..r444.memory import design
from ..r446.inference import revise

class Geometry:
    def __init__(self):
        self.sum=np.zeros((8,8));self.n=0
    def observe(self,x,y):
        h=np.column_stack([np.ones(len(x)),x])
        a,b=(states(h[i:i+32],y[i:i+32])[0] for i in (0,32))
        self.sum+=(a.T@b+b.T@a)/2
        self.n+=1
    def estimate(self):
        w,v=np.linalg.eigh(self.sum/self.n)
        return (v*np.sqrt(np.maximum(w,1e-6)))@v.T

def project(m,d):
    u,_,v=np.linalg.svd(m@d)
    return u@v@d

class Path:
    def __init__(self,w,a,b,d,method):
        self.w=w;self.a=a;self.b=b;self.d=d;self.method=method
    def step(self,x,y,local):
        maps=(self.w@design(self.a,self.b).T).reshape(-1,8,8)
        p=revise(maps,np.ones(len(maps))/len(maps),x,y)
        center=np.einsum('i,ijk->jk',p,maps)
        m=np.linalg.solve(x.T@x+24*np.eye(8),x.T@y+24*center)
        if self.method=='Size':up=m*np.linalg.norm(self.d)/max(1e-12,np.linalg.norm(m))
        elif self.method=='Open':up=local
        elif self.method=='Loop':up=m
        else:up=project(local if self.method=='Separate' else m,self.d)
        trace=dict(a=self.a,b=self.b,p=p,center=center,up=up)
        self.a,self.b=self.b,up
        return m,trace
