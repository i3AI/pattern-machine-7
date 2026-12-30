import numpy as np
from pm7.integrated.r761.unit import Unit as Core,learner,block
def five(x):
    p=np.pad(x,((0,0),(2,2)))
    return np.stack([p[:,i:i+14] for i in range(5)],-1)
def inputs(x,f,p,h):
    o=np.ones((11,14,1));a=np.concatenate([five(x[1:12]),o],2)
    u=np.concatenate([five(x[:11]),a],2)
    weights=np.column_stack([f[:11],np.ones(11)])
    def outer(t):return (t[:,:,:,None]*weights[:,None,None,:]).reshape(11,14,-1)
    c=outer(u)
    return [u,c,np.concatenate([c,p[:,h,0,:,None]],2),np.concatenate([c,p[:,h,1,:,None]],2),outer(a)]
class Unit:
    def __init__(self):
        self.core=Core()
        self.heads=[[learner(d,1) for d in (11,55,56,56,30)] for h in range(2)]
    def read(self,x,train):
        p,m,f=self.core.read(x,train);out=[]
        for h in range(2):
            v=[p[:,h,0]]
            for b,A in zip(self.heads[h],inputs(x,f,p,h)):
                X=A.reshape(154,-1)
                if train:block(b,X,x[2+h:13+h].reshape(-1,1))
                else:v.append((X@b.b).reshape(11,14).clip(0,1))
            out.append(np.stack(v,1))
        return np.stack(out,1),m,f,p
