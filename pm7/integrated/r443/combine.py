import numpy as np
from ..r434.network import Rule
from ..r438.response import rows

def features(a,b):
    n,d,_=a.shape
    def pairing(u,v):
        return np.einsum('nik,nlj->nijkl',u,v).reshape(n*d*d,d*d)
    def broadcast(u,v):
        return [np.broadcast_to(z,(n,d,d,d)).reshape(-1,d) for z in (u[:,:,None,:],v.transpose(0,2,1)[:,None,:,:])]
    return [np.column_stack([pairing(a,b),pairing(b,a)]),
            np.column_stack([*broadcast(a,b),*broadcast(b,a)]),
            np.column_stack([a.reshape(n,-1),b.reshape(n,-1)]),
            np.stack([rows(v) for v in b]).reshape(-1,d+1),
            np.column_stack([(a@b).ravel(),(b@a).ravel()])]

def design(s,c):
    x=features(s[:-2],s[1:-1])
    return x+[features(c[:-2],c[1:-1])[0]]

class Learned:
    def __init__(self,s,c):
        self.weights=[]
        for x in design(s,c):
            y=s[2:].reshape(len(x),-1)
            m=Rule(x.shape[1],y.shape[1])
            m.add(x.T@x,x.T@y,len(x))
            self.weights.append(m.w)
        self.keys=features(s[:-2],s[1:-1])[2];self.answers=s[2:].copy()

    def predict(self,s,c):
        x=design(s,c)
        preds=[(h@w).reshape(-1,8,8) for h,w in zip(x,self.weights)]
        dist=(x[2]**2).sum(1)[:,None]+(self.keys**2).sum(1)-2*x[2]@self.keys.T
        ids=dist.argmin(1)
        return np.stack([*preds,self.answers[ids]]),ids
