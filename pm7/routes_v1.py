"""Local transition memory and two-way messages. Sign IDs carry no semantics."""
import numpy as np

class Routes:
    def __init__(self,m,d):
        self.rows=np.full((m,d),-1)
    def learn(self,sign,lane,out):
        self.rows[sign,lane]=out

    @staticmethod
    def support(x):
        both=(x[:,None]>=0)&(x[None]>=0)
        same=x[:,None]==x[None]
        a=(both&same).sum(2)
        a[(both&~same).any(2)]=0
        return np.triu(a,1)

    def models(self):
        x=self.rows
        n,d=x.shape
        g=np.arange(n)
        merged=x.copy()
        while True:
            a=self.support(merged)
            if not a.any(): break
            i,j=np.unravel_index(a.argmax(),a.shape)
            merged[i]=np.maximum(merged[i],merged[j])
            merged[j]=-1
            g[g==j]=i
        def fill(y):
            return np.where(y[:,:,None]<0,1/d,np.eye(d)[y])
        own=fill(x)
        w=self.support(x)
        counts=np.eye(d)[x]*(x>=0)[:,:,None]
        peers=((w+w.T)@counts.reshape(n,-1)).reshape(counts.shape)
        def borrow(votes):
            z=votes.sum(-1,keepdims=True)
            return np.where((x[:,:,None]<0)&(z>0),votes/z.clip(1),own)
        return np.stack((fill(merged[g]),borrow(peers),own,borrow(counts.sum(1,keepdims=True)))),g

def posterior(maps,signs,left,right,hard=False,forward=False):
    b,l=signs.shape
    p=left/left.sum(1,keepdims=True)
    if hard: p=np.eye(p.shape[1])[p.argmax(1)]
    q=np.ones_like(p) if forward else right.astype(float)
    for i in range(l//2):
        p=(p[:,None]@maps[signs[:,i]])[:,0]
        q=(maps[signs[:,-1-i]]@q[:,:,None])[:,:,0]
    v=p*q
    return np.divide(v,v.sum(1,keepdims=True),out=np.full_like(v,1/v.shape[1]),where=v.sum(1,keepdims=True)>0)
