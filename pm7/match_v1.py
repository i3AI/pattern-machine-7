"""Forward and backward messages from independently fitted rule predictors."""
import numpy as np
from .bank_v1 import Bank

class Match:
    methods=('aggregate','mean','match','search')
    def __init__(self,capacity):
        self.bank=Bank('grow',capacity=capacity)
        self.reverse=Bank('identity',capacity=capacity)

    def learn(self,x,y):
        j=self.bank.learn(x,y)
        self.reverse.learn(y,x,j)
        return j

    def predict(self,x,y,q,check=False):
        a,b=self.bank.maps(),self.reverse.maps()
        k=len(a)
        def message(t):
            t=t.reshape(len(t),k,-1)
            return t/np.maximum(np.linalg.norm(t,axis=2,keepdims=True),1e-12)
        f=message(x[:,None]@a)
        r=message(y[:,None]@b)
        def score(u,v):
            pool=v.transpose(0,2,1)@v
            return ((u@pool)*u).sum(-1)
        left,right=score(f,r),score(r,f)
        def choose(l,h):return np.column_stack((l.argmax(1),h.argmax(1)))
        agg=choose(left,right)
        mean=choose((f*r.sum(1,keepdims=True)).sum(-1),(r*f.sum(1,keepdims=True)).sum(-1))
        dots=f@r.transpose(0,2,1)
        if check:
            assert np.allclose(left,(dots**2).sum(2)) and np.allclose(right,(dots**2).sum(1))
        def pair(scores):
            best=scores.reshape(len(x),-1).argmax(1)
            return np.column_stack((best//k,best%k))
        match=pair(dots)
        products=(a[:,None]@a[None]).reshape(-1,6,6)
        search=pair(-((x[:,None]@products-y[:,None])**2).mean((2,3)))
        paths=np.stack([agg,mean,match,search],axis=1)
        out=(q[:,None,None]@a[paths[:,:,0]]@a[paths[:,:,1]])[:,:,0]
        return paths,out,dots,left,right
