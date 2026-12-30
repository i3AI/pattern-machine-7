import numpy as np
class Bank:
    def __init__(self,n,d,o):
        self.G=np.tile(.001*np.eye(d),(n,1,1))
        self.C=np.zeros((n,d,o));self.W=self.C.copy()
        self.last=-1;self.size=0
    def learn(self,X,Y):
        pred=X@self.W[:self.size]
        err=((pred-Y)**2).sum((1,2))/max(1e-9,(Y**2).sum())
        if self.size<len(self.W) and (not self.size or err.min()>.35):
            i=self.size;self.size+=1
        else:i=int(np.argmin(err+.15*(np.arange(self.size)!=self.last)))
        self.G[i]+=X.T@X;self.C[i]+=X.T@Y
        self.W[i]=np.linalg.solve(self.G[i],self.C[i])
        self.last=i
        return i
class Stack:
    def __init__(self):
        self.low=Bank(12,9,1);self.high=Bank(6,12,12);self.pool=Bank(1,12,12)
        self.eye=np.eye(12);self.table=np.zeros((12,12,12))
        self.prev=-1;self.lag=np.zeros(12)
    def issue(self,X,I,y):
        n=self.low.size;last=self.low.last
        F=(X@self.low.W)[...,0]
        base=(np.arange(12)<n)/max(n,1)
        def prior(w):
            a=w.clip(min=0)*(base>0)
            return .85*a/a.sum()+.15*base if a.sum()>0 else base
        live=prior(self.high.W[self.high.last,last])
        priors=np.stack([live,base,prior(self.pool.W[0,last]),self.lag if self.lag.sum() else base,prior(self.table[self.prev,last])])
        self.lag=live
        post=priors*np.exp(-np.sum((F[:,I]-y)**2,1)/.08)
        post/=np.maximum(post.sum(1,keepdims=True),1e-200)
        local=X@np.linalg.solve(X[I].T@X[I]+.002*len(I)*np.eye(9),X[I].T@y)
        return np.stack([np.vstack([priors@F,np.zeros(len(X))]),np.vstack([post@F,local])]),priors,post
    def update(self,X,y):
        j=self.low.last;i=self.low.learn(X,y[:,None])
        if j>=0:
            if self.prev>=0:self.table[self.prev,j,i]+=1
            self.prev=j
            for bank in (self.high,self.pool):bank.learn(self.eye[[j]],self.eye[[i]])
        return i,self.high.last
