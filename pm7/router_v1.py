"""Two bounded context models. Routing decisions use only current and past readings."""
import numpy as np
from copy import deepcopy
from .lifetime_v2 import Lifetime

class Router:
    def __init__(self,sequence):
        self.sequence=sequence
        self.buffer=[]
        self.models=[]
        self.recruit=-1
        self.history=np.zeros((2,4,8))

    def fit(self):
        data=np.concatenate(self.buffer,1)
        I=np.eye(8)
        a=data[:,:-1]
        b=data[:,1:]
        at=a.transpose(0,2,1)
        F=np.linalg.solve(I+at@a,at@b) if self.sequence else np.zeros((2,8,8))
        r=b-a@F if self.sequence else data
        C=(I+r.transpose(0,2,1)@r)/r.shape[1]
        assert np.linalg.eigvalsh(C).min()>0
        self.models.append((F,np.linalg.inv(C),np.linalg.slogdet(C)[1].sum()))
        self.buffer=[]

    def choose(self,x,t):
        data=np.concatenate((self.history,x),1)
        self.history=data[:,-4:].copy()
        n=len(self.models)
        fitting=n==0 or (n==1 and self.recruit>=0)
        labels=np.full(64,n if fitting else 0)
        scores=np.zeros((64,2))
        if not fitting:
            for k,(F,P,ld) in enumerate(self.models):
                err=data[:,1:]-data[:,:-1]@F
                d=((err@P)*err).sum((0,2))
                energy=np.convolve(d,np.ones(4)/4,'valid')
                scores[:,k]=energy+ld
                if n==1 and np.any(energy>48):
                    first=int(np.argmax(energy>48))
                    labels[first:]=1
                    self.recruit=t+first
                    fitting=True
            if n==2:labels=scores.argmin(1)
        if fitting:
            self.buffer.append(x.copy())
            if len(self.buffer)==8:self.fit()
        return labels,scores

class Bank:
    def __init__(self,Q):
        self.units=[Lifetime(Q),Lifetime(Q)]
        self.past=[None,None]
    def predict(self,x,a,g,labels):
        z=np.empty((2,64,6));s=np.empty((2,64,8));p=np.empty((64,2))
        for j in np.unique(labels):
            net=deepcopy(self.units[j])
            past=self.past[j]
            X,A,G=(x,a,g) if past is None else tuple(np.concatenate([v,w],axis=-2 if v.ndim==3 else 0) for v,w in zip(past,(x,a,g)))
            m,q,f=net.step(X,A[:-64],G[:-64])
            mask=labels==j
            z[:,mask]=m[:,mask]
            s[:,mask]=q[:,mask]
            p[mask]=f[mask]
            if j==labels[-1]:
                self.units[j]=net
                self.past[j]=(X[:,-80:].copy(),A[-80:].copy(),G[-80:].copy())
        return z,s,p

class Scale:
    def __init__(self,Q):
        self.base=Lifetime(Q)
        self.C=np.tile(np.eye(8),(2,2,1,1))
        self.count=np.zeros(2)
        self.recent=[]
    def predict(self,X,A,G,t,labels):
        e,v=np.linalg.eigh(self.C/np.maximum(1,self.count)[:,None,None,None])
        W=(v/np.sqrt(e[:,:,None,:]))@v.transpose(0,1,3,2)
        def transform(x,idx):
            return np.einsum('rti,trij->rtj',x,W[idx])
        if t>=128:
            ix=np.arange(t-80,t-16)
            y=(A[ix,None,None]*G[ix[:,None]+np.arange(1,17)]).reshape(64,32)
            self.base.net.step(transform(X[:,ix],np.repeat(self.recent,64)[48:112]),X[:,ix+1],y)
        x=X[:,t:t+64]
        z,s,p=self.base.net.read(transform(x,labels))
        j=labels[-1]
        self.recent=(self.recent+[j])[-2:]
        self.count[j]+=64
        self.C[j]+=x.transpose(0,2,1)@x
        return z,s,p.reshape(64,16,2).sum(1)
