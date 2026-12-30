"""Independent local slot selection with a common delayed-effect reader."""
import numpy as np
from .factors_v1 import Factors

class Parameter:
    def __init__(self,p):
        self.p=p.copy()
        self.m=np.zeros_like(p)
        self.v=np.zeros_like(p)
        self.t=0
    def update(self,d):
        self.t+=1
        self.m=.9*self.m+.1*d
        self.v=.999*self.v+.001*d*d
        self.p-=.02*(self.m/(1-.9**self.t))/(np.sqrt(self.v/(1-.999**self.t))+1e-8)

class Compose:
    def __init__(self,Q,mode):
        self.mode=mode
        self.groups=4 if mode=='whole' else 2
        self.C=np.tile(np.eye(8),(2,self.groups,1,1))
        self.n=np.zeros((2,self.groups))
        if mode=='dense':Q=np.pad(Q,((0,0),(0,2),(0,0)))
        slots=1 if mode=='dense' else self.groups
        self.w=[[Parameter(q) for _ in range(slots)] for q in Q]
        self.h=[[Parameter(np.zeros((6,8))) for _ in range(slots)] for _ in Q]
        self.b=[Parameter(np.zeros((6,32))) for _ in range(4 if mode=='whole' else 1)]
        self.unit=Factors(Q,'adaptive')
        self.white=None
    def prepare(self):
        e,v=np.linalg.eigh(self.C/np.maximum(1,self.n)[:,:,None,None])
        self.white=(v/np.sqrt(e[:,:,None,:]))@v.transpose(0,1,3,2)
    def local(self,j):
        return [j,j] if self.mode=='whole' else [j//2,j%2]
    def observe(self,x,pair):
        for j in np.unique(pair):
            for k,l in enumerate(self.local(j)):
                z=x[k,pair==j]
                self.n[k,l]+=len(z)
                self.C[k,l]+=z.T@z
    def bind(self,x,j):
        slots=self.local(j)
        z=x@self.white[[0,1],slots]
        if self.mode=='dense':
            z=np.concatenate((z,np.broadcast_to(np.eye(2)[slots,None,:],(2,z.shape[1],2))),2)
            slots=[0,0]
        w,h=[[p[k][s] for k,s in enumerate(slots)] for p in (self.w,self.h)]
        b=self.b[j if self.mode=='whole' else 0]
        self.unit.p=[np.stack([v.p for v in w]),np.stack([v.p for v in h]),b.p]
        return z,w,h,b
    def update(self,x,pair,target,y):
        for j in np.unique(pair):
            mask=pair==j
            z,w,h,b=self.bind(x[:,mask],j)
            dw,dh,db=self.unit.gradients(z,target[:,mask],y[mask])
            for k in range(2):
                w[k].update(dw[k])
                h[k].update(dh[k])
            b.update(db)
    def read(self,x,pair):
        n=len(pair)
        msg=np.empty((2,n,6));near=np.empty_like(x);effect=np.empty((n,2))
        for j in np.unique(pair):
            mask=pair==j
            z,*_=self.bind(x[:,mask],j)
            m,s,y=self.unit.read(z)
            msg[:,mask]=m
            near[:,mask]=s
            effect[mask]=y.reshape(-1,16,2).sum(1)
        return msg,near,effect
