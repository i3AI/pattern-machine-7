"""Reconstruction of 302's two-rate experiment from protocol and pm7.v1."""
import numpy as np
from .v1 import Unit

class Context:
    methods=['loop','observed','pool','message','fast','last']
    def __init__(self,n):
        self.n=n
        self.fast=Unit(4*n,8)
        self.fast.inv=np.tile(np.eye(49),(4*n,1,1))
        self.fast.weights=np.zeros((4*n,49,8))
        self.slow=Unit(2*n,8)
        self.plain=Unit(n,8)
        self.last=np.zeros((n,8))
        self.ctx=np.zeros((n,4,2))
        self.total=np.zeros((n,4,8))
        self.valid=np.ones(n,bool)
        self.t=0
    def step(self,y,seen):
        n=self.n
        p=self.fast.forecast.reshape(n,4,8)
        out=np.concatenate([p,self.plain.forecast[:,None],self.last[:,None]],1)
        z=np.where(seen[:,None,None],y[:,None],out)
        self.total+=np.stack([p[:,0],z[:,1],z[:,2],p[:,3]],1)
        self.valid&=seen;self.t+=1
        if self.t%4==0:
            m=self.total/4
            a=m[:,:2].reshape(-1,8)
            m[:,:2]=self.slow.step(a,a,np.repeat(self.valid,2)).reshape(n,2,8)
            self.ctx=np.stack([m.mean(2),(m*m).mean(2)],2)
            self.valid.fill(True);self.total.fill(0)
        u=self.fast
        if u.features is not None:
            ix=np.flatnonzero(np.repeat(seen,4))
            x=u.features[ix];cov=u.inv[ix];w=u.weights[ix]
            v=(cov@x[...,None])[...,0]
            gain=v/(1+(v*x).sum(1,keepdims=True))
            err=np.repeat(y,4,axis=0)[ix]-(x[:,None,:]@w)[:,0]
            u.weights[ix]=w+gain[:,:,None]*err[:,None,:]
            u.inv[ix]=cov-gain[:,:,None]*v[:,None,:]
        now=z[:,:4].reshape(-1,8)
        a=np.column_stack([now,u.last]);c=self.ctx.reshape(-1,2)
        u.features=np.column_stack([a,np.ones(len(a)),a*c[:,:1],a*c[:,1:]])
        u.last=now
        u.forecast=(u.features[:,None,:]@u.weights)[:,0].clip(-1,1)
        self.plain.step(z[:,4],y,seen)
        self.last=z[:,5]
        return out
