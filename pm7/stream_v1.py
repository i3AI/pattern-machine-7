"""One input at a time. Only observed outcomes can switch the active predictor."""
import numpy as np
from .v1 import Unit

class Stream:
    def __init__(self,n):
        self.n=n
        self.i=np.arange(n)
        self.w=np.zeros((n,8,6,6))
        self.inv=np.tile(np.eye(6)/.05,(n,8,1,1))
        self.size=np.zeros(n,int)
        self.last=np.full(n,-1)
        self.count=np.zeros(n,int)
        self.t=0
        self.upper=Unit(n,8)
        self.buf=np.zeros((n,12,2,6))
        self.fill=np.zeros(n,int)

    def predict(self,x):
        y=(x[:,None,None]@self.w)[:,:,0]
        others=(np.arange(8)<self.size[:,None])&(np.arange(8)!=self.last[:,None])
        stay=y[self.i,self.last]
        uniform=others/others.sum(1,keepdims=True).clip(1)
        f=np.maximum(self.upper.forecast,0)*others
        mass=f.sum(1,keepdims=True)
        p=np.divide(f,mass,out=uniform.copy(),where=mass>0)
        hazard=np.where(self.size>1,(self.count+1)/(self.t+2),0)[:,None]
        def mix(weights):
            return stay+hazard*((weights[:,:,None]*y).sum(1)-stay)
        return np.stack((mix(p),mix(uniform),stay),1),p,y

    def observe(self,x,target,label=None):
        # label is used exclusively by the marked comparison.
        if label is None:
            error=(((x[:,None,None]@self.w)[:,:,0]-target[:,None])**2).mean(2)
            error[np.arange(8)>=self.size[:,None]]=np.inf
            slot=error.argmin(1)
            fit=error[self.i,slot]<=.02
        else:
            slot=label.copy()
            fit=np.ones(self.n,bool)
            self.size=np.maximum(self.size,slot+1)
        a=self.i[fit];ix=a,slot[a]
        p=self.inv[ix]
        v=(p@x[a,:,None])[:,:,0]
        gain=v/(1+(x[a]*v).sum(1,keepdims=True))
        self.w[ix]+=gain[:,:,None]*(target[a]-(x[a,None]@self.w[ix])[:,0])[:,None]
        self.inv[ix]-=gain[:,:,None]*v[:,None]
        self.fill[fit]=0
        u=self.i[~fit]
        self.buf[u,self.fill[u],0]=x[u]
        self.buf[u,self.fill[u],1]=target[u]
        self.fill[u]+=1
        new=self.i[(self.fill==12)&(self.size<8)]
        self.fill[self.fill==12]=0
        if len(new):
            h=self.buf[new,:,0];z=self.buf[new,:,1]
            ht=h.transpose(0,2,1)
            ix=new,self.size[new]
            self.inv[ix]=np.linalg.inv(ht@h+.05*np.eye(6))
            self.w[ix]=self.inv[ix]@(ht@z)
            slot[new]=self.size[new]
            self.size[new]+=1
            fit[new]=True
        changed=fit&(slot!=self.last)
        self.count+=changed&(self.last>=0)
        self.last[changed]=slot[changed]
        if changed.any():
            # Gather only active rows so non-events never advance the upper clock.
            u=Unit(changed.sum(),8)
            for k,val in vars(self.upper).items():
                if val is not None:setattr(u,k,val[changed])
            one=np.eye(8)[slot[changed]]
            u.step(one,one,np.ones(len(one),bool))
            for k,val in vars(u).items():
                if getattr(self.upper,k) is None:setattr(self.upper,k,np.zeros((self.n,val.shape[1])))
                getattr(self.upper,k)[changed]=val
        self.t+=1
        return changed
