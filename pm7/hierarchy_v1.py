"""Cumulative predictive response updates with a choice of output coordinates."""
import numpy as np

class Unit:
    def __init__(self,d,m,k):
        self.xx=np.zeros((d,d)); self.xy=np.zeros((d,m)); self.w=self.xy.copy()
        self.cross=np.zeros((d*m,d*m)); self.left=np.zeros(d*m); self.right=self.left.copy()
        self.last=None; self.n=0
        self.aligned=np.eye(d*m,k); self.ordered=self.aligned.copy()
    def observe(self,x,y,learn=True):
        forecast=x@self.w
        g=(x[:,:,None]*(y-forecast)[:,None,:]).reshape(len(x),-1)
        outputs=(g@self.aligned,g@self.ordered,g,forecast)
        if learn:
            self.n+=len(x)
            self.xx+=x.T@x; self.xy+=x.T@y
            self.w=np.linalg.solve(self.xx+.001*self.n*np.eye(len(self.xx)),self.xy)
            a=g if self.last is None else np.vstack([self.last,g])
            self.last=g[-1].copy()
            self.cross+=a[:-1].T@a[1:]
            self.left+=a[:-1].sum(0); self.right+=a[1:].sum(0)
            c=self.cross-np.outer(self.left,self.right)/(self.n-1)
            v=np.linalg.eigh(c+c.T)[1][:,::-1][:,:self.aligned.shape[1]]
            u,_,vt=np.linalg.svd(v.T@self.aligned)
            self.aligned=v@u@vt
            self.ordered=v*np.where((v*self.ordered).sum(0)<0,-1,1)
        return outputs

class Hierarchy:
    def __init__(self):
        self.lower=[Unit(4,1,1) for _ in range(8)]
        self.upper=Unit(4,4,2)
        self.tail=np.zeros((7,20))
    def observe(self,commands,readings,learn=True):
        states=[];forecasts=[]
        for unit,x,y in zip(self.lower,commands,readings):
            a,_,_,p=unit.observe(x,y,learn)
            states.append(a.reshape(-1,8).mean(1));forecasts.append(p.reshape(-1,8))
        z=np.column_stack(states)
        a,b,g,p=self.upper.observe(z[:,:4],z[:,4:],learn)
        h=np.vstack([self.tail,np.column_stack([a,b,g])])
        self.tail=h[-7:].copy()
        return np.lib.stride_tricks.sliding_window_view(h,8,axis=0).mean(2),z,p,np.stack(forecasts,1)
