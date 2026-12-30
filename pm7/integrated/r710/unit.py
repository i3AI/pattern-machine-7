import numpy as np
from pm7.integrated.r708.unit import Fit,features
class Gate:
    def __init__(self):
        self.n=0;self.total=0.;self.sq=0.
    def active(self):
        return self.n>=32 and self.total>2*np.sqrt(self.sq)
    def record(self,d):
        self.n+=len(d);self.total+=d.sum();self.sq+=d@d
class Unit:
    def __init__(self,n,dynamic):
        self.up=Unit(n-1,dynamic) if n else None
        self.dynamic=dynamic
        self.gate=Gate()
        self.prev=np.zeros(8);self.hold=np.zeros(8)
        self.last=np.r_[1.,np.zeros(16)]
        self.buffer=np.empty((0,8))
        self.pending=None
        self.fast=Fit(9,8);self.slow=Fit(17,8)
        self.means=np.zeros((n,8))
    def flags(self):
        return [] if self.up is None else [int(self.gate.active())]+self.up.flags()
    def step(self,x):
        f=features(x)
        own=f@self.fast.w
        alt=own
        cue=np.zeros_like(x)
        trail=np.empty((len(x),0))
        if self.up is not None:
            passed=self.gate.active() or not self.dynamic
            a=np.vstack([self.buffer,x]);n=len(a)//4
            z=a[:n*4].reshape(n,4,8).mean(1)
            emitted,_,upper=self.up.step(z)
            j=(np.arange(1,len(x)+1)+len(self.buffer))//4
            self.buffer=a[4*n:].copy()
            ret=np.vstack([self.hold,emitted])
            cue=ret[j];self.hold=ret[-1].copy()
            table=np.vstack([self.means.reshape(1,-1),np.column_stack([z,upper])])
            trail=table[j];self.means=table[-1].reshape(-1,8).copy()
            joint=features(x,cue)
            alt=joint@self.slow.w
            if len(x):
                pred=np.stack([own,alt],1)
                last=pred[:-1] if self.pending is None else np.concatenate([self.pending[None],pred[:-1]])
                target=x[-len(last):] if len(last) else x[:0]
                err=((last-target[:,None])**2).mean(2)
                self.gate.record(err[:,0]-err[:,1])
                self.pending=pred[-1].copy()
            self.slow.update(np.vstack([self.last,joint])[:-1],x)
            if len(x):self.last=joint[-1].copy()
            if not passed:alt=own;cue=np.zeros_like(x)
        self.fast.update(features(np.vstack([self.prev,x])[:-1]),x)
        if len(x):self.prev=x[-1].copy()
        return alt,cue,trail
class Net:
    def __init__(self):
        self.units=[Unit(3,True)]+[Unit(j,False) for j in range(1,4)]
        self.fit=[Fit(w,16) for w in (17,9,17,17,17,33)]
        self.ext=[Gate() for _ in range(3)]
    def issue(self,h):
        local=self.units[0].flags()
        ext=[int(g.active()) for g in self.ext]
        vals=[u.step(h) for u in self.units]
        x=[features(h,vals[0][1]),features(h)]+[features(h,v[1]) for v in vals[1:]]+[features(h,vals[-1][2])]
        p=[a@f.w for a,f in zip(x,self.fit)]
        k=1+int(np.cumprod(ext).sum())
        return np.stack(p+[p[k]],axis=1),x+[x[k]],local,ext
    def learn(self,y,o):
        p,x,_,_=o
        sl=slice(8,27)
        err=((p[sl,1:5,8:]-y[sl,None,8:])**2).mean(2)
        for j,g in enumerate(self.ext):g.record(err[:,j]-err[:,j+1])
        for f,v in zip(self.fit,x):f.update(v[sl],y[sl])
