import numpy as np

class Belief:
    def __init__(self,maps,limit=4):
        self.maps=np.asarray(maps).reshape(-1,8,8)
        self.limit=limit
        self.w=np.zeros((1,8,8));self.c=np.eye(8)[None]/8;self.p=np.ones(1)
        self.prior=np.stack([np.eye(8)/8]+[.02*np.eye(8)]*len(self.maps))

    def predict(self,x):
        # States are kept in descending order of posterior mass.
        proposals=np.concatenate([self.w,np.zeros((1,8,8)),self.w[0]@self.maps])
        cov=np.concatenate([self.c,self.prior])
        prior=np.r_[self.p*(51/52),np.full(len(self.prior),1/(52*len(self.prior)))]
        out=x@proposals
        z=cov@x;v=.04+z@x
        self.pending=proposals,cov,prior,out,z,v
        return prior@out

    def observe(self,y):
        w,c,p,out,z,v=self.pending
        e=y-out
        l=np.log(np.maximum(p,1e-300))-4*np.log(v)-.5*(e*e).sum(1)/v
        q=np.exp(l-l.max());q/=q.sum()
        fresh=q[len(self.p):].sum()
        i=np.argsort(-q,kind='stable')[:self.limit]
        self.p=q[i]/q[i].sum()
        gain=z[i,:,None]/v[i,None,None]
        self.w=w[i]+gain*e[i,None,:]
        self.c=c[i]-gain*z[i,None,:]
        self.pending=None
        return fresh,1-q[i].sum(),self.p[0]
