import numpy as np

def combine(p,l):
    return p*l/(p*l+(1-p)*(1-l))

class Net:
    def __init__(self,k):
        r=np.random.default_rng([688,k,1])
        self.N=np.full((3,6,24),2.)
        self.M=np.repeat(r.uniform(.8,1.2,(3,1,24)),6,1)
        self.R=np.ones(2);self.D=np.full(2,2.)
        self.p=np.full((6,16),.5);self.h=np.full(6,.2);self.last=np.full(16,.5)
    def block(self,data,train):
        c,b,l,h,y,reset,rate=data[:7]
        P,A,B=self.M/self.N
        u=P[:,c];a=A[:,b];d=B[:,b]
        r=(self.R/self.D)[h];light=np.where(l>0,r,1-r)
        H=np.broadcast_to(self.h[:,None,None],u.shape).copy()
        H[3]=np.arange(16)[:,None]%8==0;H[4]=reset;H[5]=rate
        before=np.empty_like(u);prior=np.empty_like(u);post=np.empty_like(u)
        for t in range(16):
            self.p[2]=np.roll(self.p[2],1)
            before[:,t]=self.p
            q=prior[:,t]=self.p*(1-H[:,t])+H[:,t]*u[:,t]
            self.p=post[:,t]=np.where(y[t]>0,combine(q,a[:,t]/(a[:,t]+d[:,t])),combine(q,(1-a[:,t])/(2-a[:,t]-d[:,t])))
        raw=prior*a+(1-prior)*d
        local=u[0]*a[0]+(1-u[0])*d[0]
        last=np.vstack([self.last,np.where(y[:-1]>0,.75,.25)])
        self.last=np.where(y[-1]>0,.75,.25)
        pred=np.concatenate([combine(raw,light),np.stack([combine(local,light),light,(raw[0]+light)/2,combine(last,light)])])
        if train:
            gamma=post.copy();pos=np.empty_like(gamma);neg=np.empty_like(gamma)
            for t in range(15,-1,-1):
                f=gamma[:,t]/prior[:,t];g=(1-gamma[:,t])/(1-prior[:,t])
                pos[:,t]=H[:,t]*u[:,t]*f
                neg[:,t]=H[:,t]*(1-u[:,t])*g
                if t:gamma[:,t-1]=before[:,t]*(pos[:,t]+neg[:,t]+(1-H[:,t])*f)
            w=np.stack([pos+neg,gamma,1-gamma])
            mass=np.stack([pos,gamma*(y>0),(1-gamma)*(y>0)])
            ix=np.stack([c,b,b])[:,None]+24*np.arange(18).reshape(3,6,1,1)
            for counts,delta in [(self.M,mass),(self.N,w)]:
                counts+=np.bincount(ix.ravel(),delta.ravel(),432).reshape(counts.shape)
            self.h[[0,2]]+=.2*((pos+neg).mean((1,2))-self.h)[[0,2]]
            self.R+=np.bincount(h.ravel(),(l==y).ravel(),2);self.D+=np.bincount(h.ravel(),minlength=2)
        return pred,(u,a,d,H,before,prior,post,raw,last)

