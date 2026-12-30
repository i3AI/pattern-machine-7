"""One lifelong stream per batch row. No domain or boundary inputs."""
import numpy as np
from .v1 import Unit
from .messages_v1 import Pair

class Lifetime:
    methods=('recent','sample','fixed','fast','last')
    def __init__(self,x,seeds):
        n=self.n=len(x)
        pairs=[Pair(a) for a in x]
        self.maps=[(np.stack([m.center for m in ms])[:,None],np.stack([m.encoder for m in ms]))
                   for ms in ([p.fast for p in pairs],[p.slow for p in pairs])]
        self.window=np.repeat(x[:,None,-20:],3,axis=1)
        assert np.allclose(self.address()[:,0],np.vstack([p.encode(a,np.array([len(a)]))[1] for p,a in zip(pairs,x)]))
        self.fast=Unit(n,8)
        for v in x.transpose(1,0,2):self.fast.step(v,v,np.ones(n,bool))
        for k,v in vars(self.fast).items():setattr(self.fast,k,np.repeat(v,4,axis=0))
        self.last=x[:,-1].copy()
        self.keys=np.zeros((n,3,256,8))
        self.values=np.zeros((n,3,256,4,8))
        self.stamps=np.full((n,3,256),-1)
        self.count=np.zeros(n,int)
        self.rng=[np.random.default_rng([int(s),301,1]) for s in seeds]
        self.run=np.full(n,20)
        self.err=np.ones((2,n,3,8))
        self.t=0

    def address(self):
        h=np.lib.stride_tricks.sliding_window_view(self.window[:,:,1:],4,axis=2)
        (a,b),(c,d)=self.maps
        z=(h.transpose(0,1,2,4,3).reshape(self.n,48,32)-a)@b
        return (z.reshape(self.n,3,4,4,8).mean(3).reshape(self.n,3,32)-c)@d

    def query(self):
        self.q=self.address()
        diff=self.keys-self.q[:,:,None]
        dist=np.einsum('ijkl,ijkl->ijk',diff,diff)
        dist[np.broadcast_to(np.arange(256)>=self.count[:,None,None],dist.shape)]=np.inf
        pick=dist.argpartition(15)[:,:,:16]
        ix=np.arange(self.n)[:,None,None],np.arange(3)[None,:,None],pick
        self.matches=self.stamps[ix]
        self.path=self.values[ix].sum(2)/self.count.clip(1,16)[:,None,None,None]

    def store(self):
        i=np.flatnonzero(self.run>=24)
        k=self.count[i]
        j=np.array([v if v<256 else self.rng[u].integers(v+1) for u,v in zip(i,k)],int)
        for m,slot in enumerate((k%256,j,k)):
            row=i[slot<256]
            ix=row,m,slot[slot<256]
            self.keys[ix]=self.q[row,m]
            self.values[ix]=self.window[row,m,-4:]
            self.stamps[ix]=self.t
        self.count[i]+=1

    def step(self,v,seen):
        if self.t%4==0:self.query()
        f=self.fast.forecast.reshape(self.n,4,8)
        out=np.concatenate((f,self.last[:,None]),axis=1)
        c=self.path[:,:,self.t%4]
        e=self.err+.0001
        w=e[0]/e.sum(0)
        w[self.count==0]=0
        out[:,:3]+=w*(c-f[:,:3])
        ok=seen&(self.count>0)
        loss=(np.stack((f[ok,:3],c[ok]))-v[ok,None])**2
        self.err[:,ok]+=.02*(loss-self.err[:,ok])
        done=np.where(seen[:,None,None],v[:,None],out[:,:4])
        self.last[seen]=v[seen]
        self.window[:,:,:-1]=self.window[:,:,1:]
        self.window[:,:,-1]=done[:,:3]
        self.fast.step(done.reshape(-1,8),np.repeat(v,4,axis=0),np.repeat(seen,4))
        self.run=np.where(seen,self.run+1,0)
        self.t+=1
        if self.t%4==0:self.store()
        return out,f,c,w
