import numpy as np
class Net:
    def __init__(self,k,n):
        self.n=n
        r=np.random.default_rng([690,k,n,1])
        self.V=np.repeat(r.normal(0,.1,(1,n,2)),4,0)
        self.V[1,:,1]=0.
        self.ix=n*np.arange(4)[:,None]
        self.table=np.zeros((n,n));self.count=self.table.copy()
    def learn(self,x,y,i,z):
        a=self.V[:,x];b=self.V[:,i]
        target=np.stack([y*z,y*z,y*np.roll(z,1),y*z])
        err=target-(a*b).sum(2);err[3]=0
        ids=np.concatenate([self.ix+x,self.ix+i],1).ravel()
        g=np.concatenate([b,a],1)*np.tile(err,(1,2))[:,:,None]
        u=np.stack([np.bincount(ids,h.ravel(),4*self.n) for h in g.transpose(2,0,1)],1).reshape(self.V.shape)*.04
        self.V+=u/np.maximum(1,np.linalg.norm(u,axis=2,keepdims=True)/.15)
        self.V/=np.maximum(1,np.linalg.norm(self.V,axis=2,keepdims=True))
        p=np.minimum(x,i),np.maximum(x,i)
        np.add.at(self.table,p,y*z);np.add.at(self.count,p,1)
    def query(self,mate):
        a=np.arange(self.n)
        p=np.minimum(a,mate),np.maximum(a,mate)
        return np.vstack([(self.V*self.V[:,mate]).sum(2),self.table[p]/np.maximum(1,self.count[p])])
