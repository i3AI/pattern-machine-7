import numpy as np
from pm7.integrated.r496.trust import Trust

class Bank:
    def __init__(self,n,source):
        self.base=Trust(n)
        self.source=source
        self.G=np.zeros_like(self.base.G)
        self.C=np.zeros_like(self.base.C)
        self.bank=np.zeros((16,n,8,81))
        self.born=np.full(16,-1)
        self.err=np.ones((2,17,len(source)))
    def tick(self,x,u,y):
        t=self.base.i
        B=self.base.s.B
        raw,_,_=self.base.tick(x,u,y)
        f=self.base.X[:,t%64]
        target=self.base.Y[:,t%64]
        self.G+=f[:,:,None]*f[:,None,:]
        self.C+=f[:,:,None]*target[:,None,:]
        n=len(self.source)
        ix=np.where(self.born>=0)[0]
        live=np.r_[0,ix+1]
        valid=np.r_[True,t-self.born[ix]>=2048]
        pred=[*raw[[0,1,3],:n]]
        if len(ix):
            A=self.bank[ix]
            own=np.einsum('knij,nj->kni',A[:,:n],f[:n])
            other=np.einsum('knij,nj->kni',A[:,self.source],f[:n])
            snaps=np.einsum('nij,dknj->dkni',B[:n],np.stack([own,other]))
            forecasts=np.concatenate([np.broadcast_to(pred[2],(2,1,n,8)),snaps],axis=1)
        else:
            forecasts=np.broadcast_to(pred[2],(2,1,n,8))
        weights=(self.err[:,live]+1e-8)**-8*valid[None,:,None]
        weights/=weights.sum(1,keepdims=True)
        blends=(weights[:,:,:,None]*forecasts).sum(1)
        out=np.stack(pred+[forecasts[0,valid].mean(0),blends[1],blends[0]])
        self.err[:,live]+=(np.nanmean((forecasts-y[:n])**2,axis=-1)-self.err[:,live])/64
        if (t+1)%1024==0:
            j=(t//1024)%16
            self.bank[j]=np.linalg.solve(self.G+np.eye(81),self.C).swapaxes(1,2)
            self.born[j]=t+1
            self.err[:,j+1]=self.err[:,0]
            self.G.fill(0);self.C.fill(0)
        return out,weights,forecasts
