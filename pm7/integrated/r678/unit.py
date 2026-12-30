import numpy as np
class Population:
    def __init__(self,k,n):
        self.n=n;r=np.random.default_rng([678,k,1])
        S=r.normal(size=(24,24))[:n];S/=np.linalg.norm(S,axis=1,keepdims=True)
        self.S=np.repeat(S[None],6,0)
        self.W=np.repeat(r.normal(0,.05,(1,24,24,2))[:,:n,:n],6,0)
        self.score=np.zeros(self.W.shape[:-1]);self.corr=np.zeros_like(self.W[0])
        self.rng=np.random.default_rng([678,k,n,5])
        first=self.rng.random((n,n)).argsort(1)[:,:2]
        self.active=np.zeros_like(self.score,dtype=bool)
        np.put_along_axis(self.active,np.broadcast_to(first,(6,n,2)),True,axis=2)
        self.active[4]=True
    def issue(self,x,told):
        pr=self.rng.random((self.n,self.n))
        self.active[3]=False;np.put_along_axis(self.active[3],pr.argsort(1)[:,:2],True,axis=1)
        self.active[5]=told
        probe=np.where(self.active,2,pr).argmin(2)
        contacts=self.active.copy();np.put_along_axis(contacts[:4],probe[:4,:,None],True,axis=2)
        z=np.einsum('tnd,mnd->mtn',x,self.S)
        p=np.stack([z@(self.W[:,:,:,l]*self.active).transpose(0,2,1) for l in (0,1)],3)
        return z,p,contacts,probe
    def learn(self,x,v,target,sign,t):
        z,p,contact,probe=v
        e=target[None]-p
        def cross(a,b):
            return np.stack([a[:,:,:,l].transpose(0,2,1)@b for l in (0,1)],3)
        C=cross(e,z)/len(x);var=np.mean(z*z,1)[:,None,:,None]
        g=C-(~self.active)[:,:,:,None]*var*self.W
        utility=((g+.5*var*self.W)*self.W).sum(3)
        self.score+=.25*contact*(utility-self.score)
        self.corr+=.25*contact[1,:,:,None]*(cross(target[None],z[1:2])[0]/len(x)-self.corr)
        self.score[1]=np.linalg.norm(self.corr,axis=2)
        # Sum the individual loss differences analytically and divide by the private signed perturbation.
        cw=self.W*contact[:,:,:,None]
        credit=sum(e[:,:,:,l]@cw[:,:,:,l] for l in (0,1))
        sq=(cw*cw).sum(3)
        credit-=z*(sq*(~self.active)).sum(1)[:,None]
        credit-=.05*sign[None]*sq.sum(1)[:,None]
        credit/=np.sqrt(np.maximum(1,contact.sum(1)))[:,None]
        for w,d in [(self.S,np.einsum('tnd,mtn->mnd',x,credit)/len(x)),(self.W,g*contact[:,:,:,None])]:
            w+=d*np.minimum(.04,.2/np.maximum(np.linalg.norm(d,axis=-1,keepdims=True),1e-12))
        self.S/=np.linalg.norm(self.S,axis=2,keepdims=True)
        for i in range(3 if t<128 else 2):
            j=np.arange(self.n);b=probe[i];a=np.where(self.active[i],self.score[i],np.inf).argmin(1)
            swap=self.score[i,j,b]>self.score[i,j,a]
            self.active[i,j[swap],a[swap]]=False;self.active[i,j[swap],b[swap]]=True
