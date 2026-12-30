import numpy as np
class Population:
    def __init__(self,k,n):
        self.n=n;r=np.random.default_rng([679,k,1])
        S=r.normal(size=(24,24))[:n];S/=np.linalg.norm(S,axis=1,keepdims=True)
        self.S=np.zeros((7,n,24));self.S[3]=S
        Q=r.normal(size=(24,8))[:n];self.S[[0,1,2,4,5,6],:,:8]=Q/np.linalg.norm(Q,axis=1,keepdims=True)
        self.h=np.zeros((7,n,8));self.d=self.h.copy()
        self.rate=np.full((7,n),.15)
        self.W=np.repeat(r.normal(0,.05,(1,24,24,2))[:,:n,:n],7,0)
        self.score=np.zeros(self.W.shape[:-1]);self.corr=np.zeros_like(self.W[0])
        self.rng=np.random.default_rng([679,k,n,5])
        first=self.rng.random((n,n)).argsort(1)[:,:2]
        self.active=np.zeros_like(self.score,dtype=bool)
        np.put_along_axis(self.active,np.broadcast_to(first,(7,n,2)),True,axis=2)
    def trace(self,x,truth):
        self.rate[4]=truth
        a=self.rate[:,:,None];b=np.sqrt(a*(2-a))
        H=[];D=[];h=self.h;d=self.d
        for y in x:
            d=(1-a)*d+a*(1-a)*((1-a)/b*y-h)
            h=(1-a)*h+b*y
            H.append(h);D.append(d)
        self.h=h;self.d=d
        return np.stack(H),np.stack(D)
    def issue(self,x,told):
        pr=self.rng.random((self.n,self.n))
        self.active[:5]=told
        probe=np.where(self.active,2,pr).argmin(2)
        contacts=self.active.copy();np.put_along_axis(contacts[5:],probe[5:,:,None],True,axis=2)
        z=np.einsum('tmnd,mnd->mtn',x,self.S)
        p=np.stack([z@(self.W[:,:,:,l]*self.active).transpose(0,2,1) for l in (0,1)],3)
        return z,p,contacts,probe
    def learn(self,x,v,target,sign,t,deriv):
        z,p,contact,probe=v
        e=target[None]-p
        def cross(a,b):
            return np.stack([a[:,:,:,l].transpose(0,2,1)@b for l in (0,1)],3)
        C=cross(e,z)/len(x);var=np.mean(z*z,1)[:,None,:,None]
        g=C-(~self.active)[:,:,:,None]*var*self.W
        utility=((g+.5*var*self.W)*self.W).sum(3)
        self.score+=.25*contact*(utility-self.score)
        # Sum the individual loss differences analytically and divide by the private signed perturbation.
        cw=self.W*contact[:,:,:,None]
        credit=sum(e[:,:,:,l]@cw[:,:,:,l] for l in (0,1))
        sq=(cw*cw).sum(3)
        credit-=z*(sq*(~self.active)).sum(1)[:,None]
        credit-=.05*sign[None]*sq.sum(1)[:,None]
        credit/=np.sqrt(np.maximum(1,contact.sum(1)))[:,None]
        for i in [0,2,5]:
            e=credit[i] if i!=2 else np.roll(credit[i],64,0)
            dc=np.einsum('tnd,nd->tn',deriv[:,i],self.S[i,:,:8])
            change=np.clip(.15*np.mean(e*dc,0),-.10,.10)
            logit=np.log(self.rate[i]/(1-self.rate[i]))+change
            self.rate[i]=np.clip(1/(1+np.exp(-logit)),.015,.8)
        for w,d in [(self.S,np.einsum('tmnd,mtn->mnd',x,credit)/len(x)),(self.W,g*contact[:,:,:,None])]:
            w+=d*np.minimum(.04,.2/np.maximum(np.linalg.norm(d,axis=-1,keepdims=True),1e-12))
        self.S/=np.linalg.norm(self.S,axis=2,keepdims=True)
        for i in [5,6]:
            j=np.arange(self.n);b=probe[i];a=np.where(self.active[i],self.score[i],np.inf).argmin(1)
            swap=self.score[i,j,b]>self.score[i,j,a]
            self.active[i,j[swap],a[swap]]=False;self.active[i,j[swap],b[swap]]=True
