import numpy as np
class Net:
    def __init__(self,k):
        r=np.random.default_rng([693,k,1])
        self.maps=np.tile(r.normal(0,.1,(2,14,7)),(3,1,1,1))
        self.q=np.full((3,16),.5)
        self.s=np.full(2,2.);self.n=np.full(2,2.)
        self.m=np.zeros((7,16,14));self.P=np.broadcast_to(np.eye(14),(7,16,14,14)).copy()
        self.history=np.zeros((8,16));self.tick=0;self.one=self.maps[0,0].copy()
    def issue(self,x,y,h,domain):
        self.q=1/112+(1-2/112)*self.q
        gram=self.maps@self.maps.transpose(0,1,3,2)
        C=np.empty_like(self.P)
        weights=np.stack([self.q[0],self.q[1],np.zeros(16),self.q[2],domain,np.roll(self.q[0],1),1-(self.history.mean(0)>.999).astype(float)])
        for m,a in enumerate([0,1,0,2,2,0,2]):
            C[m]=gram[a,0]+weights[m,:,None,None]*(gram[a,1]-gram[a,0])
        C[2]=self.one@self.one.T
        C+=.1*np.eye(14)
        self.m*=.8;self.P*=.64;self.P+=.36*C
        records=[];lanes=np.arange(16)
        for j in range(2):
            ids=x[:,j];tag=h[:,j];v=self.s/self.n
            R=np.repeat(v[tag][None],7,0)
            c=self.P[:,lanes,ids,:]
            prior=self.m[:,lanes,ids]
            error=y[:,j]-prior
            gain=c/(R+c[:,lanes,ids])[:,:,None]
            records.append(np.stack([prior,R,gain[:,lanes,ids],error],2))
            self.m+=gain*error[:,:,None]
            self.P-=gain[:,:,:,None]*c[:,:,None,:]
        p=self.m.clip(-1,1)
        return p,.8*p,np.stack(records,2),weights
    def learn(self,x,y,h,c,domain,train):
        i,j=x.T;t=c.prod(1)
        z=(self.maps[:,:,i]*self.maps[:,:,j]).sum(3)
        err=t-z
        ll=err[:,0]**2-err[:,1]**2;ll[1]=ll[1].mean()
        self.q=1/(1+(1-self.q)/self.q*np.exp(-ll))
        self.history[self.tick%8]=(abs(c)==1).mean(1);self.tick+=1
        if not train:return
        self.s+=np.bincount(h.ravel(),((y-c)**2).ravel(),2)
        self.n+=np.bincount(h.ravel(),minlength=2)
        q=self.q.copy();q[2]=domain
        delta=np.stack([1-q,q],1)*err
        V=np.concatenate([self.maps.reshape(6,14,7),self.one[None]])
        grad=np.vstack([delta.reshape(6,16),t-(self.one[i]*self.one[j]).sum(1)])
        g=np.zeros_like(V)
        for l,u in [(i,j),(j,i)]:
            np.add.at(g,(np.arange(7)[:,None],l),.04*grad[:,:,None]*V[:,u])
        V+=g/np.maximum(1,np.linalg.norm(g,axis=2,keepdims=True)/.15)
        V/=np.maximum(1,np.linalg.norm(V,axis=2,keepdims=True))
        self.maps=V[:6].reshape(3,2,14,7);self.one=V[6]
