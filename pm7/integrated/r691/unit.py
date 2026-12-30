import numpy as np
class Net:
    def __init__(self,k):
        self.V=np.random.default_rng([691,k,1]).normal(0,.1,(14,7))
        self.init=self.V@self.V.T;self.flat=self.init.copy()
        self.s=np.full(2,2.);self.n=np.full(2,2.)
        self.m=np.zeros((8,16,14));self.avg=np.zeros((16,14))
        self.P=np.broadcast_to(self.init+.1*np.eye(14),(8,16,14,14)).copy()
    def issue(self,x,y,h):
        G=self.V@self.V.T
        C=np.repeat(G[None],8,0)
        C[4]=self.init;C[6]=self.flat;C[7]=np.eye(14)
        C+=.1*np.eye(14)
        self.m*=.8;self.P*=.64;self.P+=.36*C[:,None]
        self.m[5]=0;self.P[5]=C[5]
        records=[];lanes=np.arange(16)
        for j in range(2):
            ids=x[:,j];tag=h[:,j];v=self.s/self.n
            R=np.repeat(v[tag][None],8,0)
            R[1]=self.s.sum()/self.n.sum();R[2]=v[1-tag]
            c=self.P[:,lanes,ids,:]
            prior=self.m[:,lanes,ids]
            error=y[:,j]-prior;error[3]=y[:,j]
            gain=c/(R+c[:,lanes,ids])[:,:,None]
            records.append(np.stack([prior,R,gain[:,lanes,ids],error],2))
            self.m+=gain*error[:,:,None]
            self.P-=gain[:,:,:,None]*c[:,:,None,:]
        self.m[3]=np.clip(self.m[3],-1,1)
        self.avg=.8*self.avg+.2*self.m[5]
        p=np.concatenate([self.m[:6],self.avg[None],self.m[6:]])
        return p.clip(-1,1),.8*p.clip(-1,1),np.stack(records,2)
    def learn(self,x,y,h,clean):
        self.s+=np.bincount(h.ravel(),((y-clean)**2).ravel(),2)
        self.n+=np.bincount(h.ravel(),minlength=2)
        i,j=x.T;t=clean.prod(1)
        err=t-(self.V[i]*self.V[j]).sum(1)
        g=np.zeros_like(self.V)
        np.add.at(g,i,.04*err[:,None]*self.V[j])
        np.add.at(g,j,.04*err[:,None]*self.V[i])
        self.V+=g/np.maximum(1,np.linalg.norm(g,axis=1,keepdims=True)/.15)
        self.V/=np.maximum(1,np.linalg.norm(self.V,axis=1,keepdims=True))
        u=.04*(t-self.flat[i,j])
        np.add.at(self.flat,(i,j),u);np.add.at(self.flat,(j,i),u)
        d,V=np.linalg.eigh(self.flat);self.flat=(V*d.clip(0,14))@V.T
