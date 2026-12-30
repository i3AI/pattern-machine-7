import numpy as np
class Net:
    def __init__(self,k):
        r=np.random.default_rng([692,k,1])
        self.maps=np.tile(r.normal(0,.1,(14,7)),(7,2,1,1))
        self.use=np.zeros(7,int);self.ids=np.arange(7)
        self.s=np.full(2,2.);self.n=np.full(2,2.)
        self.m=np.zeros((7,16,14))
        V=self.maps[0,0]
        self.P=np.broadcast_to(V@V.T+.1*np.eye(14),(7,16,14,14)).copy()
        self.score=np.zeros(2);self.peak=0.;self.both=False
        self.mu=np.zeros(14);self.proto=[];self.freeze=False
    def restore(self,old):
        self.maps[[4,6]]=old.maps[1]
        self.P[5]=old.P[1];self.m[5]=old.m[1]
        self.freeze=True
    def issue(self,x,y,h):
        V=self.maps[self.ids,self.use]
        C=V@V.transpose(0,2,1)+.1*np.eye(14)
        self.m*=.8;self.P*=.64;self.P+=.36*C[:,None]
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
        return p,.8*p,np.stack(records,2)
    def learn(self,x,y,h,clean):
        self.s+=np.bincount(h.ravel(),((y-clean)**2).ravel(),2)
        self.n+=np.bincount(h.ravel(),minlength=2)
        i,j=x.T;t=clean.prod(1)
        v=self.maps[0];pred=(v[:,i]*v[:,j]).sum(2)
        self.score=.8*self.score+.2*(t*t-(t-pred)**2).mean(1)
        self.peak=max(self.peak,self.score[0])
        if self.peak>=.08 and self.score[0]<0:self.both=True
        if self.both:self.use[0]=self.score.argmax()
        mean=np.bincount(x.ravel(),clean.ravel(),14)/np.maximum(1,np.bincount(x.ravel(),minlength=14))
        self.mu=.8*self.mu+.2*mean
        dist=[np.mean((p-self.mu)**2)**.5 for p in self.proto]
        if not dist or (len(dist)==1 and dist[0]>.35):
            self.use[2]=len(dist);self.proto.append(self.mu.copy())
        else:
            a=np.argmin(dist);self.use[2]=a
            self.proto[a]+=.1*(self.mu-self.proto[a])
        V=self.maps[self.ids,self.use]
        err=t-(V[:,i]*V[:,j]).sum(2)
        g=np.zeros_like(V)
        for l,u in [(i,j),(j,i)]:
            np.add.at(g,(self.ids[:,None],l),.04*err[:,:,None]*V[:,u])
        if self.freeze:g[6]=0
        V+=g/np.maximum(1,np.linalg.norm(g,axis=2,keepdims=True)/.15)
        V/=np.maximum(1,np.linalg.norm(V,axis=2,keepdims=True))
        self.maps[self.ids,self.use]=V
