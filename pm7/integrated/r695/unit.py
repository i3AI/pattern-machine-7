import numpy as np
from pm7.integrated.r693.unit import Net as Base

class Net(Base):
    def __init__(self,k,mate):
        super().__init__(k)
        self.maps[:]=np.random.default_rng([694,k,1]).normal(0,.1,(2,14,7))
        self.one=self.maps[0,0].copy()
        self.maps[:]=np.random.default_rng([695,k,1]).normal(0,.1,(2,14,7))
        self.one=self.maps[0,0].copy()
        self.mate=mate
        self.links=np.ones((16,16))-np.eye(16)-np.eye(16)[mate]
        self.V=np.random.default_rng([695,k,5]).normal(0,.1,(16,4))
        self.start=self.V.copy();self.profile=np.zeros((16,16))
    def upper(self,p):
        target=np.outer(p,p)*self.links
        self.profile+=target
        g=.04*(target-(self.V@self.V.T)*self.links)@self.V
        self.V+=g/np.maximum(1,np.linalg.norm(g,axis=1,keepdims=True)/.15)
        self.V/=np.maximum(1,np.linalg.norm(self.V,axis=1,keepdims=True))

class Panel:
    def __init__(self,k):
        self.maps=np.tile(np.random.default_rng([695,k,7]).normal(0,.1,(2,14,7)),(7,1,1,1))
    def update(self,q,x,c,train):
        i,j=x.T;target=c.prod(1)
        a=self.maps[:,:,i];b=self.maps[:,:,j]
        err=target-(a*b).sum(3)
        q=1/(1+(1/np.maximum(q,1e-12)-1)*np.exp(err[:,1]**2-err[:,0]**2))
        if train:
            q[4:6]=self.start[4:6]
            d=np.stack([1-q,q],1)*err
            g=np.zeros_like(self.maps)
            mi=np.arange(7)[:,None,None];si=np.arange(2)[None,:,None]
            for l,v in [(i,b),(j,a)]:
                np.add.at(g,(mi,si,l),.04*d[:,:,:,None]*v)
            self.maps+=g/np.maximum(1,np.linalg.norm(g,axis=3,keepdims=True)/.15)
            self.maps/=np.maximum(1,np.linalg.norm(self.maps,axis=3,keepdims=True))
        return q
    def test(self,x,c,y,R):
        q=np.full((len(self.maps),len(x[0])),.5)
        for t in range(8):q=self.update(q,x[t],c[t],False)
        G=self.maps@self.maps.transpose(0,1,3,2)
        P=G[:,0,None]+q[:,:,None,None]*(G[:,1,None]-G[:,0,None])+.1*np.eye(14)
        z=np.zeros(q.shape+(14,));lanes=np.arange(q.shape[1])
        for j in range(2):
            i=x[8,:,j];v=P[:,lanes,i,:]
            K=v/(v[:,lanes,i]+R[:,j])[:,:,None]
            z+=K*(y[:,j]-z[:,lanes,i])[:,:,None]
            P-=K[:,:,:,None]*v[:,:,None,:]
        return z.clip(-1,1),q

