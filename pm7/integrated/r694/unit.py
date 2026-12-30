import numpy as np
from pm7.integrated.r693.unit import Net as Base

class Net(Base):
    def __init__(self,k,mate):
        super().__init__(k)
        self.maps[:]=np.random.default_rng([694,k,1]).normal(0,.1,(2,14,7))
        self.one=self.maps[0,0].copy()
        self.mate=mate
        self.links=np.ones((16,16))-np.eye(16)-np.eye(16)[mate]
        self.V=np.random.default_rng([694,k,5]).normal(0,.1,(16,4))
        self.start=self.V.copy();self.profile=np.zeros((16,16))
    def upper(self,p):
        target=np.outer(p,p)*self.links
        self.profile+=target
        g=.04*(target-(self.V@self.V.T)*self.links)@self.V
        self.V+=g/np.maximum(1,np.linalg.norm(g,axis=1,keepdims=True)/.15)
        self.V/=np.maximum(1,np.linalg.norm(self.V,axis=1,keepdims=True))
    def query(self,p,x,y,h,rel,d):
        m=self.mate
        w=(self.V*self.V[m]).sum(1);init=(self.start*self.start[m]).sum(1)
        a=self.profile*self.links[m];b=a[m]
        dense=(a*b).sum(1)/np.maximum(1e-10,np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
        zero=np.zeros_like(w)
        q=(1+np.stack([w*p[m],zero,p,(p.sum()-p)/15,w*np.roll(p[m],1),init*p[m],zero,rel*p[m],d,dense*p[m]]))/2
        G=self.maps[0]@self.maps[0].transpose(0,2,1)
        P=G[0]+q[:,:,None,None]*(G[1]-G[0])+.1*np.eye(14)
        z=np.zeros((10,16,14));lanes=np.arange(16)
        R=(self.s/self.n)[h]
        for j in range(2):
            i=x[:,j];c=P[:,lanes,i,:]
            K=c/(c[:,lanes,i]+R[:,j])[:,:,None]
            z+=K*(y[:,j]-z[:,lanes,i])[:,:,None]
            P-=K[:,:,:,None]*c[:,:,None,:]
        return z.clip(-1,1),q,w,G,R,dense
