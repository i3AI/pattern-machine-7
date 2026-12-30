"""Predict a lower message from current evidence and preceding context."""
import numpy as np

class Map:
    def __init__(self,d,k):
        self.xx=np.zeros((d,d));self.xy=np.zeros((d,k));self.n=0
        self.w=self.xy.copy()
    def update(self,x,y):
        self.n+=len(x)
        self.xx+=x.T@x;self.xy+=x.T@y
        self.w=np.linalg.solve(self.xx+.001*self.n*np.eye(len(self.xx)),self.xy)

def join(x,h):
    return np.column_stack([x,(x[:,:,None]*h[:,None,:]).reshape(len(x),-1)])

class Downward:
    def __init__(self):
        self.maps=[Map(d,4) for d in (12,68,4,3)]
        self.decoders=[Map(8,1) for _ in range(4)]
        self.device=Map(4,1)
    def features(self,x,h,g):
        return [join(x,h),join(x,g),x,np.column_stack([np.ones(len(x)),h])]
    def predict(self,x,h,g,wrong):
        designs=self.features(x,h,g)
        return np.stack([v@m.w for v,m in zip(designs,self.maps)]+[join(x,wrong)@self.maps[0].w],1)
    def read(self,z,cmd,a):
        out=[]
        for j,m in enumerate(self.decoders):
            base=cmd[:,j]@m.w[:4,0]
            slope=cmd[:,j]@m.w[4:,0]
            out.append(base[:,None,:]+z[:,:,j,None]*slope[:,None,:])
        return np.stack(out,2),a[:,None]*(z@self.device.w[:,0])
    def learn(self,x,h,g,z,cmd,obs,a,target):
        for v,m in zip(self.features(x,h,g),self.maps):m.update(v,z)
        for j,m in enumerate(self.decoders):
            u=cmd[:,j].reshape(-1,4)
            m.update(join(u,np.repeat(z[:,j,None],cmd.shape[2],axis=0)),obs[:,j].reshape(-1,1))
        if target is not None:self.device.update(a[:,None]*z,target[:,None])
