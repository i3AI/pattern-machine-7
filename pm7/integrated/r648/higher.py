import numpy as np
from pm7.integrated.r644.ground import Map,sufficient,solve
class Higher:
    def __init__(self,k):
        rng=np.random.default_rng([648,k,3])
        self.proj=[rng.normal(size=(n,32))/np.sqrt(n) for n in (512,128,512)]
        self.maps=[Map(33) for _ in self.proj]
        for m in self.maps:m.W=np.zeros((33,512))
        self.P=np.tile(np.eye(17),(32,1,1));self.W=np.zeros((32,17,16))
        self.hist=[]
    def encode(self,F,x,y):
        A=F.reshape(32,16)
        z=[np.r_[v.ravel()@p,1.] for v,p in zip([A,y,x[:,:,None]*y[:,None,:]],self.proj)]
        return A,z,np.column_stack([A,np.ones(32)])
    def forecast(self,record):
        A,z,B=record
        pred=[(v@m.W).reshape(32,4,4) for v,m in zip(z,self.maps)]
        local=(B[:,None]@self.W).reshape(32,4,4)
        old=self.hist[-96][1][0] if len(self.hist)>=96 else z[0]
        return np.stack([pred[0],A.reshape(32,4,4),pred[1],pred[2],local,(old@self.maps[0].W).reshape(32,4,4)])
    def add(self,record):
        A,z,B=record
        if len(self.hist)>=32:
            _,old,b=self.hist[-32]
            for v,m in zip(old,self.maps):m.add(v,A.ravel())
            w=(self.P@b[:,:,None])[:,:,0]
            gain=w/(1+(w*b).sum(1,keepdims=True))
            self.P-=gain[:,:,None]*w[:,None,:]
            self.W+=gain[:,:,None]*(A-(b[:,None]@self.W)[:,0])[:,None,:]
        self.hist=(self.hist+[record])[-96:]

def read(u,a,x,y,q,F):
    L=u.ties[a].routing()[0]
    s=solve(L.astype(float)@sufficient(x,y))
    forecast=(s[:,None,:]@F)[:,:,0].reshape(len(F),128)
    out=(forecast@u.translate[1-a][0].W).reshape(len(F),32,4)
    _,idx,ok=u.ties[1-a].routing()
    return (q*out[:,idx]).sum(2)*ok,s
