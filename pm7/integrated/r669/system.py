from pm7.integrated.r667.system import Network
from pm7.integrated.r663.unit import Layer
import numpy as np
def new(n,o):return Layer(np.zeros((n,o)))
class System:
    def __init__(self,k,w):
        self.nets=[Network(k+200,w,0) for _ in range(2)]
        self.raw=[new(w,2) for _ in range(2)]
        self.maps=[[new(n,n) for _ in range(2)] for n in [6,w,4]]
    def predict(self,x,c,t):
        vals=[m.predict(x[:256]) for m in self.nets]
        z,f=vals[0][:2]
        if t==512:self.fixed=[v.w.copy() for v in self.maps[0]]
        R=np.column_stack([l.w for l in self.nets[0].fast])
        U=np.column_stack([l.w for l in self.raw])
        coords=c[:256,:4]
        now=np.stack([f,f*0,f,x[:256]@U,coords,coords*0],1)
        fut=[];latent=[]
        for a,W,M in [(z,R,[l.w for l in self.maps[0]]),(z,R,getattr(self,'fixed',[l.w for l in self.maps[0]])),(x[:256],U,[l.w for l in self.maps[1]]),(coords,np.eye(4),[l.w for l in self.maps[2]])]:
            v=np.stack([a@l for l in M],1);latent.append(v)
            fut.append(np.stack([v[:,i]@W[:,::2] for i in (0,1)],2).reshape(256,4))
        fut.insert(1,vals[1][1]);fut.append(coords*0)
        return vals,now,np.stack(fut,1),latent
    def update(self,t,x,c,vals,target,y,q):
        b=t//128%2
        for a,row in zip([x@self.nets[0].sender.w,x,c[:,:4]],self.maps):
            for h,l in zip((2,8),row):l.update(a[:256],np.sign(a[h:h+256]-a[:256]@l.w))
        l=self.raw[b];l.update(x[:256],np.sign(c[:256,2*b:2*b+2]-x[:256]@l.w))
        for u,v,d in zip(self.nets,vals,[c[:256,:4],target]):u.adapt(x[:256],v,t,d,y,q)
