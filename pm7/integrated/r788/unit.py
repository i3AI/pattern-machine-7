import numpy as np
from pm7.integrated.r785.unit import Reader
from pm7.integrated.r786.unit import P

class Relation:
    def __init__(self):
        self.stats=np.zeros((6,256))
        self.sum=np.zeros(16);self.count=np.zeros(16)
    def step(self,a,values,forecast,h,r):
        I=np.arange(h-1,64-h,h);K=np.arange(len(I))[:,None]
        seen=np.zeros((64,16));m=np.zeros_like(seen)
        seen[np.arange(64)[:,None],a]=2*values-1;m[np.arange(64)[:,None],a]=1
        A=a[I];X=seen[I[:,None],A];F=2*forecast[I+h,:,int(h==4)*2][K,A]-1
        ix=np.sort(A[:,P],axis=2);ix=ix[:,:,0]*16+ix[:,:,1]
        prod=X[:,P].prod(2);base=F[:,P].prod(2)
        n,sx,sr,xx,xr,sy=self.stats[:,ix]
        mu=sx/(n+4);bias=sr/(n+4)
        gain=(xr-mu*sr)/(xx-sx*mu+4)*(prod-mu)
        picks=[]
        for u in [abs(self.sum/(self.count+4))[A],r.random(A.shape),abs(X)]:
            pick=u.argsort(1)[:,-2:]
            picks.append((np.sort(pick,axis=1)[:,None,:]==P).all(2))
        out=np.stack([*(base+bias+gain*b for b in picks),base+bias+gain,base+bias,base,sy/(n+4)],1).clip(-1,1)
        y=seen[(I+h)[:,None],A];ok=m[(I+h)[:,None],A]
        z=X*(y-F)*ok
        np.add.at(self.sum,A,z*(z.sum(1,keepdims=True)-z))
        np.add.at(self.count,A,ok*(ok.sum(1,keepdims=True)-ok))
        target=y[:,P].prod(2);keep=ok[:,P].prod(2);err=target-base
        for s,v in zip(self.stats,[keep,prod,err,prod**2,prod*err,target]):
            np.add.at(s,ix,v*keep)
        return I,out,F,np.stack(picks,1).argmax(2)
