import numpy as np
from pm7.integrated.r721.unit import Ridge
E=np.eye(16)
def norm(x):
    z=x.clip(min=0);s=z.sum(-1,keepdims=True)
    return np.divide(z,s,out=np.full_like(z,1/16),where=s>0)
def features(p):
    return np.concatenate([p,p*p,np.ones((*p.shape[:2],1))],2)
class Source:
    def __init__(self):
        self.hist=np.zeros(15,int);self.p=np.full((7,16),1/16)
        self.one=Ridge(97,16);self.far=Ridge(97,16)
        self.private=Ridge(17,1)
class Net:
    def __init__(self):
        self.sources=[Source() for _ in range(3)]
        self.shared=Ridge(17,1);self.raw=Ridge(17,1);self.now=Ridge(3,1)
    def issue(self,i,b,fresh):
        u=self.sources[i];a=np.r_[u.hist,b];t=np.arange(len(b))+15
        x=np.column_stack([E[a[t[:,None]-[0,1,2,3,7,15]]].reshape(len(b),96),np.ones(len(b))])
        p=norm(x@u.one.fit())
        h=np.vstack([u.p,p])[t[:112,None]-8-np.arange(8)].transpose(0,2,1)
        r=E[a[t[:112,None]-np.arange(8)]].transpose(0,2,1)
        z=features(h);g=features(r);m=features(h[:,:,:1])
        pairs=[(self.shared,z),(u.private,z),(self.raw,g),(self.now,m),(fresh,z)]
        y=[norm((v@model.fit())[:,:,0]) for model,v in pairs]
        preds=np.stack(y[:4]+[p[:112],norm(x[:112]@u.far.fit()),y[4]],1)
        return preds,h,(pairs,x,p)
    def learn(self,i,b,cache,y):
        u=self.sources[i];pairs,x,p=cache
        for w,v in pairs:w.add(v.reshape(-1,v.shape[-1]),y.reshape(-1,1))
        u.one.add(x[:112],E[b[1:113]]);u.far.add(x[:112],y)
        u.hist=b[-15:].copy();u.p=p[-7:].copy()

