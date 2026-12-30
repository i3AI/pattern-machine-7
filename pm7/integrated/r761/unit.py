import numpy as np
from pm7.integrated.r757.unit import VectorBelief

def learner(d,o):
    b=VectorBelief(np.eye(d));b.b=np.zeros((d,o));return b

def block(b,x,y):
    # Information form of independent scalar updates, solved at block end.
    if not hasattr(b,'gram'):
        b.gram=np.eye(x.shape[-1])*.5;b.cross=np.zeros_like(b.b)
    b.gram+=x.T@x;b.cross+=x.T@y
    b.b=np.linalg.solve(b.gram,b.cross)

def patch(x):
    p=np.pad(x,[(0,0)]*(x.ndim-1)+[(1,1)])
    return np.stack([p[...,i:i+14] for i in range(3)]+[np.ones_like(x)],-1)

def lower(x):
    X=patch(x[:-1]);T=X.swapaxes(-1,-2)
    return np.linalg.solve(T@X+.5*np.eye(4),T@x[1:,:,None])[...,0]

class Unit:
    def __init__(self):
        self.slow=[learner(5,4) for _ in range(2)]
        self.raw=[learner(7,1) for _ in range(2)]
        self.extra=[learner(8,1) for _ in range(2)]
    def read(self,x,train):
        f=lower(x);maps=np.empty((11,2,2,4))
        for t in range(11):
            if train and t:
                for b,i,j in zip(self.slow,[t-1,t],[t,t-1]):
                    b.step(np.r_[f[i],1.][None],f[j,None])
            for i,b in enumerate(self.slow):
                u=f[t]
                for h in range(2):
                    u=np.r_[u,1.]@b.b;maps[t,h,i]=u
        if train:
            for b,i,j in zip(self.slow,[10,11],[11,10]):b.step(np.r_[f[i],1.][None],f[j,None])
        current=x[1:12];X=np.concatenate([patch(x[:11])[:,:,:3],patch(current)],-1)
        v=np.repeat(current[:,None],3,axis=1);out=[]
        for h in range(2):
            g=np.concatenate([maps[:,h],f[:11,None]],axis=1)
            v=np.einsum('nmci,nmi->nmc',patch(v),g).clip(0,1)
            Z=np.concatenate([X,v[:,0,:,None]],-1)
            flat=(X@self.raw[h].b).clip(0,1);plus=(Z@self.extra[h].b).clip(0,1)
            out.append(np.concatenate([v,current[:,None],flat.transpose(0,2,1),plus.transpose(0,2,1)],1))
            if train:
                y=x[2+h:13+h].reshape(-1,1)
                for b,A in [(self.raw[h],X),(self.extra[h],Z)]:block(b,A.reshape(len(y),-1),y)
        return np.stack(out,1),maps,f
