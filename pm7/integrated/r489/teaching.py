import numpy as np
from pm7.integrated.r487.sensing import Core
from pm7.integrated.r488.recursive import sign

def matrices(seed):
    rng=np.random.default_rng([seed,489])
    return [np.c_[rng.normal(size=(8,w))/np.sqrt(w),np.zeros(8)] for w in [16,16,40]]
def gradient(residual,W,V,h,x):
    g=np.nan_to_num(residual)/6
    d=np.einsum('bi,bij->bj',g,V[:,:,:8])*(1-h*h)
    return d[:,:,None]*x[:,None,:],g[:,:,None]*np.c_[h,np.ones(len(h))][:,None,:],np.einsum('bi,bij->bj',d,W)
def transmit(up,h,x):
    return np.einsum('bti,btj->bij',up[:,None,:8]*(1-h*h)/4,x)
class Unit:
    def __init__(self,W):
        self.W=W;self.V=np.zeros((len(W),8,9))
        self.h=np.zeros((len(W),8));self.p=self.h.copy()
        self.x=None
    def teach(self,y,freeze=0):
        if self.x is None:return np.zeros((len(y),self.W.shape[2]))
        dw,dv,g=gradient(self.p-y,self.W,self.V,self.h,self.x)
        self.W[:len(y)-freeze]-=.08*dw[:len(y)-freeze]
        self.V-=.08*dv
        return g
    def forward(self,z):
        self.x=np.c_[z,self.h,np.ones(len(z))]
        self.h=np.tanh(np.einsum('bij,bj->bi',self.W,self.x))
        self.p=np.einsum('bij,bj->bi',self.V[:,:,:8],self.h)+self.V[:,:,8]
        return self.h

class Network:
    def __init__(self,seeds):
        self.n=len(seeds)
        self.core=Core(self.n)
        f,s,b=map(np.stack,zip(*(matrices(k) for k in seeds)))
        self.fast=Unit(np.tile(f,(3,1,1)))
        self.slow=Unit(np.tile(s,(4,1,1)))
        self.wide=Unit(b);self.saved=None
    def block(self,v):
        n=self.n;y=sign(v)
        slow=np.stack([*np.split(self.slow.p,4),self.wide.p],1)
        fast=[];pri=[];measure=[];hidden=[];inputs=[]
        for i in range(4):
            fast.append(np.stack(np.split(self.fast.p,3),1))
            _,p,z=self.core.step(v[:,i]);pri.append(p);measure.append(z)
            self.fast.teach(np.tile(y[:,i],(3,1)),freeze=n)
            hidden.append(self.fast.forward(np.tile(np.clip(z,-1,1),(3,1))))
            inputs.append(self.fast.x[:n])
        h=np.stack(hidden,1);x=np.stack(inputs,1)
        senses=np.stack(measure,1);obs=np.clip(senses,-1,1)
        label=y.mean(1)
        g=self.slow.teach(np.tile(label,(4,1)))
        self.wide.teach(label)
        if self.saved is not None:self.fast.W[:n]-=.08*transmit(g[:n],*self.saved)
        self.saved=(h[:n],x)
        self.slow.forward(np.concatenate([h.mean(1),obs.mean(1)]))
        self.wide.forward(obs.reshape(n,32))
        return slow,np.stack(fast,1),np.stack(pri,1),senses,np.stack(np.split(h,3),2)
