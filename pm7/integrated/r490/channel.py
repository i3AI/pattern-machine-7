import numpy as np
from pm7.integrated.r487.sensing import Core
from pm7.integrated.r488.recursive import sign
def init(seed,w):
    rng=np.random.default_rng([seed,490,w])
    def mat(d):return np.c_[rng.normal(size=(w,d+w))/np.sqrt(d+w),np.zeros(w)]
    return mat(8),mat(8),mat(32),rng.normal(size=(8,32))

class Unit:
    def __init__(self,W):
        self.W=W;self.w=W.shape[1]
        self.V=np.zeros((len(W),8,self.w+1))
        self.h=np.zeros((len(W),self.w));self.p=np.zeros((len(W),8));self.x=None
    def step(self,z,y):
        if self.x is not None:
            g=np.nan_to_num(self.p-y)/6
            d=np.einsum('bi,bij->bj',g,self.V[:,:,:-1])*(1-self.h*self.h)
            self.W-=.08*d[:,:,None]*self.x[:,None,:]
            self.V[:,:,:-1]-=(.64/self.w)*g[:,:,None]*self.h[:,None,:]
            self.V[:,:,-1]-=(.64/self.w)*g
        self.x=np.c_[z,self.h,np.ones(len(z))]
        self.h=np.tanh(np.einsum('bij,bj->bi',self.W,self.x))
        self.p=np.einsum('bij,bj->bi',self.V[:,:,:-1],self.h)+self.V[:,:,-1]
        return self.p
class System:
    def __init__(self,seeds,w):
        a,b,c,self.proj=map(np.stack,zip(*(init(k,w) for k in seeds)))
        self.fast=Unit(a);self.slow=Unit(np.tile(b,(4,1,1)));self.full=Unit(c)
        self.core=Core(len(seeds))
        self.total=np.zeros((len(seeds),8));self.count=self.total.copy()
        self.msg=np.zeros((len(seeds),4,8));self.last=np.zeros((len(seeds),4,8))
    def block(self,v):
        slow=np.stack([*np.split(self.slow.p,4),self.full.p],1)
        msg=self.msg;last=self.last
        y=sign(v);fast=[];prior=[];post=[]
        for j in range(4):
            fast.append(np.stack([self.fast.p,self.total/np.maximum(1,self.count)],1))
            _,p,z=self.core.step(v[:,j])
            prior.append(p);post.append(z)
            self.fast.step(np.clip(z,-1,1),y[:,j])
            self.total+=np.nan_to_num(y[:,j]);self.count+=np.isfinite(y[:,j])
        state=np.stack(post,1);self.last=np.clip(state,-1,1);flat=self.last.reshape(len(v),32)
        self.msg=sign(np.stack([self.fast.p,self.last[:,-1],self.last.mean(1),np.einsum('bij,bj->bi',self.proj,flat)],1))
        self.slow.step(np.concatenate(np.moveaxis(self.msg,1,0)),np.tile(y.mean(1),(4,1)))
        self.full.step(flat,y.mean(1))
        return slow,msg,last,np.stack(fast,1),np.stack(prior,1),state
