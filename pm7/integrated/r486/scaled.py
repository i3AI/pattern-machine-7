import numpy as np
from pm7.integrated.r483.reciprocal import Unit, Mixer, Correction

def nearest(d):
    if d.shape[1]<=12:return d.argsort(1,kind='stable')
    ix=np.argpartition(d,12,axis=1)[:,:13]
    row=np.arange(len(d))[:,None]
    ix=ix[row,np.lexsort((ix,d[row,ix]),axis=1)]
    tie=d[row,ix][:,11]==d[row,ix][:,12]
    if tie.any():ix[tie]=d[tie].argsort(1,kind='stable')[:,:13]
    return ix[:,:12]

def recall(keys,answers,h,base):
    delta=keys-h[:,None]
    d=np.einsum('bki,bki->bk',delta,delta)
    r=np.arange(len(h))[:,None];idx=nearest(d)
    y=answers[r,idx]
    dist=np.where(np.isfinite(y),d[r,idx,None],np.inf)
    low=dist.min(axis=1,keepdims=True)
    weight=np.exp((np.where(np.isfinite(low),low,0)-dist)*.5)
    denom=weight.sum(1)
    return np.divide(np.einsum('bki,bki->bi',weight,np.nan_to_num(y)),denom,out=base.copy(),where=denom>0)

class Learner:
    def __init__(self,n,capacity):
        self.n=n;self.capacity=capacity;self.age=0
        self.slow=Unit(n);self.flat=Unit(n,4)
        self.core=Unit(2*n);self.late=Correction(n)
        self.first=Mixer(2*n);self.second=Mixer(2*n)
        self.keys=np.empty((2*n,capacity,16));self.answers=np.empty((2*n,capacity,8))
        self.h=np.zeros((2*n,16));self.queue=[];self.recent=[]
    def step(self,v,draw):
        n=self.n;i=self.age;self.age+=1
        if i%4==0:
            self.vis=np.where(np.isfinite(v))[1].reshape(n,6)
            self.obs=np.tile(self.vis,(2,1))
            self.s=self.slow.predict();self.sv=np.tile(self.s,(2,1))
        y=np.tile(v,(2,1));a=self.core.predict();base=self.first.predict(a,self.sv)
        if i>=4:
            key,target=self.queue.pop(0)
            j=np.full(2*n,i-4) if i-4<self.capacity else np.tile(draw,2)
            k=np.flatnonzero(j<self.capacity)
            self.keys[k,j[k]]=key[k];self.answers[k,j[k]]=target[k]
            m=min(i-3,self.capacity)
            mem=recall(self.keys[:,:m],self.answers[:,:m],self.h,base)
        else:mem=base
        self.queue.append((self.h,y))
        joint=self.second.predict(base,mem)
        src=joint.copy();src[n:]=base[n:]
        state=self.core.finish(src,y,self.obs)
        display=self.late.revise(joint[n:],v,self.vis)
        flat=self.flat.predict()
        prior=np.stack([joint[:n],joint[n:],base[n:],flat],1)
        post=np.stack([state[:n],display,state[n:],self.flat.finish(flat,v,self.vis)],1)
        self.h=np.concatenate([self.h[:,8:],state],1)
        self.first.observe(y,a,self.sv);self.second.observe(y,base,mem)
        self.recent.append(v)
        if i%4==3:
            self.slow.finish(self.s,np.stack(self.recent,1).mean(1),self.vis)
            self.recent=[]
        return np.stack([prior,post],1),(a,self.sv,self.first.weight,base,mem,self.second.weight)
