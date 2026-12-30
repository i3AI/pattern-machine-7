import numpy as np
from pm7.integrated.r483.reciprocal import Unit,Mixer
class Core:
    def __init__(self,n):
        self.fast=Unit(n);self.slow=Unit(n);self.mix=Mixer(n)
        self.h=np.zeros((n,16));self.block=[]
    def step(self,v):
        if not self.block:self.s=self.slow.predict()
        obs=np.where(np.isfinite(v))[1].reshape(len(v),6)
        f=self.fast.predict();p=self.mix.predict(f,self.s);key=self.h
        state=self.fast.finish(p,v,obs)
        self.mix.observe(v,f,self.s)
        self.h=np.c_[key[:,8:],state]
        self.block.append(v)
        if len(self.block)==4:
            self.slow.finish(self.s,np.stack(self.block,1).mean(1),obs)
            self.block=[]
        return key,p,state

def split(x):
    z=x-x.mean(0)
    a=np.linalg.eigh(z.T@z)[1][:,-1]
    a*=np.sign(a[np.argmax(abs(a))])
    return a,np.median(x@a)
def group(x,y):
    train=np.zeros(len(x),int);test=np.zeros(len(y),int)
    planes=[]
    for level in (1,2):
        for j in range(level):
            a,b=split(x[train==j]);planes.append((a,b))
            train[(train==j)&(x@a>b)]+=level
            test[(test==j)&(y@a>b)]+=level
    return train,test,planes

def tables(x,y):
    # Only pairs with both current and future measurements contribute.
    a=np.stack([x<0,x>=0],-1).astype(float)
    b=np.stack([y<0,y>=0],-1).astype(float)
    return np.einsum('...tij,...tkl->...ikjl',a,b)+1

def decide(c,sign):
    counts=c.sum(-1)
    prob=c[...,1]/counts
    # Algebraically identical. All integer products fit exactly in float64 at this budget.
    det=c[...,0,0]*c[...,1,1]-c[...,1,0]*c[...,0,1]
    value=det**2/(counts.prod(-1)*counts.sum(-1)**2)
    outcomes=np.where(sign[:,:,None],prob[...,1],prob[...,0])
    return value.argmax(1),outcomes

def choose(p,a):
    return np.take_along_axis(p,a[:,None],axis=1)[:,0]
def assess(h,f,x,y,H,F,X,Y):
    sign=X>=0;target=Y>=0
    groups=[];summaries=[];details=[]
    for u,v in [(f,F),(h,H)]:
        a,b,planes=group(u,v)
        groups.append(b)
        c=np.stack([tables(x[a==j],y[a==j]) for j in range(4)])
        summaries.append(c[b])
        details.append(dict(plane=[np.r_[d,e] for d,e in planes],counts=c,sizes=np.bincount(a,minlength=4)))
    global_table=tables(x,y);summaries.append(np.broadcast_to(global_table,(len(X),8,8,2,2)))
    idx=[]
    for block in np.split(H,16):
        d=block[:,None]-h
        idx.append(np.einsum('bki,bki->bk',d,d).argsort(1,kind='stable')[:,:64])
    near=np.vstack(idx)
    summaries.append(tables(x[near],y[near]))
    results=[decide(c,sign) for c in summaries]
    actions=[k for k,p in results];common=results[0][1]
    a,b,_=group(f,F)
    def rate(x):
        return (1+(x>=0).sum(0))/(2+np.isfinite(x).sum(0))
    marginal=np.stack([rate(x[a==j]) for j in range(4)])[b]
    none=np.stack([rate(y[a==j]) for j in range(4)])[b]
    actions.extend([np.broadcast_to(np.arange(8),target.shape),np.broadcast_to((marginal*(1-marginal)).argmax(1)[:,None],target.shape),np.zeros(target.shape,int)])
    err=(common-target[:,None])**2
    guesses=[choose(common,k) for k in actions]+[none]+[choose(p,k) for k,p in results[1:]]
    losses=np.stack([(p-target)**2 for p in guesses]+[err.mean(1),err.min(1)],1)
    mean=losses.reshape(4,128,13,8).mean(1)
    samples=[dict(i=i*4,h=H[i],f=F[i],current=sign[i],target=target[i],groups=[g[i] for g in groups],actions=[z[i] for z in actions],pred=[z[i] for z in guesses],alternatives=common[i],search=summaries[-1][i]) for i in (0,127,128,255,256,383,384,511)]
    return dict(loss=mean,changes=[[(z!=z[:,:1]).any(1).mean(),(z!=z[:1]).any(0).mean()] for z in actions],samples=samples,details=details,pooled=global_table)
