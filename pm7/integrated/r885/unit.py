import numpy as np
from pm7.integrated.r881.unit import fit,predict
def risk(err,m,links):
    n=err.shape[1]
    count=m.reshape(-1,8,n).sum(1)
    total=(err*m).reshape(-1,8,n).sum(1)
    label=total/np.maximum(count,1)
    v=count>0
    def prior(a):
        x=np.vstack([np.zeros(n),a.cumsum(0)])[:-1]
        return x-x[np.maximum(0,np.arange(len(x))-16)]
    c=prior(count)
    slow=np.where(c,prior(total)/np.maximum(c,1),.125)
    fast=np.vstack([np.zeros(n),label[:-1]])
    fast=np.where(np.vstack([np.zeros(n),v[:-1]]),fast,slow)
    h=np.stack([fast,slow],2)
    idx=links.repeat(32,0)
    menus=[h,np.concatenate([h,np.broadcast_to(h.mean(1,keepdims=True),h.shape)],2)]
    for j in [0,2]:
        peers=h[np.arange(len(h))[:,None,None],idx[:,j,:,:4]]
        menus.append(np.concatenate([h,peers.reshape(len(h),n,8)],2))
    def read(x):
        a=x.transpose(1,0,2)
        p=np.full_like(label,.125)
        for t in range(8,len(x),8):
            r=slice(max(0,t-128),t)
            w,b=fit(a[:,r],v[r].T,label[r].T-.125)
            p[t:t+8]=np.clip((a[:,t:t+8]@w[:,:,None])[:,:,0]+b+.125,0,1).T
        return p
    return np.stack([read(menus[j]) for j in [2,0,3,1]]+[slow,fast,np.broadcast_to(slow.mean(1,keepdims=True),slow.shape)],1),h
def decisions(p):
    n=p.shape[-1];q=n//4
    t=np.sort(p,axis=-1)[...,-q,None]
    z=p>t;eq=p==t
    return z+eq*((q-z.sum(-1,keepdims=True))/eq.sum(-1,keepdims=True))

