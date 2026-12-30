import numpy as np
from pm7.integrated.r866.unit import fit,moments

def cluster(w):
    a=np.linalg.svd(np.diff(w[:,:12],axis=0),False)[2][:,0]
    c=[a[0]]
    for i in range(3):
        c.append(a[np.abs(a@np.array(c).T).max(1).argmin()])
    c=np.array(c)
    for _ in range(8):
        ids=np.abs(a@c.T).argmax(1)
        for i in range(4):
            if np.any(ids==i):c[i]=np.linalg.svd(a[ids==i],False)[2][0]
    u,_,v=np.linalg.svd(c,False)
    return u@v
def runnet(train,z,known,random):
    x=np.vstack([np.full((1,12),.5),train[:-1]])
    w=fit(moments(x.reshape(-1,512,12),train.reshape(-1,512,12)))
    pc=lambda t:np.linalg.svd(t-t.mean(0),False)[2][:4]
    basis=np.stack([cluster(w),pc(train),pc((w[:,:12]-w[:,:12].mean(0)).reshape(-1,12)),random,known])
    n=len(z);d=np.concatenate([np.broadcast_to(train[-17:],(n,17,12)),z],1)
    a=np.concatenate([d,np.ones((*d.shape[:2],1))],2)
    f=a[:,None,:-1]@w
    errors=f-d[:,None,1:]
    def energy(v):
        s=np.cumsum(v**2,2)
        return np.concatenate([s[:,:,15:16],s[:,:,16:]-s[:,:,:-16]],2)[:,:,:z.shape[1]]
    e=energy(errors);idx=e.sum(-1).argmin(1)
    pred=f[:,:,16:]
    whole=pred[np.arange(n)[:,None],idx,np.arange(z.shape[1])]
    local=np.take_along_axis(pred,e.argmin(1)[:,None],1)[:,0]
    out=[];chosen=[]
    for b in basis:
        ix=energy(errors@b.T).argmin(1)
        msg=np.take_along_axis(pred@b.T,ix[:,None],1)[:,0]
        out.append(whole+(msg-whole@b.T)@b);chosen.append(ix)
    recent=[]
    for t in range(z.shape[1]):
        u=fit(moments(d[:,t:t+16],d[:,t+1:t+17]))
        recent.append((a[:,t+16:t+17]@u)[:,0])
    return dict(pred=np.stack(out+[local,whole,np.stack(recent,1)],2),basis=basis,weights=w,choices=np.stack(chosen,2),whole=idx)
