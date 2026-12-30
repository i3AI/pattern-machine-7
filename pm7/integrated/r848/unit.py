import numpy as np
def group(v):
    c=np.cov(v[:1536].T)
    return (np.linalg.eigh(c)[1][:,-1].argsort().argsort()>=len(c)//2).astype(int)
def evidence(z,maps):
    return ((z[:,:4]@(maps[1]-maps[0]).T)*z[:,1:]).sum(1)
def pool(e,g):
    out=np.zeros_like(e)
    for l in np.unique(g):
        out[:,g==l]=e[:,g==l].mean(1,keepdims=True)
    return out
def transport(x,idx,gain):
    return np.take_along_axis(x,idx,1)*gain
def learn(z,maps,true,random,oracle):
    e=evidence(z,maps)
    g=group(e);raw=group(z.mean(1));w=len(g)
    labels=np.stack([g,np.arange(w),np.zeros(w,int),raw,true,random])
    sel=(np.stack([pool(e,a) for a in labels],1)>0).astype(int)
    idx=maps.argmax(2)[sel,np.arange(w)]
    gain=maps.max(2)[sel,np.arange(w)]
    idx=np.concatenate([idx,oracle[:,None],idx[:,:1]],1)
    gain=np.concatenate([gain,np.full_like(gain[:,:1],.84),np.zeros_like(gain[:,:1])],1)
    p=np.repeat(z[:,-1,None],8,1)
    ans=[]
    for h in range(3):
        p=np.take_along_axis(p,idx,2)*gain
        if h!=1:ans.append(.5+.5*p)
    return dict(P=np.stack(ans,1),sel=sel,e=e,labels=labels,idx=idx,gain=gain)

