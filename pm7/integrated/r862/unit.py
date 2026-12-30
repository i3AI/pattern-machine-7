import numpy as np
from pm7.integrated.r861.unit import replay

def correct(p,obs,m,perm,step):
    n=len(p)
    peer=p[:,::-1]
    def lag(a):return np.concatenate([np.full_like(a[:1],.5),a[:-1]])
    msgs=np.stack([peer,lag(obs[:,::-1]),np.full_like(p,.5),lag(peer)],2)
    q=np.concatenate([np.broadcast_to(p[:,:,None],msgs.shape)-.5,msgs-.5,np.ones((*msgs.shape[:3],1))],3)
    out=[];weights=[]
    for i in range(0,n,step):
        sel=slice(max(0,i-16*step),i)
        w=np.zeros((2,4,12,25))
        for j in range(2):
            for l in range(12):
                a=m[sel,j,l]
                if a.any():
                    f=q[sel,j][a].transpose(1,0,2)
                    y=(obs[sel,j,l]-p[sel,j,l])[a]
                    u=f.transpose(0,2,1)
                    w[j,:,l]=np.linalg.solve(u@f+.01*len(y)*np.eye(25),(u@y)[...,None])[...,0]
        weights.append(w)
        out.append(np.einsum('bnki,nkji->bnkj',q[i:i+step],w))
    aligned=np.stack([p[:,1][:,np.argsort(perm)],p[:,0][:,perm]],1)
    pred=np.concatenate([np.clip(p[:,:,None]+np.vstack(out),0,1),((p+aligned)/2)[:,:,None],p[:,:,None]],2)
    return pred,msgs,np.stack(weights)

def runpair(x,m,perm,w,u):
    W,U,d=replay(x,m,w,u,1)
    y=x.transpose(0,2,1,3).reshape(-1,2,12)
    h=m.transpose(0,2,1,3).reshape(-1,2,12)
    fast=d['P'].transpose(0,2,1,3).reshape(-1,2,12)
    slow=d['S']
    v=np.where(m,x-.5,0).sum(2)/np.maximum(1,m.sum(2))+.5
    F,MF,WF=correct(fast,np.where(h,y,.5),h,perm,64)
    S,MS,WS=correct(slow,v,m.any(2),perm,8)
    return dict(P=F,S=S,MF=MF,MS=MS,WF=WF,WS=WS,fast=W,upper=U)

