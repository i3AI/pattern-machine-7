import numpy as np
from pm7.integrated.r517.relations import steps
from pm7.integrated.r516.trust import combine,read
def predict(x,y,T):
    records=list(steps(x,y))
    t=np.array([a for a,*_ in records])
    rel=np.stack([a[1] for a in records])
    slots=np.stack([np.pad(h,((0,6-len(h)),(0,0),(0,0)),mode='edge') for _,_,h,_ in records])
    # Privileged selection per target. Evaluate only the oracle with this access.
    src=(np.arange(len(x)-32)//8)
    best=np.argmin(((slots[src]-T[32:,None])**2).sum((2,3)),axis=1)
    H=np.concatenate([np.broadcast_to(np.eye(8),(len(t),1,8,8)),rel[:,[0,3]],slots],axis=1)
    forecasts=[]
    for l in (8,32):
        ids=t[:,None]+np.arange(-l,0)
        X=x[ids][:,None];Y=y[ids][:,None]
        a=H@X.swapaxes(-1,-2)
        # Equivalent primal form with eight-dimensional solves.
        W=np.linalg.solve(a@X+.25*np.eye(8),a@Y)
        v=np.einsum('ti,tmij->tmj',x[32:],W[src])
        forecasts.append(np.concatenate([np.zeros((32,4,8)),np.concatenate([v[:,:3],v[np.arange(len(src)),best+3,None,:]],axis=1)]))
    weights=[];features=[]
    def mix(a,b):
        Z,G,C=combine(y,a,b,[0]);w=read(Z,G,C)
        weights.append(w);features.append(Z)
        return a+w[:,None]*(b-a)
    short,long=forecasts
    local,guided,common,stored=[mix(short[:,j],long[:,j]) for j in range(4)]
    shared=mix(local,guided);generic=mix(local,common);oracle=mix(local,stored)
    out=np.stack([shared,local,guided,generic,common,oracle,(local+guided)/2,short[:,0],long[:,0],short[:,1],long[:,1]],1)
    return out,np.stack(weights,1),np.stack(features,1),np.stack(forecasts,1),rel
