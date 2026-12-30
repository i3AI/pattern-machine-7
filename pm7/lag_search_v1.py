"""Propose two separated predictors, validate against later intact messages."""
import numpy as np
from .competition_v1 import fit,pooled,compare,average,alternatives

def discover(M,P):
    tr=np.arange(4096,8192);va=np.arange(8192,12288)
    candidates=[]
    for lag in range(0,161,8):
        x=M[tr-lag];w=fit(x,P[tr])
        candidates.append((np.mean((P[tr]-x@w)**2),lag,w))
    ordered=sorted(candidates,key=lambda x:x[0])
    _,first,w=ordered[0]
    second=next(l for _,l,_ in ordered if abs(first-l)>=48)
    delays=sorted([first,second])
    z,pair,v=pooled(M,P,tr,delays)
    one=alternatives(M,[first])[:,0]@w
    sign,cost=compare(pair,P)
    picked=pair[va,np.argmin(cost[va-1],1)]
    scores=np.array([np.mean((y-P[va])**2) for y in (0,one[va],picked)])
    a,b,c=scores
    width=2 if min(a,b)-c>.02*a else int(a-b>.02*a)
    single=average((((one-P)**2-P**2).mean(1))[:,None],32)[:,0]
    return dict(width=width,delays=delays,first=first,scores=scores,curve=[x[0] for x in candidates],
                maps=[w,v],sample=[M[va[0]-first],one[va[0]],z[va[0]],pair[va[0]],P[va[0]],cost[va[0]-1]]),sign,np.where(single<0,1.,-1.),one,z,pair,cost
