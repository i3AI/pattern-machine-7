import numpy as np
from pm7.integrated.r511.unit import thin,unit

def paths(x):
    src=[thin((np.arange(len(a)),a),3072) for a in x]
    pairs=[];streams=[]
    for freeze in [False,True]:
        def fit(a,b,h):
            target=tuple(v[b[0]<6144] for v in b) if freeze else b
            p=unit(a,target,h)
            pairs.append((a,b,p,h))
            return p
        lo=[fit(src[i],src[i+1],2) for i in [0,2]]
        if not freeze:
            clock=[thin(s,1536)[0] for s in lo]
        mid=[(t,a[np.searchsorted(s,t)]) for t,(s,a) in zip(clock,lo)]
        hi=fit(*mid,8)
        if not freeze:t=thin(hi,768)[0]
        streams.extend([hi,fit(src[0],src[3],8)])
    streams.extend([src[0],(src[0][0],np.zeros_like(src[0][1]))])
    sent=np.stack([a[s.searchsorted(t)] for s,a in streams],1)
    msg=np.concatenate([np.zeros((1,6,8)),sent])[t.searchsorted(np.arange(len(x[0])),side='right')]
    return msg,t,pairs,streams
