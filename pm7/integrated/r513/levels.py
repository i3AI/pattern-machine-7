import numpy as np
from pm7.integrated.r511.unit import unit,thin

def levels(x):
    n=len(x[0]);src=[thin((np.arange(n),a),n//4) for a in x]
    pairs=[]
    def fit(a,b,h):
        p=unit(a,b,h);pairs.append((a,b,p,h))
        return p
    lo=[fit(src[i],src[i+1],2) for i in [0,2]]
    mid=[thin(a,n//8) for a in lo]
    hi=fit(*mid,8)
    direct=[fit(src[0],src[i],8) for i in [2,3]]
    flat=(src[0][0],(direct[0][1]+direct[1][1])/2)
    t=thin(hi,n//16)[0]
    streams=[hi,lo[0],src[0],flat,(src[0][0],np.zeros_like(src[0][1]))]
    sent=np.stack([v[s.searchsorted(t)] for s,v in streams],1)
    return np.concatenate([np.zeros((1,5,8)),sent])[t.searchsorted(np.arange(n),'right')],t,pairs,streams
