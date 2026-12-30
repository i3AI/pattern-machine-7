"""Compare two fixed maps from private updates with no task labels."""
import numpy as np
from .channel_v1 import means,scale,fit

def compare(g,maps,bounds,seed):
    left,mid,right=bounds
    rows=[]
    for h in (1,8):
        tr=np.arange(left+h-1,mid-h);va=np.arange(mid+h-1,right-h)
        ids=np.r_[tr,va];n=len(tr)
        z=means(g,h,ids);y=means(g,h,ids+h)
        targets=[y[:n]]
        if h==8:targets.append(np.random.default_rng(seed).permutation(y[:n]))
        for target in targets:
            pair=[]
            for w in maps:
                X,_,_=scale(z@w,n)
                coef=fit(X[:n],target);pred=X[n:]@coef
                pair.append(dict(error=np.mean((pred-y[n:])**2),x=X[n],w=coef,p=pred[0],y=y[n],origin=va[0]))
            rows.append(pair)
    return rows

def decide(rows):
    scores=np.mean([[[r['error'] for r in pair] for pair in sensor] for sensor in rows],0)
    return scores.argmin(1),scores
