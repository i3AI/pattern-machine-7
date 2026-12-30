"""Let a first receiver compare two maps on held-out outcomes."""
import numpy as np
from .channel_v1 import scale,fit

def choose(paths,truth,train,val,seed):
    rows=[];idx=np.r_[train,val];n=len(train)
    shuffled=np.random.default_rng(seed+419).permutation(truth[train])
    for x in paths:
        X,_,_=scale(x[idx],n)
        for target in [truth[train],shuffled]:
            w=fit(X[:n],target);p=X[n:]@w
            rows.append(dict(error=np.mean((p-truth[val])**2),x=X[n],w=w,p=p[0],y=truth[val[0]]))
    return [int(rows[i+2]['error']<rows[i]['error']) for i in (0,1)],rows

def teach(x,y):
    X,_,sd=scale(x,len(x));w=fit(X,y)
    return w[1:]/sd[:,None],dict(x=X[-1],w=w,p=X[-1]@w,y=y[-1])
