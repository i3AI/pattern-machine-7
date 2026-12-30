import numpy as np
from ..r457.questions import questions
pool=[(p,i) for p in range(13) for i in range(12)]
def select(data,mode,seed):
    if mode=='Original':return questions(data,'Greedy',seed)
    if mode=='Random':return [pool[i] for i in np.random.default_rng(seed).choice(156,24,replace=False)]
    x=data.reshape(-1,156).astype(float)
    if mode=='Split':
        g=np.zeros(len(x),int)
        # Identical rows need only be counted once.
        x,count=np.unique(x,axis=0,return_counts=True)
        g=g[:len(x)]
    else:
        x-=x.mean(0)
        cov=x.T@x
    ids=[]
    for _ in range(24):
        if mode=='Split':
            n=np.bincount(g,weights=count)
            yes=np.zeros((len(n),156))
            np.add.at(yes,g,x*count[:,None])
            gain=(yes*(n[:,None]-yes)).sum(0)
        else:gain=cov.diagonal().copy()
        gain[ids]=-np.inf
        j=int(gain.argmax());ids.append(j)
        if mode=='Split':g=np.unique(2*g+x[:,j],return_inverse=True)[1].ravel()
        elif gain[j]>=1e-8:cov-=np.outer(cov[:,j],cov[:,j])/gain[j]
    return [pool[j] for j in ids]
