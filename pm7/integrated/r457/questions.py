"""Each (prefix, root) asks whether a short loop holds after a prefix."""
import numpy as np
from ..r456.relations import paths,roll,norm
roots=[(0,i) for i in range(12)]

def questions(data,mode,seed):
    keep=roots.copy()
    parents=roots
    group=np.unique(data[:,0,:],axis=0,return_inverse=True)[1].ravel()
    rng=np.random.default_rng(seed+500)
    for _ in range(2):
        pool=[(paths.index((k,)+paths[p]),i) for k in range(3) for p,i in parents]
        if mode=='Random':
            parents=[pool[j] for j in rng.choice(len(pool),6,replace=False)]
        elif mode=='Fixed':
            parents=pool[:6]
        else:
            parents=[]
            for _ in range(6):
                n=np.bincount(group)
                def gain(pair):
                    p,i=pair
                    yes=np.bincount(group,weights=data[:,p,i])
                    return yes@(n-yes)
                q=max(pool,key=gain)
                parents.append(q);pool.remove(q)
                group=np.unique(2*group+data[:,q[0],q[1]],return_inverse=True)[1].ravel()
        keep.extend(parents)
    return keep

def bank(x,w):
    y=roll(x,w,4)
    # The same rollout supplies all prefixes and their two-step continuations.
    indices=[[paths.index(p+t) for t in paths[1:13]] for p in paths[:13]]
    z=norm(y)
    return np.stack([np.einsum('ni,npi->np',z[:,j],z[:,ix])>.5 for j,ix in enumerate(indices)],1)

def read(bank,q):
    p,i=zip(*q)
    return bank[...,list(p),list(i)]
