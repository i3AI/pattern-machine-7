import numpy as np,itertools
from pm7.integrated.r494.planning import transitions
def pairs(W,U):
    A,b=transitions(W,U)
    return np.stack([A[j]@A[i] for i,j in itertools.product(range(4),repeat=2)]),np.stack([b[j]+A[j]@b[i] for i,j in itertools.product(range(4),repeat=2)])
def group(A,b,rng):
    x=np.c_[A.reshape(16,-1)*.5,b]
    d=((x[:,None]-x[None])**2).sum(2)
    sets=[np.arange(16)]
    for _ in range(2):
        result=[]
        for s in sets:
            dist=d[s[:,None],s]
            i,j=np.unravel_index(dist.argmax(),dist.shape)
            result.extend(np.split(s[np.argsort(dist[i]-dist[j],kind='stable')],2))
        sets=result
    groups=np.stack([sets,np.arange(16).reshape(4,4).T,rng.permutation(16).reshape(4,4)])
    m=x[groups];offset=((m-m.mean(2,keepdims=True))**2).sum(-1).argmin(2)
    return groups,np.take_along_axis(groups,offset[:,:,None],2)[:,:,0]
def digits(n,depth,base=16):
    return n[...,None]//base**np.arange(depth-1,-1,-1)%base
def best(x,goal,B,A,b,sequences):
    z=x[:,None]
    for j in range(sequences.shape[-1]):
        c=sequences[...,j]
        z=np.einsum('...ij,...j->...i',A[c],z)+b[c]
    y=z@B.T
    ix=((y-goal[:,None])**2).sum(2).argmin(1);r=np.arange(len(x))
    return (sequences[ix] if sequences.ndim==2 else sequences[r,ix]),y[r,ix]
def plan(x,goal,B,W,U,H,groups,rep,flat):
    p=x@B;A,b=pairs(W,U);n=H//2
    keys=digits(np.arange(4**n),n,4)
    choices=[];out=[];highest=16**np.arange(n-1,-1,-1)
    for g,r in zip(groups,rep):
        one,_=best(p,goal,B,A,b,r[keys])
        lookup=np.empty(16,int);lookup[r]=np.arange(4)
        sets=g[lookup[one]]
        candidates=sets[np.arange(len(p))[:,None,None],np.arange(n)[None,None,:],keys[None]]
        pick,y=best(p,goal,B,A,b,candidates)
        choices.append(pick@highest);out.append(y)
    for ids in (flat,np.arange(16**n)):
        pick,y=best(p,goal,B,A,b,digits(ids,n))
        choices.append(pick@highest);out.append(y)
    return np.stack(choices),np.stack(out)
