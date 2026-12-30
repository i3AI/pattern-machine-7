import numpy as np
from pm7.integrated.r524.spatial import patches,window,choose
from pm7.integrated.r526.group import directions

def shift(a,h):
    return np.stack([np.roll(a,d*h,axis=(0,1)).ravel() for d in directions],1)
def encode(v,bank):
    old,prev,now=v[0],v[-2],v[-1]
    X=patches(v[-2:])
    local=np.clip(choose(X[1],X[0],now.ravel(),bank.T)[0],0,1)
    proposed=shift(old,5)
    current=shift(now,1);previous=shift(prev,2)
    a,b,c,p,q,err=np.split(window(np.concatenate([proposed,current,previous,
            np.minimum(proposed,current),np.minimum(previous,current),(proposed-current)**2],1)),6,axis=1)
    rigid=proposed[np.arange(784),err.round(11).argmin(1)]
    features=np.stack([np.ones_like(a),p/(a+.01),p/(b+.01),2*q/(b+c+.01),b/49,np.maximum(0,a-b)/49],2)
    i,j=np.triu_indices(6)
    delta=np.maximum(0,proposed-local[:,None])
    Z=np.einsum('ijk,ijl,ij->ikl',features,features,delta)[:,i,j]
    return Z,local,proposed,rigid
def damaged(v,r):
    x=v.copy();a,b=r.integers(28,size=2);l=r.integers(1,5)
    x[-l:,(a+np.arange(12))[:,None]%28,(b+np.arange(12))%28]=0
    return x
def training(scenes,bank,k):
    r=np.random.default_rng([527,k,2])
    swap=r.integers(2,size=228)
    for i in range(456):
        j,t=divmod(i,19);a=scenes[j]
        v=a[t:t+5];target=a[t+5].ravel()
        clean=encode(v,bank)[:2]
        alternative=encode(damaged(v,r),bank)[:2] if i%2==swap[i//2] else clean
        yield [(u,target-l) for u,l in [alternative,clean]]
def fit(scenes,bank,k):
    G=np.stack([np.eye(21)]*2);C=np.zeros((2,21))
    for pair in training(scenes,bank,k):
        for i,(z,y) in enumerate(pair):
            G[i]+=z.T@z;C[i]+=z.T@y
    return np.linalg.solve(G,C[:,:,None])[:,:,0]
def predict(v,bank,W,target):
    z,l,p,r=encode(v,bank)
    learned=np.clip(W@z.T+l,0,1)
    live=np.vstack([learned,l,(l+p.sum(1))/10,r])
    choices=np.column_stack([l,p])
    oracle=choices[np.arange(len(l)),abs(choices-target.ravel()[:,None]).argmin(1)]
    return np.vstack([live,oracle]).reshape(-1,28,28),z,p
