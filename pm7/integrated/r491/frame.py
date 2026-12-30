import numpy as np

def assign(ref,cur):
    if not cur.any():return np.arange(8)
    d=((ref[:,None]-cur)**2).sum(2)
    states={0:(0.,())}
    for row in d:
        nxt={}
        for mask,(cost,path) in states.items():
            for i,v in enumerate(row):
                if mask>>i&1:continue
                bit=mask|(1<<i)
                nxt[bit]=min(nxt.get(bit,(np.inf,())),(cost+v,path+(i,)))
        states=nxt
    return np.array(states[255][1])

def features(x,u,old):
    return np.concatenate([np.ones(x.shape[:-1]+(1,)),x,u,(u[...,None]*x[...,None,:]).reshape(x.shape[:-1]+(64,)),old],-1)

def stats(x,u,old,y):
    z=features(x,u,old)
    def one(a):
        m=np.isfinite(a)
        return z[m].T@z[m],a[m]@z[m]
    G,B=map(np.stack,zip(*(one(a) for a in y.T)))
    return G,B,np.isfinite(y).sum(0)

def fingerprint(q):
    return q[1][:,9:17]/np.maximum(1,q[2][:,None])

def transport(q,p):
    G,B,n=q
    ix=np.r_[0,1+p,9:17,(17+8*np.arange(8)[:,None]+p).ravel(),81+p]
    return G[p][:,ix][:,:,ix],B[p][:,ix],n[p]

def combine(a,b):
    return tuple(x+y for x,y in zip(a,b))

def fit(a,d):
    G,B,n=a
    return np.linalg.solve(G[:,:d,:d]+np.eye(d),B[:,:d,None])[...,0]

def decide(weights,p,x,old,U):
    # Expand linear and bilinear terms once per history.
    x=x[:,p];old=old[:,p]
    w=np.pad(weights,((0,0),(0,89-weights.shape[1])))
    const=w[:,0]+x@w[:,1:9].T+old@w[:,81:].T
    effects=w[:,9:17]+np.einsum('oiq,bq->boi',w[:,17:81].reshape(8,8,8),x)
    return (const[:,None]+np.einsum('biq,jq->bji',effects,U))[:,:,np.argsort(p)]
