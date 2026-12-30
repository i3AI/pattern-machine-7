import numpy as np
from pm7.integrated.r492.local import solve
def codes(v,common):
    out=[]
    for z in np.split(v,8,axis=1):
        a=z-common@solve(common[:6144],z[:6144]).T
        w,P=np.linalg.eigh(a[:6144].T@a[:6144])
        out.append(a@P[:,-4:]/np.sqrt(w[-4:]/6144))
    return np.stack(out,1)
def baseline(x,y):
    z=np.column_stack([np.ones(len(x)),x])
    p=np.zeros_like(y)
    for t in range(0,len(y),32):
        a=slice(max(0,t-512),max(0,t-3))
        p[t:t+32]=z[t:t+32]@solve(z[a],y[a]).T
    return p
def scores(v,e):
    if not len(v):return np.zeros(8)
    C=np.einsum('bni,bj->nij',v-v.mean(0),e-e.mean(0))/len(v)
    return (C**2).sum((1,2))
def route(details,error,other,truth):
    n=len(error)
    picks=np.zeros((n,4),int)
    corrections=np.zeros((n,4,4))
    confidence=[]
    for t in range(0,n,32):
        ix=np.arange(0,max(0,t-3),8)[-32:]
        sc=np.array([scores(details[ix],a[ix]) for a in [error,other]])
        confidence.append(sc)
        choices=[*sc.argmax(1),t//32%8,truth[t]]
        picks[t:t+32]=choices
        for j,h in enumerate(choices):
            hist=np.arange(max(0,t-1024),max(0,t-3))
            hist=hist[picks[hist,j]==h]
            W=solve(details[hist,h],error[hist])
            corrections[t:t+32,j]=details[t:t+32,h]@W.T
    return picks,corrections,np.array(confidence)
