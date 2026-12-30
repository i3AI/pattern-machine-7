import numpy as np
from pm7.integrated.r511.unit import unit

def train(x,y):
    X=np.column_stack([np.ones(len(x)),x])
    G=np.cumsum(X[:,:,None]*X[:,None,:],axis=0)+np.eye(X.shape[1])
    C=np.cumsum(X[:,:,None]*y[:,None,:],axis=0)
    return np.linalg.solve(G,C)


def aggregate(t,x,obs,valid):
    w=train(x[valid],obs[valid])
    completed=np.r_[0,valid.cumsum()[:-1]]
    return np.einsum('ti,tij->tj',np.column_stack([np.ones(len(t)),x]),
                     np.concatenate([np.zeros((1,25,8)),w])[completed])
def network(x):
    n=len(x[0]);time=np.arange(n);seen=time%512<384
    local=x[0][np.maximum.accumulate(time*seen)]
    a=time[::4];b=(a+2)[seen[a+2]]
    lower=[unit((a,v[a]),(b,x[0][b]),2)[1] for v in x[1:]]
    t=a[::4];v=seen[t+8]
    stack=np.column_stack([s[::4] for s in lower])
    raw=np.column_stack([s[t] for s in x[1:]])
    hi,flat=[aggregate(t,z,x[0][t+8],v) for z in (stack,raw)]
    delay=np.zeros_like(hi);delay[64:]=hi[:-64]
    sent=np.stack([hi,stack.reshape(-1,3,8).mean(1),raw[:,:8],flat,delay,np.zeros_like(hi)],1)
    inputs=np.concatenate([np.broadcast_to(local[:,None],(n,6,8)),sent[time//16]],2)
    return inputs,seen,lower,stack,raw,sent
