import numpy as np
def transitions(W,U):
    a=W[:,1:9]+np.einsum('ij,kjl->ikl',U,W[:,17:].reshape(8,8,8))
    b=W[:,0]+U@W[:,9:17].T
    return a,b

def expand(x,A,b,noise=None):
    y=np.einsum('bpi,aji->bpaj',x,A)+b
    if noise is not None:y+=noise[:,None,None]
    return y.reshape(len(x),-1,8)
def paths(x,A,b,length,noise=None,bridge=None):
    z=x[:,None]
    for j in range(length):
        if j and bridge is not None:z=z@bridge
        z=expand(z,A,b,None if noise is None else noise[:,j])
    return z

def score_plan(x,goal,B,W,U,H,mode):
    if mode=='Additive':
        W=W.copy();W[:,17:]=0
    a,b=transitions(W,U);idx=np.arange(len(x))
    if mode=='Greedy':
        state=x@B;choice=np.zeros(len(x),int)
        for j in range(H):
            values=expand(state[:,None],a,b)
            act=((values@B.T-goal[:,None])**2).sum(2).argmin(1)
            choice=4*choice+act;state=values[idx,act]
        return choice,state@B.T
    predictions=paths(x@B,a,b,H,bridge=B.T@B if mode=='Loop' else None)@B.T
    c=((predictions-goal[:,None])**2).sum(2).argmin(1)
    return c,predictions[idx,c]
