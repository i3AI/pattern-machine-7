import numpy as np
from pm7.integrated.r492.local import solve

def fit(v,y,q,n):
    mu=v[:n].mean(0)
    x=v[:n]-mu
    pred=np.linalg.svd(x.T@(y[:n]-y[:n].mean(0)),full_matrices=False)[0][:,:8]
    var=np.linalg.eigh(x.T@x)[1][:,-8:]
    for basis in (pred,var,q,np.eye(64)):
        train=x@basis
        W=solve(np.column_stack([np.ones(n),train]),y[:n])
        yield mu,basis,W

def test(maps,raw,target,q,x,n):
    preds=[];messages=[];matrices=[]
    for v in [maps,raw]:
        for mu,basis,W in fit(v,target,q,n):
            features=(v[768:]-mu)@basis
            mat=(np.column_stack([np.ones(len(x)),features])@W.T).reshape(-1,8,8)
            preds.append(np.einsum('bi,bij->bj',x,mat))
            messages.append(features)
            matrices.append(mat)
    avg=target[:n].mean(0).reshape(8,8)
    preds.append(x@avg);messages.append(np.empty((len(x),0)))
    matrices.append(np.tile(avg,(len(x),1,1)))
    return np.stack(preds),messages,np.stack(matrices)
