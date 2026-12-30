import numpy as np
from pm7.integrated.r491.frame import features

def accumulate(v,u):
    a=np.zeros((8,8));b=np.zeros((len(v),8,8))
    for i,y in enumerate(v[1:]):
        seen=np.isfinite(y)
        a[seen]=.98*a[seen]+y[seen,None]*u[i]
        b[i+1]=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-15)
    return b

def transform(v,B):
    return np.einsum('ti,tij->tj',np.nan_to_num(v),B)

def sample(v,u,B,ideal=False):
    x=transform(v[:-1],B[:-1]);y=transform(v[1:],B[1:] if ideal else B[:-1])*(8/6)
    return features(x,u,x)[:,:81],y

def solve(x,y):
    return np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@y).T
