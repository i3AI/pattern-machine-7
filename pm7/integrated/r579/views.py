import numpy as np
from pm7.integrated.r560.project import solve
def fit(X,Y):
    return solve(X.T@X,X.T@Y)
def basis(W):
    return np.linalg.svd(W,full_matrices=False)[2][:8].T
def views(A,B,random):
    ab=fit(A,B);ba=fit(B,A)
    selfmap=fit(A[:-1],A[1:])
    off=fit(B[:-128],A[128:])
    return [basis(ba),basis(selfmap),random,basis(off),np.eye(A.shape[1])],ba,off,ab,selfmap
def trace(x,r):
    v=np.zeros_like(x,dtype=float)
    for t in range(1,len(x)):v[t]=v[t-1]*r+np.sqrt(1-r*r)*x[t-1]
    return v
def answer(x,r,y):
    v=trace(x,r)
    P=x@x[:192].T;T=v@v[:192].T
    kernel=P+T+P*T
    return kernel@solve(kernel[:192],y),v
