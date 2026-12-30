import numpy as np
from pm7.integrated.r579.views import fit,basis,trace
from pm7.integrated.r560.project import solve
def maps(A,B):
    last=None
    for t in range(64,len(A)+1,32):
        l=max(0,t-512)
        M=fit(B[l:t],A[l:t]);p=basis(M)
        if last is None:initial=p;old=M;last=p
        else:
            U,_,V=np.linalg.svd(p.T@last)
            last=p@U@V
        R=np.stack([last,p,initial,initial])
        S=np.stack([M@last,M@p,M@initial,old@initial])
        yield t,R,S
def read(x,r,labels,delay):
    v=trace(x,r)
    F=np.c_[x,v,(x[:,:,None]*v[:,None,:]).reshape(len(x),64)]
    G=np.zeros((80,80));H=np.zeros(80);left=0
    pred=np.zeros(len(x))
    for t in range(0,len(x),32):
        right=min(len(labels),max(0,t-delay+1))
        u=F[left:right];G+=u.T@u;H+=u.T@labels[left:right]
        pred[t:t+32]=F[t:t+32]@solve(G,H)
        left=right
    return pred,v
