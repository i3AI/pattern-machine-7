import numpy as np
from pm7.integrated.r576.context import Ridge
from pm7.integrated.r560.project import solve
def top(A):
    return np.linalg.eigh((A+A.T)*.5)[1][:,-4:]
def features(x,v):
    return np.concatenate([x,v,(x[:,:,None]*v[:,None,:]).reshape(len(x),-1)],1)
def lift(p):
    b=np.zeros((168,24))
    b[:12,:4]=p;b[12:24,4:8]=p;b[24:,8:]=np.kron(p,p)
    return b
def learn(X,E,a,L,show,fixed,known):
    low=Ridge(1,X.shape[1],12)
    p=np.zeros_like(E);v=np.zeros_like(E)
    for t,x in enumerate(X):
        if t:
            low.update(X[t-1:t],E[t-1:t])
            v[t]=.6*v[t-1]+.8*p[t-1]
        p[t]=low.predict(x[None])[0]
    F=features(p,v);G=np.zeros((168,168));H=np.zeros(168)
    out=np.zeros((len(X),6));frames={}
    for t in range(0,len(X),32):
        ix=np.arange(max(0,t-35),max(0,t-3));ix=ix[show[ix]]
        G+=F[ix].T@F[ix];H+=F[ix].T@(a[ix]*L[ix])
        full=solve(G,H);W=full[24:].reshape(12,12)
        bases=np.stack([top(W@W.T+W.T@W),top(p[:t].T@p[:t]),fixed,known])
        out[t:t+32,4]=F[t:t+32]@full
        for j,U in enumerate(bases):
            B=lift(U);w=solve(B.T@G@B,B.T@H)
            out[t:t+32,j]=features(p[t:t+32]@U,v[t:t+32]@U)@w
        frames[t]=bases
    return out,p,v,frames

