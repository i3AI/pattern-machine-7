import numpy as np
from pm7.integrated.r560.project import solve
from pm7.integrated.r579.views import fit,basis
def with_bias(x):
    return np.c_[x,np.ones(len(x))]
def features(v,p,d):
    den=np.linalg.norm(v,axis=1)*np.linalg.norm(p,axis=1)
    return np.column_stack([np.ones(len(v)),10*np.mean((v-p)**2,1),(v*p).sum(1)/np.maximum(den,1e-12),10*np.mean(d*d,1)])
def evaluate(x,y,w):
    m=len(x);prev=None
    issued=np.zeros((m+4,196))
    G=np.zeros((2,4,4));H=np.zeros((2,4))
    A=with_bias(x);one=np.eye(10)[y]
    CG=A[:64].T@A[:64];CH=A[:64].T@one[:64]
    for t in range(64,m,32):
        l=max(t-512,0);block=x[l:t];z=x[t:t+32,:w]
        L=fit(with_bias(block[:,:w]),block[:,w:])
        P=basis(L[:-1])
        if prev is not None:
            U,_,V=np.linalg.svd(P.T@prev);P=P@U@V
        prev=P
        S=fit(with_bias(block[:-4,w:]@P),block[4:])
        issued[t+3:t+35]=(with_bias(x[t-1:t+31,w:]@P)@S).clip(0,1)
        current=(with_bias(z)@L).clip(0,1)
        prior=issued[t:t+32];shift=issued[t-1:t+31]
        candidates=[];weights=[];coefs=[]
        for j,p in enumerate([prior,shift]):
            d=p[:,w:]-current;F=features(z,p[:,:w],d)
            theta=solve(G[j],H[j]);a=(F@theta).clip(0,1)
            candidates.append(current+a[:,None]*d);weights.append(a);coefs.append(theta)
            if t>=96:
                G[j]+=F.T@(F*(d*d).sum(1,keepdims=True))
                H[j]+=F.T@((x[t:t+32,w:]-current)*d).sum(1)
        pooled=fit(with_bias(np.c_[block[4:,:w],block[:-4]]),block[4:,w:])
        alt=(with_bias(np.c_[z,x[t-4:t+28]])@pooled).clip(0,1)
        out=np.stack([candidates[0],current,prior[:,w:],(current+prior[:,w:])/2,candidates[1],x[t-1:t+31,w:],alt,x[t:t+32,w:]],1)
        C=solve(CG,CH)
        scores=(with_bias(np.c_[z,np.zeros_like(current)])@C)[:,None,:]+out@C[w:-1]
        yield t,out,scores,prior,shift,np.array(weights).T,np.array(coefs),P
        CG+=A[t:t+32].T@A[t:t+32];CH+=A[t:t+32].T@one[t:t+32]
