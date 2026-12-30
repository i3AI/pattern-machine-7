import json,numpy as np
from pathlib import Path
def modes(C):
    e,U=np.linalg.eigh(C)
    return e[::-1],U[:,::-1]
def fit(x,d,k):
    x=x-x.mean(0);C=x.T@x/len(x)
    s,V=modes(C);W=(V/s**.5)@V.T
    R=x[:-d].T@x[d:]/(len(x)-d)
    e,U=modes(W@((R+R.T)/2)@W)
    B=W@U[:,:k]
    assert np.allclose(B.T@C@B,np.eye(k))
    return B,e[:k].clip(0,1),B.T@C
def run(seed):
    rng=np.random.default_rng(seed);n=32;I=np.eye(n);D=np.diff(I,axis=0)
    A=.995*I-D.T@np.diag(rng.uniform(.10,.22,n-1))@D
    order=rng.permutation(n);A=A[order][:,order]
    e,U=modes(A);T=np.linalg.matrix_power(A,32)
    assert np.allclose(T,(U*e**32)@U.T)
    x=rng.normal(size=(4096,n));x[1:]=x[1:]@np.linalg.cholesky(I-A@A).T
    for i in range(1,len(x)):x[i]+=x[i-1]@A
    a,b,c=fit(x,1,32);P=a[:,:8];Q=c[:8]
    M={}
    for name,F,G in [('repeat',P,Q),('random',(J:=np.linalg.qr(rng.normal(size=(n,8)))[0]),J.T),('direct',I,I)]:
        h,l,w=fit(x@F,32,3)
        M[name]=(F@h,l,w@G)
    for name,k in [('short',3),('wide',8),('full',32)]:M[name]=(a[:,:k],b[:k]**32,c[:k])
    M['reference']=U[:,:3],e[:3]**32,U[:,:3].T
    X=rng.normal(size=(2048,n));Y=X@T+rng.normal(size=X.shape)@np.linalg.cholesky(I-T@T).T
    i,j=np.triu_indices(n,1);best=np.maximum(T[i],T[j])
    row=dict(seed=seed,order=order,truth=T,models={},noise=np.mean((X@T-Y)**2),energy=np.sum(T*T)/n,lower=P)
    for name,(F,l,G) in M.items():
        R=(F*l)@G;basis=np.linalg.qr(F)[0]
        regret=best-np.where(R[i]>=R[j],T[i],T[j])
        row['models'][name]=dict(pred=R,err=np.sum((R-T)**2)/np.sum(T*T),mse=np.mean((X@R-Y)**2),regret=regret.mean(),overlap=np.sum((basis.T@U[:,:3])**2)/3,code=F,rates=l)
    assert abs(row['models']['reference']['err']-sum(e[3:]**64)/sum(e**64))<1e-10
    return row
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(seed) for seed in range(12600,12620)],default=lambda x:x.tolist(),allow_nan=False))
