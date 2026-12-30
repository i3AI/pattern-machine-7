import numpy as np
from pm7.integrated.r537.cancel import cancellation,stream
def bridge(A,B,C):
    G=A@A.T
    return (C@A.T)@np.linalg.solve(G+(.01*np.trace(G)/len(A)+1e-8)*np.eye(len(A)),B)
def predict(A,B,C):
    old=np.vstack([A,-A])
    best=((C[:,None]-old[None])**2).sum(2).argmin(1)
    return np.stack([bridge(A,B,C),np.vstack([B,-B])[best],B,bridge(A,np.roll(B,1,0),C)])
def acquire(y,b,a):
    expected=np.zeros_like(y);maps=[]
    for t,end in [(0,576),(576,960)]:
        x=y[t:end];ids=b[t//4:end//4];s=a[t//4:end//4]
        w=np.zeros((2,8,28,28));n=np.zeros(8)
        for j,(u,v) in enumerate(zip(ids,s)):
            for i in range(2 if t==0 else 1):
                p=4*j+1+2*i
                expected[t+p]=v*w[i,u]/max(n[u],1)
                w[i,u]+=v*(x[p]-x[4*j])
            n[u]+=1
        maps.extend((w/np.maximum(n[None,:,None,None],1))[:2 if t==0 else 1])
    return expected,np.array(maps).reshape(3,8,-1)
def vision(y,k,b,a,expected,m):
    w=expected.copy()
    w[961::4]=cancellation(y[576:],b[144:],a[144:])[0][385::4]
    w[963::4]=a[240:,None,None]*m.reshape(8,28,28)[b[240:]]
    z=(y-w).clip(0,1)
    return z,stream(z,k)[0]
