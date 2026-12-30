import numpy as np
from pm7.integrated.r507.remote import train

def predict(x):
    if len(x)<2:return np.zeros_like(x)
    w=train(x[:-1],x[1:])
    # The forecast of item i uses pairs ending at or before i-1.
    return np.vstack([np.zeros((1,8)),np.einsum('ti,tij->tj',
            np.column_stack([np.ones(len(x)-1),x[:-1]]),np.concatenate([np.zeros((1,9,8)),w[:-1]]))])
def scales(x):
    return predict(x),predict(x.reshape(-1,8,8).mean(1)).repeat(8,axis=0)
def combine(y,f,s,starts):
    d=s-f;r=y-f
    a=np.sum(r*r,1);b=np.sum((y-s)**2,1);den=a+b+1e-8
    delta=(a-b)/den
    norm=np.sum(d*d,1)
    disc=norm/(np.sum(f*f+s*s,1)+1e-8)
    hist=[]
    for l,u in zip(starts,[*starts[1:],len(y)]):
        smooth=np.zeros(u-l+1)
        for i,v in enumerate(delta[l:u]):smooth[i+1]=.875*smooth[i]+.125*v
        hist.append(np.column_stack([np.ones(u-l),np.r_[0,delta[l:u-1]],smooth[:-1],disc[l:u]]))
    X=np.vstack(hist)
    G=X[:,:,None]*X[:,None,:]*(norm/den)[:,None,None]
    C=X*(np.sum(d*r,1)/den)[:,None]
    return X,G,C
def read(X,G,C,init=None):
    A,B=(np.eye(4),np.zeros(4)) if init is None else init
    g=A+np.concatenate([np.zeros((1,4,4)),G.cumsum(0)[:-1]])
    c=B+np.vstack([np.zeros(4),C.cumsum(0)[:-1]])
    return np.clip((X*np.linalg.solve(g,c[:,:,None])[:,:,0]).sum(1),0,1)
def apply(y,n):
    f,s=scales(y);starts=[0,n,n*2]
    X,G,C=combine(y,f,s,[0])
    shared=read(X,G,C)
    U,A,B=combine(y,f,s,starts)
    def part(i,init=None):
        a=slice(i,i+n)
        return read(U[a],A[a],B[a],init)
    fresh=np.concatenate([part(i) for i in starts])
    saved=fresh.copy();saved[2*n:]=part(2*n,(np.eye(4)+A[:n].sum(0),B[:n].sum(0)))
    z=np.zeros(len(y));w=np.column_stack([shared,fresh,z,z+1,z+.5,(1+X[:,2])/2,saved])
    out=f[:,None]+w[:,:,None]*(s-f)[:,None]
    rf,rs=[np.vstack(a) for a in zip(*(scales(x) for x in np.split(y,3)))]
    V,D,E=combine(y,rf,rs,starts)
    reset=np.concatenate([read(V[i:i+n],D[i:i+n],E[i:i+n]) for i in starts])
    rp=rf+reset[:,None]*(rs-rf)
    return np.concatenate([out,rp[:,None]],1),np.column_stack([w,reset]),[f,s,rf,rs,X,U,V]
