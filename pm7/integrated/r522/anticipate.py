import numpy as np
from pm7.integrated.r521.parts import predict
from pm7.integrated.r516.trust import combine,read

def cumulative(v):
    x=v[:-1];y=v[1:]
    g=np.cumsum(x[:,:,None]*x[:,None,:],axis=0)+np.eye(x.shape[1])
    c=np.cumsum(x[:,:,None]*y[:,None,:],axis=0)
    w=np.linalg.solve(g,c)
    return np.vstack([np.zeros_like(v[:1]),np.einsum('ti,tij->tj',v[1:],w)])
def run_net(x,y):
    n,d=x.shape;idx=np.arange(d);dummy=idx^1
    p,peers,logs,W=predict(x,y,dummy,dummy)
    fast=p[:,0];c=np.zeros((n//8,d));raw=c.copy()
    for t,(ids,link,_) in logs.items():
        c[t//8]=W[ids[0],link,idx].mean(0)
        raw[t//8]=(x[t-8:t,link]*y[t-8:t]).mean(0)
    # Last dummy target unused, all fits end before their prediction.
    upper,_,_,_=predict(c,np.vstack([c[1:],np.zeros((1,d))]),dummy,dummy)
    selfmap=np.vstack([np.zeros((1,d)),np.cumsum(c[:-1]*c[1:],0)/(1+np.cumsum(c[:-1]**2,0))])
    higher=np.stack([upper[:,0],cumulative(c),cumulative(raw),selfmap*c],1)
    a=x[np.arange(n)[:,None],peers]
    direct=fast[:,None]+(higher.repeat(8,0)-c.repeat(8,0)[:,None])*a[:,None]
    w=np.zeros_like(direct);features=np.empty((*w.shape,4))
    for i in range(4):
        for j in range(d):
            z,g,b=combine(y[:,j:j+1],fast[:,j:j+1],direct[:,i,j:j+1],[0])
            w[:,i,j]=read(z,g,b);features[:,i,j]=z
    mixed=fast[:,None]+w*(direct-fast[:,None])
    return np.concatenate([mixed,fast[:,None],direct[:,:1]],1),peers,c,raw,higher,direct,w,features
