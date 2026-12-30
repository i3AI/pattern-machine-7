import numpy as np
from pm7.integrated.r868.unit import fit,moments
def ridge(a,b):
    u=a-a.mean(0);v=b-b.mean(0)
    w=np.linalg.solve(u.T@u+.01*len(a)*np.eye(a.shape[1]),u.T@v)
    return np.vstack([w,b.mean(0)-a.mean(0)@w])
def learn(a,b,n):
    w=ridge(a[:n],b[:n])
    return a[128:]@w[:-1]+w[-1]
def encode(x,w,p):
    r=(np.c_[x.reshape(-1,12),np.ones(len(x)*x.shape[1])].reshape(len(x),32,13)[:,None,:31]@w-x[:,None,1:])@p.T
    ids=(r**2).sum(2).argmin(1)
    slopes=w[:,:12]@p.T
    mu=slopes.mean(0)
    axis=np.linalg.svd((slopes-mu).transpose(2,0,1),False)[2][:,0]
    coords=np.einsum('kij,ji->kj',slopes-mu,axis)
    return coords[ids,np.arange(12)],slopes[ids,:,np.arange(12)].transpose(0,2,1),mu,axis
def moment(x):
    a=x[:,:-1]-x[:,:-1].mean(1,keepdims=True)
    b=x[:,1:]-x[:,1:].mean(1,keepdims=True)
    return (a.transpose(0,2,1)@b/(31*.18**2)).reshape(len(x),144)
def forecast(x,y,w,frames,n,order):
    # Encode only training outcomes.
    maps=[];codes=[]
    for j,p in enumerate(frames):
        a,u,m,h=encode(x,w,p);b,v,_,_=encode(y[:n],w,p)
        def decode(c):return (m+c[:,None,:]*h.T)@p
        c=learn(a,b,n)
        maps.append(decode(c));codes.append(np.stack([a[128:],c],1))
        if j==0:
            same=decode(a[128:]);shuffle=decode(learn(a,b[order],n))
            wide=learn(u.reshape(len(u),144),v.reshape(n,144),n).reshape(-1,12,12)@p
    cross=learn(moment(x),moment(y[:n]),n).reshape(-1,12,12)
    last=fit(moments(x[128:,:-1],x[128:,1:]))[:,:12]
    z=np.stack([maps[0],maps[1],same,wide,cross,shuffle,last,maps[2],last*0],1)
    inputs=np.concatenate([x[128:,-1:],y[128:,:7]],1)
    return dict(pred=.5+(inputs[:,None]-.5)@z,maps=z,codes=np.stack(codes,1),inputs=inputs,order=order)
