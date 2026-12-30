import numpy as np
from pm7.integrated.r851.unit import predict,update
def grad(z,t,w,prior):
    buf=np.concatenate([np.broadcast_to(t,(3,*t.shape)),z],2)
    a=w[:,:,:12];b=w[:,:,12:24]
    e=z-buf[:,:,:8]@a.transpose(0,2,1)-buf[:,:,1:9]@b.transpose(0,2,1)-w[:,None,:,24]
    g=e.copy()
    g[:,:,:-2]-=e[:,:,2:]@a
    g[:,:,:-1]-=e[:,:,1:]@b
    g[2]=0
    g[[0,2]]+=z[[0,2]].mean(2,keepdims=True)-prior[:,None]
    return g
def infer(x,m,w,t,prior,last):
    v=np.where(m,x-.5,0)
    buf=np.concatenate([t,v.copy()],1)
    for j in range(8):
        p=np.einsum('bij,bj->bi',w[:,:,:24],buf[:,j:j+2].reshape(len(x),24))+w[:,:,24]
        buf[:,2+j]=np.where(m[:,j],v[:,j],p.clip(-.5,.5))
    f=buf[:,2:]
    z=np.stack([f]*3)
    for _ in range(8):z=np.where(m,v,np.clip(z-.1*grad(z,t,w,prior),-.5,.5))
    pos=np.arange(8)[None,:,None]
    l=np.maximum.accumulate(np.where(m,pos,-1),1)
    r=np.minimum.accumulate(np.where(m,pos,8)[:,::-1],1)[:,::-1]
    left=np.take_along_axis(v,np.where(l<0,r,l).clip(0,7),1)
    right=np.take_along_axis(v,np.where(r>7,l,r).clip(0,7),1)
    allz=np.concatenate([z,np.stack([f,(left+right)/2,v,x-.5])])
    a,b=allz[:,:,-2],allz[:,:,-1]
    out=[]
    for _ in range(4):
        a,b=b,np.clip(np.einsum('bij,mbj->mbi',last[:,:,:24],np.concatenate([a,b],2))+last[:,:,24],-.5,.5)
        out.append(b+.5)
    return allz.transpose(1,0,2,3)+.5,np.stack([out[0],out[3]],2).transpose(1,2,0,3)
def learn(old,x,m):
    W=old['fast'][4,0].copy();U=old['upper'][4,0].copy()
    t=old['tail'].copy();h=old['buf'].copy()
    rows=[]
    for z,v in zip(x,m):
        q=np.r_[h.ravel(),1]
        p=predict(U,q)
        rows.append((W.copy(),t.copy(),p,h.copy()))
        for y,a in zip(z,v):
            u=np.r_[t.ravel(),1]
            update(W,u,np.where(a,y-.5-predict(W,u),0))
            t[0]=t[1];t[1]=np.where(a,y-.5,0)
        n=v.sum(0)
        mean=np.where(v,z-.5,0).sum(0)/np.maximum(1,n)
        update(U,q,(mean-p)*(n>0))
        h[0]=h[1];h[1]=mean
    w,past,prior,hist=map(np.stack,zip(*rows))
    Z,P=infer(x,m,w,past,prior,np.concatenate([w[1:],W[None]]))
    return dict(P=P,Z=Z,W=w,past=past,prior=prior,hist=hist,fast=W,upper=U,tail=t,buf=h)

