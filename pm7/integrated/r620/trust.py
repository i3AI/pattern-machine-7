import numpy as np
from pm7.integrated.r615.life import forecast
from pm7.integrated.r619.message import mappings
def weights(G,h):
    a,b,c=G[:,0,0]+1,G[:,0,1],G[:,1,1]+1
    x,y=h.T
    p=(c*x-b*y)/(a*c-b*b);q=(a*y-b*x)/(a*c-b*b)
    u=np.clip((x-y+c-b)/(a+c-2*b),0,1);z=np.zeros_like(u)
    w=np.stack([np.stack([p,q],1),np.stack([u,1-u],1),np.stack([(x/a).clip(0,1),z],1),np.stack([z,(y/c).clip(0,1)],1)],1)
    f=(w[:,:,0]*(a[:,None]*w[:,:,0]+2*b[:,None]*w[:,:,1]-2*x[:,None])+w[:,:,1]*(c[:,None]*w[:,:,1]-2*y[:,None]))
    f[:,0]=np.where((p>=0)&(q>=0)&(p+q<=1),f[:,0],np.inf)
    return w[np.arange(8),f.argmin(1)]
def stream(z,perm,m):
    C=np.eye(64);G=np.zeros((8,2,2));h=np.zeros((8,2))
    for t,(p,_,_,_,_) in enumerate(forecast(z,perm,m)):
        if t%128==0:W,P=mappings(C,np.zeros((8,8,2))+np.eye(8,2))
        v=m[t,:4];j=m[t,4:];e=z[t+1]-p[1]
        compact=np.einsum('id,idjh->jh',e[v],W[0,v])/4
        d=np.stack([p[0]-p[1],compact],1)
        w=weights(G,h)
        yield np.stack([p[1]+np.einsum('ij,ijd->id',w,d),p[0],p[1]+compact,p[1],p[1]+d.mean(1)]),w,np.einsum('id,idu->iu',e[v],P[v,0])
        G*=.99;h*=.99
        G[j]+=d[j]@d[j].transpose(0,2,1);h[j]+=np.einsum('ijk,ik->ij',d[j],e[j])
        C+=np.outer(e,e)
