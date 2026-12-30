import numpy as np
E=np.eye(36)
def norm(c):
    n=c.sum(-1,keepdims=True)
    return np.divide(c,n,out=np.full(c.shape,1/36),where=n>0)
def nearest(c):
    p=norm(c)
    mask=(c.sum(2)>0).astype(float)
    n=mask@mask.T
    t=(p*p).sum(2)@mask.T
    a=p.reshape(len(c),-1)
    d=(t+t.T-2*a@a.T)/np.maximum(n,1)
    d[n==0]=np.inf
    np.fill_diagonal(d,np.inf)
    j=np.argsort(d,axis=1,kind='stable')[:,:3]
    w=np.zeros_like(n)
    i=np.arange(len(c))[:,None]
    w[i,j]=np.isfinite(d[i,j])
    s=w.sum(1,keepdims=True)
    return np.where(s>0,w/np.maximum(1,s),np.eye(len(c)))
class Unit:
    def __init__(self,n):self.c=np.zeros((n,n,36))
    def learn(self,x,y):
        self.c*=.8
        a=x[:,0,:,None]*x[:,1,None,:]
        self.c+=(a.reshape(len(y),-1).T@np.eye(36)[y]).reshape(self.c.shape)
    def links(self):return nearest(self.c),nearest(self.c.transpose(1,0,2))
    def grid(self,mode,links):
        if mode==1:return norm(self.c)
        l,r=links
        fill=self.c
        if mode!=3:fill=(l@fill.reshape(len(l),-1)).reshape(fill.shape)
        if mode!=2:fill=(r@fill.transpose(1,0,2).reshape(len(r),-1)).reshape(fill.shape).transpose(1,0,2)
        return norm(np.where(self.c.sum(2,keepdims=True)>0,self.c,fill))
    def issue(self,x,mode):
        return np.einsum('bi,bj,ijk->bk',x[:,0],x[:,1],self.grid(mode,self.links()),optimize=True)
def grids(w):
    l=w.links()
    return [w.grid(0,l),w.grid(1,l),.5*(w.grid(2,l)+w.grid(3,l))]
def apply(p,grid):
    n=len(p)
    return ((p[:,0]@grid.reshape(36,-1)).reshape(n,36,36)*p[:,1,:,None]).sum(1)
class Net:
    def __init__(self):
        self.units=[Unit(36) for _ in range(3)]
    def learn(self,data):
        for w,(x,y) in zip(self.units,data):
            w.c*=.8
            np.add.at(w.c,(*x.T,y),1)
    def issue(self,i,x,z,old):
        w=self.units[i]
        h,d,a=grids(self.units[2])
        f,g,m=grids(w)
        def take(t):return t[x[:,::2],x[:,1::2]]
        p=take(f)
        q=[p,take(g),p,take(m),take(w.grid(0,old[i])),np.roll(p,1,2),E[z],take(g)]
        return np.stack([apply(u,v) for u,v in zip(q,[h,h,d,a,h,h,h,d])],1),p,h[z[:,0],z[:,1]]

