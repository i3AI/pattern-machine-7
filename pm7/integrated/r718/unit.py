import numpy as np
E=np.eye(36)
def norm(c):
    n=c.sum(-1,keepdims=True)
    return np.divide(c,n,out=np.full(c.shape,1/6),where=n>0)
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
    def __init__(self,n):self.c=np.zeros((n,n,6))
    def learn(self,x,y):
        self.c*=.8
        a=x[:,0,:,None]*x[:,1,None,:]
        self.c+=(a.reshape(len(y),-1).T@np.eye(6)[y]).reshape(self.c.shape)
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
class Net:
    def __init__(self,k):
        self.low=[Unit(36),Unit(36)]
        self.high=[Unit(6) for _ in range(5)]
    def predict(self,c,x,known,old=None):
        links=[w.links() for w in self.low]
        def get(mode,t):
            grid=np.stack([w.grid(mode,b) for w,b in zip(self.low,t)])
            return grid[c[:,None],x[:,::2],x[:,1::2]]
        a=[get(i,links) for i in range(4)]
        if old is not None:a.extend([get(0,old),np.roll(a[0],1,2)])
        return a+[known]
    def learn(self,b):
        if len(b)==3:
            for w,x in zip(self.high,self.predict(b[2][0],b[2][1],b[2][3])):
                w.learn(x,b[2][2])
        c,x,y,_=b[1]
        for i,w in enumerate(self.low):w.learn(E[x[c==i]],y[c==i])
    def issue(self,c,x,known,old):
        a=self.predict(c,x,known,old)
        p=[self.high[j].issue(z,j if j<4 else 0) for j,z in zip([0,1,2,3,0,0,4],a)]
        p.append(np.full_like(p[0],1/6))
        return np.stack(p,1),a[0],np.stack(a,1)
