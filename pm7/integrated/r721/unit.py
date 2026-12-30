import numpy as np
class Ridge:
    def __init__(self,n,m):
        self.g=np.zeros((n,n));self.b=np.zeros((n,m))
    def add(self,x,y,keep=1.):
        self.g=keep*self.g+x.T@x
        self.b=keep*self.b+x.T@y
    def fit(self):
        return np.linalg.solve(self.g+.01*np.eye(len(self.g)),self.b)
class Net:
    def __init__(self,H,x,y):
        self.h=H
        d=y.shape[1];self.d=d
        self.local=Ridge(2*d,d);self.write=Ridge(2*d,d)
        self.views=[Ridge(2*d,d//2) for _ in H]
        for u in [self.local,self.write]:u.add(x,y)
        self.step=self.local.fit()
    def update(self,j,x,y,a,b):
        h=self.h[j]
        self.local.add(a,b,.98);self.views[j].add(x,y,.98)
        p=x@self.write.fit()
        t=p+(y-p@h)@np.linalg.pinv(h)
        self.write.add(x,t,.98);self.write.add(a,b)
        for u,v in zip(x,y):
            self.step+=.5*np.outer(u,(v-u@self.step@h)@h.T)/(.01+u@u)
        self.step+=.5*a.T@(b-a@self.step)/(.01+(a*a).sum())
    def normal(self,ids):
        g=np.kron(self.local.g+.01*np.eye(2*self.d),np.eye(self.d))
        b=self.local.b.copy()
        for j in ids:
            u,h=self.views[j],self.h[j]
            g+=np.kron(u.g,h@h.T)
            b+=u.b@h.T
        return np.linalg.solve(g,b.ravel()).reshape(b.shape)
    def models(self):
        a,b=[self.normal([j]) for j in range(2)]
        local=self.local.fit()
        sep=np.hstack([v.fit() if v.g.any() else local@h for v,h in zip(self.views,self.h)])@np.linalg.pinv(np.hstack(self.h))
        return np.stack([self.normal([0,1]),self.write.fit(),local,a,b,sep,(a+b)/2,self.step])
