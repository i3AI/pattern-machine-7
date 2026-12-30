import numpy as np
from pm7.integrated.r726.unit import Model,bias,pool,Ridge
def mix(g):
    n=len(g);a=g+.01*np.eye(n);best=np.inf
    for s in range(1,2**n):
        ix=np.flatnonzero(s & (1<<np.arange(n)))
        z=np.linalg.solve(a[np.ix_(ix,ix)],np.ones(len(ix)))
        if z.min()<-1e-10:continue
        p=np.zeros(n);p[ix]=z/z.sum()
        if p@a@p<best:best=p@a@p;out=p
    return out
class Unit:
    def __init__(self,w,h,prior):
        self.model=Model(0,w,[h]);self.old=list(prior)
        n=len(prior)
        self.fits=[Ridge(d,6) for d in [9]+[7]*n+[9]*n]
        self.err=np.zeros((2,n+1,n+1))
    def features(self,x):
        prev=[u.model.issue(0,x) for u in self.old]
        return [self.model.code(0,x)]+[bias(p) for p,z in prev]+[z for p,z in prev]
    def learn(self,x,y):
        target=pool(y)
        rows=[pool(v) for v in self.features(x)]
        r=np.stack([v@a.fit()-target for a,v in zip(self.fits,rows)])
        n=len(self.old)
        for j,z in enumerate([r[:n+1],np.concatenate([r[:1],r[n+1:]])]):
            u=z.reshape(n+1,-1)
            self.err[j]+=u@u.T
        for v,a in zip(rows,self.fits):a.add(v,target)
        self.model.learn(0,x,y)
    def issue(self,x):
        n=len(self.old)
        p=np.stack([v@a.fit() for a,v in zip(self.fits,self.features(x))])
        w=mix(self.err[0]);h=mix(self.err[1])
        def avg(g,t):return np.tensordot(g,t,axes=1)
        old=avg(mix(self.err[0,1:,1:]),p[1:n+1]) if n else p[0]
        y=[avg(w,p[:n+1]),p[0],old,p[:n+1].mean(0),avg(h,np.concatenate([p[:1],p[n+1:]])),p[min(n,1)],p[n],self.model.issue(0,x)[0]]
        return np.stack(y,1),w,h
