import numpy as np
from pm7.integrated.r739.unit import fit,center
def windows(x,i):
    return x[i[:,None]+np.arange(4)].reshape(len(i),-1)
class Unit:
    def __init__(self,x,y):
        self.mu=x.mean(0);self.avg=y.mean(0)
        self.w=fit(x,y)
        p=center(x)@self.w
        self.axes=np.linalg.eigh(p.T@p)[1][:,-8:]
    def predict(self,x):
        return self.avg+(x-self.mu)@self.w
    def send(self,x):
        return (x-self.mu)@(self.w@self.axes)
def context(train,previous):
    n=len(train);i=np.arange(4,n-1)
    low=Unit(train[:-1],train[1:])
    # previous ends immediately before the final position under consideration
    raw=previous
    fast=low.send(raw);pool=raw.reshape(-1,4,8).mean(1)
    j=np.arange(4,n-3)
    def up(x):
        u=Unit(windows(x,j-4),windows(x,j))
        return u.predict(windows(x,np.arange(len(raw)-3)))[:,:8]
    h=up(fast);p=up(pool)
    f=windows(raw,np.arange(len(raw)-3))
    return [h,h[:,:0],p,f,h,np.hstack([h,f]),fast[3:]],i-4
def conditional(c,y,test):
    w=fit(c,y) if c.shape[1] else np.zeros((0,64))
    err=center(y)-center(c)@w
    return y.mean(0)+(test-c.mean(0))@w,err.T@err
def observe(prior,S,x,visible):
    out=prior.copy()
    for m in np.unique(visible,axis=0):
        rows=np.flatnonzero((visible==m).all(1))
        v=np.flatnonzero(np.repeat(m,8))
        delta=x[np.ix_(rows,v)]-prior[np.ix_(rows,v)]
        out[rows]+=delta@np.linalg.solve(S[np.ix_(v,v)]+np.eye(len(v)),S[v])
    return out
def forecast(train,history,mask):
    # history contains four-tick blocks starting with the training window
    n=len(train);a=len(mask)
    contexts,i=context(train,history[:-1])
    y=np.hstack([train[4:-1],train[5:]])
    x=history[n:n+a]
    out=[];inputs=[]
    for j,c in enumerate(contexts):
        b=n-4-(8 if j==4 else 0);test=c[b:b+a]
        prior,S=conditional(c[i],y,test)
        guess=observe(prior,S,x,mask)
        full=observe(prior,S,x,np.ones_like(mask))
        out.append(np.hstack([guess,full[:,32:40]]))
        inputs.append(test)
    return np.stack(out,1),inputs

