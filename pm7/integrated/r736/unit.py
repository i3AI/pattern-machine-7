import numpy as np
from collections import deque
def center(x):return x-x.mean(1,keepdims=True)
class Moments:
    def __init__(self,d):
        self.n=0;self.a=np.zeros(d);self.b=np.zeros(240)
        self.g=np.zeros((d,d));self.c=np.zeros((d,240))
    def add(self,x,y):
        self.n+=1;self.a+=x;self.b+=y
        self.g+=np.outer(x,x);self.c+=np.outer(x,y)
    def fit(self):
        g=self.g-np.outer(self.a,self.a)/self.n
        c=self.c-np.outer(self.a,self.b)/self.n
        w=np.linalg.solve(g+np.eye(len(g)),c)
        l,v=np.linalg.eigh(g)
        def directions(lags):
            z=w.reshape(len(g),40,6)[:,lags].reshape(len(g),-1)
            f=np.sqrt(l.clip(0))[:,None]*(v.T@z)
            return np.linalg.qr(z@np.linalg.svd(f,full_matrices=False)[2][:3].T)[0]
        def path(q):return q@np.linalg.solve(q.T@g@q+np.eye(3),q.T@c)
        return w,directions,path,v[:,-3:]
class Trace:
    def __init__(self,k):
        self.queue=deque(maxlen=40)
        self.pub=Moments(18);self.raw=Moments(12)
        self.rand=np.linalg.qr(np.random.default_rng([736,k,2]).normal(size=(18,3)))[0]
    def update(self,x,p,y):
        self.queue.append((x,p,y))
        if len(self.queue)==40:
            target=np.concatenate([a[2] for a in self.queue])
            self.pub.add(self.queue[0][1],target);self.raw.add(self.queue[0][0],target)
    def issue(self,x,p):
        w,d,path,v=self.pub.fit();_,r,raw,_=self.raw.fit()
        qs=[d(slice(None)),d([1,4,16]),d([0,1,2]),v,self.rand]
        p=center(p);x=center(x)
        vals=[p@path(q) for q in qs]+[x@raw(r(slice(None))),p@w,np.zeros((*x.shape[:2],240))]
        return np.stack(vals,1).reshape(len(x),8,8,40,6),p@qs[0]
