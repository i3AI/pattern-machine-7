import numpy as np
from collections import deque
from pm7.integrated.r710.unit import Gate

class Bank:
    def __init__(self,n):
        self.n=n
        self.s=np.zeros((n,8))
        self.total=np.zeros_like(self.s)
        self.q=deque()
    def best(self,s,l):
        def score(row):
            g=Gate()
            g.n,g.total,g.sq=int(row[0]),row[4+l],max(0.,row[6+l])
            return g.total/g.n if g.active() else -1
        v=np.array([score(row) for row in s])
        return int(v.argmax()) if v.max()>=0 else -1
    def issue(self):
        s=self.s
        w=s[:,2:4]/(1+s[:,1:2])
        ok=(s[:,0]>=8)&(abs(w[:,0])>2/np.sqrt(1+s[:,1]))
        slope=int(np.where(ok,abs(w[:,0]),-1).argmax()) if ok.any() else -1
        return w,[self.best(s,0),self.best(s,1),self.best(self.total,0),slope,0,-1]
    def update(self,idx,x,sign,y,w):
        a=x[:,None]*sign
        p=w[idx]*a
        d=y*y-(y-p)**2
        u=np.zeros_like(self.s)
        np.add.at(u,idx,np.column_stack([np.ones(len(idx)),x*x,a*y,d,d*d]))
        self.q.append(u)
        self.s+=u;self.total+=u
        if len(self.q)>24:self.s-=self.q.popleft()
