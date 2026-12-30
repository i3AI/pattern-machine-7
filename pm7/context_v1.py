"""Route by completed block statistics. The chosen model predicts the next block."""
import numpy as np
from collections import deque

class Rule:
    def __init__(self,d,m,recent=False):
        self.xx=np.zeros((d,d));self.xy=np.zeros((d,m));self.n=0
        self.q=deque() if recent else None
        self.w=self.xy.copy()
    def add(self,xx,xy,n):
        self.xx+=xx;self.xy+=xy;self.n+=n
        if self.q is not None:
            self.q.append((xx,xy,n))
            if len(self.q)>8:
                a,b,k=self.q.popleft()
                self.xx-=a;self.xy-=b;self.n-=k
        self.w=np.linalg.solve(self.xx+.001*self.n*np.eye(len(self.xx)),self.xy)

class Router:
    def __init__(self):
        self.centers=[]
    def assign(self,x):
        if len(self.centers)<2:
            self.centers.append(x.copy())
            return len(self.centers)-1
        j=int(np.argmin(((self.centers-x)**2).sum(1)))
        self.centers[j]+=.05*(x-self.centers[j])
        return j

class Network:
    def __init__(self,d,m):
        self.rules=[[Rule(d,m,k==5) for _ in range(2 if k<4 else 1)] for k in range(6)]
        self.select=[0]*6
        self.routers=[Router(),Router()]
    def predict(self,x,reference):
        self.select[3]=int(reference)
        return np.stack([x@rules[j].w for rules,j in zip(self.rules,self.select)],1)
    def learn(self,x,y,random):
        n=len(x);xx=x.T@x;xy=x.T@y
        signals=[xy.ravel()/n,np.r_[x.mean(0),y.mean(0)]]
        self.select[:3]=[r.assign(v) for r,v in zip(self.routers,signals)]+[int(random)]
        for rules,j in zip(self.rules,self.select):rules[j].add(xx,xy,n)
        return signals
