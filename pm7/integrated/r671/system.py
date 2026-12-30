import numpy as np
from pm7.integrated.r670.system import System
from pm7.integrated.r669.system import new
class Selector:
    def __init__(self,n):
        self.n=0;self.a=np.zeros((2,n));self.b=self.a.copy()
        self.xy=np.zeros((n,n));self.jump=np.zeros(n);self.last=None
    def observe(self,v):
        a=v[:-1] if self.last is None else np.vstack([self.last,v[:-1]])
        b=v[-len(a):];self.last=v[-1].copy()
        self.n+=len(a);self.xy+=a.T@b;self.jump+=((a-b)**2).sum(0)
        for i,x in enumerate([a,b]):
            self.a[i]+=x.sum(0);self.b[i]+=(x*x).sum(0)
    def rank(self):
        s=np.sqrt(self.b-self.a**2/self.n)
        R=(self.xy-np.outer(*self.a)/self.n)/np.outer(*s)
        return np.stack([(R**2).sum(1)-R.diagonal()**2,R.diagonal(),self.jump/self.n])
def make(k,w,picks):
    # Exactly identical methods share a deterministic evaluation.
    cache={};units=[]
    for i,j in enumerate(picks):
        key=(int(j),i==4)
        if key not in cache:
            u=System(k+400,w)
            if i==4:u.net.i=4
            cache[key]=u
        units.append(cache[key])
    return units,new(w,1)
