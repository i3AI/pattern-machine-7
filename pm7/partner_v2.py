"""Leading direction for predicting another sensor bank, from paired moments."""
import numpy as np
class Partner:
    def __init__(self,d=2):
        self.n=0;self.s=np.zeros(d);self.t=np.zeros(2)
        self.xx=np.zeros((d,d));self.xy=np.zeros((d,2))
    def add(self,x,y):
        self.n+=len(x);self.s+=x.sum(0);self.t+=y.sum(0)
        self.xx+=x.T@x;self.xy+=x.T@y
    def solve(self):
        x=self.s/self.n;y=self.t/self.n
        c=self.xx/self.n-np.outer(x,x)
        w=np.linalg.solve(c+.001*np.eye(len(x)),self.xy/self.n-np.outer(x,y))
        v=np.linalg.eigh(w.T@c@w)[1][:,-1]
        d=w@v
        return x,d/max(np.linalg.norm(d),1e-12),w@np.outer(v,v),y
