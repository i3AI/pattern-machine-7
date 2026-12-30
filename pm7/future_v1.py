"""Local direction selection by reduced rank prediction of the next update."""
import numpy as np
from .hierarchy_v1 import Unit

class Future(Unit):
    def __init__(self,d,m,k,shuffle=None):
        super().__init__(d,m,k)
        self.shuffle=shuffle
        self.auto=np.zeros_like(self.cross)
        self.count=0

    def observe(self,x,y):
        p=x@self.w
        g=(x[:,:,None]*(y-p)[:,None,:]).reshape(len(x),-1)
        msg=g@self.aligned
        self.n+=len(x)
        self.xx+=x.T@x
        self.xy+=x.T@y
        self.w=np.linalg.solve(self.xx+.001*self.n*np.eye(len(self.xx)),self.xy)
        if self.shuffle is None:
            a=g[:-1] if self.last is None else np.vstack([self.last,g[:-1]])
            b=g[-len(a):]
        else:
            a=g[:-1]
            b=self.shuffle.permutation(g[1:])
        self.last=g[-1].copy()
        self.count+=len(a)
        self.auto+=a.T@a
        self.cross+=a.T@b
        self.left+=a.sum(0)
        self.right+=b.sum(0)
        s=self.auto-np.outer(self.left,self.left)/self.count
        c=self.cross-np.outer(self.left,self.right)/self.count
        w=np.linalg.solve(s+.001*self.count*np.eye(len(s)),c)
        v=np.linalg.eigh(w.T@s@w)[1][:,::-1][:,:self.aligned.shape[1]]
        q=np.linalg.qr(w@v)[0]
        u,_,vt=np.linalg.svd(q.T@self.aligned)
        self.aligned=q@u@vt
        return msg,None,g,p
