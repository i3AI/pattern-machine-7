"""Cumulative residual directions with continuity of learned coordinates."""
import numpy as np

class Ridge:
    def __init__(self,d):
        self.xx=np.zeros((d,d));self.xy=np.zeros(d)
        self.w=self.xy.copy();self.n=0
    def update(self,x,y):
        self.n+=len(y);self.xx+=x.T@x;self.xy+=x.T@y
        self.w=np.linalg.solve(self.xx+.001*self.n*np.eye(len(self.w)),self.xy)

class Live:
    def __init__(self,d):
        self.model=Ridge(d)
        self.cross=np.zeros((d,d));self.left=np.zeros(d);self.right=np.zeros(d)
        self.n=0;self.tail=np.empty((0,d));self.bases=None
    def observe(self,x,y):
        pred=x@self.model.w
        g=x*(y-pred)[:,None]
        a=np.vstack([self.tail,g])
        h=np.lib.stride_tricks.sliding_window_view(a,8,axis=0).mean(2)[-len(x):]
        before=self.bases
        if len(self.tail):a=a[-len(x)-1:]
        l,r=a[:-1],a[1:]
        self.cross+=l.T@r;self.left+=l.sum(0);self.right+=r.sum(0);self.n+=len(l)
        c=self.cross-np.outer(self.left,self.right)/self.n
        u=np.linalg.eigh(c+c.T)[1][:,-2:][:,::-1]
        if before is None:self.bases=(u,u)
        else:
            p,_,q=np.linalg.svd(u.T@before[0])
            self.bases=(u@p@q,u*np.where((u*before[1]).sum(0)<0,-1,1))
        self.tail=g[-7:]
        self.model.update(x,y)
        return pred,h,before
