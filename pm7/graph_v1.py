"""Undirected response products. Selection reads only local messages."""
import numpy as np
from .hierarchy_v1 import Unit

class Router:
    def __init__(self,n):
        self.i,self.j=np.triu_indices(n,1)
        self.sums=np.zeros((5,len(self.i)))
        self.n=0;self.last=None
    def products(self,z):
        return z[:,self.i]*z[:,self.j]
    def observe(self,v):
        a=v if self.last is None else np.vstack([self.last,v])
        self.last=v[-1].copy()
        l,r=a[:-1],a[1:]
        self.n+=len(l)
        self.sums+=np.array([t.sum(0) for t in (l,r,l*l,r*r,l*r)])
    def scores(self):
        a,b,x,y,z=self.sums/self.n
        return (z-a*b)/np.sqrt(np.maximum((x-a*a)*(y-b*b),1e-16))

class Graph:
    def __init__(self,edges):
        self.edges=edges
        self.unit=Unit(len(edges),1,2)
        self.tail=np.zeros((7,2))
    def observe(self,v):
        # Unit's prediction remains zero by using residual products directly.
        u=self.unit
        g=v[:,self.edges]
        a=np.vstack([self.tail,g@u.aligned]);self.tail=a[-7:].copy()
        u.n+=len(g)
        x=g if u.last is None else np.vstack([u.last,g])
        u.last=g[-1].copy()
        u.cross+=x[:-1].T@x[1:];u.left+=x[:-1].sum(0);u.right+=x[1:].sum(0)
        c=u.cross-np.outer(u.left,u.right)/(u.n-1)
        v=np.linalg.eigh(c+c.T)[1][:,-2:][:,::-1]
        p,_,q=np.linalg.svd(v.T@u.aligned)
        u.aligned=v@p@q
        return np.lib.stride_tricks.sliding_window_view(a,8,axis=0).mean(-1)
