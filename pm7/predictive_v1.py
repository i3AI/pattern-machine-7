"""Bounded online moments for predicting observations and signed action effects."""
from collections import deque
import numpy as np

class State:
    def __init__(self,d,g,h):
        self.d,self.h=d,h
        self.buf=deque(maxlen=h)
        self.C=np.eye(d)
        self.B=np.zeros((d,h*(d+g)))

    def observe(self,x,a,g):
        if len(self.buf)==self.h:
            old,action,_=self.buf.popleft()
            y=np.concatenate([np.r_[v,action*u] for v,_,u in self.buf]+[np.r_[x,action*g]])
            self.C+=np.outer(old,old)
            self.B+=np.outer(old,y)
        self.buf.append((x,a,g))

    def frames(self,random):
        e,q=np.linalg.eigh(self.C)
        w=(q/np.sqrt(e))@q.T
        def axes(M):return np.linalg.svd(M,full_matrices=False)[0]
        ext=self.B.reshape(self.d,self.h,-1)[:,:,:self.d].reshape(self.d,-1)
        return [w@axes(w@self.B),w@axes(w@ext),axes(self.B),q[:,::-1],random]

    def decoder(self,Q):
        return np.linalg.solve(Q.T@self.C@Q,Q.T@self.B)
