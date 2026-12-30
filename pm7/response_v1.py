"""A shared sensory projection chosen by learned responses to actions."""
import numpy as np
from .conditional_v1 import bind
from .phase_v1 import fit

class Response:
    def __init__(self,width=8):
        d=(width+1)*3
        self.xx=np.zeros((d,d))
        self.xy=np.zeros(d)
        self.n=0
    def add(self,x,f,y):
        a=bind(x,f)
        self.xx+=a.T@a
        self.xy+=a.T@y
        self.n+=len(a)
    def solve(self,U):
        m=np.zeros((U.shape[0]+1,U.shape[1]+1))
        m[:-1,:-1]=U
        m[-1,-1]=1
        q=np.kron(m,np.eye(3))
        return np.linalg.solve(q.T@self.xx@q+self.n*.001*np.eye(q.shape[1]),q.T@self.xy)
    def directions(self,marginal=False):
        if marginal:
            ix=np.arange(2,len(self.xy),3)
            return np.linalg.solve(self.xx[np.ix_(ix,ix)]+self.n*.001*np.eye(len(ix)),self.xy[ix])[:-1,None]
        return self.solve(np.eye(len(self.xy)//3-1)).reshape(-1,3)[:-1]

def basis(readers,marginal=False):
    return np.linalg.svd(np.column_stack([r.directions(marginal) for r in readers]),full_matrices=True)[0][:,:3]

def forecast(reader,U,x,f):
    return bind(x@U,f)@reader.solve(U)
