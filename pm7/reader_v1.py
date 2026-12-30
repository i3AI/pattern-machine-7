"""Cross-region reader with delayed targets and optional projection of past evidence."""
import numpy as np

def products(x):
    return (x[0,:,:,None]*x[1,:,None,:]).reshape(x.shape[1],-1)

def align(x,previous,current):
    u,_,vt=np.linalg.svd((x@current).T@(x@previous))
    result=current@u@vt
    assert np.linalg.norm(x@(result-previous))<=np.linalg.norm(x@(current-previous))+1.e-8
    return result

class Reader:
    def __init__(self,d):
        self.C=np.zeros((d,d))
        self.B=np.zeros((d,32))
        self.count=0
    def observe(self,p,y):
        self.C+=p.T@p
        self.B+=p.T@y
        self.count+=len(p)
    def fit(self,q=None):
        if q is None:q=np.eye(len(self.C))
        return np.linalg.solve(q.T@self.C@q+np.eye(q.shape[1]),q.T@self.B)
    def whiten(self):
        e,q=np.linalg.eigh(self.C)
        return (q*np.sqrt(max(1,self.count)/(1+e)))@q.T
