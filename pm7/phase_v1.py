"""Learn predictive directions without assuming an angular coordinate system."""
from itertools import combinations_with_replacement
from math import factorial
import numpy as np

def expand(x,degree=2):
    blocks=[x]
    for k in range(2,degree+1):
        terms=list(combinations_with_replacement(range(x.shape[1]),k))
        weights=np.array([factorial(k)/np.prod([factorial(t.count(i)) for i in set(t)]) for t in terms])
        b=x[:,[t[0] for t in terms]]
        for i in range(1,k):b*=x[:,[t[i] for t in terms]]
        blocks.append(b*np.sqrt(weights))
    return np.column_stack(blocks)

def fit(x,y):
    return np.linalg.solve(x.T@x+len(x)*.001*np.eye(x.shape[1]),x.T@y)

class Phase:
    def __init__(self,x,r,degree=2,variance=False,check=False):
        self.degree=degree
        # Each adjacent pair contributes its two ends, and their cross product.
        c=b=s=0
        for start in range(0,len(x)-1,1024):
            z=expand(x[start:start+1025],degree)
            a,t=z[:-1],z[1:]
            c=c+a.T@a+t.T@t
            b=b+a.T@t
            s=s+a.sum(0)+t.sum(0)
        n=len(x)-1
        self.mean=s/(2*n)
        C=c/(2*n)-np.outer(self.mean,self.mean)
        # Center cross moments with source and target endpoint corrections.
        first,last=expand(x[[0,-1]],degree)
        B=b/n-np.outer((s+first-last)/(2*n),self.mean)-np.outer(self.mean,(s+last-first)/(2*n))+np.outer(self.mean,self.mean)
        if check:
            z=expand(x,degree)-self.mean
            assert np.allclose(C,(z[:-1].T@z[:-1]+z[1:].T@z[1:])/(2*n))
            assert np.allclose(B,z[:-1].T@z[1:]/n)
        e,q=np.linalg.eigh(C)
        w=(q/np.sqrt(e+.001))@q.T
        self.W=q[:,::-1][:,:r] if variance else w@np.linalg.svd(w@B@w,full_matrices=False)[0][:,:r]
        z=self.read(x)
        self.forward=fit(z[:-1],z[1:])
        self.reverse=fit(z[1:],z[:-1])
    def read(self,x):
        return np.vstack([(expand(x[j:j+1024],self.degree)-self.mean)@self.W for j in range(0,len(x),1024)])
