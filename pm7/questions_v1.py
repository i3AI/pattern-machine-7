"""Select predictions by the observed effects they help explain."""
import numpy as np
from .phase_v1 import fit

def bias(x):return np.column_stack([x,np.ones(len(x))])
def train(x,j,a,y,n):
    z=bias(x)
    return np.column_stack([fit(z[j==i],(a*y)[j==i]) for i in range(n)])
def predict(x,j,a,w):
    return a*(bias(x)@w)[np.arange(len(x)),j]
def select(p,tr,val):
    n=p.shape[1]
    x=p[:len(tr[0])]
    z=p[len(x):len(x)+len(val[0])]
    j,a,y=val
    error=(a*z[np.arange(len(z)),j]-y)**2
    def per(e):return np.bincount(j,weights=e)/np.bincount(j)
    def greedy(mode):
        chosen=[]
        for _ in range(3):
            def objective(i):
                subset=chosen+[i]
                if mode=='diverse':
                    b=bias(z[:,chosen])
                    return -np.mean((z[:,i]-b@fit(b,z[:,i]))**2)
                w=train(x[:,subset],*tr,n)
                e=(predict(z[:,subset],j,a,w)-y)**2
                return e.mean() if mode=='value' else per(e).mean()
            chosen.append(min([i for i in range(n) if i not in chosen],key=objective))
        return chosen
    return [greedy('value'),np.argsort(per(error))[:3].tolist(),greedy('diverse'),greedy('equal')]
