import numpy as np
from ..r434.context_v1 import Rule

def features(p,y):
    dot=(p*y).sum((1,2));a=np.linalg.norm(p,axis=(1,2));b=np.linalg.norm(y,axis=(1,2))
    return np.column_stack((np.ones(len(p)),dot/np.maximum(a*b,1e-12),
        ((p-y)**2).sum((1,2))/np.maximum(a*a+b*b,1e-12),np.minimum(a,b)/np.maximum(np.maximum(a,b),1e-12)))

class Gain:
    def __init__(self,n):
        self.r=Rule(n,1)
    def predict(self,f):
        return float(np.clip(f@self.r.w[:,0],0,1))
    def observe(self,f,delta,residual):
        x=delta[:,None]*f
        self.r.add(x.T@x,x.T@residual[:,None],len(delta))
