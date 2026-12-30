"""Append a response direction after checking out-of-sample benefit."""
import numpy as np
from .questions_v1 import bias,fit

class Space:
    def __init__(self,mode,U):
        self.mode=mode
        self.U=U.copy()
        self.readers=[]
    def learn(self,x,y,v,t):
        old=self.U
        w=fit(bias(x),y)[:-1]
        residual=w-old@(old.T@w)
        # Second Gram-Schmidt pass when a proposed direction is nearly redundant.
        residual-=old@(old.T@residual)
        possible=old.shape[1]<len(w) and np.linalg.norm(residual)>1e-8
        extra=np.column_stack([old,residual/np.linalg.norm(residual)]) if possible else old
        assert np.allclose(extra.T@extra,np.eye(extra.shape[1]),atol=1e-7)
        def evaluate(u):
            reader=fit(bias(x@u),y)
            return reader,(bias(v@u)@reader-t)**2
        before,e=evaluate(old)
        after,f=evaluate(extra)
        delta=e-f
        margin=.01+3*delta.std(ddof=1)/np.sqrt(len(t))
        add=bool(possible and {'Evidence':delta.mean()>margin,'Surprise':e.mean()>.25,'Always':True,'Three':len(old.T)<3,'Given':False,'Full':False}[self.mode])
        if add:self.U=extra
        self.readers.append(after if add else before)
        return [len(self.U.T),e.mean(),f.mean(),margin,int(add)]
    def predict(self,x,i):
        w=self.readers[i]
        return (x@self.U)[:,:len(w)-1]@w[:-1]+w[-1]
