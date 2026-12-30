"""Ground two estimates in delayed outcomes, conditioning on their disagreement."""
import numpy as np
from .conditional_v1 import Reader

def cell(p,g,sd):
    return np.searchsorted([1,2,4],np.linalg.norm(p-g,axis=1)/sd,side='right')

class Receiver:
    def __init__(self):
        self.direct=[Reader(),Reader()]
        self.sums=np.zeros((2,4,5))
    def update(self,p,g,q,sd,y):
        k=cell(p,g,sd)
        v=np.column_stack([np.ones(len(p)),((p-y)**2).sum(1),((g-y)**2).sum(1),((p-g)**2).sum(1),((p-g)*(y-g)).sum(1)])
        np.add.at(self.sums,(q,k),v)
        for j in range(2):
            i=q==j
            if i.any():self.direct[j].update(np.column_stack([p[i],g[i],np.ones(i.sum())]),y[i])
    def predict(self,p,g,q,sd):
        k=cell(p,g,sd)
        _,a,b,_,_=self.sums.sum(1)[q].T
        hist=np.divide(b,a+b,out=np.full(len(p),.5),where=a+b>0)
        _,a,b,d,e=self.sums[q,k].T
        conflict=np.divide(b,a+b,out=hist.copy(),where=a+b>0)
        blend=np.divide(e,d,out=hist.copy(),where=d>0).clip(0,1)
        w=np.column_stack([hist,conflict,blend])
        out=np.empty_like(p)
        for j,m in enumerate(self.direct):
            i=q==j
            out[i]=m.predict(np.column_stack([p[i],g[i],np.ones(i.sum())])) if m.n else (p[i]+g[i])/2
        return np.concatenate([p[:,None],g[:,None],g[:,None]+w[:,:,None]*(p-g)[:,None],out[:,None]],1),w,k
