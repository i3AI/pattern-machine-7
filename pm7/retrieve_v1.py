"""Bounded retrieval by measured dynamics or static second moments."""
import numpy as np
from .phase_v1 import fit
from .restore_v1 import Store

def signature(x):
    return np.stack([fit(x[:-1],x[1:]),x.T@x/len(x)])

class Memory:
    def __init__(self,seed):
        self.blocks=[]
        self.rng=np.random.default_rng([seed,346])
        self.sample=np.random.default_rng([seed,346,1])
    def add(self,t,x,y):
        j=t if t<48 else self.rng.integers(t+1)
        if j>=48:return
        safe=y.copy()
        safe[-6:]=np.nan
        item=(t,x.copy(),safe,signature(x))
        if t<48:self.blocks.append(item)
        else:self.blocks[j]=item
    def choices(self,prefix):
        assert prefix.shape==(64,8)
        if not self.blocks:return [[],[],[]]
        d=np.stack([b[3] for b in self.blocks])-signature(prefix)
        choices=list(np.argsort((d*d).sum((2,3)),axis=0,kind='stable')[:16].T)
        choices.append(self.sample.choice(len(d),min(len(d),16),replace=False))
        return choices
    def replay(self,choice,x,dual=False):
        store=Store()
        ids=[]
        for i in sorted(choice,key=lambda j:self.blocks[j][0]):
            t,a,b,_=self.blocks[i]
            ids.append(t)
            store.add(a,b)
        p,h=store.forecasts(x,dual)
        assert np.isfinite(p).all()
        return ids,p,h
