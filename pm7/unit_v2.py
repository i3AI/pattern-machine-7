"""Causal batches of 64. Memory is independent of stream duration."""
import numpy as np
from .streaming_v1 import Predictor,training

class StreamUnit:
    def __init__(self,d,m,k,start,cut,seed=None):
        self.start=start;self.cut=cut;self.n=0;self.k=k
        self.rng=None if seed is None else np.random.default_rng(seed)
        self.xx=np.zeros((d,d));self.xy=np.zeros((d,m));self.w=self.xy.copy()
        self.rule=Predictor(d*m,m,k)
        self.tail=np.empty((0,d*m+m));self.state=None

    def observe(self,x,y):
        assert len(x)==len(y)==64
        pred=x@self.w
        g=(x[:,:,None]*(y-pred)[:,None,:]).reshape(64,-1)
        msg=None if self.state is None else (g-self.state[0])@self.state[4]
        block=np.vstack([self.tail,np.column_stack([g,y])])
        offset=self.n-len(self.tail)
        self.n+=64
        self.xx+=x.T@x;self.xy+=x.T@y
        self.w=np.linalg.solve(self.xx+.001*self.n*np.eye(len(self.xx)),self.xy)
        lo=max(self.start,self.n-192)
        ids=np.arange(lo,self.n-128)
        if len(ids):
            if self.rng is not None:
                assert lo%8==len(ids)%8==0
                ids=ids[::8]+self.rng.integers(0,8,len(ids)//8)
            split=g.shape[1]
            self.rule.add(*training(block[:,:split],block[:,split:],ids-offset))
        self.tail=block[-135:].copy()
        if self.n>=self.cut and (self.n-self.cut)%512==0:
            self.state=self.rule.refresh()
        return msg,pred,g
