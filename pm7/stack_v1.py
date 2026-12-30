"""Two copies of Span communicate causal winner indices at a fixed lag."""
import numpy as np
from .span_v1 import Span

class Stack:
    def __init__(self):
        self.low=Span(capacity=32,width=4,d=4)
        self.low.threshold=4/3
        self.high=Span(capacity=64,width=2,d=32)
        self.high.threshold=2/3
        self.links=np.zeros((32,32))
        self.eye=np.eye(32)

    def learn(self,fragments):
        recent=[]
        for tick,x in enumerate(fragments):
            self.low.observe(x)
            m=self.low.means[:self.low.size]-x
            j=np.einsum('ijk,ijk->i',m,m).argmin()
            if tick>=8:
                i=recent.pop(0)
                self.links[i,j]+=1
                self.high.observe(self.eye[[i,j]])
            recent.append(j)

    def read(self,x):
        low=self.low.means
        _,idx=Span.read(low[:self.low.size],np.arange(4),x)
        upper=self.high.means[:self.high.size]
        def forecast(j):
            z,_=Span.read(upper,[0],self.eye[j,None,:])
            return z[:,1]
        freq=self.links[idx]
        denom=freq.sum(1,keepdims=True)
        probs=np.stack([forecast(idx),forecast((idx+1)%32),
                        np.divide(freq,denom,out=np.full_like(freq,1/32),where=denom>0)],1)
        return np.einsum('nmk,kij->nmij',probs,low),idx,probs
