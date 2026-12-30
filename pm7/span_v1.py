"""Online trajectory prototypes with a single masked read. No phase labels."""
import numpy as np

class Span:
    def __init__(self,key=None,capacity=64,width=12,d=8):
        self.means=np.zeros((capacity,width,d))
        self.count=np.zeros(capacity,int)
        self.size=0
        self.key=slice(None) if key is None else key
        self.threshold=4 if key is None else 4*len(key)/width

    def observe(self,x):
        delta=self.means[:self.size,self.key]-x[self.key]
        dist=np.einsum('ijk,ijk->i',delta,delta)
        if self.size<len(self.means) and (not self.size or dist.min()>self.threshold):
            j=self.size
            self.size+=1
        else:j=dist.argmin()
        self.count[j]+=1
        self.means[j]+=(x-self.means[j])/self.count[j]

    @staticmethod
    def read(bank,indices,evidence):
        keys=bank[:,indices].reshape(len(bank),-1)
        score=2*evidence.reshape(len(evidence),-1)@keys.T-(keys**2).sum(1)
        best=score.argmax(1)
        weights=np.exp((score-score.max(1,keepdims=True))/.25)
        weights/=weights.sum(1,keepdims=True)
        return (weights@bank.reshape(len(bank),-1)).reshape(len(evidence),*bank.shape[1:]),best
