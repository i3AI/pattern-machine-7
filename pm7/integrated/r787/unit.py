import numpy as np
from pm7.integrated.r786.unit import P,Link,pairs,quads,select,observe

class Route:
    def __init__(self,mode,k):
        self.mode=mode
        self.fixed=np.random.default_rng([787,k,2]).integers(6,size=4)
        self.teach=Link((4,6));self.upper=Link(216 if mode=='Flat' else 6)
    def choice(self):
        if self.mode=='Random':return self.fixed
        if self.mode=='Flat':
            j=self.upper.best();i=self.fixed.copy();i[P[j//36]]=[j//6%6,j%6];return i
        return self.teach.best()
    def train(self,x,y):
        if self.mode=='Flat':
            self.upper.add(quads(x),quads(y),4);return
        i=self.choice()
        self.upper.add(pairs(select(x,i)),pairs(select(y,i)),4)
        if self.mode=='Local':
            self.teach.add(x,y,4);return
        if self.mode=='Random':return
        z=x[:-4]*y[4:]
        def outside(v):
            a=v.sum(2)
            total=a.sum(1,keepdims=True)-a
            if self.mode=='Shift':total=np.roll(total,62,axis=0)
            return total[:,:,None]
        self.teach.s+=(z*outside(z)).sum(0)
        self.teach.n+=(abs(z)*outside(abs(z))).sum(0)
    def decode(self):
        i=self.choice();j=self.upper.best()
        g=j if self.mode=='Flat' else j*36+6*i[P[j,0]]+i[P[j,1]]
        return i,g,self.upper.coef()[j]
