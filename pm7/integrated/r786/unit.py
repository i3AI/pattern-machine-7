import numpy as np
from itertools import combinations
P=np.array(list(combinations(range(4),2)))
def pairs(x):return x[...,P[:,0]]*x[...,P[:,1]]
def quads(x):
    return (x[:,P[:,0],:,None]*x[:,P[:,1],None,:]).reshape(len(x),216)
def select(z,i):return z[:,np.arange(4),i]

class Link:
    def __init__(self,shape):
        self.n=np.zeros(shape);self.s=self.n.copy();self.m=self.n.copy()
    def add(self,x,y,h):
        z=x[:-h]*y[h:]
        self.n+=abs(z).sum(0);self.s+=z.sum(0);self.m+=(x[:-h]*(y[h:]!=0)).sum(0)
    def best(self,local=False):
        score=self.s/(32+self.n)
        if local:score=self.n/(32+self.n)*(1-(self.m/np.maximum(self.n,1))**2)
        return abs(score).argmax(-1)
    def coef(self):return self.s/(32+self.n)

class Tree:
    def __init__(self,mode):
        self.lo=Link((4,6));self.hi=Link(6);self.mode=mode
    def choice(self):return self.lo.best(self.mode=='Local')
    def train(self,x,y):
        i=self.choice()
        self.hi.add(pairs(select(x,i)),pairs(select(y,i)),4)
        self.lo.add(x,y,1)
    def predict(self,x):
        i=self.choice();j=self.hi.best(self.mode=='Local')
        z=select(x,i)
        v=z*self.lo.coef()[np.arange(4),i]
        w=pairs(z)[:,j]*self.hi.coef()[j]
        return i,j*36+6*i[P[j,0]]+i[P[j,1]],v,w

class Flat:
    def __init__(self):
        self.lo=Link((4,6));self.hi=Link(216)
    def train(self,x,y):
        self.lo.add(x,y,1);self.hi.add(quads(x),quads(y),4)
    def predict(self,x):
        i=self.lo.best();j=self.hi.best()
        return i,j,select(x,i)*self.lo.coef()[np.arange(4),i],quads(x)[:,j]*self.hi.coef()[j]

def observe(x,choice,random,u):
    options=np.array([[z for z in range(4) if z not in p] for p in P])
    omit=(u*4).astype(int) if random else options[choice,(u*2).astype(int)]
    return x*(np.arange(4)!=omit[...,None])
