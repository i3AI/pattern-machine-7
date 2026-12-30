from itertools import product
import numpy as np
from ..r434.context_v1 import Rule
paths=[p for k in range(5) for p in product(range(3),repeat=k)]
tests=paths[1:40]
def norm(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def train(x,a):
    out=[]
    for k in range(3):
        u=x[:-1][a==k];v=x[1:][a==k]
        r=Rule(48,48);r.add(u.T@u,u.T@v,len(u));out.append(r.w)
    return np.stack(out)

def roll(x,w,depth):
    allx=[x];front=x[:,None,:]
    for _ in range(depth):
        front=np.einsum('npi,aij->npaj',front,w,optimize=True).reshape(len(x),-1,48)
        allx.extend(front.transpose(1,0,2))
    return np.stack(allx,1)

def signature(x,w):
    forecast=roll(x,w,3)[:,1:]
    return (np.einsum('ni,npi->np',norm(x),norm(forecast))>.5).astype(float)

def graph_paths(start,edges):
    dest=[start]
    for p in paths[1:]:dest.append(edges[dest[paths.index(p[:-1])],p[-1]])
    return np.stack(dest,1)

def graph_signature(edges):
    s=np.arange(len(edges))
    return (graph_paths(s,edges)[:,1:40]==s[:,None]).astype(float)

class Count:
    def __init__(self,x,a):
        self.centers=np.empty((len(x),48));self.n=0
        codes=[]
        for v in norm(x):
            score=self.centers[:self.n]@v
            if self.n and score.max()>.5:
                idx=score.argmax()
            else:
                idx=self.n;self.centers[idx]=v;self.n+=1
            codes.append(idx)
        self.centers=self.centers[:self.n].copy()
        counts=np.zeros((self.n,3,self.n),int)
        np.add.at(counts,(codes[:-1],a,codes[1:]),1)
        self.edges=np.where(counts.sum(2)>0,counts.argmax(2),np.arange(self.n)[:,None])
        self.sig=graph_signature(self.edges)
    def code(self,x):
        return (norm(x)@self.centers.T).argmax(1)

def match(z,t):
    return (np.abs(z-t[:,None,:])).sum(-1).argmin(1)
def rates(x):
    return np.stack([x[...,i:j].sum(-1) for i,j in [(0,3),(3,12),(12,39)]],-1)
