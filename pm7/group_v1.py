"""Maximum spanning forest and within-group compression for a fixed number of groups."""
import numpy as np
from .address_v1 import private
from .channel_v1 import means

def partition(n,pairs,scores,count):
    labels=np.arange(n)
    for a,b in pairs[np.argsort(-scores)]:
        if len(np.unique(labels))<=count:break
        labels[labels==labels[b]]=labels[a]
    return np.unique(labels,return_inverse=True)[1]

def compress(pairs,scores,products,labels,width):
    blocks=[]
    for i in np.unique(labels):
        ids=np.flatnonzero((labels[pairs]==i).all(1))
        ids=ids[np.argsort(-scores[ids])[:6*width]]
        if not len(ids):
            blocks.append((np.zeros((len(products),width)),ids,np.empty(0),np.empty((0,width))))
            continue
        x=products[:,ids]
        mu=x[2048:4096].mean(0)
        a=x[2048:4096]-mu
        c=a[:-1].T@a[1:]
        v=np.linalg.eigh(c+c.T)[1][:,-width:][:,::-1]
        v=np.pad(v,((0,0),(0,width-v.shape[1])))
        h=np.zeros((len(x),width))
        h[7:]=(means(x,8,np.arange(7,len(x)))-mu)@v
        blocks.append((h,ids,mu,v))
    return blocks

