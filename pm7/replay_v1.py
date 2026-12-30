"""Replay ordered pairs from a learned bank. No task labels from the world."""
import numpy as np
from .bank_v1 import ridge

def tasks(w,rng,n=128):
    k=len(w)
    order=np.repeat(np.indices((k,k)).reshape(2,-1).T,n,axis=0)
    x=rng.uniform(-1,1,(len(order),5,6))
    y=x@w[order[:,0]]@w[order[:,1]]+rng.normal(0,.03,x.shape)
    return x,y,order

def features(x,y):
    return np.column_stack(((x.transpose(0,2,1)@y/4).reshape(len(x),36),np.ones(len(x))))

class Decoder:
    names=['joint','parts','restricted','search','local']
    def __init__(self,bank,rng):
        self.w=w=bank.maps()
        k=self.k=len(w)
        x,y,p=tasks(w,rng)
        h=features(x[:,:4],y[:,:4])
        i,j=p.T
        labels=np.eye(k)[p].reshape(len(p),2*k)
        self.joint=ridge(h,np.eye(k*k)[i*k+j])
        self.parts=ridge(h,labels)
        self.restricted=ridge(h[i==j],labels[i==j])

    def predict(self,x,y,q):
        w,k=self.w,self.k
        h=features(x,y)
        def parts(matrix):
            return (h@matrix).reshape(len(x),2,k).argmax(2)
        def decode(j):
            return np.column_stack((j//k,j%k))
        routes=[decode((h@self.joint).argmax(1)),parts(self.parts),parts(self.restricted)]
        # Explicit search is an independent control.
        products=(w[:,None]@w[None]).reshape(k*k,6,6)
        errors=((x[:,None]@products-y[:,None])**2).mean((2,3))
        routes.append(decode(errors.argmin(1)))
        pred=[(q[:,None]@w[p[:,0]]@w[p[:,1]])[:,0] for p in routes]
        pred.append((q[:,None]@ridge(x,y))[:,0])
        return np.stack(routes,axis=1),np.stack(pred,axis=1)
