"""Delayed additive correction. Both learners update against original measurements."""
import numpy as np
from .phase_v1 import fit
from .anchor_v1 import refresh,translate

def fast(bits):
    n=len(bits)
    x=np.column_stack([np.ones(n),np.vstack([np.zeros(8),bits[:-1]])])
    xx=np.zeros((9,9));xy=np.zeros((9,8));w=xy.copy()
    pred=np.empty_like(bits);g=np.empty((n//8,72))
    for i in range(0,n,64):
        a=x[i:i+64];y=bits[i:i+64];p=a@w
        pred[i:i+64]=p
        g[i//8:i//8+8]=np.einsum('bti,btj->bij',a.reshape(8,8,9),(y-p).reshape(8,8,8)).reshape(8,72)/8
        xx+=a.T@a;xy+=a.T@y
        w=np.linalg.solve(xx+.001*(i+64)*np.eye(9),xy)
    return pred,g

def evaluate(data,records):
    rng=np.random.default_rng(427)
    bits=np.unpackbits(data[:,None],axis=1).astype(float)*2-1
    pred,g=fast(bits)
    n=len(g)
    def past(a):
        out=np.zeros_like(a)
        out[8:]=np.lib.stride_tricks.sliding_window_view(a,8,axis=0)[:-1].mean(2)
        return out
    last=past(g);history=past(bits.reshape(n,8,8).mean(1))
    err=(bits-pred).reshape(n,8,8)
    target=err.mean(1)
    correction=np.zeros((n,7,8))
    examples=[];prev=first=None
    for i in range(2304,n,256):
        tr=slice(i-2112,i-64);now=slice(i,i+256)
        links=refresh(g[i-2113:i-65],last[tr],target[tr],prev,first,rng)
        first=links[2];prev=links[0]['v']
        mh=history[tr].mean(0);mt=target[tr].mean(0)
        wh=fit(history[tr]-mh,target[tr]-mt)
        correction[now,0]=translate(last[now],links[0])
        correction[now,1]=translate(last[now],links[4])
        correction[now,2]=translate(last[now],links[5])
        correction[now,3]=translate(last[i-256:i],links[0])
        correction[now,4]=(history[now]-mh)@wh+mt
        correction[now,5]=mt
        if i in records:
            a=8*i
            examples.append(dict(t=a,past=data[a-8:a],byte=data[a:a+8],bits=bits[a:a+8],fast=pred[a:a+8],last=last[i],lag=last[i-256],history=history[i],mh=mh,wh=wh,mt=mt,links=[links[0],links[4],links[5]],target=target[i],correction=correction[i],output=pred[a]+correction[i]))
    return err,correction,examples
