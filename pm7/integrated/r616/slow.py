import numpy as np
from pm7.integrated.r615.life import forecast
from pm7.integrated.r614.private import private
def models(z,perm,mask):
    fast=[];wins=[]
    for t,(p,B,O,edge,T) in enumerate(forecast(z,perm,mask)):
        fast.append(p[:2]);wins.append(((O-z[t+1,:,None])**2).sum(2).argmin(1))
    fast=np.stack(fast)
    past=fast[:,1].reshape(-1,4,8,8).mean(1)
    actual=z[1:].reshape(-1,4,8,8).mean(1)
    def run(a):return np.stack([np.einsum('ij,ijd->id',B,O) for B,O in private(a,perm)])
    repeat=run(past);raw=run(actual)
    g=np.tile(np.eye(8),(11,8,1,1));h=np.zeros_like(g);G=np.tile(np.eye(64),(8,1,1));H=np.zeros((8,64,8))
    idx=np.arange(8);out=[]
    for i in range(len(actual)-1):
        t=4*(i+1)
        select=np.stack([idx*0,idx*0+1,idx*0+2,3+wins[t-1]])
        a=np.stack([repeat[i],raw[i],past[i],actual[i]])
        d=z[max(t-7,0):t+1]
        x=np.pad(d,((8-len(d),0),(0,0),(0,0)),mode='edge').transpose(1,0,2).reshape(8,64)
        p=(a[...,None,:]@np.linalg.solve(g[select,idx],h[select,idx]))[...,0,:]
        wide=(x[:,None]@np.linalg.solve(G,H))[:,0]
        out.append(np.concatenate([p,wide[None],actual[i,None]]))
        y=actual[i+1]
        g[select,idx]+=a[...,None]*a[...,None,:];h[select,idx]+=a[...,None]*y[:,None,:]
        G+=x[:,:,None]*x[:,None];H+=x[:,:,None]*y[:,None]
    return np.stack(out),fast,past,actual,repeat,raw,np.array(wins)
