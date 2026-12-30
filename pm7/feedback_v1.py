"""Transfer delayed error dynamics between two-reader banks."""
import numpy as np
from .common_v1 import Outcome,inputs,augment

def history(c,y):
    l=((c-y[:,None])**2).sum(2)
    s=(l[:,0]-l[:,1])/(l.sum(1)+1e-8)
    h=np.lib.stride_tricks.sliding_window_view(s,32)[:-9]
    return h.reshape(-1,8,4).mean(2),s[40:]

def transfer(training,h):
    X,s,d,r=[np.concatenate(v) for v in zip(*training)]
    model=Outcome()
    model.update(*inputs(X,np.empty((len(X),0))),s[:,None])
    w=model.W.reshape(9,5,9)[:,-1,-1]
    z=augment(X)
    normal=z.T@((d*d).sum(1)[:,None]*z)
    direct=np.linalg.solve(normal+.001*len(X)*np.eye(9),z.T@(d*r).sum(1))
    a=h[:,-1]
    scores=np.column_stack([augment(h)@w,a,a+10.5/4*(a-h[:,-2]),a*0,2*(augment(h)@direct)-1])
    return np.clip((scores+1)/2,0,1)
