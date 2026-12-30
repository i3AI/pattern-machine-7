import numpy as np
from pm7.integrated.r739.unit import forward,joint,shapes
def weight(pred,y):
    d=pred[:,0]-pred[:,1];v=(d*d).sum()
    return np.clip((d*(y-pred[:,1])).sum()/v,0,1) if v else .5
def update(p,y,basis):
    hist=p[np.arange(-384,0)[:,None]-np.arange(48)]
    f=forward(p,y)
    w=np.stack([joint(hist,y[-384:],b) for b in [basis,shapes(f)]])
    return w,y[-384:].mean(0)-np.einsum('ij,mjik->mk',hist.mean(0),w),f
def predict(hist,w,offset):
    return np.einsum('nij,mjik->nmk',hist,w)+offset

