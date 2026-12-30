import numpy as np
from pm7.integrated.r546.unit import Unit
def calibrate(x,y,blocks,delay):
    # Four ports. Input and target have shape [4, examples, channels].
    g=np.broadcast_to(1.1*np.eye(8),(4,8,8)).copy()
    h=np.zeros((4,8,y.shape[-1]))
    fast=Unit(h.copy())
    sums=np.zeros((2,2,4));prior=np.zeros((4,1,y.shape[-1]))
    for l,b in enumerate(np.unique(blocks)):
        X=x[:,blocks==b];Y=y[:,blocks==b]
        if l:
            err=X[:,:8]@np.linalg.solve(g,h)-Y[:,:8]
            sums[0,0]+=(err**2).sum((1,2))
            sums[0,1]+=(Y[:,:8]**2).sum((1,2))
        g+=X.swapaxes(1,2)@X;h+=X.swapaxes(1,2)@Y
        pending={}
        for i in range(X.shape[1]+delay):
            if i in pending:
                old,label=pending.pop(i)
                fast.observe(old,label)
            if i>=X.shape[1]:continue
            ticket=fast.issue(X[:,i:i+1],prior)
            if l and i>=X.shape[1]-8:
                sums[1,0]+=((ticket[2][:,0]-Y[:,i])**2).sum(1)
                sums[1,1]+=(Y[:,i]**2).sum(1)
            pending[i+delay]=ticket,Y[:,i:i+1]
    return np.linalg.solve(g,h),1-sums[:,0]/sums[:,1]
def route(X,T,R,t,r):
    scores=np.minimum(t,r)
    chosen=scores.argmax(1)
    states=X@T
    paths=states@R
    return states,paths,chosen,scores

