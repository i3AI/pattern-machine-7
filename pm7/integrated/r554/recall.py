import numpy as np
from pm7.integrated.r546.unit import Unit

def snapshots(streams):
    # Parallel independent readers for the measured trajectory and diagnostic alternatives.
    n,T=streams.shape[:2]
    u=Unit(np.zeros((2*n,8,16)))
    compressed=streams[:,:,::-1].reshape(n,T,2,4,4).mean(-1)
    for t in range(2,T):
        x=np.concatenate([compressed[:,t-2],compressed[:,t-1]],2).reshape(2*n,1,8)
        u.observe(u.issue(x,np.zeros((2*n,1,16))),streams[:,t].reshape(2*n,1,16))
        yield t,u.w.reshape(n,2,8,16)
def select(bank,X,Y):
    loss=((X@bank-Y)**2).mean((1,2))
    logw=-6*loss/((Y**2).mean()+.01)
    w=np.exp(logw-logw.max());w/=w.sum()
    return w,w@bank.reshape(len(bank),-1)

