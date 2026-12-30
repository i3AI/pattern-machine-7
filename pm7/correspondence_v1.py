"""Two-feature specialization of Outcome with delayed paired observations."""
import numpy as np

def relative(c,y):
    loss=((c-y[:,None])**2).sum(2)
    return (loss[:,0]-loss[:,1])/(loss.sum(1)+1e-8)

def local(x,y):
    # Row i uses only 0..i-9. The first nine rows predict zero.
    z=np.column_stack([x,np.ones(len(x))])
    n=np.maximum(0,np.arange(len(x))-8)
    def past(v):
        return np.cumsum(np.concatenate([np.zeros_like(v[:1]),v]),0)[n]
    xx=past(z[:,:,None]*z[:,None,:])+.001*np.maximum(n,1)[:,None,None]*np.eye(2)
    xy=past(z*y[:,None])
    w=np.linalg.solve(xx,xy[:,:,None])[:,:,0]
    return np.clip((1+(z*w).sum(1))/2,0,1)
