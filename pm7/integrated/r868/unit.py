import numpy as np
from pm7.integrated.r867.unit import cluster,moments

def fit(g):
    h=g/g[:,-1:,-1:];m=h[:,-1,:-1]
    c=h[:,:-1,:-1]-m[:,:,None]*m[:,None,:]
    w=np.linalg.solve(c[:,:12,:12]+np.eye(12)*.01,c[:,:12,12:])
    return np.concatenate([w,m[:,None,12:]-m[:,None,:12]@w],1)
def joint(delta):
    a=delta.transpose(0,2,1)@delta
    frame=np.eye(12)
    for _ in range(8):
        for i in range(11):
            for j in range(i+1,12):
                x=a[:,i,i]-a[:,j,j];y=2*a[:,i,j]
                t=np.arctan2(2*(x@y),x@x-y@y)/4
                c,s=np.cos(t),np.sin(t)
                r=np.array([[c,s],[-s,c]])
                a[:,[i,j]]=r@a[:,[i,j]]
                a[:,:,[i,j]]=a[:,:,[i,j]]@r.T
                frame[[i,j]]=r@frame[[i,j]]
    return frame
def runnet(train,z,known):
    x=np.vstack([np.full((1,12),.5),train[:-1]])
    w=fit(moments(x.reshape(-1,256,12),train.reshape(-1,256,12)))
    delta=np.diff(w[:,:12],axis=0)
    basis=np.stack([joint(delta),np.linalg.svd(delta.reshape(-1,12),False)[2],np.eye(12),np.pad(cluster(w),((0,8),(0,0))),known])
    n=len(z);d=np.concatenate([np.broadcast_to(train[-17:],(n,17,12)),z],1)
    a=np.concatenate([d,np.ones((*d.shape[:2],1))],2)
    f=a[:,None,:-1]@w
    errors=f-d[:,None,1:]
    def energy(v):
        s=np.cumsum(v**2,2)
        return np.concatenate([s[:,:,15:16],s[:,:,16:]-s[:,:,:-16]],2)[:,:,:z.shape[1]]
    e=energy(errors);idx=e.sum(-1).argmin(1)
    pred=f[:,:,16:]
    whole=pred[np.arange(n)[:,None],idx,np.arange(z.shape[1])]
    local=np.take_along_axis(pred,e.argmin(1)[:,None],1)[:,0]
    out=[];chosen=[]
    for b in basis:
        ix=energy(errors@b.T).argmin(1)
        msg=np.take_along_axis(pred@b.T,ix[:,None],1)[:,0]
        out.append(whole+(msg-whole@b.T)@b);chosen.append(ix)
    recent=[]
    for t in range(z.shape[1]):
        u=fit(moments(d[:,t:t+16],d[:,t+1:t+17]))
        recent.append((a[:,t+16:t+17]@u)[:,0])
    return dict(pred=np.stack(out+[whole,np.stack(recent,1)],2),basis=basis,weights=w,choices=np.stack(chosen,2),whole=idx)
