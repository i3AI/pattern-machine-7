import numpy as np
from pm7.integrated.r865.unit import fit

def moments(x,y):
    a=np.concatenate([x,y,np.ones((*x.shape[:-1],1))],-1)
    return a.swapaxes(-1,-2)@a
def bank(train):
    t=train.reshape(-1,128,12)
    g=moments(np.vstack([np.full((1,12),.5),train[:-1]]).reshape(t.shape),t)
    total=g.sum(0,keepdims=True)
    h=total[0]/total[0,-1,-1]
    mu=h[-1,:-1];c=h[:-1,:-1]-np.outer(mu,mu)
    w=np.linalg.solve(c[:12,:12]+np.eye(12)*.01,c[:12,12:])
    return fit(g),g[:,-1,:12]/128,fit(total)[0],np.vstack([w,mu[12:]-mu[:12]@w])
def test(train,z,truth_weights):
    w,means,glob,full=bank(train)
    n=len(z)
    x=np.concatenate([np.broadcast_to(train[-18:],(n,18,12)),z],1)
    hist=np.concatenate([x,np.ones((*x.shape[:-1],1))],2)
    out=[];which=[]
    for i in range(z.shape[1]):
        a=hist[:,i+1:i+18]
        b=x[:,i+2:i+18]
        pred=np.clip(a[:,None]@w,0,1)
        e=((pred[:,:,:16]-b[:,None])**2).mean(2)
        l=e.argmin(1);h=e.mean(2).argmin(1)
        d=((a[:,:16,:12].mean(1)[:,None]-means)**2).sum(2).argmin(1)
        f=pred[:,:,-1]
        v=a[:,-1]
        recent=fit(moments(a[:,:16,:12],b))
        out.append(np.stack([np.take_along_axis(f,l[:,None],1)[:,0],f[np.arange(n),h],f[np.arange(n),d],f.mean(1),v@glob,v@full,(v[:,None]@recent)[:,0],(truth_weights*f).sum(1)],1))
        which.append(np.c_[l,h,d])
    return dict(pred=np.clip(np.stack(out,1),0,1),which=np.stack(which,1),weights=w,means=means,glob=glob,full=full)
