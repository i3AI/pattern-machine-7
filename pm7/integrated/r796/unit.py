import numpy as np
from itertools import combinations
from pm7.integrated.r795.unit import Wide,chain,embed,Frame
groups=np.array(list(combinations(range(6),4)))
def nearest(f,y):
    d=(y*y).sum(-1)[...,None]+(f.z*f.z).sum(1)-2*(y@f.z.T)
    return np.where(d.min(-1)<=f.radius2,d.argmin(-1),-1)
def decode(f,m,p,gate):
    flat=p.reshape(-1,p.shape[-1]);n=len(f.z)
    y=np.broadcast_to(f.x,(len(flat),n,3)).copy()
    valid=np.ones(y.shape[:2],bool)
    for key in flat.T[::-1]:
        ix=gate[key]
        if ix.any():
            h=nearest(f,y[ix,:,:2]);g=m[key[ix,None],h]
            valid[ix]&=(h>=0)&(g>=0)
            y[ix]=f.x[g]
        y[~ix]=y[~ix]@f.T[key[~ix]]
    return np.where(valid,nearest(f,y[:,:,:2]),-1).reshape(p.shape[:-1]+(n,))
def read(x,M,mean):
    return np.where(M>=0,x[np.arange(len(x))[:,None,None],M],mean)
def proposals(m,mean,validation):
    frames=[];loss=[]
    for group in groups:
        f=Frame(embed(m[group],-1),m);frames.append(f)
        losses=[]
        for x,p,y in validation:
            pred=read(x,f.decode(p),mean)
            losses.append(np.stack([((pred-np.roll(y,d,0))**2).mean((1,2)) for d in (0,1)]))
        loss.append(np.concatenate(losses,1))
    x,p,y=validation[0]
    direct=read(x,chain(p,m),mean)
    base=np.stack([((direct-np.roll(y,d,0))**2).mean((1,2)) for d in (0,1)])
    loss=np.array(loss)
    err=np.stack([(loss[:,:,:len(x)]-base)[:,:,p[:,0,0]==a].mean(-1) for a in range(6)],2)
    return frames,loss[:,:,len(x):].mean(2),err
