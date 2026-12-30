import numpy as np
from pm7.integrated.r546.unit import Unit
from pm7.integrated.r557.link import Link
def summary(loss):
    return (loss[...,0]-loss[...,1])/(loss.sum(-1)+1e-8)
def rates(z):
    return np.stack([np.ones_like(z),z],-1)
def windows(y,h,ids):
    X=y[:,:16].reshape(-1,4,4).mean(2)
    return np.column_stack([X[ids-1],X[ids]]),y[ids+h,16:]
def read(X,link):
    return (X@link.maps()[1:3]).reshape(2,len(X),4,16).transpose(1,2,3,0)
def blend(p,w):
    return p[...,1,None]+(p[...,0]-p[...,1])[...,None]*w[None,:,None,:]
def teach(link,x,y):
    for a,b in zip(x,y):link.observe(a,b)
def lifetime(stream):
    links=[Link(8,64) for _ in (1,3)]
    upper=Unit(np.zeros((1,3,1)))
    last=np.zeros((2,4))
    for seen,fresh in stream:
        recent=[];probes=[]
        for h,link in zip((1,3),links):
            x,y=windows(seen,h,np.arange(1,32-h))
            err=[]
            for i,(a,b) in enumerate(zip(x,y)):
                if i>=len(x)-8:
                    pred=read(a[None],link)[0]
                    err.append((pred-b.reshape(4,16,1))**2)
                link.observe(a,b)
            recent.append(summary(np.mean(err,(0,2))))
            hidden,_=windows(fresh,h,np.arange(1,9))
            X,Y=windows(fresh,h,np.arange(12-h,20-h))
            probes.append((read(hidden,link),read(X,link),X,Y))
        rec=np.array(recent)
        features=np.stack([np.ones_like(last),rec,last],-1)
        gain=(.5+features@upper.w[0,:,0]).clip(0,1)
        w=np.stack([gain,np.ones_like(last),np.zeros_like(last),np.full_like(last,.5),
                    .5-.5*rec,.5-.5*last,np.roll(gain,1,1)],-1)
        yield features,w,probes,upper.w.copy()
        terms=[];bases=[];truth=[]
        for i,(link,(_,p,X,Y)) in enumerate(zip(links,probes)):
            delta=p[...,0]-p[...,1]
            terms.append((delta[...,None]*features[i][None,:,None,:]).reshape(-1,3))
            bases.append(p.mean(-1).ravel())
            truth.append(Y.ravel())
            last[i]=summary(((p-Y.reshape(8,4,16,1))**2).mean((0,2)))
            teach(link,X,Y)
        ticket=upper.issue(np.vstack(terms)[None],np.concatenate(bases)[None,:,None])
        upper.observe(ticket,np.concatenate(truth)[None,:,None])

