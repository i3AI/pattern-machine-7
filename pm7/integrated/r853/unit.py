import numpy as np
from pm7.integrated.r851.unit import predict
def axes(a,b,r,old):
    x=a-a.mean(0)
    v=x.T@b
    u=x.T@b[r.permutation(len(b))]
    p=old.copy()
    for j,c in [(0,v@v.T),(1,x.T@x),(3,u@u.T)]:
        d=np.linalg.eigh(c)[1][:,-1]
        p[j]=d if d@old[j]>=0 else -d
    return p,a.mean(0)
def learn(old,x,m,source,k):
    r=np.random.default_rng([853,k,1])
    w=np.tile(old['fast'][1],(8,3,1,1))
    u=np.tile(old['upper'],(8,3,1,1))
    past=old['past'][1].copy();hist=old['buf'].copy()
    proj=r.normal(size=(4,24));proj/=np.linalg.norm(proj,axis=1,keepdims=True)
    center=np.zeros(24)
    rate=np.array([1,1,1,1,1,.5,0,1])[:,None,None]*.175
    rows=[];features=[];updates=[]
    for i,(z,v) in enumerate(zip(x,m)):
        if i>=128 and i%64==0:
            proj,center=axes(np.stack(features[-768:]),np.stack(updates[-768:]),r,proj)
        a=hist.flatten()
        sel=np.zeros(8,int)
        if i>=128:sel[:4]=(proj@(a-center)>0)
        sel[7]=source[i]
        ix=np.arange(8),sel
        W=w[ix];U=u[ix]
        before=W[4].copy()
        q=np.r_[a,1.]
        slow=predict(U,q)
        initial=past.copy()
        out=[]
        for y,h in zip(z,v):
            f=np.r_[past.ravel(),1.]
            p=predict(W,f)
            W+=rate*np.where(h,y-.5-p,0)[:,:,None]*f/(1+f@f)
            past[0]=past[1];past[1]=np.where(h,y-.5,0.)
            out.append(.5+p)
        count=v.sum(0)
        mean=np.where(v,z-.5,0.).sum(0)/np.maximum(1,count)
        U+=rate*((mean-slow)*(count>0))[:,:,None]*q/(1+q@q)
        hist[0]=hist[1];hist[1]=mean
        w[ix]=W;u[ix]=U
        delta=(W[4]-before).ravel()
        features.append(a);updates.append(delta/max(np.linalg.norm(delta),1e-12))
        rows.append((np.stack(out),slow+.5,sel,proj,center,initial))
    return dict(zip('P S sel axes center past'.split(),map(np.stack,zip(*rows))),fast=w,upper=u,tail=past,buf=hist,features=np.stack(features),updates=np.stack(updates))

