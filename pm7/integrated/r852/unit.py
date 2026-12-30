import numpy as np
from pm7.integrated.r851.unit import probe,predict,update
def learn(old,x,m,ref,shift):
    W=np.tile(old['fast'][0],(6,1,1));U=old['upper'][1].copy()
    past=np.tile(old['tail'][-2:],(6,1,1));hist=old['buf'][1].copy()
    num=old['num'][1,0];den=old['den'][1,0]
    stale=np.zeros(12);probes=[];rows=[];snap=[]
    def check():return np.stack([probe(w,ref) for w in W])
    probes.append(check());snap.append(W.copy())
    for i,(z,v) in enumerate(zip(x,m)):
        u=np.r_[hist.ravel(),1.]
        prior=predict(U,u)
        r=np.stack([prior,np.zeros(12),hist[1],stale,np.zeros(12),shift[i]])
        stale=prior.copy()
        preds=[];weights=[];initial=past.copy()
        for y,h in zip(z,v):
            q=np.column_stack([past.reshape(6,24),np.ones(6)])
            p=np.clip(.5+r+np.einsum('bij,bj->bi',W,q),0,1)
            err=np.where(h,y-p,0)
            update(W,q,err)
            a=np.clip(num/(den+.01),0,1)
            d=.5+prior-p[4]
            num=.97*num+(err[4]*d).sum()
            den=.97*den+((d*h)**2).sum()
            p[4]+=a*d
            preds.append(p);weights.append(a)
            past[:,0]=past[:,1];past[:,1]=np.where(h,y-.5-r,0)
        rows.append((np.stack(preds),r,initial,hist.copy(),weights))
        count=v.sum(0)
        mean=np.where(v,z-.5,0).sum(0)/np.maximum(1,count)
        update(U,u,(mean-prior)*(count>0))
        hist[0]=hist[1];hist[1]=mean
        if i%128==127:probes.append(check());snap.append(W.copy())
    return dict(zip('P R initial hist weights'.split(),map(np.stack,zip(*rows))),fast=W,upper=U,past=past,buf=hist,probes=np.stack(probes),snap=np.stack(snap))

