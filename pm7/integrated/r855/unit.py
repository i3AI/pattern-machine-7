import numpy as np
from pm7.integrated.r851.unit import update,predict,probe
def extend(w):
    return np.tile(np.pad(w,((0,0),(0,24))),(8,1,1))
def inputs(v,self_state,other,raw,delay):
    q=np.zeros((8,49))
    q[:,:24]=v[-2:].ravel();q[:,24]=1
    q[:7,25:37]=self_state[:7]
    q[:,37:]=other
    q[3:,37:]=0
    q[4,37:]=raw;q[5,37:]=delay[5];q[6,37:]=v[0]
    return q
def learn(old,x,m,ref):
    W=extend(old['fast']);U=extend(old['upper'])
    t=np.vstack([np.zeros(12),old['tail']]);h=np.vstack([np.zeros(12),old['buf']])
    last=np.zeros((8,12));p=last.copy();up=last.copy();delay=last.copy()
    rows=[];snaps=[]
    for i,(z,v) in enumerate(zip(x,m)):
        if i%128==0:snaps.append(W.copy())
        u=inputs(h,p,up,t[-1],delay);u[2,37:]=0
        prior=predict(U,u)
        ablate=predict(U[:,:,:37],u[:,:37])
        out=[];base=[];q0=None
        for y,a in zip(z,v):
            q=inputs(t,last,prior,h[-1],p);q[1,37:]=0
            if q0 is None:q0=q.copy()
            last=predict(W,q)
            out.append(last);base.append(predict(W[:,:,:37],q[:,:37]))
            update(W,q,np.where(a,y-.5-last,0.))
            t[:-1]=t[1:];t[-1]=np.where(a,y-.5,0.)
        n=v.sum(0)
        mean=np.where(v,z-.5,0.).sum(0)/np.maximum(n,1)
        update(U,u,(mean-prior)*(n>0))
        h[:-1]=h[1:];h[-1]=mean
        delay=up;up=np.mean(out,0);p=prior
        rows.append((np.stack(out)+.5,p+.5,u,q0,np.stack(base)+.5,ablate+.5))
    snaps.append(W.copy())
    probes=np.array([[probe(w[:,:25],ref) for w in a] for a in snaps])
    return dict(zip('P S u q nocross noslow'.split(),map(np.stack,zip(*rows))),fast=W,upper=U,tail=t,buf=h,last=last,prior=p,up=up,delay=delay,snap=np.stack(snaps),probes=probes)

