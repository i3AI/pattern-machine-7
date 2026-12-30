from pm7.integrated.r529.scale import pool,unit,patches
import numpy as np
def reduce(x):return pool(pool(x))
def lift(x):return x.repeat(4,0).repeat(4,1)
def receive(y,k):
    fast=list(unit(y,1,1,k,0))
    mid=list(unit(pool(np.array([a[0] for a in fast])[::2]),1,1,k,1))
    high=list(unit(pool(np.array([a[0] for a in mid])[::2]),1,1,k,2))
    state=[(np.eye(d),np.zeros(d)) for d in (5,1,5,5)]
    pending=[]
    for t in range(4,len(y)-7,4):
        if pending and pending[0][0]<=t:
            i,b,design=pending.pop(0)
            residual=(reduce(y[i])-b).flatten()
            for (A,h),X in zip(state,design):
                A+=X.T@X;h+=X.T@residual
        f,c,B=fast[t]
        for _ in range(6):
            f=np.clip((patches(f[None])[0]*B[c]).sum(1).reshape(28,28),0,1)
        b=reduce(f);u=high[t//4][0]
        sd=np.sqrt(reduce((f-lift(b))**2))
        design=[];outs=[];weights=[]
        for (A,h),v in zip(state,[u,u,np.roll(u,3,1),np.zeros_like(u)]):
            feat=np.stack([np.ones_like(b),b,v,sd,abs(v-b)],2).reshape(49,5)[:,:len(h)]
            design.append(feat*(v-b).reshape(49,1))
            w=(feat@np.linalg.solve(A,h)).reshape(7,7).clip(0,1)
            weights.append(w);outs.append((f+lift(w*(v-b))).clip(0,1))
        pending.append((t+7,b,design))
        yield t,u,np.stack(outs+[(f+lift(.5*(u-b))).clip(0,1),f]),np.stack(weights)

