import numpy as np
from pm7.integrated.r529.scale import pool,unit,patches
def inputs(y,k):
    fast=list(unit(y,1,1,k,0))
    mid=list(unit(pool(np.array([v[0] for v in fast])[::2]),1,1,k,1))
    upper=list(unit(pool(np.array([v[0] for v in mid])[::2]),1,1,k,2))
    for t in range(4,len(y)-7,4):
        f,c,B=fast[t];roll=[f]
        for _ in range(6):
            roll.append(np.clip((patches(roll[-1][None])[0]*B[c]).sum(1).reshape(28,28),0,1))
        yield t,[roll[0],roll[2],roll[6]],[mid[t//2-1][0],mid[t//2][0],upper[t//4][0]]
def features(x,r,u):
    d=28//len(u);b=pool(r) if d==2 else pool(pool(r))
    def expand(a):return (a-b).repeat(d,0).repeat(d,1)
    return np.stack([x-r,expand(u),expand(np.roll(u,3,1))],-1)
def network(y,k):
    groups=[[0,1],[0],[0,2]]
    pending=[[] for _ in range(3)]
    stats=np.zeros((3,4,4))
    for t,rs,us in inputs(y,k):
        levels=[]
        for i,(h,r,u) in enumerate(zip((1,3,7),rs,us)):
            q=pending[i]
            if q and q[0][0]<=t:
                j,R,X=q.pop(0)
                Z=np.column_stack([X.reshape(-1,3),(y[j]-R).flatten()])
                stats[i]=.9*stats[i]+Z.T@Z/784
            X=features(y[t],r,u);q.append((t+h,r,X))
            w=[];out=[]
            for cols in groups:
                A=stats[i][np.ix_(cols,cols)]+.001*np.eye(len(cols))
                v=np.linalg.solve(A,stats[i,cols,3]).clip(0,1)
                w.append(v);out.append((r+X[:,:,cols]@v).clip(0,1))
            levels.append((np.stack(out+[(r+.5*X[:,:,1]).clip(0,1),r,y[t]]),u,w))
        yield t,levels
