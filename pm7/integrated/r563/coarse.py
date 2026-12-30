import numpy as np
from pm7.integrated.r546.unit import Unit
def tiles(y):
    n=len(y)//2
    return y.reshape(n,2,n,2,-1).transpose(0,2,1,3,4).reshape(n,n,-1)
def targets(y):
    return np.stack([np.roll(y,s,(0,1)) for s in [(0,0),(0,1),(0,-1),(1,0),(-1,0)]],2).reshape(-1,5)
def axes(G,last):
    Q=np.linalg.eigh((G+G.T)/2)[1][:,-2:]
    U,_,V=np.linalg.svd(Q.T@last)
    return Q@U@V
def network(y):
    lower=Unit(np.zeros((1,8,5)))
    compressed=Unit(np.zeros((4,16,5)));flat=Unit(np.zeros((1,64,5)))
    basis=np.eye(5,2);other=np.eye(8,2)
    pending={};cached=None
    for t,frame in enumerate(y):
        raw=tiles(frame-.5)
        means=raw.mean(-1)
        grid=tiles(means).mean(-1)
        if t==0:
            old=raw
            continue
        if t>1:lower.observe(previous,targets(means)[None])
        X=np.concatenate([old,raw],-1).reshape(196,8)
        previous=lower.issue(X[None],np.zeros((1,196,5)))
        pred=previous[2][0]
        old=raw
        if t%2:continue
        if t in pending:
            goal=targets(grid)[None]
            for unit,ticket in zip((compressed,flat),pending.pop(t)):unit.observe(ticket,goal)
        W=lower.w[0];G=lower.g[0]
        basis=axes(W.T@G@W,basis);other=axes(G,other)
        code=(pred@basis).reshape(14,14,2)
        messages=np.stack([code,(X@other/2).reshape(14,14,2),X.reshape(14,14,2,4).mean(-1),np.roll(code,5,1)])
        C=np.stack([tiles(z).reshape(49,8) for z in messages])
        F=tiles(X.reshape(14,14,8)).reshape(1,49,32)
        if cached is not None:
            inputs=[np.concatenate([a,b],2) for a,b in zip(cached[:2],(C,F))]
            tickets=[u.issue(x,np.zeros((*x.shape[:2],5))) for u,x in zip((compressed,flat),inputs)]
            pending[t+4]=tickets
            out=np.vstack([a[2][:,:,0] for a in tickets]+[grid.reshape(1,49)])
            yield t,(out.reshape(6,7,7)+.5).clip(0,1),np.stack([cached[2],messages]),pred.reshape(14,14,5),basis,other
        cached=(C,F,messages)

