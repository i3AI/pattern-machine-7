import numpy as np
from pm7.integrated.r605.tree import stream
def messages(z,G,H):
    records=list(stream(z,G,H))
    intact=np.stack([r[0][0] for r in records[768:]])
    p=np.stack([r[3][0] for r in records[768:]])
    last=np.eye(5)[np.stack([r[2] for r in records[767:-1]])]
    cold=np.stack([r[3][0] for r in stream(z[768:],np.tile(np.eye(8),(3,1,1)),np.zeros_like(H))])
    speed=np.mean(abs(np.diff(z,axis=0)),2)
    cuts=np.quantile(speed[:767],np.arange(1,5)/5)
    raw=np.eye(5)[np.searchsorted(cuts,speed[767:-1])]
    return np.stack([p,last,np.roll(p,-1,1),raw,np.ones_like(p)/5,cold],1),intact
def route(z,G,H):
    a,b=messages(z,G,H)
    g=np.tile(np.eye(16),(32,1,1));h=np.zeros((32,16,8));W=h.copy()
    for i,x in enumerate(z[768:-4]):
        if i%16==4:
            D=F.transpose(0,2,1)*stored[:,None,:]
            g+=D@F;h+=D@(x-origin);W=np.linalg.solve(g,h)
        wt=np.vstack([a[i].transpose(0,2,1).reshape(30,8),np.ones((2,8))])
        f=np.tile(np.column_stack([x,z[767+i]]),(32,1,1));f[-1,:,8:]=b[i]
        if i%16==0:F=f;origin=x;stored=wt.copy()
        u=f@W
        p=np.concatenate([(u[:30]*wt[:30,:,None]).reshape(6,5,8,8).sum(1),u[30:]])+x
        yield p,a[i],b[i],u[:5]+x
