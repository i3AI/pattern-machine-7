import numpy as np
def stream(z,G,H):
    G=np.concatenate((G,np.eye(8)[None]));H=np.concatenate((H,np.zeros((1,8,8))))
    counts=[np.full((5**i,5),.2) for i in range(7)]
    keys=np.array([np.full(8,3*(5**i-1)//4) for i in range(7)])
    log=np.zeros(7);prev=z[0]
    for t,x in enumerate(z[:-1]):
        W=np.linalg.solve(G,H)
        opts=np.concatenate([x@W[:3],x[None],(2*x-prev)[None]])
        p=np.array([c[j] for c,j in zip(counts,keys)])
        p/=p.sum(-1,keepdims=True)
        w=np.exp(log-log.max());w/=w.sum()
        q=np.concatenate([(p*w[:,None,None]).sum(0)[None],p[[0,1,6]]])
        pred=np.concatenate([np.einsum('msi,isd->msd',q,opts),opts[3:],(x@W[3])[None]])
        y=z[t+1];win=((opts-y)**2).sum(-1).argmin(0)
        yield np.concatenate((pred,opts[win,np.arange(8)][None])),w,win,q,opts
        for j in range(4):
            m=win==j if j<3 else np.ones(8,bool)
            G[j]+=x[m].T@x[m];H[j]+=x[m].T@y[m]
        log=.99*log+np.log(p[:,np.arange(8),win]).mean(1)
        for d,c in enumerate(counts):
            np.add.at(c,(keys[d],win),1)
            keys[d]=(keys[d]*5+win)%len(c)
        prev=x
