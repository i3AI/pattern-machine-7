import numpy as np
def stream(z,G,H,rotate=False):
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
        y=np.roll(z[t+1],3,axis=1) if rotate and t==767 else z[t+1];win=((opts-y)**2).sum(-1).argmin(0)
        yield np.concatenate((pred,opts[win,np.arange(8)][None])),w,win,q,opts
        for j in range(4):
            m=win==j if j<3 else np.ones(8,bool)
            G[j]+=x[m].T@x[m];H[j]+=x[m].T@y[m]
        log=.99*log+np.log(p[:,np.arange(8),win]).mean(1)
        for d,c in enumerate(counts):
            np.add.at(c,(keys[d],win),1)
            keys[d]=(keys[d]*5+win)%len(c)
        prev=x

def issue(z,G,H):
    def learned(x,g,h,rotate=False):
        return np.stack([v[0] for v,*_ in stream(x,g,h,rotate)])[-1535:]
    b=z.copy();b[:768]=np.roll(b[:768],3,axis=2)
    x=z[768:-1];last=z[767:-2]
    return np.stack([learned(z,G,H),learned(z[768:],np.tile(np.eye(8),(3,1,1)),np.zeros_like(H)),
                     learned(z[768:],G,H),learned(b,np.roll(G,(3,3),(1,2)),np.roll(H,(3,3),(1,2)),True),
                     last,2*x-last,x],1)

def read(z,signals):
    g=np.tile(np.eye(16),(6,1,1));b=np.zeros((6,16,8));w=b.copy()
    for i,x in enumerate(z[768:-4]):
        if i%16==4:
            g+=saved.transpose(0,2,1)@saved
            b+=saved.transpose(0,2,1)@(x-origin)
            w=np.linalg.solve(g,b)
        f=np.concatenate([np.broadcast_to(x,(6,8,8)),signals[i,:6]],2)
        if i%16==0:saved=f;origin=x
        yield np.concatenate([x+f@w,x[None]])
