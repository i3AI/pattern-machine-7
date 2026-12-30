import numpy as np
from pm7.integrated.r614.private import private,proposals
def forecast(z,perm,order):
    T=np.zeros((8,8,8,8));risk=np.zeros((8,8));i=np.arange(8)
    for t,(B,O) in enumerate(private(z,perm)):
        edge=np.zeros((8,8),bool);edge[i[:,None],np.argsort(risk+np.eye(8)*1e15,kind='stable')[:,:3]]=True
        y=z[t+1];v=order[t,:4]
        b=np.einsum('ij,ijd->id',B,O)
        pick=((O[v]-y[v,None])**2).sum(2).argmin(1)
        d=np.eye(8)[pick]-B[v]
        A=proposals(B,O,T[:,v])
        c=np.einsum('js,ijsd->ijd',d,A)
        w=edge[:,v,None]
        def mean(a):return (w*a).sum(1)/w.sum(1).clip(1)
        pred=b+np.stack([mean(c),np.zeros_like(b),c.mean(1),mean(np.einsum('js,ijsd->ijd',np.roll(d,1,0),A))])
        yield pred,B,O,edge,T
        win=((O-y[:,None])**2).sum(2).argmin(1)
        delta=np.einsum('js,ijsd->ijd',np.eye(8)[win]-B,proposals(B,O,T))
        risk=.95*risk+(((b-y)[:,None]+delta)**2).sum(-1)
        T=T*.98;T[i[:,None],i,win,win[:,None]]+=1
