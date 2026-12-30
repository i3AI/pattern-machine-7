import numpy as np

def fits(x,y):
    a=x.swapaxes(-1,-2)
    return np.linalg.solve(a@x+np.eye(x.shape[-1]),a@y)

def route(err,links):
    d=err.shape[-1]
    scores=np.stack([err+err[:,links[0]],err, np.broadcast_to(err.mean(1,keepdims=True),err.shape),err+err[:,links[1]],err+err[:,links[2]]])
    return np.argsort(scores,axis=1,kind='stable')[:,:4]

def predict(x,y,random,known):
    n,d=x.shape
    length=n//64*64
    W=fits(x[:length].reshape(-1,64,d),y[:length].reshape(-1,64,d))
    times=np.arange(64,n,8)
    ids=times[:,None]+np.arange(-64,0)
    fast=fits(x[ids],y[ids])
    out=np.zeros((n,6,d));peer=np.zeros((n,d),int);records={}
    for r,t in enumerate(times):
        sl=slice(t,t+8)
        out[sl,5]=x[sl]@fast[r]
        end=(t-8)//64;start=max(0,end-128)
        if not end:continue
        bank=W[start:end]
        edge=np.square(bank).sum(0);edge+=edge.T.copy()
        np.fill_diagonal(edge,-1)
        link=edge.argmax(1);peer[sl]=link
        err=np.square(x[t-8:t]@bank-y[t-8:t]).mean(1)
        idx=route(err,[link,random,known])
        # Gather only the columns used by each target.
        selected=bank.transpose(0,2,1)[idx,np.arange(d)].mean(1)
        out[sl,:5]=np.einsum('ti,mdi->tmd',x[sl],selected)
        records[t]=(idx+start,link,fast[r])
    return out,peer,records,W
