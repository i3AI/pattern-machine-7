import numpy as np
from pm7.integrated.r507.remote import remote
def choose(m,budget):
    held=np.zeros(8);z=np.log(.1);ids=[]
    for i,x in enumerate(m):
        left=budget-len(ids);remain=len(m)-i
        d=x-held
        send=left>0 and ((d@d)/8>np.exp(z) or left==remain)
        if send:held=x;ids.append(i)
        z=min(np.log(10.),max(np.log(1e-7),z+.12*(send-left/remain)))
    return np.array(ids)
def hold(ids,m,n):
    return np.vstack([np.zeros(8),m])[np.searchsorted(ids,np.arange(n),side='right')]
def links(m):
    n=len(m)
    first=choose(m,1024)
    p=remote(first,m[first],n,12)[:,0]
    second=first[choose(p[first],256)]
    direct=choose(m,256)
    age=np.arange(n)-np.maximum.accumulate(np.where(np.isin(np.arange(n),second),np.arange(n),-256))
    timing=np.zeros_like(m);timing[:,0]=np.minimum(256,age)/256
    timing[:second[0]]=0
    return (first,second,direct),p,np.stack([hold(second,p[second],n),hold(second,m[second],n),hold(direct,m[direct],n),timing])
def read(local,sources,y):
    n=len(local);b=n//16
    out=[]
    for source in sources:
        x=np.column_stack([np.ones(n),local,source])
        W=np.zeros((b,17,8))
        idx=np.arange(0,n-48,16)
        g=np.cumsum(x[:,:,None]*x[:,None,:],0)[idx]+np.eye(17)
        c=np.cumsum(x[:,:,None]*y[:,None,:],0)[idx]
        W[3:]=np.linalg.solve(g,c)
        out.append((x.reshape(-1,16,17)@W).reshape(n,8))
    return np.array(out).transpose(1,0,2)
