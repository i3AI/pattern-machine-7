import numpy as np
from pm7.integrated.r615.life import forecast
def controls(z,bits,byte,A,mask,base):
    C=np.eye(64);M=bits[0].sum(0);N=8
    table=np.full((256,8),0.);cnt=np.ones(256)
    np.add.at(cnt,byte[0,:7],1);np.add.at(table,byte[0,:7],bits[0,1:])
    err=(z[1:]-base).reshape(-1,64)
    out=np.zeros((len(err),3,8,8))
    for t,e in enumerate(err):
        if t%128==0:cache={};frozen=C.copy()
        v=tuple(sorted(mask[t,:4]))
        if v not in cache:
            cols=(8*np.array(v)[:,None]+np.arange(8)).flatten()
            cache[v]=cols,np.linalg.solve(frozen[np.ix_(cols,cols)],frozen[cols])
        j,W=cache[v]
        out[t,0]=base[t]+(e[j]@W).reshape(8,8)
        out[t,1:]=M/N
        prev=np.r_[byte[t,-1],byte[t+1,:7]]
        use=np.isin(np.arange(8)-1,v);use[0]=True
        out[t,2,use]=table[prev[use]]/cnt[prev[use],None]
        C+=np.outer(e,e)
        np.add.at(cnt,prev,1);np.add.at(table,prev,bits[t+1])
        N+=8;M+=bits[t+1].sum(0)
    out[:,0]=np.einsum('tij,idj->tid',out[:,0],A)
    return out
def run_stream(z,perm,mask):
    for t,(p,b,o,edge,_) in enumerate(forecast(z,perm,mask)):
        w=((o-z[t+1,:,None])**2).mean(2).argmin(1)
        yield p,b,o,edge,w
