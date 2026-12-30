import numpy as np
from pm7.integrated.r508.relay import choose,hold
from pm7.integrated.r507.remote import train

def thin(stream,budget):
    t,x=stream;idx=choose(x,budget)
    return t[idx],x[idx]

def unit(local,neighbor,h):
    t,x=local;s,y=neighbor
    earlier=np.searchsorted(t,s-h,side='right')-1
    valid=earlier>=0
    W=train(x[earlier[valid]],y[valid])
    completed=np.searchsorted(s[valid],t,side='right')
    # Batch execution of the moment update, zero prediction before first pair.
    params=np.concatenate([np.zeros((1,9,8)),W])
    return t,np.einsum('ti,tij->tj',np.column_stack([np.ones(len(t)),x]),params[completed])

def layers(x):
    sources=[thin((np.arange(len(a)),a),3072) for a in x]
    lower=[unit(s,sources[j^1],2) for j,s in enumerate(sources)]
    mid=[thin(s,1536) for s in lower]
    upper=[unit(s,mid[j^2],8) for j,s in enumerate(mid)]
    final=[thin(s,768) for s in upper]
    return sources,lower,mid,upper,final

def paths(net,other):
    src,lo,mid,hi,end=net
    low=src[0];t=end[0][0]
    self1=unit(low,low,2)
    broken1=unit(low,other[0][1],2)
    def aligned(stream):
        idx=np.searchsorted(stream[0],mid[0][0])
        return mid[0][0],stream[1][idx]
    sm=aligned(self1);bm=aligned(broken1)
    self2=unit(sm,sm,8)
    broken2=unit(bm,other[2][2],8)
    flat=[unit(low,src[i],8) for i in (2,3)]
    fst=flat[0]
    mean=(fst[0],(fst[1]+flat[1][1])/2)
    choices=[hi[0],low,lo[0],self2,broken2,mean,fst,(low[0],np.zeros_like(low[1]))]
    msgs=np.stack([a[np.searchsorted(s,t)] for s,a in choices],1)
    held=np.vstack([np.zeros((1,64)),msgs.reshape(768,64)])[np.searchsorted(t,np.arange(12288),side='right')]
    return held.reshape(-1,8,8),[self1,self2,broken1,broken2,*flat]
