import numpy as np
from pm7.integrated.r511.unit import unit

def network(x,seen,other):
    n=len(x[0]);time=np.arange(n)
    last=np.maximum.accumulate(time*seen)
    age=time-last;false=time-np.maximum.accumulate(time*other)
    a=time[::4];b=(a+2)[seen[a+2]]
    lower=[unit((a,v[a]),(b,x[0][b]),2)[1] for v in x[1:]]
    mean=np.mean(lower,axis=0)[::4]
    local=x[0][last];remote=mean[time//16];peer=x[1][time//16*16]
    zero=np.zeros_like(remote)
    signals=np.stack([remote,remote,remote,remote,zero,peer,zero],1)
    z=np.zeros(n);g=age/(age+16)
    gates=np.column_stack([g,~seen,false/(false+16),z,g,g,z])
    m=np.concatenate([np.broadcast_to(local[:,None],signals.shape),signals],2)
    return np.concatenate([m,gates[:,:,None]*m],2),age,gates,np.column_stack(lower)
