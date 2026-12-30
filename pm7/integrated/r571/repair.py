import numpy as np
from pm7.integrated.r560.project import solve
def repair(reader,Z,sums,counts,true):
    w=reader.proj[0];v=reader.maps[1]
    ix=counts>0
    y=sums[ix]/counts[ix,None]
    a=Z@w;b=Z@v
    r=y-a[ix]
    inv=np.linalg.solve(w.T@w+.1*np.eye(8),w.T)
    good=Z.copy();good[ix]+=r@inv
    bad=Z.copy();bad[ix]+=(np.roll(y,1,0)-a[ix])@inv
    top=a+Z@solve(Z[ix].T@Z[ix],Z[ix].T@r)
    direct=a.copy();direct[ix]=y
    s=reader.second
    relay=solve(w.T@s.g@w,w.T@s.h)
    second=b.copy();second[ix]+=r@relay
    return [good,Z,bad,Z,Z,Z,Z],np.stack([np.c_[good@w,good@v],np.c_[a,b],np.c_[bad@w,bad@v],np.c_[top,b],np.c_[direct,b],np.c_[direct,second],true])

