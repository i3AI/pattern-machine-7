import numpy as np
from pm7.integrated.r531.channel import directions,pack
from pm7.integrated.r532.clocks import merge,route
from pm7.integrated.r533.residual import remove
from pm7.integrated.r529.scale import unit
def tiles(y):
    return y.reshape(-1,14,2,14,2).transpose(0,1,3,2,4).reshape(-1,14,14,4)
def pair(x,k,mean=False):
    d=np.full((len(x),4),.5) if mean else np.array(list(directions(x,k)))[:,0]
    z,h,f=route(x,d,k)
    a=remove(x[::4],d[::4]);v=np.array(list(directions(a,k)))[:,0]
    b,y,s=route(a,v,k)
    return merge(f[3::4],s,v),f[3::4],[(z[3::4],h[3::4],d[3::4]),(b,y,v)]
def network(y,k):
    x=tiles(y-.5)
    p,f,paths=pair(x,k);m,_,mp=pair(x,k,True)
    resets=[pair(x[i:i+192],k) for i in range(0,len(x),192)]
    rp=[tuple(np.concatenate([a[2][j][b] for a in resets]) for b in range(3)) for j in range(2)]
    direct=np.array([v[0] for v in unit(y,1,1,k,0)])[3::4]
    return np.stack([pack(p)+.5,pack(f)+.5,pack(np.concatenate([a[0] for a in resets]))+.5,pack(m)+.5,direct,y[3::4],np.full_like(direct,.5)],1),paths+rp+mp
def bound(target,paths):
    a=np.stack([p[2][:len(target)] for p in paths[:2]],1)
    P=np.linalg.pinv(a)@a
    u=tiles(target-.5).reshape(len(target),196,4)
    return ((u-u@P)**2).mean((1,2))
