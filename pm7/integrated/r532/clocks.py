import numpy as np
from pm7.integrated.r531.channel import directions,pack
from pm7.integrated.r529.scale import unit
def route(x,v,k):
    z=.5+np.einsum('thwc,tc->thw',x,v)
    h=np.array([f for f,_,_ in unit(z,1,1,k,0)])
    return z,h,(h-.5)[...,None]*v[:,None,None,:]
def merge(f,s,w):
    return f+.5*w[:,None,None,:]*np.einsum('thwc,tc->thw',s-f,w)[...,None]
def network(x,k):
    d=np.array(list(directions(x,k)))
    slow=np.array(list(directions(x[::4],k)))[:,0]
    y=x.reshape(len(x),196,4)
    basis=np.linalg.eigh(np.cumsum(y.transpose(0,2,1)@y,axis=0))[1][:,:,-2]
    for j in range(1,len(basis)):
        if basis[j]@basis[j-1]<0:basis[j]*=-1
    axes=[d[:,0],slow,d[::4,0],d[:,3],basis[::4]]
    paths=[route(x[::step],v,k) for v,step in zip(axes,[1,4,4,1,4])]
    I=np.arange(3,len(x),4);J=I//4
    f,s,a,b,c=[p[2][i] for p,i in zip(paths,[I,J,J,I,J])]
    out=np.stack([merge(f,s,slow),f,s,merge(f,a,axes[2]),merge(b,c,axes[4]),merge(f,np.roll(s,3,axis=2),slow),np.zeros_like(f)],1)
    return out,paths,axes
