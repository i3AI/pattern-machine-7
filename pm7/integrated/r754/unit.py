import numpy as np
from pm7.integrated.r753.unit import Actor
from pm7.integrated.r750.unit import features
def positions(F):
    U=features()
    return U/np.sqrt(((U@F)*U).sum(1).mean())
def step(units,t,Z,y,noise,rand,change):
    out=[net.choose(t,Z,rand,change) for net in units]
    A=np.stack([a for a,p,w in out],1)
    for net,(a,_,_) in zip(units,out):
        j=np.arange(8),0,a[:,0]
        net.learn(t,Z[j],y[j]+noise)
    return A,np.stack([p for a,p,w in out],1),np.stack([w for a,p,w in out])

