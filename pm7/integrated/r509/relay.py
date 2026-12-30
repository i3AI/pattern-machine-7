import numpy as np
from pm7.integrated.r508.relay import choose,hold
from pm7.integrated.r492.local import solve
def receive(x):
    ids=choose(x,1536)
    return ids,hold(ids,x[ids],len(x))
def bases(x,rng):
    mu=x.mean(0);z=x-mu
    c=z[:-4].T@z[4:]
    c=(c+c.T)/(2*(len(z)-4))
    idx=np.arange(len(mu))//8
    mask=idx[:,None]==idx
    def top(a):return np.linalg.eigh(a)[1][:,-4:]
    return mu,[top(c*~mask),top(c*mask),top(z.T@z),np.linalg.qr(rng.normal(size=(len(mu),4)))[0],
               np.tile(np.eye(8)[:,:4],(len(mu)//8,1))/(len(mu)//8),np.eye(len(mu)),np.empty((len(mu),0))]
def decode(v,target):
    X=np.column_stack([np.ones(len(v)),v])
    w=solve(X[6144:7168],target[6144:7168])
    return X[7172:12284]@w.T
