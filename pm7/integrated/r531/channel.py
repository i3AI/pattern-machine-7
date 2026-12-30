import numpy as np
from pm7.integrated.r529.scale import unit,patches
def pack(x):
    return x.reshape(-1,14,14,2,2).transpose(0,1,3,2,4).reshape(-1,28,28)
def directions(x,k):
    g=np.zeros((4,36));c=np.zeros((4,4));v=np.ones((3,4))*.5
    a=np.random.default_rng([531,k,2]).normal(size=4);a/=np.linalg.norm(a)
    for t,b in enumerate(x):
        y=b.reshape(-1,4)
        if t:
            g+=y.T@old
            w=np.linalg.eigh(g@g.T)[1][:,-1]
            v[0]=w if w@v[0]>=0 else -w
        c+=y.T@y
        q=np.linalg.eigh(c)[1][:,[3,0]].T
        v[1:]=np.where((q*v[1:]).sum(1,keepdims=True)<0,-q,q)
        old=patches(b.transpose(2,0,1)).transpose(1,0,2).reshape(196,36)
        yield np.array([v[0],np.full(4,.5),a,*v[1:]])
def predict(x,k,span=192):
    d=np.array(list(directions(x,k)))
    freeze=d[:,0].copy();freeze[span:]=freeze[span-1]
    reset=np.concatenate([np.array(list(directions(x[i:i+span],k)))[:,0] for i in range(0,len(x),span)])
    d=np.concatenate([d,freeze[:,None],reset[:,None]],axis=1)
    z=.5+np.einsum('thwc,tmc->tmhw',x,d)
    def learn(a):return np.array([u[0] for u in unit(a,1,1,k,0)])
    h=np.stack([learn(z[:,j]) for j in range(6)]+[np.concatenate([learn(z[i:i+span,6]) for i in range(0,len(x),span)])],axis=1)
    pred=pack((h-.5)[...,None]*d[:,:,None,None,:]).reshape(len(x),7,28,28)+.5
    return np.concatenate([pred,learn(pack(x)+.5)[:,None],np.full((len(x),1,28,28),.5)],1),d,z,h
