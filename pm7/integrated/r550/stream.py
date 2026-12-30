import numpy as np
from pm7.integrated.r548.state import keys,Unit
def update(rows,x):
    _,s,v=np.linalg.svd(np.concatenate([rows,x[:,None]],1),full_matrices=False)
    return s[:,:4,None]*v[:,:4],v[:,:4]
def encode(a,y,random):
    rows=np.zeros((3,4,784));u=Unit(np.zeros((1,8,784)));last=np.zeros(784)
    for t,(b,z) in enumerate(zip(a,y)):
        x=keys[b][None,None]
        ticket=u.issue(x,.8*last[None,None])
        delta=z-.8*last
        signals=np.stack([keys[b]@u.w[0],delta,keys[random[t]]@u.w[0]])
        rows,B=update(rows,signals)
        u.observe(ticket,z[None,None])
        last=z
        yield B,signals
def probe(B,m,visible):
    X=B[:,:,m]
    c=np.linalg.solve(X@X.swapaxes(1,2)+.05*np.eye(4),(X@visible)[...,None])
    return (c.swapaxes(1,2)@B)[:,0],c[...,0]

