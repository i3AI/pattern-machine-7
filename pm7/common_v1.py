"""One response representation with multiple named outcome readers."""
import numpy as np
from .remote_v1 import augment,products

def port(x,width):
    return np.pad(x,((0,0),(0,width-x.shape[1])))

def inputs(x,a,b=None):
    if b is None:b=np.empty((len(x),0))
    return products(augment(port(x,8)),augment(port(a,4))),augment(port(b,8))

class Outcome:
    def __init__(self):
        self.n=0
    def update(self,p,q,y):
        features=products(p,q)
        if not self.n:
            self.active=np.any(features!=0,0)
            k=self.active.sum()
            self.xx=np.zeros((k,k));self.xy=np.zeros((k,y.shape[1]))
        assert not features[:,~self.active].any()
        a=features[:,self.active]
        self.xx+=a.T@a
        self.xy+=a.T@y
        self.n+=len(a)
        W=np.zeros((405,y.shape[1]))
        W[self.active]=np.linalg.solve(self.xx+self.n*.001*np.eye(len(a.T)),self.xy)
        self.W=W.reshape(45,-1)

class Common:
    def __init__(self,seed):
        self.tasks={}
        self.fixed=np.linalg.qr(np.random.default_rng([seed,366]).normal(size=(45,6)))[0]
    def update(self,name,p,q,y):
        self.tasks.setdefault(name,Outcome()).update(p,q,y)
        maps=[t.W for t in self.tasks.values()]
        self.shared=np.linalg.svd(np.column_stack(maps),full_matrices=False)[0][:,:6]
        self.fair=np.linalg.svd(np.column_stack([w/max(1e-12,np.linalg.norm(w)) for w in maps]),full_matrices=False)[0][:,:6]
    def bases(self,name):
        return [self.shared,self.fair,np.linalg.svd(self.tasks[name].W,full_matrices=False)[0][:,:2],self.fixed,np.eye(45)]
    def predict(self,name,p,q):
        w=self.tasks[name].W
        return np.stack([np.einsum('nij,ni->nj',((p@u)@(u.T@w)).reshape(len(p),9,-1),q) for u in self.bases(name)],1)
