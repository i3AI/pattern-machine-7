"""Stream one bilinear fit on each side of a scalar outcome."""
import numpy as np
from .remote_v1 import products

class Fit:
    def __init__(self,width):
        self.xx=np.zeros((width*2,width*2))
        self.xy=np.zeros(width*2)
        self.n=0
    def update(self,x,p,y):
        z=products(x,p)
        self.xx+=z.T@z
        self.xy+=z.T@y
        self.n+=len(x)
        self.W=np.linalg.solve(self.xx+.001*self.n*np.eye(len(self.xy)),self.xy).reshape(-1,2)
        return self.W

class Exchange:
    def __init__(self,seed,mode):
        self.mode=mode
        self.g=np.random.default_rng([seed,357])
        self.U=np.linalg.qr(self.g.normal(size=(36,2)))[0]
        self.fixed=[np.linalg.qr(self.g.normal(size=(9,2)))[0] for _ in range(2)]
        self.local=Fit(36)
        self.rooms=[Fit(9),Fit(9)]
    def practice(self,a,b,y,j):
        sent=a@self.U
        v=self.rooms[j].update(b,sent,y)
        reply=b@(self.fixed[j] if self.mode=='Fixed' else v)
        if self.mode=='Shuffle':reply=reply[self.g.permutation(len(reply))]
        u=np.linalg.qr(self.local.update(a,reply,y))[0]
        l,_,r=np.linalg.svd(u.T@self.U)
        self.U=u@l@r
    def predict(self,a,b,j):
        return ((a@self.U)*(b@self.rooms[j].W)).sum(1)
