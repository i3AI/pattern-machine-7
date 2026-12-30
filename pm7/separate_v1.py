"""Fixed spectral partition and full-field control for two Queue inputs."""
import numpy as np
from .compose_v1 import Compose,Parameter

def basis(x):
    lag=x[1:].T@x[:-1]
    _,v=np.linalg.eigh((lag+lag.T)/2)
    return v[:,::-1].copy()

class Field(Compose):
    def __init__(self,Q):
        super().__init__(Q,'shared')
        self.C=np.tile(np.eye(16),(2,2,1,1))
        self.h=[[Parameter(np.zeros((6,16))) for _ in range(2)] for _ in range(2)]
        self.pending=[np.empty((0,96)) for _ in range(4)]
        self.count=np.zeros(4,int)
    def update(self,x,pair,target,y):
        rows=np.column_stack((x.transpose(1,0,2).reshape(-1,32),
                              target.transpose(1,0,2).reshape(-1,32),y))
        for j in np.unique(pair):
            a=np.concatenate((self.pending[j],rows[pair==j]))
            if len(a)>=64:
                u=a[:64]
                super().update(u[:,:32].reshape(64,2,16).transpose(1,0,2),
                               np.full(64,j),u[:,32:64].reshape(64,2,16).transpose(1,0,2),u[:,64:])
                self.count[j]+=1
                a=a[64:]
            self.pending[j]=a.copy()
