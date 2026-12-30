"""Update the upper forecast only along directions tested by the lower inputs."""
import numpy as np
from .relation_v1 import Relation,Unit

class Evidence(Relation):
    methods=('tested','whole','scalar')
    def __init__(self,n):
        self.n=n
        self.slow=Unit(n*3,64)
        self.prior=np.zeros((n,3,8,8))
        self.eye=np.eye(8)
    def finish(self):
        unsupported=.05*self.inv
        factor=unsupported.trace(axis1=1,axis2=2)/8
        targets=np.stack((self.mean+unsupported@self.prior[:,0],
                          self.mean,self.mean+factor[:,None,None]*self.prior[:,2]),axis=1)
        x=np.repeat(self.mean.reshape(self.n,64),3,axis=0)
        assert np.array_equal(x[::3],x[1::3]) and np.array_equal(x[::3],x[2::3])
        self.prior=self.slow.step(x,targets.reshape(-1,64),np.ones(len(x),bool)).reshape(self.n,3,8,8)
        return targets
