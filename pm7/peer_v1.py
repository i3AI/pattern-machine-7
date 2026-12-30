"""Choose one direction from completed blocks of cross-sensor evidence."""
import numpy as np

class Peer:
    def __init__(self):
        self.metric=np.zeros((8,4,4))
        self.direction=np.eye(4)[np.zeros(8,dtype=int)]
    def step(self,x,other):
        sent=(x*self.direction).sum(2)
        a=x-x.mean(0);b=other-other.mean(0)
        cross=np.concatenate([a[:,:4].reshape(64,16).T@b[:,4:].reshape(64,16),
                              a[:,4:].reshape(64,16).T@b[:,:4].reshape(64,16)]).reshape(8,4,16)/64
        self.metric+=cross@cross.transpose(0,2,1)
        u=np.linalg.eigh(self.metric)[1][:,:,-1]
        self.direction=u*np.where((u*self.direction).sum(1,keepdims=True)<0,-1,1)
        return sent
