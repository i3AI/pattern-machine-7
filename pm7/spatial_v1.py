"""A shared bank of local predictors. Time-major batch evaluation uses causal windows."""
import numpy as np
from .bank_v1 import Bank,ridge

def neighbors(x):
    return np.stack((np.roll(x,1,-1),x,np.roll(x,-1,-1)),axis=-1)

def history(x):
    # Four preceding transitions, zero padded, excluding the current target.
    return np.moveaxis(np.lib.stride_tricks.sliding_window_view(
        np.pad(x,((4,0),(0,0),(0,0)))[:-1],4,axis=0),-1,-2)

class Spatial:
    methods=('shared','global','private','marked','last','shuffled')
    def __init__(self):
        self.bank=Bank('grow',3)
        self.teacher=Bank('identity',3)
        for b in (self.bank,self.teacher):b.cross=np.zeros((8,3,1))

    def learn(self,x,y,label):
        h=neighbors(x)
        j=self.bank.learn(h,y[:,None])
        self.teacher.learn(h,y[:,None],label)
        return j

    def infer(self,z):
        w=self.bank.maps()[:,:,0]
        p=neighbors(z[:-1])@w.T
        cost=history((p-z[1:,:,None])**2).sum(2)
        return p,cost

    def predict(self,z,labels,perm):
        p,cost=self.infer(z)
        slot=cost.argmin(2)
        def pick(pred,idx):
            return np.take_along_axis(pred,idx[:,:,None],axis=2)[:,:,0]
        local=pick(p,slot)
        global_=pick(p,cost.sum(1,keepdims=True).argmin(2))
        x=neighbors(z[:-1])
        private=(x[:,:,None]@ridge(history(x),history(z[1:,:,None])))[:,:,0,0]
        marked=pick(x@self.teacher.maps()[:,:,0].T,labels)
        q,d=self.infer(z[:,perm])
        shuffled=pick(q,d.argmin(2))[:,np.argsort(perm)]
        pred=np.stack((local,global_,private,marked,z[:-1],shuffled),axis=1)
        pred[0,[0,1,2,5]]=z[0]
        return pred,slot
