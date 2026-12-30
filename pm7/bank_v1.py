"""Event-level competition for persistent local transformation predictors."""
import numpy as np

def ridge(x,y):
    t=x.swapaxes(-1,-2)
    return np.linalg.solve(t@x+.05*np.eye(x.shape[-1]),t@y)

class Bank:
    def __init__(self,mode,d=6,capacity=8):
        self.mode=mode
        self.capacity=capacity
        self.gram=np.tile(.05*np.eye(d),(capacity,1,1))
        self.cross=np.zeros_like(self.gram)
        self.size=self.count=0

    def maps(self):
        return np.linalg.solve(self.gram[:self.size],self.cross[:self.size])

    def learn(self,x,y,label=None):
        if self.mode=='identity': slot=int(label)
        elif self.mode=='single':slot=0
        elif self.mode=='fixed' or (self.mode=='static' and self.count<self.capacity):
            slot=self.count%self.capacity
        elif not self.size:slot=0
        else:
            errors=((x@self.maps()-y)**2).mean((1,2))
            slot=int(errors.argmin())
            if self.mode=='grow' and errors[slot]>.02 and self.size<self.capacity:
                slot=self.size
        self.size=max(self.size,slot+1)
        self.gram[slot]+=x.T@x
        self.cross[slot]+=x.T@y
        self.count+=1
        return slot

    def select(self,x,y,label=None):
        maps=self.maps()
        if self.mode=='identity':return np.broadcast_to(maps[label],(len(x),*maps.shape[1:]))
        e=((x[:,None]@maps-y[:,None])**2).mean((2,3))
        return maps[e.argmin(1)]
