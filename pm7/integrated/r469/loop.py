import numpy as np
from ..r468.belief import Belief

class Loop:
    def __init__(self,store,mode):
        self.store=store;self.mode=mode
        self.unit=Belief(self.maps(),1)
        self.anchor=None
    def maps(self):
        if self.mode=='Local':return np.empty((0,8,8))
        return np.stack(self.store.stored())
    def predict(self,x):
        self.unit.maps=self.maps()
        return self.unit.predict(x)
    def observe(self,x,y,boundary=None):
        before=self.unit.w[0]
        mass=self.unit.observe(y)[0]
        flag=boundary if self.mode=='Told' else mass>.5
        if flag:self.anchor=before
        if self.anchor is not None and self.mode not in ('Local','Frozen'):
            past=x@self.anchor
            if self.mode=='Scrambled':past=np.roll(past,3)
            event=self.store.add(past,y)
            return mass,past,event
        return mass,None,None
