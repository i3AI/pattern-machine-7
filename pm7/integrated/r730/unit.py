import numpy as np
from pm7.integrated.r727.unit import mix
from pm7.integrated.r729.unit import Recognizer
def forecast(u,x,local=False):
    if u is None:return np.zeros((*x.shape[:-1],6))
    if local:return u.model.code(0,x)@u.fits[0].fit()
    weights=mix(u.err[0])
    return sum(s*(a@b.fit()) for s,a,b in zip(weights,u.features(x),u.fits))
class Agent(Recognizer):
    def __init__(self,w,h,j):
        super().__init__(w,h,'live')
        self.j=j
    def route(self,x,y):
        if self.j==2:return 0 if self.slots else self.open()
        return super().route(x,y)
    def predict(self,x):
        return forecast(self.slots[self.active] if self.slots else None,x,self.j==3)
