import numpy as np
from ..r471.passive import DirectBelief,Belief

class Bridge:
    def __init__(self,width):
        self.cross=np.zeros((width,width))
    def observe(self,a,b):
        self.cross+=np.outer(a,b)
    def coordinates(self):
        u,_,v=np.linalg.svd(self.cross)
        return u@v

def transport(maps,p):
    return p.T@maps@p

def receiver(signal,maps,direct=False):
    model=(DirectBelief if direct else Belief)(maps,1)
    forecasts=[]
    for x,y in zip(signal,signal[1:]):
        forecasts.append(model.predict(x))
        model.observe(y)
    return np.array(forecasts)
