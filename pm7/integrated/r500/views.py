import numpy as np
from pm7.integrated.r499.lifetime import Lifetime
class Views:
    def __init__(self,n):
        self.system=Lifetime(n)
        self.loss=np.ones((2,n))
    def tick(self,x,a,y):
        w=1/(1+((self.loss[0]+1e-8)/(self.loss[1]+1e-8))**4)
        learned,_,_,direct,_=self.system.tick(x,a,y)
        out=np.stack([learned,direct,(learned+direct)/2,
                      learned+w[:,None]*(direct-learned),
                      direct+w[:,None]*(learned-direct)])
        costs=np.nanmean((out-y)**2,2)
        self.loss+=(costs[:2]-self.loss)/64
        return out,costs,w
