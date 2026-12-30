import numpy as np
from pm7.integrated.r682.unit import Net

class Local(Net):
    def __init__(self,k):
        super().__init__(k)
        self.mean=np.zeros(8)
    def observe(self,y):
        values=[]
        for x in y:
            self.mean=self.mean+(x-self.mean)/128
            values.append(self.mean)
        return np.stack(values)
    def issue_centered(self,x,means):
        V=self.issue(x)
        return (*V[:-1],V[-1]+means[:,None,:,None])

