import numpy as np
from pm7.integrated.r751.unit import Unit
class Actor:
    def __init__(self,F,C,name):
        self.unit=Unit(F,C,'Infer' if name in ('Act','NoStore','Random') else name)
        self.name=name
    def choose(self,t,z,rand,signal=False):
        both=z.reshape(-1,z.shape[-1])
        mix,raw,w=self.unit.issue(both,t,signal)
        p=(raw if self.name=='NoStore' else mix).reshape(z.shape[:-1])
        a=p.argmax(-1)
        if self.name=='Random':a[:,0]=rand
        return a,p,0. if self.name=='NoStore' else w
    def learn(self,t,selected,reading):
        self.unit.learn(selected,reading,t)

