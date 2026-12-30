from collections import deque
import numpy as np
from ..r449.learning import Learner

class Comparisons:
    def __init__(self,unit):
        self.frozen=Learner(unit.w.copy(),unit.hat,unit.a,unit.b,'Frozen')
        self.window=deque(maxlen=16)
        self.previous=unit.b.copy()

    def step(self,x,y):
        u,v=x[:16],y[:16]
        f,_,_=self.frozen.predict(u,v)
        local=np.linalg.solve(u.T@u+2*np.eye(8),u.T@v)
        inputs=np.column_stack([np.ones(len(x)),x])
        xx=inputs[:16].T@inputs[:16];xy=inputs[:16].T@v
        for a,b in self.window:
            xx+=a;xy+=b
        pool=np.linalg.solve(xx+2*np.eye(9),xy)
        pair=[f,local,np.zeros((8,8)),np.eye(8),self.previous]
        matrices=[np.vstack([np.zeros(8),m]) for m in pair]
        self.window.append((inputs.T@inputs,inputs.T@y))
        self.previous=np.linalg.solve(x.T@x+2*np.eye(8),x.T@y)
        return np.stack([*matrices,np.vstack([v.mean(0),np.zeros((8,8))]),pool])
