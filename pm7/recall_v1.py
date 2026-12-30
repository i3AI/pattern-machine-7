"""Choose a stored response from delayed observations in a visible domain."""
from collections import deque
import numpy as np
from .alternatives_v1 import regress

class Recall:
    def __init__(self):
        self.memory=deque(maxlen=64)
        self.errors=deque(maxlen=16)
    def predict(self,candidates,x):
        choice=int(np.argmin(np.sum(self.errors,0))) if self.errors else 0
        if self.memory:
            a,b=zip(*self.memory)
            fresh=regress(np.array(a),np.array(b),x[None])[0]
        else:fresh=np.zeros_like(candidates[0])
        return choice,np.stack([candidates[choice],candidates.mean(0),fresh])
    def feedback(self,candidates,x,y):
        e=((candidates-y)**2).sum(1)
        self.errors.append(e)
        self.memory.append((x,y))
        return e
