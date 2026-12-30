"""Additional signed proposal for the mixed learner. No stream identifiers."""
from collections import deque
import numpy as np
from ..r434.context_v1 import Rule
from ..r446.inference import revise
from ..r452.readout import readout

class Channel:
    def __init__(self):
        self.history=deque(maxlen=33)

    def forecast(self):
        if len(self.history)<2:
            last=self.history[-1].mean(0) if self.history else np.zeros(8)
            return np.stack([np.zeros(8),np.zeros(8),last,np.zeros(8),np.zeros(8)])
        y=np.stack(self.history)
        m=y.mean(1)
        x=m[:-1];t=m[1:]
        rule=Rule(8,8)
        rule.add(x.T@x,x.T@t,len(x))
        signed=m[-1]@rule.w
        f=y.reshape(len(y),-1)
        u=f[:-1]
        flat=(f[-1]@u.T)@np.linalg.solve(u@u.T+.001*len(u)*np.eye(len(u)),t)
        return np.stack([signed,flat,m[-1],np.zeros(8),-signed])

    def learn(self,y):
        self.history.append(y.copy())

def integrate(refs,maps,x,y,slow):
    original,d=readout(refs,maps,x,y)
    u=np.column_stack((np.ones(len(x)),x))
    def add(level):
        option=np.zeros((1,9,8));option[0,0]=level
        proposals=np.concatenate((d['options'],option))
        weights=revise(proposals,np.ones(11)/11,u,y)
        prior=np.einsum('i,ijk->jk',weights,proposals)
        return np.linalg.solve(u.T@u+24*np.eye(9),u.T@y+24*prior),weights[-1]
    extra=[add(slow[j]) for j in [0,4,1]]
    current=np.zeros((9,8));current[0]=y.mean(0)
    return np.stack([extra[0][0],original[0],extra[1][0],extra[2][0],current]),[r[1] for r in extra],d['options']
