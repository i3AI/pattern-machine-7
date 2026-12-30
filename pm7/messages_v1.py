"""Local, causal memory addresses learned from future samples during consolidation."""
import numpy as np
from .memory_v1 import LinearFuture

def histories(x, k):
    return np.lib.stride_tricks.sliding_window_view(x,k,axis=0).transpose(0,2,1).reshape(len(x)-k+1,-1)

class Message:
    def __init__(self, x, length=4, delays=(1,2,4), width=8):
        self.length = length
        h = histories(x,length)
        if delays:
            t = np.arange(length-1,len(x)-max(delays))
            self.reg = LinearFuture(h[:len(t)], np.hstack([x[t+d] for d in delays]))
            self.center = self.reg.mean
            values = (h[:len(t)]-self.center) @ self.reg.weights
        else:
            self.reg = None
            self.center = h.mean(0)
            values = h-self.center
        directions = np.linalg.eigh(values.T@values)[1][:,::-1][:,:width]
        scale = np.sqrt(np.mean(np.sum((values@directions)**2,axis=1)))
        self.encoder = (self.reg.weights @ directions if delays else directions)/max(scale,1e-12)

    def encode(self, x):
        return (histories(x,self.length)-self.center)@self.encoder

class Pair:
    def __init__(self, x):
        self.fast = Message(x)
        _,blocks = self.layers(x)
        self.slow = Message(blocks)

    def layers(self,x):
        # Omit the first incomplete block. The first valid block ends at tick 8.
        z = self.fast.encode(x)
        return z, z[1:1+4*(len(z[1:])//4)].reshape(-1,4,8).mean(1)

    def encode(self,x,t):
        assert np.all(t%4==0) and min(t)>=20
        z,blocks = self.layers(x)
        return z[t-4],self.slow.encode(blocks)[t//4-5]
