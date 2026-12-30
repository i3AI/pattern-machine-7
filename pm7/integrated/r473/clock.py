from collections import deque
import numpy as np

class Clock:
    def __init__(self,bank):
        self.bank=np.stack([np.zeros((8,8)),*bank])
        self.past=deque(maxlen=33)
        self.n=0
        self.local=np.zeros((8,8))
    def step(self,x,boundary=None,local=False):
        if boundary is None and self.n:
            boundary=np.sum((x-self.avg)**2)>24*.04*(1+1/self.n)
        if not self.n or boundary:
            if self.n:self.past.append(self.avg)
            self.avg=x.copy();self.n=1
            if local and len(self.past)>1:
                a=np.stack(self.past)
                self.local=np.linalg.solve(a[:-1].T@a[:-1]+.032*np.eye(8),a[:-1].T@a[1:])
        else:
            self.n+=1;self.avg+=(x-self.avg)/self.n
        if len(self.past)<2:return np.zeros(8)
        v=np.stack([self.past[-2],self.past[-1],self.avg])
        loss=((v[:-1]@self.bank-v[1:])**2).sum((1,2))
        return self.avg@self.bank[loss.argmin()]

class Flat:
    def __init__(self):
        self.queue=deque(maxlen=14);self.w=np.zeros((64,8));self.inv=np.eye(64)
    def step(self,x):
        self.queue.append(x)
        h=np.array(self.queue)
        if len(h)==14:
            q=h[:8].ravel()
            v=self.inv@q
            k=v/(1+v@q)
            self.w+=np.outer(k,x-q@self.w)
            self.inv-=np.outer(k,v)
        return h[-8:].ravel()@self.w if len(h)>=8 else np.zeros(8)
