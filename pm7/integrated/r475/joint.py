import numpy as np
from collections import deque
from ..r470.consolidation import EventLoop,EventStore
from ..r469.loop import Loop
from ..r474.time import counts

class Joint:
    def __init__(self,ch,mode):
        self.m=Loop(ch,mode) if mode in ('Frozen','Local') else EventLoop(EventStore(ch,'Once'),'Once')
        self.d=deque(maxlen=24);self.last=None
    def close(self,mean):
        event=None
        if self.last is not None:
            self.m.predict(self.last)
            event=self.m.observe(self.last,mean)
        self.last=mean
        return event
    def matrix(self):
        w=self.m.unit.w[0];bank=self.m.maps()
        return (51*w+(w@bank).sum(0)/(len(bank)+1))/52

class Group:
    def __init__(self,ch,names):
        self.models=[Joint(ch,k) for k in names]
        self.n=0;self.done=deque(maxlen=24)
    def step(self,x,start):
        if start is None and self.n:start=np.sum((self.avg-x)**2)>24*.04*(1+1/self.n)
        if not self.n or start:
            if self.n:
                self.done.append(self.n)
                for m in self.models:m.close(self.avg)
            self.n=1;self.avg=x.copy()
            self.w=np.stack([m.matrix() for m in self.models])
        else:
            self.n+=1;self.avg+=(x-self.avg)/self.n
    def forecast(self):
        out=[np.tile(self.avg,(len(self.w),1))]
        for _ in range(11):out.append(np.einsum('ij,ijk->ik',out[-1],self.w))
        p=counts(list(self.done),self.n)[[2,6,11]]
        return np.concatenate([np.einsum('hn,nmk->hmk',p,out),out[1][None]])
