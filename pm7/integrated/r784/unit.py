import numpy as np
from pm7.integrated.r783.unit import Unit

def clear(u):
    u.last.fill(0);u.actor.last.fill(0)
    for l in u.actor.sites:l.pending.fill(0)

class Memory:
    def __init__(self,mode,k):
        self.mode=mode;self.rng=np.random.default_rng([784,k,1])
        self.units=[Unit() for _ in range(1 if mode in ['Single','Restart'] else 2)]
        self.slot=0;self.last=0;self.n=np.zeros(2);self.total=np.zeros(2)
    def act(self,t,q):
        if t==64 and len(self.units)>1:self.slot=1
        if self.last!=self.slot:clear(self.units[self.slot])
        self.last=self.slot
        return self.units[self.slot].act(q,'Random' if t//64%4==0 else 'Goal')
    def see(self,q,a,values):
        i=self.slot;ix=np.arange(64)[:,None]
        if self.mode=='Fit':
            x=np.zeros((64,16));x[ix,a]=values
            X=np.column_stack([x[:-2],x[1:-1],np.ones(62)])
            errors=[np.mean((np.take_along_axis((X@u.actor.sites[0].B).clip(0,1),a[2:],1)-values[2:])**2) for u in self.units]
            self.slot=int(np.argmin(errors))
        if self.mode=='Scalar':
            self.n[i]+=1;self.total[i]+=values.mean()
            self.slot=int(np.argmin(abs(self.total/np.maximum(1,self.n)-values.mean())))
        if self.mode=='Random':self.slot=int(self.rng.integers(2))
        return self.units[i].infer(q,a,values)
