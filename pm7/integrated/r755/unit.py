import numpy as np
from pm7.integrated.r751.unit import Unit,Belief,kernel
from pm7.integrated.r753.unit import Actor
def key(x):
    u=x.reshape(-1,72)
    return np.r_[(u*u).mean(0),(u[:,:-1]*u[:,1:]).mean(0)]
def normalize(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)
class Archive(Unit):
    def __init__(self,F,C,name,k,log):
        super().__init__(F,C,'Infer')
        self.keys=[];self.total=np.zeros(143);self.name=name
        self.r=np.random.default_rng([755,k]);self.logfile=log
    def reset(self,t):
        n=len(self.cuts)+1
        slot=n-1 if n<=48 else int(self.r.integers(n))
        if n<=48:
            self.keys.append(normalize(self.total));self.memory.append(self.live.b.copy())
        elif slot<48:
            self.keys[slot]=normalize(self.total);self.memory[slot]=self.live.b.copy()
        self.total.fill(0);self.cuts.append(t);self.start=t
        K=np.stack(self.keys)
        if self.name=='Shuffle':K=np.roll(K,len(K)//2,axis=0)
        sel=np.arange(len(K)) if self.name=='Sample' else (K@normalize(self.batch)).argsort()[::-1][:(len(K)+1)//2]
        self.logfile.append([t,slot,sel.tolist()])
        self.live=Belief(self.F);self.other=Belief(kernel(np.stack(self.memory)[sel],self.C))
class Agent(Actor):
    def __init__(self,F,C,name,k,log):
        self.name=name;self.unit=Archive(F,C,name,k,log)
    def choose(self,t,z,rand,signal=False):
        self.unit.batch=key(z[:,0])
        return super().choose(t,z,rand)
    def learn(self,t,selected,reading):
        super().learn(t,selected,reading)
        self.unit.total+=self.unit.batch

