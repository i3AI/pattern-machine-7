import numpy as np
from pm7.integrated.r751.unit import Unit,Belief,kernel
from pm7.integrated.r753.unit import Actor
from pm7.integrated.r749.unit import group
def normalized(a):
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
def select(mode,B,ids,Q,n,T,k,tags,current):
    R=normalized(B@T);H=normalized(Q@T)
    g=group(R,k)[0] if mode in ('Slow','One') and n>=8 else np.zeros(len(B),int)
    if mode=='Recent':return Q,g,np.zeros(len(B))
    if mode=='Named':
        w=(np.asarray(tags)==current).astype(float)
    elif mode=='Pool':w=np.ones(len(B))
    else:
        if mode=='One':H=H[-1:]
        valid=np.asarray(ids)[:,None]!=np.arange(n-len(H),n)
        sim=(R@H.T)**2*valid
        if mode=='Similar':w=sim.sum(1)/valid.sum(1).clip(1)
        else:
            scores=[sim[g==j].sum()/max(1,valid[g==j].sum()) for j in np.unique(g)]
            w=(g==np.unique(g)[np.argmax(scores)]).astype(float)
    if not w.any():w=np.ones(len(B))
    return B*np.sqrt(w[:,None]),g,w
class Archive(Unit):
    def __init__(self,F,C,name,k,events,families=None):
        super().__init__(F,C,'Infer')
        d,V=np.linalg.eigh(C);self.T=V*np.sqrt(d.clip(0))
        self.ids=[];self.recent=[];self.tags=[];self.families=families
        self.name=name;self.k=k;self.r=np.random.default_rng([755,k]);self.events=events
    def reset(self,t):
        n=len(self.cuts)+1
        slot=n-1 if n<=48 else int(self.r.integers(n))
        old=self.live.b.copy()
        self.recent=(self.recent+[old])[-3:]
        if n<=48:self.memory.append(None);self.ids.append(None);self.tags.append(None)
        if slot<48:
            self.memory[slot]=old;self.ids[slot]=n-1
            if self.name=='Named':self.tags[slot]=self.families[4*(self.start+t)]
        tag=self.families[t*8] if self.name=='Named' else None
        B,g,w=select(self.name,np.stack(self.memory),self.ids,np.stack(self.recent),n,self.T,self.k,self.tags,tag)
        self.events.append([t,slot,g.tolist(),w.tolist()])
        self.cuts.append(t);self.start=t
        self.live=Belief(self.F);self.other=Belief(kernel(B,self.C))
class Control(Actor):
    def __init__(self,F,C,name,k,events,families):
        self.name=name;self.unit=Archive(F,C,name,k,events,families if name=='Named' else None)

