import numpy as np
from pm7.integrated.r663.unit import Stack,parameters
def directions(c):
    return np.linalg.eigh(c)[1][:,-2:]
class Gate:
    def __init__(self):
        self.prev=None;self.n=0
    def protect(self,L,e,mode,cue,jump):
        q=directions(e.T@e)
        change=self.prev is not None and 1-((q.T@self.prev)**2).sum()/2>.25
        self.prev=q
        use=(change,False,cue,jump,cue,change)[mode]
        if use:
            v=directions(sum(L.history[-min(self.n,8):]))
            if mode==2:
                U,S,_=np.linalg.svd(L.P@v,full_matrices=False)
                v=U[:,S>1e-8]
            else:L.P=np.eye(len(L.P))
            L.P-=v@v.T;self.n=0
        self.n+=1
        return int(use)
class Network(Stack):
    def __init__(self,par,mode):
        super().__init__(par,7 if mode==5 else 0)
        self.mode=mode;self.gates=[Gate() for L in self.layers];self.avg=None
    def adapt(self,vals,y,p,r,cue=False):
        layers=self.layers+[self.readers[r]]
        d=y-p[:,2*r:2*r+2];f=[np.sign(d)]
        for l in layers[:0:-1]:f.insert(0,l.send(f[0],False))
        jump=False
        if self.mode==3:
            error=abs(d).mean()
            if self.avg is None:self.avg=error
            jump=error>2*self.avg
            self.avg+=(error-self.avg)/8
        flags=[g.protect(l,e,self.mode,cue,jump) for g,l,e in zip(self.gates,self.layers,f)]
        for l,x,e in zip(layers,vals,f):l.update(x,e)
        return [0]*(2-len(flags))+flags

