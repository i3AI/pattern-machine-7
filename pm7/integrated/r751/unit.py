import numpy as np
from pm7.integrated.r749.unit import kernel

class Belief:
    def __init__(self,K):
        self.P=K.copy();self.b=np.zeros(len(K));self.log=0.
    def step(self,X,y):
        v=self.P@X.T
        A=X@v+.5*np.eye(len(X))
        err=y-X@self.b
        gain=np.linalg.solve(A,v.T).T
        d=-np.log(np.diag(np.linalg.cholesky(A))).sum()-.5*err@np.linalg.solve(A,err)
        self.b+=gain@err
        self.P-=gain@v.T
        self.P=(self.P+self.P.T)/2
        self.log+=d
        return d

class Unit:
    def __init__(self,F,C,mode):
        self.F=F;self.C=C;self.mode=mode;self.memory=[];self.live=Belief(F);self.other=None
        self.cuts=[];self.start=0
    def reset(self,t):
        self.memory=(self.memory+[self.live.b.copy()])[-48:]
        self.cuts.append(t);self.start=t
        self.live=Belief(self.F);self.other=Belief(kernel(np.stack(self.memory),self.C))
    def issue(self,X,t,change=False):
        if (self.mode=='Window' and t and t%16==0) or (self.mode=='Told' and change):self.reset(t)
        w=0 if self.other is None else np.exp(self.other.log-np.logaddexp(self.live.log,self.other.log))
        a=X@self.live.b
        return a if self.other is None else a+w*(X@self.other.b-a),a,w
    def learn(self,X,y,t):
        old=self.live.b.copy()
        err=np.mean((y-X@old)**2)
        d=self.live.step(X,y)
        cut=(self.mode=='Infer' and t>0 and Belief(self.F).step(X,y)-d>np.log(16)) or (self.mode=='Error' and t>0 and err>1.5)
        if cut:
            self.live.b=old
            self.reset(t)
            self.live.step(X,y)
        if self.other is not None:self.other.step(X,y)

