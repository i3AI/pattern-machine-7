import numpy as np
from ..r465.trust import features

class Reader:
    def __init__(self,mode,bank,beta):
        self.mode=mode;self.beta=beta;self.bank=bank
        self.w=np.zeros((8,8));self.inv=np.eye(8)/.2
        self.x=[];self.y=[];self.anchor=None
        self.idx=-1;self.gain=0.
    def update(self,x,y,told=False):
        err=y-x@self.w
        innovation=(err@err)/(.04*(1+x@self.inv@x))
        alarm=told if self.mode=='Told' else self.mode!='Window' and innovation>32
        if alarm:
            self.x=[];self.y=[];self.anchor=self.w.copy()
        self.x=(self.x+[x])[-32:];self.y=(self.y+[y])[-32:]
        u=np.array(self.x);v=np.array(self.y)
        penalty=.2;prior=0;self.idx=-1;self.gain=0.
        if self.anchor is not None and len(u)<=8:
            penalty=2.
            if self.mode!='Local':
                options=self.anchor@self.bank
                self.idx=((u@options-v)**2).sum((1,2)).argmin()
                chosen=options[self.idx]
                f=features((u@chosen)[None],v[None])[0]
                self.gain=np.clip(f@self.beta,0,1)
                prior=self.gain*chosen
        self.inv=np.linalg.inv(u.T@u+penalty*np.eye(8))
        self.w=self.inv@(u.T@v+penalty*prior)
        return alarm,innovation
