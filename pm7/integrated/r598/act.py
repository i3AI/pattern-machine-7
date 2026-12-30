import numpy as np
from pm7.integrated.r597.circuits import Circuit,archive,refresh,emit
def forecast(c,x):
    if c.model is None:return np.zeros((len(x),2)),np.zeros((len(x),2,12))
    lo,j,d,out,_=c.model
    h=np.stack([emit(x[:,list(pair)],m)[0] for pair,m in lo],1)
    return (emit(h,out)[0] if j>=2 else np.c_[np.ones(len(x)),x.reshape(-1,48)]@out),h
class Controller:
    def __init__(self,R,P,N):
        self.Q=list(R)+[P];self.P=P;self.X=np.zeros((N,4,12));self.Y=np.zeros((N+6,2,12))
        self.z=np.zeros((N+18,2));self.F=np.ones((N,49))
        self.bank=[Circuit(self.Y) for _ in range(3)]
        self.memory=[np.empty((N//512,12,*shape)) for shape in [(89,89),(89,24),(24,)]]
        self.last=0;self.earned=False;self.pred=np.zeros((N,2,2));self.delays=np.zeros((N,2),int)
    def start(self,t,x):
        if t>=1024:
            l=t-1024
            stats=archive(self.X[l:l+518],self.Y[l:l+518],self.P)
            for buf,v in zip(self.memory,stats):buf[l//512]=v[0]
        for c in self.bank:
            if c.dirty and len(c.ids)>=2:
                c.model=refresh(c.ids,self.X,self.Y,self.z,self.F,self.Q,self.memory,c.h,t);c.dirty=False
        self.ready=[i for i in range(2) if self.bank[i].model is not None]
        self.entry=self.last if self.last in self.ready else 0
        values=[forecast(c,x) for c in self.bank]
        self.out=np.stack([p.reshape(512,-1,2) for p,h in values],1)
        self.h=np.stack([h.reshape(512,-1,2,12) for p,h in values],1)
        self.d=np.array([c.model[2] if c.model else 0 for c in self.bank[:2]])
        self.delays[t:t+512]=self.d
        self.err=[]
        if len(self.ready)==2:
            a=np.arange(18,t)[:,None]-self.d
            a=a[(self.delays[a,[0,1]]==self.d).all(1)][-110:]
            self.err=list(np.mean((self.pred[a,[0,1]]-self.z[a[:,0]+self.d[0],None])**2,2))
    def risk(self,t):
        a=t-self.d
        if np.any(self.delays[a,[0,1]]!=self.d):return None
        return np.mean((self.pred[a,[0,1]]-self.z[t])**2,1)
    def choose(self,t,g):
        if len(self.ready)==2:
            z=self.risk(t)
            if z is not None:self.err=(self.err+[z])[-110:]
        j=int(np.argmin(np.sum(self.err,0))) if self.err else self.entry
        return j,np.mean((self.out[t%512,j]-g)**2,1).argmin()
    def teach(self,t,i,x,y,z):
        self.X[t]=x;self.Y[t+6]=y;self.z[t+18]=z;self.F[t,1:]=x.ravel()
        self.pred[t]=self.out[t%512,:2,i]
        for j,c in enumerate(self.bank):c.h[t]=self.h[t%512,j,i]
    def finish(self,t):
        ids=np.arange(t+18,t+512);base=np.mean(self.z[ids]**2)
        scores=[np.mean((self.pred[ids-self.d[j],j]-self.z[ids])**2) for j in self.ready]
        if len(scores)==2:self.last=int(np.argmin(scores))
        elif self.bank[1].ids:self.last=1
        elif scores:
            self.last=int(self.earned and scores[0]>base);self.earned=bool(self.earned or scores[0]<base)
        self.bank[self.last].add(t//512);self.bank[2].add(t//512)
        return dict(entry=self.entry,assigned=self.last,scores=scores,base=base,paths=[c.model[1] if c.model else None for c in self.bank],opts=[c.model[4] if c.model else None for c in self.bank])
