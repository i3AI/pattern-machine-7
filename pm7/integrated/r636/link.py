import numpy as np
from pm7.integrated.r633.bank import Bank
E=np.eye(12);C=np.eye(8)
def normalize(x,default):
    s=x.sum(-1,keepdims=True)
    return np.where(s>0,x/np.maximum(1e-100,s),default)
def base(bank):
    return (np.arange(12)<bank.size)/max(bank.size,1)
class Upper:
    def __init__(self):
        self.bank=Bank(6,8,12);self.hist=[];self.t=0
    def add(self,c,w):
        self.hist=(self.hist+[(c,w)])[-8:];self.t+=1
        if len(self.hist)==8 and self.t%4==0:
            a,b=np.array(self.hist).T
            self.bank.learn(C[a],E[b])
    def prior(self,bank,h=None):
        b=base(bank);j=self.bank.last if h is None else h
        return .85*normalize(self.bank.W[j],b)+.15*b

class Link:
    def __init__(self):
        self.a=Bank(12,9,1);self.b=Bank(12,5,5)
        self.A=Upper();self.B=Upper();self.branches=[Upper() for _ in range(4)]
        self.pool=np.zeros((8,12));self.pairs=np.zeros((12,12));self.delay=self.pairs.copy()
        self.freq=np.zeros((2,12,8));self.last=-1;self.ready=False;self.matched=[]
    def links(self):
        return [self.pairs,E,self.delay,self.freq[0]@self.freq[1].T]
    def update(self,c,d,a,b):
        if a is not None:
            i=self.a.learn(*a);self.A.add(c,i);self.pool[c,i]+=1
            self.freq[0,i,d]+=1
            for h in self.branches:h.add(c,i)
        if b is not None:
            j=self.b.learn(*b);self.B.add(c,j);self.freq[1,j,d]+=1
            if a is not None:
                self.pairs[i,j]+=1;self.ready=True
                if self.last>=0:self.delay[self.last,j]+=1
                self.last=i
            elif self.ready:
                for h,M in zip(self.branches,self.links()):
                    if M[:,j].sum():
                        h.add(c,int(M[:,j].argmax()))
                        if h is self.branches[0]:self.matched=h.hist[-min(len(self.matched)+1,8):]
        return self.a.last,self.b.last
    def signal(self):
        live,index,late,told=self.branches
        m,idm,delayed,truth=self.links()
        def down(M):
            return normalize(M*(base(self.b)>0),base(self.b))
        bridge=down(m);pool=.85*normalize(self.pool,base(self.a))+.15*base(self.a)
        h=self.A.bank
        x,y=np.array(self.matched,dtype=int).reshape(-1,2).T
        best=((h.W[:h.size,x]-E[y])**2).sum((1,2)).argmin()
        return np.stack([live.prior(self.a)@bridge,self.B.prior(self.b),index.prior(self.a)@down(idm),
                         late.prior(self.a)@down(delayed),pool@bridge,self.A.prior(self.a,best)@bridge,
                         told.prior(self.a)@down(truth)])
    def picture(self):
        return np.stack([self.branches[0].prior(self.a),self.A.prior(self.a),
                         .85*normalize(self.pool,base(self.a))+.15*base(self.a),np.tile(base(self.a),(8,1))])
