import numpy as np
from pm7.integrated.r633.bank import Bank
class Context:
    def __init__(self):
        self.low=Bank(12,9,1);self.high=Bank(6,8,12)
        self.pool=np.zeros((8,12));self.rule=np.zeros((4,8,12))
        self.eye=np.eye(8);self.out=np.eye(12)
        self.history=[];self.mem=[];self.lag=np.zeros(12);self.t=0
    def window(self):
        if not self.history:return np.zeros_like(self.pool)
        a,b=np.array(self.history).T
        return self.eye[a].T@self.out[b]
    def retrieval(self,c):
        if not self.mem:return np.zeros(12)
        candidates=self.mem[:-2]
        if not candidates:return np.zeros(12)
        a,b=np.array(self.history).T
        M=np.stack(candidates);rows=M[:,c]
        valid=rows.sum(1)>0
        losses=((M[:,a].sum(2)>0)&(M[:,a].argmax(2)!=b)).sum(1)
        return (np.exp(-losses)*valid)@(rows/np.maximum(1,rows.sum(1,keepdims=True)))
    def issue(self,X,c,I,y,rule):
        F=(X@self.low.W)[...,0]
        base=(np.arange(12)<self.low.size)/max(1,self.low.size)
        def prior(w):
            return .85*w/w.sum()+.15*base if w.sum() else base
        live=prior(self.high.W[self.high.last,c])
        p=np.stack([live,base,prior(self.pool[c]),self.lag if self.lag.sum() else base,prior(self.window()[c]),prior(self.retrieval(c)),prior(self.rule[rule,c])])
        self.lag=live
        q=p*np.exp(-np.sum((F[:,I]-y)**2,1)/.08)
        q/=np.maximum(q.sum(1,keepdims=True),1e-200)
        return np.stack([p@F,q@F]),p,q
    def update(self,X,T,c,rule):
        l=self.low.learn(X,T[:,None])
        self.t+=1;self.pool[c,l]+=1;self.rule[rule,c,l]+=1
        self.history=(self.history+[(c,l)])[-8:]
        if self.t>=8 and self.t%4==0:
            a,b=np.array(self.history).T
            self.high.learn(self.eye[a],self.out[b])
            self.mem=(self.mem+[self.window()])[-66:]
        return l,self.high.last
