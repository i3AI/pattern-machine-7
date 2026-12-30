import numpy as np
class Attention:
    def __init__(self):
        self.H=np.ones((3,10,2));self.T=np.ones(2);self.mu=np.zeros((2,6))
        self.last=0;self.recent=[]
    def scores(self,short,long):
        s,l=np.digitize(np.stack([short,long]),np.arange(.25,2.26,.25))
        b=np.stack([s,l,np.r_[self.last,s[:-1]]],1);self.last=s[-1]
        return b
    def learn(self,B,Y,O):
        for b,y,o in zip(B,Y,O):
            self.H[np.arange(3),b,y]+=1;self.T[y]+=1;self.mu[y]+=o
            self.recent=(self.recent+[b])[-256:]
    def read(self,b):
        h=self.H[np.arange(3),b]
        return h[:,1]/h.sum(1)
    def signals(self,b):
        p,r=self.read(b)[[0,2]]
        return np.array([abs(p-r),min(p,1-p)])
    def start(self):
        self.train=np.stack([self.signals(b) for b in self.recent])
    def decide(self,b,t,random):
        if t%8==0:self.left=np.array([2,2])
        score=self.signals(b)
        pct=((self.train<score).mean(0)+(self.train<=score).mean(0))/2
        n=8-t%8
        get=(self.left>0)&((self.left==n)|(pct>1-self.left/n))
        self.left-=get
        choose=np.array([get[0],get[1],random,get[0],False,True])
        s,l,r=self.read(b)
        p=np.where(choose,l,s)
        odds=p[3]/(1-p[3])*r/(1-r)*self.T[0]/self.T[1]
        p[3]=odds/(1+odds)
        m=self.mu/(self.T[:,None]-1)
        return choose,p,m[0]+p[:,None]*(m[1]-m[0]),pct
