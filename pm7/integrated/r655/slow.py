import numpy as np
from pm7.integrated.r653.bank import fit
from pm7.integrated.r654.switch import Switch
P=np.random.default_rng([655,99]).normal(0,.5,(6,4))
def choose(scores,ok,i):
    v=np.where(ok,scores,-np.inf)
    return np.where(v[:,i]==v.max(1),i,v.argmax(1))
class Slow(Switch):
    def __init__(self):
        super().__init__(False)
        self.S=np.zeros((8,17,23));self.buf=np.zeros((8,17,23))
        self.time=0;self.version=np.zeros(7,int);self.epoch=0
    def issue(self,x):
        p=x@fit(self.S)
        return x,p,self.i,self.version.copy(),self.epoch
    def update(self,rec,target):
        x,p,i,version,epoch=rec
        a=x[:,None]*np.r_[x,target]
        self.S[7]+=a
        if version[i]==self.version[i]:self.S[i]+=a
        n=self.time;self.time+=1
        self.buf[n%8]=a
        if epoch==self.epoch:
            d=((p[:7]-target)**2).mean(1)
            valid=(version==self.version)&np.r_[self.age>=0,n>=8]
            self.gain+=np.where(valid,d[i]-d,0)
            self.gain=self.gain.clip(min=0)
            self.age[i]=n
            j=self.gain.argmax()
            if self.gain[j]>.8:
                if j==6:
                    j=np.where(np.arange(6)==i,n+1,self.age).argmin()
                    self.S[j]=self.S[6];self.age[j]=n;self.version[j]+=1
                self.epoch+=1;self.i=j;self.gain.fill(0)
        if n%8==7:
            self.S[6]=self.buf.sum(0);self.gain[6]=0;self.version[6]+=1

def usage(ids):
    return np.r_[1,(np.eye(6)[ids].reshape(4,4,6).mean(1)@P).flatten()]
def inputs(hist,x,t):
    return usage(hist[-16:]),np.r_[1,x[t-160:t].reshape(4,40,4).mean(1).flatten()],usage(hist[-32:-16])

