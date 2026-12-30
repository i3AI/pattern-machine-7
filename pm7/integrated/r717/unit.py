import numpy as np
from pm7.integrated.r716.unit import E,Bank,pair,join
def distribution(low,m):
    return .5*((1-m[...,None])*E[low]+(1+m[...,None])*E[low+3])
class Net:
    def __init__(self,k):
        self.v=np.random.default_rng([717,k,2]).normal(0,.1,(2,36))
        self.low=np.zeros((2,36,3))
        self.s=np.zeros((2,36,36));self.n=self.s.copy()
        self.banks=[Bank(36) for _ in range(5)]+[Bank(1296)]
    def profile(self):
        t=self.s/np.maximum(self.n,1e-12)
        b=(self.n>0).astype(float)
        return t,t@t.transpose(0,2,1)/np.maximum(1,b@b.transpose(0,2,1))
    def addresses(self,c,x,known,old=None):
        t,p=self.profile()
        l=self.low.argmax(-1)[c[:,None],x]
        i,j=x[:,::2],x[:,1::2]
        low=(l[:,::2]+l[:,1::2])%3
        def prod(v):
            return v[c[:,None],i]*v[c[:,None],j]
        def addr(m):return join(distribution(low,m))
        v=self.v[c[:,None],x]
        q=distribution(l,v)
        a=[addr(prod(self.v)),addr(np.zeros_like(low)),addr(t[c[:,None],i,j]),addr(p[c[:,None],i,j]),join(known),pair(join(q[:,:2]),join(q[:,2:]))]
        if old is not None:a.extend([addr(prod(old)),addr(prod(np.roll(self.v,1,1)))])
        return a,distribution(low,prod(self.v)),q
    def learn(self,b):
        if len(b)==3:
            c,x,y,known=b[2]
            for bank,a in zip(self.banks,self.addresses(c,x,known)[0]):bank.learn(a,y)
        c,x,y,_=b[0]
        self.low*=.84
        np.add.at(self.low,(c,x[:,0],y),1)
        c,x,y,_=b[1];i,j=x.T
        sign=np.where(y>=3,1.,-1.)
        err=sign-self.v[c,i]*self.v[c,j]
        g=np.zeros_like(self.v)
        self.s*=.95;self.n*=.95
        for a,z in [(i,j),(j,i)]:
            np.add.at(g,(c,a),self.v[c,z]*err)
            np.add.at(self.s,(c,a,z),sign)
            np.add.at(self.n,(c,a,z),1)
        self.v=np.clip(self.v+np.clip(.04*g,-.15,.15),-1,1)
    def issue(self,c,x,known,old):
        a,m,q=self.addresses(c,x,known,old)
        out=np.stack([self.banks[j].issue(a[i]) for i,j in zip([0,1,2,3,6,7,4,5],[0,1,2,3,0,0,4,5])],1)
        return out,m,q
