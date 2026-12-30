import numpy as np
from pm7.integrated.r721.unit import Ridge
def bias(x):return np.concatenate([x,np.ones((*x.shape[:-1],1))],-1)
def pool(x):return x.sum(1)/np.sqrt(x.shape[1])
class Weight:
    def __init__(self,w):self.w=w.copy();self.m=0;self.v=0;self.t=0
    def step(self,g):
        self.t+=1;self.m=.9*self.m+.1*g;self.v=.999*self.v+.001*g*g
        self.w-=.01*(self.m/(1-.9**self.t))/(np.sqrt(self.v/(1-.999**self.t))+1e-8)
def gradients(x,y,w,h,paired):
    a=bias(x);z=bias(np.maximum(a@w,0));e=z@h-y
    if not paired:e=np.broadcast_to(e.mean(1,keepdims=True),e.shape)*x.shape[1]
    a=a.reshape(-1,13);z=z.reshape(-1,9);e=e.reshape(-1,6)/len(a)
    return a.T@((e@h[:-1].T)*(z[:,:8]>0)),z.T@e
class Model:
    def __init__(self,j,w,h):
        self.j=j
        self.enc=[Weight(w) for _ in range(2 if j==1 else 1)]
        self.head=[Weight(t) for t in h]
        if j in (3,4,6):
            self.bank=[Ridge({3:9,4:13,6:5}[j],6) for _ in range(2)]
        self.c=np.zeros((12,12));self.s=np.zeros(12);self.n=0
    def encoder(self,i):return self.enc[i if self.j==1 else 0]
    def code(self,i,x):
        if self.j in (4,6):return bias(x)
        if self.j==3:
            u=np.linalg.eigh(self.c-np.outer(self.s,self.s)/self.n)[1][:,-8:]
            return bias(np.maximum((x-self.s/self.n)@u,0))
        return bias(np.maximum(bias(x)@self.encoder(i).w,0))
    def learn(self,i,x,y):
        if self.j in (3,4,6):
            if self.j==3 and i==0:
                a=x.reshape(-1,12);self.c+=a.T@a;self.s+=a.sum(0);self.n+=len(a)
            self.bank[i].add(pool(self.code(i,x)),pool(y))
        else:
            w=self.encoder(i);h=self.head[i]
            dw,dh=gradients(x,y,w.w,h.w,self.j==5)
            if self.j!=2 and not (i==1 and self.j==7):w.step(dw)
            h.step(dh)
    def issue(self,i,x):
        z=self.code(i,x)
        return z@(self.bank[i].fit() if self.j in (3,4,6) else self.head[i].w),z
