import numpy as np
from pm7.integrated.r627.credit import add,Cell,Reader,low,inputs
class Predict(Cell):
    def learn(self,q,p,y,W):
        w=W[:-1];err=p-y
        r=(w*w).mean(1)-2*q*(err@w.T)/32
        grad=self.x.T@((q-self.mean)*r)/len(q)
        self.t+=1;self.m=.9*self.m+.1*grad;self.v=.999*self.v+.001*grad**2
        self.W+=.01*(self.m/(1-.9**self.t))/(np.sqrt(self.v/(1-.999**self.t))+1e-8)
class Path:
    def __init__(self,a,b,i):
        self.i=i;self.send=i not in (1,2);self.read=i!=2
        self.lower=Cell(np.vstack([a[:-1],np.zeros((4,4)),a[-1:]]) if self.send else a,0)
        self.local=Reader(8 if self.read else 4)
        self.parent=Predict(b,0) if i in (0,1,3) else None
        self.top=Reader(32 if i==5 else 4);self.top.H=np.zeros((len(self.top.G),32));self.top.W=self.top.H.copy()
        self.context=np.zeros((49,32))
    def step(self,x,u,v,label):
        if label is not None:
            self.lower.learn(self.bits,self.pred,label,np.vstack([self.local.W[:4],self.local.W[-1:]]))
            self.local.fit(self.row,label)
        old=self.context
        moved=np.roll(old,24,axis=0).reshape(-1,4)
        c=moved if self.i==3 else old.reshape(-1,4)
        if self.i==0:
            alt=np.where(u<(1+np.tanh(add(np.column_stack([x,moved]))@self.lower.W))/2,1.,-1.)
            self.altered=add(np.column_stack([alt,moved]))@self.local.W
            self.altbits=alt
        self.bits=self.lower.send(np.column_stack([x,c]) if self.send else x,u)
        self.row=np.column_stack([self.bits,c]) if self.read else self.bits
        self.pred=add(self.row)@self.local.W
        q=self.bits.reshape(49,32)
        if self.parent is not None or self.i==5:
            if label is not None:
                if self.parent is not None:self.parent.learn(self.code,old,q,self.top.W)
                self.top.fit(self.code,q)
            self.code=self.parent.send(q,v) if self.parent is not None else q
            self.context=add(self.code)@self.top.W
        elif self.i==4:self.context=q
        return self.pred,self.bits,c,self.context
def stream(y,k):
    rng=np.random.default_rng([627,k])
    A,B,_=[rng.normal(size=(d+1,4))/np.sqrt(d) for d in (8,32,64)]
    paths=[Path(A,B,i) for i in range(6)]
    for t in range(3,len(y),4):
        x=inputs(y,t).reshape(392,8)
        u=rng.random((392,4));v=rng.random((49,4))
        label=low(y,t-4) if t>3 else None
        rows=[a.step(x,u,v,label) for a in paths]
        f,q,c,h=map(np.stack,zip(*rows))
        yield t,np.concatenate([f,paths[0].altered[None]]),q,c,h,paths[0].altbits,paths
