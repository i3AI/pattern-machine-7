"""A clock predicts from completed samples. Commit measurements only after predicting."""
from collections import deque
import numpy as np
from .coordinates_v2 import update
from .readout_v1 import Reader
from .context_v1 import Rule

class Clock:
    def __init__(self):
        self.reader=Reader()
        self.history=deque(maxlen=256)
        self.pending=[]
        self.maps=[np.eye(8),np.eye(8)]
        self.count=0
        self.previous=np.zeros(8)
        self.variance=np.ones(8)

    def issue(self,x):
        if not self.pending:
            if self.count and self.count%64==0:
                a,b=zip(*self.history)
                self.maps,_=update(np.stack(a),np.stack(b),self.maps)
            v=self.maps[0];r=self.reader
            loss=((r.errors@v)**2).mean(1)/(((r.last@v)**2).mean(0)+1e-9)
            alpha=np.exp(-128*(loss-loss.min(0)))
            self.alpha=alpha/alpha.sum(0)
            self.inv=np.linalg.inv(v)
        self.candidates=np.stack([x@m.w for m in self.reader.bank.models])
        p=np.einsum('ma,mta->ta',self.alpha,self.candidates@self.maps[0])@self.inv
        self.issued=(x,p)
        return p

    def observe(self,y):
        x,p=self.issued
        self.pending.append((x,y))
        self.previous=y[-1].copy()
        if sum(len(a) for a,b in self.pending)==64:
            a,b=map(np.vstack,zip(*self.pending))
            self.reader.bank.predict(a)
            self.reader.learn(a,b)
            self.history.append((a,b))
            self.pending=[];self.count+=1

class Blend:
    def __init__(self):
        self.cross=np.zeros((8,8))
        self.slow=np.ones((8,8));self.fast=self.slow.copy()
    def apply(self,p,h,y):
        gain=np.clip((self.fast-self.cross)/np.maximum(self.fast+self.slow-2*self.cross,1e-9),0,1)
        weight=np.tile(gain,(8,1))
        est=p+weight*(h-p)
        a,b=p-y,h-y
        for moment,val in [(self.fast,a*a),(self.slow,b*b),(self.cross,a*b)]:
            moment+=.05*(val.reshape(8,8,8).mean(0)-moment)
        return est,weight

def inputs(prev,y):
    return np.column_stack([np.ones(len(y)),np.vstack([prev,y[:-1]])])

class Machine:
    def __init__(self,initial):
        self.fast=Clock();self.slow=Clock()
        self.fast.previous=initial.copy()
        self.blends=[Blend() for _ in range(3)]
        self.lag=deque([np.zeros((8,8)) for _ in range(4)],maxlen=4)
        self.flat=Rule(17,8)
        self.mean=np.zeros(8)
        self.n=0
        self.prevforecast=np.zeros(8)

    def block(self,y,record=False):
        # Vectorized teacher forcing. Each row sees only earlier observations.
        x=inputs(self.fast.previous,y)
        m=y.reshape(8,8,8).mean(1)
        u=inputs(self.slow.previous,m)
        p=self.fast.issue(x);h=self.slow.issue(u)
        z=np.repeat(h,8,axis=0);delayed=np.repeat(self.lag[0],8,axis=0)
        flatx=np.column_stack([x,np.repeat(u[:,1:],8,axis=0)])
        blends=[b.apply(p,t,y) for b,t in zip(self.blends,[z,delayed,-z])]
        pred=np.stack([blends[0][0],p,blends[1][0],blends[2][0],.5*(p+z),flatx@self.flat.w])
        upper=np.stack([h,u[:,1:],np.tile(self.mean,(8,1))])
        var=np.maximum(self.slow.variance,.0001)
        nll=.5*(np.log(2*np.pi*var)+(m-h)**2/var)
        qx=np.column_stack([np.ones(8),np.vstack([self.prevforecast,p[7:-1:8]]),h])
        qy=abs(y-x[:,1:]).reshape(8,8,8).mean(1)
        demo=None
        if record:
            demo=dict(x=x[0],u=u[0],target=y[0],mean=m[0],pred=pred[:,0],upper=upper[:,0],var=var,lag=delayed[0],gains=[b[1][0] for b in blends],flat=flatx[0],weights=self.flat.w.copy(),clocks=[dict(candidates=c.candidates[:,0],alpha=c.alpha,matrix=c.maps[0]) for c in [self.fast,self.slow]])
        self.fast.variance+=.05*(((p-y)**2).mean(0)-self.fast.variance)
        self.slow.variance+=.05*(((m-h)**2).mean(0)-self.slow.variance)
        self.prevforecast=p[-1].copy();self.lag.append(h.copy())
        self.flat.add(flatx.T@flatx,flatx.T@y,len(y))
        self.fast.observe(y);self.slow.observe(m)
        self.n+=1;self.mean+=(m.mean(0)-self.mean)/self.n
        return pred,upper,nll,qx,qy,demo
