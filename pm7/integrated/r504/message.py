import numpy as np
from pm7.integrated.r503.continual import norm
from pm7.integrated.r492.local import solve

class Replace:
    def __init__(self,x):
        self.W=np.stack([solve(x[i:i+64],x[i+1:i+65]).T for i in range(0,512,64)])
        self.slot=0;self.recent=[];self.err=np.ones(8)
    def update(self,v):
        start=0
        while start<len(v)-1:
            n=min(64-16*len(self.recent),len(v)-1-start)
            x=v[start:start+n];y=v[start+1:start+1+n]
            loss=((x@self.W-y)**2).mean(2)
            self.err=self.err*(15/16)**n+loss@((15/16)**np.arange(n-1,-1,-1)/16)
            for j in range(0,n-15,16):self.recent.append((x[j:j+16],y[j:j+16]))
            if len(self.recent)==4:
                x,y=map(np.vstack,zip(*self.recent))
                self.W[self.slot]=solve(x,y).T
                self.recent.clear()
                self.slot=(self.slot+1)%8
            start+=n

def messages(m,v,Q,p):
    w=norm(m.err)
    z=w@m.W.reshape(8,64)
    obs=(v[:-1].T@v[1:]/32).ravel()
    return [8*w,8*w[p],4*z@Q,4*obs@Q,4*z,4*obs,np.empty(0)]

class Head:
    def __init__(self,d):
        self.G=np.eye(d+1);self.C=np.zeros((d+1,64))
    def predict(self,f,x):
        return x@(np.r_[1.,f]@np.linalg.solve(self.G,self.C)).reshape(8,8)
    def teach(self,f,y):
        a=np.r_[1.,f]
        self.G+=np.outer(a,a);self.C+=np.outer(a,y)
