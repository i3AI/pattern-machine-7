import numpy as np
from pm7.integrated.r560.project import solve
def basis(g):
    return np.linalg.eigh((g+g.T)/2)[1][:,-8:]
class Relay:
    def __init__(self,n,fixed):
        self.fixed=fixed
        self.A=np.zeros((n,32));self.D=np.zeros((n,8))
        self.a=np.zeros((n,1));self.d=self.a.copy()
        self.G=np.zeros((2,32,32));self.H=np.zeros((2,32,8))
        self.queue={}
    def tick(self,t,early,late):
        if t>=1:
            i,s,_,_=self.queue[t-1]
            self.a[i]+=1;self.A[i]+=s*early
        if t>=8:
            i,s,x,u=self.queue.pop(t-8)
            if late is not None:
                self.D[i]+=s*late;self.d[i]+=1
                z=np.stack([x,u])
                self.G+=z[:,:,None]*z[:,None,:]
                self.H+=z[:,:,None]*late
        if t%16==0:self.refresh()
    def press(self,t,i,s,ideal):
        self.queue[t]=(i,s,s*self.A[i]/(1.1+self.a[i]),ideal)
    def refresh(self):
        g,h=self.G[0],self.H[0]
        w=solve(g,h)
        self.P=[basis(w@w.T),basis(g),self.fixed,np.eye(32)]
        self.B=[p@solve(p.T@g@p,p.T@h) for p in self.P]
    def predict(self,ix,ideal):
        x=self.A[ix]/(1.1+self.a[ix])
        y=[x@b for b in self.B]
        return x,np.stack([*y,self.D[ix]/(1.1+self.d[ix]),np.roll(y[0],-1,0),ideal@solve(self.G[1],self.H[1])])

