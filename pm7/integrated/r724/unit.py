import numpy as np
from pm7.integrated.r721.unit import Ridge
class Agent:
    def __init__(self,L,j,delay=None):
        self.j=j;self.L=L;self.d=1 if j==1 else 12
        self.trace=np.zeros((L+1,self.d));self.fast=Ridge(12,1)
        self.slow=Ridge(L*12,1) if j==4 else None
        self.lag=delay if j==3 else 1
        self.g=np.zeros((L,self.d,self.d));self.b=np.zeros((L,self.d,1))
    def refresh(self):
        self.f=self.fast.fit()[:,0]
        if self.j==4:
            self.w=self.slow.fit().reshape(self.L,12).sum(0)
        elif self.j==5:self.w=np.zeros(12)
        else:
            z=np.linalg.solve(self.g+.01*np.eye(self.d),self.b)
            if self.j<2:self.lag=int((z*self.b).sum((1,2)).argmax())+1
            self.w=z[self.lag-1,:,0]
    def issue(self,t,x):
        if t%16==0:self.refresh()
        u=x@self.f
        return np.column_stack([u,u*self.w[0] if self.j==1 else x@self.w])
    def learn(self,t,x,p,y,r):
        self.fast.add(x[None],np.array([[y]]))
        self.trace[t%(self.L+1)]=p[0] if self.j==1 else x
        if r is None or self.j==5:return
        q=self.trace[(t-np.arange(1,self.L+1))%(self.L+1)]
        if self.j==4:self.slow.add(q.reshape(1,-1),np.array([[r]]))
        else:
            self.g+=q[:,:,None]*q[:,None,:];self.b+=q[:,:,None]*r

