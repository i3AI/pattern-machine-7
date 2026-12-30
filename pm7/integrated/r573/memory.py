import numpy as np
from pm7.integrated.r560.project import solve
class Memory:
    def __init__(self,n,mode):
        self.n=n;self.mode=mode;B=3*n
        self.A=np.zeros((B,32));self.c=np.full((B,1),1.1)
        self.total=np.zeros((2,B,8));self.count=np.zeros((2,B,1))
        self.last=np.full((2,B,1),-100*n)
        self.mean=np.zeros((2,B,32))
        self.g=np.zeros((2,32,32));self.h=np.zeros((2,32,8))
        self.queue={}
    def read(self,t,early,late):
        if t:
            i,s,_=self.queue[t-1];self.A[i]+=early*s;self.c[i]+=1
        if t>=8:
            i,s,z=self.queue.pop(t-8)
            for l,y in enumerate(late):
                if y is None:continue
                b=self.A[i]/self.c[i]
                if self.mode in (1,2):
                    a=z if self.mode==1 else b*s
                    self.g[l]+=np.outer(a,a);self.h[l]+=np.outer(a,y)
                else:
                    self.count[l,i]+=1;self.total[l,i]+=s*y
                    self.last[l,i]=t
                    if self.mode==3:self.mean[l,i]+=b
        X=self.A/self.c
        if t%8==0:
            if self.mode not in (1,2):
                for l in range(2):
                    x=self.mean[l]/np.maximum(1,self.count[l]) if self.mode==3 else X
                    if self.mode==4:x=x*(self.last[l]>t-2*self.n)
                    self.g[l]=x.T@(self.count[l]*x);self.h[l]=x.T@self.total[l]
            self.W=np.hstack([solve(g,h) for g,h in zip(self.g,self.h)])
        return X@self.W
    def issue(self,t,i,s):self.queue[t]=(i,s,s*self.A[i]/self.c[i])

