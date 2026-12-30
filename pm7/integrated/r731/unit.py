import numpy as np
from pm7.integrated.r730.unit import Agent,forecast
from pm7.integrated.r727.unit import Unit
def pad(p):return np.concatenate([p,np.zeros_like(p)],-1)
class System:
    def __init__(self,j,w,h):
        self.j=j;self.w=w;self.h=h
        self.agent=Agent(w,h,2 if j==1 else 0)
        self.named=[];self.high=[]
    def start(self,i):
        if self.j==2 and i==len(self.named):self.named.append(Unit(self.w[i],self.h[i],self.named))
        if self.j==3:self.agent=Agent(self.w,self.h,0)
    def issue(self,x,i):
        if self.j==2:return forecast(self.named[i],x)
        if self.j==4:return np.zeros((*x.shape[:-1],6))
        return self.agent.predict(x)
    def learn(self,i,x,p,y,z):
        if self.j==4:return -1
        if self.j==2:
            for a,b in zip(x,y):self.named[i].learn(a,b)
            return i
        j=self.agent.train(x,y)
        if self.j==0:
            if j==len(self.high):
                self.high.append([Unit(self.w[3+j],self.h[3+j],[]) for _ in range(2)])
            for a,b,c in zip(x,p,z):
                self.high[j][0].learn(pad(b),c)
                self.high[j][1].learn(a,c)
        return j
    def upper(self,x,p):
        r,d=self.high[self.agent.active]
        return np.stack([forecast(r,pad(p)),forecast(d,x),p],1)
