import numpy as np
from pm7.integrated.r560.project import solve
class Live:
    def __init__(self,n,direct):
        self.direct=direct
        self.A=np.zeros((n,32));self.c=np.full((n,1),1.1)
        self.G=np.zeros((2,32,32));self.H=np.zeros((2,32,8))
        self.D=np.zeros((2,n,8));self.num=np.full((2,n,1),1.1)
        self.queue={}
    def read(self,t,early,late):
        if t:
            i,s,_=self.queue[t-1]
            self.A[i]+=early*s;self.c[i]+=1
        if t>=8:
            i,s,x=self.queue.pop(t-8)
            for j,target in enumerate(late):
                if target is None:continue
                if self.direct:
                    self.D[j,i]+=s*target;self.num[j,i]+=1
                else:
                    self.G[j]+=np.outer(x,x);self.H[j]+=np.outer(x,target)
        if self.direct:return (self.D/self.num).transpose(1,0,2).reshape(-1,16)
        if t%8==0:self.W=np.hstack([solve(g,h) for g,h in zip(self.G,self.H)])
        return (self.A/self.c)@self.W
    def issue(self,t,i,s):
        self.queue[t]=(i,s,s*self.A[i]/self.c[i])
def choose(p,level,g,history,menu):
    base=.9**8*level+(.9**np.arange(7,0,-1)*np.sign(history))@p[abs(history)-1]
    a=p[menu];dot=a@(g-base)
    b=((a*a).sum(1)-2*abs(dot)).argmin()
    return (menu[b]+1)*(1 if dot[b]>=0 else -1),base

