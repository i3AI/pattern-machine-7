from pm7.integrated.r730.unit import Agent,forecast
from pm7.integrated.r733.unit import Fit,bias
import numpy as np
class Reader:
    def __init__(self,j,n):
        self.j=j;self.err=np.zeros(n)
        widths=[6]*n
        if j==1:widths=[8]*n
        if j==2:widths=[6*n]
        if j==4:widths=[6]
        if j==5:widths=[12]
        if j==6:widths=[6,6]
        self.f=[Fit(z+7,6) for z in widths]
    def issue(self,raw,public,hidden,state,priv=None):
        j=self.j;z=public
        if j==1:z=hidden
        if j==2:z=[np.hstack(public)]
        if j==4:z=[public[-1]]
        if j==5:z=[raw]
        active=range(len(self.f))
        if j==6:
            c,slot=priv
            active=[c];z=[public[slot]]
        self.pick=int(np.argmin(self.err)) if j in (0,1) else 0
        self.x=[bias(np.column_stack([p,state])) for p in z]
        self.p=np.stack([self.f[q].predict(b) for q,b in zip(active,self.x)])
        self.active=active
        return self.p.mean(0) if j==3 else self.p[self.pick]
    def learn(self,a,y):
        if self.j in (0,1):self.err=.85*self.err+((self.p[:,a]-y)**2).sum(1)
        for i,b in zip(self.active,self.x):self.f[i].add(b[a:a+1],y[None])
def codes(net,x):
    return [forecast(u,x) for u in net.slots],[u.model.code(0,x)[...,:8] for u in net.slots]
