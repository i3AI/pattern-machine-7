import numpy as np
from collections import deque
from pm7.integrated.r706.unit import Memory,design,residual
def state(mem,h):
    z,_=residual(mem.all)
    x,c=residual(mem.s)
    v=c[:,0,0].clip(0)+1
    return design(h)@z,design(h)@x[:,:,0].T,c[:,0,1:]/v[:,None],np.sqrt(v/(1+mem.s[:,0,0]))
def message(s):
    return np.c_[np.ones(8),s[2]]
def decision(s,beta,h,g):
    z,x,_,sd=s
    coef=g@beta.T
    idx=(abs(coef)*sd).argmax(1)
    base=((z-h)*g).sum(1)
    return idx,base,x,coef
def answer(d,x):
    j,b,p,a=d
    if j[0]<0:return b
    ix=np.arange(len(j)),j
    return b+(x[ix]-p[ix])*a[ix]
class Model:
    def __init__(self):
        self.smooth=Memory();self.cum=Memory();self.sep=[Memory(),Memory()]
        self.win=Memory();self.q=deque()
        self.a=np.eye(9);self.b=np.zeros((9,8))
    def issue(self,h,g,i):
        s=state(self.smooth,h)
        w=state(self.win,h);c=state(self.cum,h);r=state(self.sep[i],h)
        beta=message(s)@np.linalg.solve(self.a,self.b)
        out=[decision(t,u,h,g) for t,u in [(s,beta),(s,s[2]),(s,w[2]),(c,c[2]),(s,c[2]),(s,s[2]),(s,np.roll(beta,1,0)),(r,r[2])]]
        out[5][0][:]=-1
        return out,beta,s
    def update(self,h,j,seen,z,i):
        rows=np.arange(len(j))%len(h)
        s=state(self.smooth,h)
        f=message(s)[j]*(seen-s[1][rows,j])[:,None]
        self.a+=f.T@f
        self.b+=f.T@(z-s[0])[rows]
        delta=Memory();delta.learn(h[rows],j,seen,z[rows])
        if len(rows)!=len(h):
            a=np.column_stack([design(h),z]);delta.all=a.T@a
        self.smooth.s*=15/16;self.smooth.all*=15/16
        for m in (self.smooth,self.cum,self.win,self.sep[i]):
            m.s+=delta.s
            m.all+=delta.all
        self.q.append(delta)
        if len(self.q)>16:
            d=self.q.popleft()
            self.win.s-=d.s
            self.win.all-=d.all
