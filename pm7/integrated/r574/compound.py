import numpy as np
from pm7.integrated.r560.project import solve
def menus(n):
    a,b=np.triu_indices(n,1)
    c,d=np.indices((n,n)).reshape(2,-1)
    pairs=np.vstack([np.c_[a,b],np.c_[a+n,b+n],np.c_[c,d+n]])
    groups=np.split(np.arange(4*len(pairs)),[4*len(a),8*len(a)])
    signs=np.tile([[1,1],[1,-1],[-1,1],[-1,-1]],(len(pairs),1))
    return np.repeat(pairs,4,axis=0),signs,groups
def combo(M,p,s):
    return (M[p[...,0]]*s[...,0,None]+M[p[...,1]]*s[...,1,None])/np.sqrt(2)
def index(a):return a//4*2+np.minimum(a%4,3-a%4)
class Unit:
    def __init__(self,n,h,p,s):
        self.p=p;self.s=s;self.h=h;self.n=n
        self.shift=np.arange(2*n).reshape(2,n)
        self.shift=np.roll(self.shift,-1,1).ravel()
        self.B=np.zeros((2*n,32));self.P=np.eye(2*n)/1.1
        width=2*n if h==1 else 32
        self.G=np.zeros((2,width,width));self.H=np.zeros((2,width,8))
        if h==2:
            self.sum=np.zeros((len(p)//2,2,8));self.count=np.full((len(p)//2,2,1),1.1)
    def read(self,t,prev,early,old,late):
        if t and self.h in (0,3):
            x=combo(self.P,self.p[prev],self.s[prev])
            gain=x/(1+combo(x[:,None],self.p[prev],self.s[prev])[0])
            self.B+=np.outer(gain,early-combo(self.B,self.p[prev],self.s[prev]))
            self.P-=np.outer(gain,x)
        if t>=8:
            for l,v in enumerate(late):
                if v is None:continue
                if self.h==2:
                    b=index(old)
                    self.sum[b,l]+=self.s[old,0]*v;self.count[b,l]+=1
                else:
                    if self.h==1:
                        z=np.zeros(2*self.n);z[self.p[old]]=self.s[old]/np.sqrt(2)
                    else:z=combo(self.B,self.p[old],self.s[old])
                    self.G[l]+=np.outer(z,z);self.H[l]+=np.outer(z,v)
        if self.h!=2:
            if t%8==0:self.W=np.hstack([solve(g,h) for g,h in zip(self.G,self.H)])
            self.out=self.W if self.h==1 else self.B@self.W
            if self.h==3:self.out[:,8:]=self.out[self.shift,8:]
    def predict(self,a):
        if self.h==2:
            b=index(a)
            return (self.sum[b]/self.count[b]).reshape(-1,16)*self.s[a,:1]
        return combo(self.out,self.p[a],self.s[a])

