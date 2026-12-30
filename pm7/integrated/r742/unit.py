import numpy as np
from pm7.integrated.r741.unit import observe,windows
def moments(*data):
    a=np.column_stack((np.ones(len(data[0])),*data))
    return a.T@a
def centered(m):
    avg=m[0,1:]/m[0,0]
    return avg,m[1:,1:]-np.outer(m[1:,0],avg)
def encoder(m):
    _,s=centered(m)
    w=np.linalg.solve(s[:32,:32]+np.eye(32),s[:32,32:])
    return w@np.linalg.eigh(w.T@s[:32,:32]@w)[1][:,-8:]
def convert(m,t):
    a=np.zeros((len(m),97));a[0,0]=1
    a[1:-64,1:33]=np.kron(np.eye(4),t);a[-64:,-64:]=np.eye(64)
    return a.T@m@a
def transfer(m,x,old,new):
    return convert(m,np.linalg.lstsq(x@old,x@new,rcond=1e-10)[0])
def reader(m,e):
    a,s=centered(m)
    u=s[:32,:32];v=s[:32,32:]
    w=np.linalg.solve(u+np.eye(32),v[:,:32]@e)
    gram=w.T@u@w;cross=w.T@v
    b=np.linalg.solve(gram+np.eye(8),cross)
    r=s[32:,32:]-b.T@cross-cross.T@b+b.T@gram@b
    return a[:32],a[32:],w,b,r
def issue(m,e,x,mask):
    h,y,w,b,r=reader(m,e)
    c=(windows(x@e,np.arange(251))-h)@w
    prior=y+c@b
    g=x[4:-1]
    return np.hstack([observe(prior,r,g,mask),observe(prior,r,g,np.ones_like(mask))[:,32:40]]),c
def chunk(x):
    return moments(windows(x,np.arange(251)),x[4:-1],x[5:])
class Bank:
    def __init__(self):
        self.low=np.zeros((65,65));self.raw=np.zeros((193,193))
        self.old=None;self.pool=np.tile(np.eye(8)/4,(4,1))
        self.m=np.zeros((7,97,97))
    def learn(self,x):
        self.low+=moments(x[:-1],x[1:])
        e=encoder(self.low)
        if self.old is None:self.fixed=e
        else:self.m[0]=transfer(self.m[0],x,self.old,e)
        self.old=e
        self.enc=[e,e,e,e,self.pool,self.fixed,np.zeros_like(e)]
        raw=chunk(x);self.raw+=raw
        new=convert(raw,e)
        self.m[:2]+=new;self.m[2]=new;self.m[3]=convert(self.raw,e)
        for i in range(4,7):self.m[i]+=convert(raw,self.enc[i])
    def predict(self,x,mask):
        p,c=zip(*(issue(m,e,x,mask) for m,e in zip(self.m,self.enc)))
        return np.stack(p,1),np.stack(c,1)

