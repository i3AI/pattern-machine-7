import numpy as np
from pm7.integrated.r487.sensing import Core

def sign(a):return np.where(np.isfinite(a),np.where(a>=0,1.,-1.),np.nan)
def div(a,b):return a/np.maximum(b,1)

class Table:
    def __init__(self,n,fixed=False):
        self.centers=np.zeros((n,32,16));self.visits=np.zeros((n,32))
        self.count=np.zeros((n,32,8));self.total=np.zeros_like(self.count)
        self.all=np.zeros((n,8));self.seen=np.zeros_like(self.all)
        self.old=np.zeros_like(self.all);self.winner=None
        self.rows=np.arange(n);self.t=0;self.fixed=fixed
    def advance(self,x,y):
        r=self.rows;w=self.winner
        values=np.nan_to_num(y);known=np.isfinite(y)
        self.all+=values;self.seen+=known
        if w is not None:
            self.total[r,w]+=values;self.count[r,w]+=known
        key=np.concatenate([x,.5*self.old],1)
        if self.t<32:
            w=np.full(len(r),self.t)
        else:
            d=self.centers-key[:,None];w=np.einsum('bki,bki->bk',d,d).argmin(1)
        self.visits[r,w]+=1
        if self.t<32 or not self.fixed:
            self.centers[r,w]+=(key-self.centers[r,w])/self.visits[r,w,None]
        self.winner=w;self.t+=1
        self.old=(self.total[r,w]+4*div(self.all,self.seen))/(4+self.count[r,w])
        return self.old

class Stack:
    def __init__(self,n):
        self.core=Core(n);self.fast=Table(n)
        self.upper=[Table(n),Table(n),Table(n,True)]
        self.total=np.zeros((n,2,8));self.count=np.zeros_like(self.total)
        self.previous=np.zeros((n,8));self.pool=np.zeros_like(self.previous)
        self.recent=np.zeros_like(self.previous)
    def group(self,v,label):
        # Prior slow predictions are captured before any of this block is read.
        slow=np.stack([a.old for a in self.upper]+[self.pool,self.recent,div(self.total[:,label],self.count[:,label])],1)
        pre=[];post=[];fast=[];emitted=[]
        y=sign(v)
        for j in range(4):
            fast.append(np.stack([self.fast.old,self.previous,div(self.fast.all,self.fast.seen)],1))
            h,p,z=self.core.step(v[:,j])
            pre.append(p);post.append(z)
            self.previous=sign(z)
            emitted.append(self.fast.advance(np.clip(z,-1,1),y[:,j]))
        z=np.stack(post,1);f=np.stack(emitted,1)
        self.pool=f.mean(1);self.recent=sign(z).mean(1)
        self.total[:,label]+=np.nan_to_num(y).sum(1);self.count[:,label]+=np.isfinite(y).sum(1)
        for a,x in zip(self.upper,[self.pool,np.clip(z,-1,1).mean(1),self.pool]):
            a.advance(x,y.mean(1))
        return slow,np.stack(fast,1),np.stack(pre,1),z,f
