import numpy as np

class Codebook:
    def __init__(self):
        self.means=np.zeros((4,16));self.n=np.zeros(4,int)
    def update(self,x):
        size=np.count_nonzero(self.n)
        d=np.linalg.norm(self.means[:size]-x,axis=1)
        j=size if size<4 and (not size or d.min()>.25) else d.argmin()
        self.n[j]+=1;self.means[j]+=(x-self.means[j])/self.n[j]
    def assign(self,x):
        return np.linalg.norm(x[:,None]-self.means[self.n>0],axis=2).argmin(1)

def describe(s,p,I):
    t=I[:,None]+np.arange(-15,1)
    x=s[t];delta=np.abs(x-s[t-1])
    err=np.column_stack([np.log1p((x-p[t-h,j])**2).mean(1) for j,h in enumerate([2,6])])
    return [err,np.column_stack([x.mean(1),x.std(1)]),np.column_stack([delta.mean(1),(delta**2).mean(1)])]

def answers(x,i):
    t=i[:,None]+np.arange(1,17)
    return np.stack([x[t].mean(1),np.abs(x[t]-x[t-1]).mean(1)],1)
