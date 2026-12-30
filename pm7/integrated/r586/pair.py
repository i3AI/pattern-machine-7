import numpy as np
from pm7.integrated.r576.context import Ridge
def features(z):
    return np.concatenate([z.reshape(-1,8),(z[:,0,:,None]*z[:,1,None,:]).reshape(-1,16)],1)
class Pair:
    def __init__(self,n,kind,fixed):
        self.kind=kind;self.n=n;self.fixed=fixed
        self.acc=np.zeros((2*n,4));self.count=np.zeros(2*n);self.last=self.acc.copy()
        self.upper=Ridge(1,[24,8,24,24,n*2][kind],4)
    def local(self,ij,y):
        self.acc[ij]+=y;self.count[ij]+=1;self.last[ij]=y
    def delayed(self,z,y):
        self.upper.update(z[None],y[None])
    def predict(self,ij):
        k=self.kind
        if k==4:
            x=np.zeros((len(ij),2*self.n));x[np.arange(len(ij))[:,None],ij]=1
            z=np.zeros((len(ij),2,4))
        else:
            z=self.fixed[ij] if k==2 else self.last[ij] if k==3 else self.acc[ij]/(self.count[ij,None]+1.1)
            x=features(z)[:,:self.upper.W.shape[1]]
        return x@self.upper.W[0],x,z
