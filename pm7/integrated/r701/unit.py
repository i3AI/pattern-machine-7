import numpy as np
L=[1,2,4,8,16,32]
B=8191
P=np.array([[pow(17,i,B) if i<l else 0 for i in range(32)] for l in L])
def encode(history,x):
    a=np.lib.stride_tricks.sliding_window_view(np.r_[history,x],32)[1:113,::-1]
    return (a+1)@P.T%B
def targets(x):
    z=np.eye(16)[x]
    return np.stack([z[1:113],sum(z[i:i+112] for i in range(9,17))/8],axis=1)
class Net:
    def __init__(self):
        self.hist=np.zeros(32,int)
        self.s=np.zeros((6,B,2,16))
        self.total=np.zeros((2,16))
        self.g=np.zeros((6,13,2))
        self.d=np.ones_like(self.g)
    def step(self,x):
        keys=encode(self.hist,x)
        self.hist=x[-32:].copy()
        raw=self.s[np.arange(6),keys]
        n=raw[:,:,0].sum(-1)
        q=raw/np.maximum(1,n[:,:,None,None])
        m=np.broadcast_to(self.total/self.total[0].sum() if self.total.any() else np.full((2,16),1/16),(112,2,16))
        y=targets(x)
        p=c=h=m
        weights=[]
        for j in range(6):
            u=n[:,j,None,None]
            b=np.floor(np.log2(np.maximum(1,n[:,j]))).astype(int).clip(0,12)
            a=(self.g[j,b]/self.d[j,b]).clip(0,1)[:,:,None]*(u>0)
            r=(q[:,j]-p)*(u>0)
            np.add.at(self.g[j],b,((y-p)*r).sum(2))
            np.add.at(self.d[j],b,(r*r).sum(2))
            p=p+a*r
            weights.append(a[:,:,0])
            c=c+u/(u+4)*(q[:,j]-c)
            h=np.where(u>0,q[:,j],h)
            if j==0:local=h
            np.add.at(self.s[j],keys[:,j],y)
        self.total+=y.sum(0)
        k=(n>0).sum(1)[:,None,None]
        eq=np.where(k>0,q.sum(1)/np.maximum(k,1),m)
        return np.stack([p,local,eq,c,h,m],2),np.stack(weights,2)
