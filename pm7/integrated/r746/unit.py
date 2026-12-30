import numpy as np
def orth(x):return np.linalg.qr(x)[0]
class Bank:
    def __init__(self):
        self.G=np.zeros((30,73,73));self.H=np.zeros((30,73))
    def learn(self,x,a,f,y):
        h=np.column_stack([np.ones(len(x)),x])
        self.G[:6]+=h.T@h;self.H[:6]+=f.T@h
        for j in np.unique(a):
            p=a==j;self.G[j+6]+=h[p].T@h[p];self.H[j+6]+=y[p]@h[p]
    def fit(self,E):
        g=self.G;h=self.H;n=np.maximum(g[:,0,0],1)
        mu=(g[:,0,1:]@E)/n[:,None];mean=h[:,0]/n
        A=(E.T@g[:,1:,1:]@E)-n[:,None,None]*mu[:,:,None]*mu[:,None,:]
        b=h[:,1:]@E-h[:,0,None]*mu
        w=np.linalg.solve(A+np.eye(E.shape[1]),b[:,:,None])[:,:,0].T
        return w,mean-(mu*w.T).sum(1)
def update(E,reader,x,a,f,y,method,perm):
    w,b=reader;p=x@E@w+b
    d=(f-p[:,:6])@w[:,:6].T/6
    j=6+a
    slow=(y-p[np.arange(len(x)),j])[:,None]*w.T[j]
    if method==0:d+=slow
    if method==2:d+=slow[perm]
    return orth(E+.2*(x-x.mean(0)).T@d/len(x))
def readouts(bank,states):
    full=bank.fit(np.eye(72))[0]
    maps=states+[np.tile(np.eye(18)/4,(4,1)),np.eye(72)[:,-18:],np.eye(72),np.linalg.svd(full,full_matrices=False)[0][:,:6]]
    return [(e,*bank.fit(e)) for e in maps]

