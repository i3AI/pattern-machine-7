import numpy as np
from pm7.integrated.r747.unit import maps
def init(bank,k):
    (mu,O),(_,R),_=maps(bank,k)
    G=bank.G[0];C=G[1:,1:]/G[0,0]-np.outer(mu,mu)
    return mu,O@O.T,R@R.T,C
def posterior(K,x,y):
    v=K@x.T;cov=x@v+.5*np.eye(len(x))
    u=np.linalg.solve(cov,y)
    return v@u,-np.log(np.diagonal(np.linalg.cholesky(cov))).sum()-.5*y@u
def mixture(models):
    w=np.array([s for b,s in models]);w=np.exp(w-w.max());w/=w.sum()
    return w@np.stack([b for b,s in models]),np.pad(w,(0,3-len(w)))
class Memory:
    def __init__(self,bank,k):
        self.mu,self.old,self.base,self.C=init(bank,k)
        self.g=np.zeros((6,72,72));self.recent=[]
    def predict(self,x,y,family):
        basic=posterior(self.base,x,y);old=posterior(self.old,x,y)
        outputs=[];weights=[]
        for i in [0,None,-1,1,2,3+family]:
            models=[basic,old]
            if i==-1:models=models[:1]
            elif i is not None:
                G=self.g[i];power=(G*self.C).sum()
                if power>1e-12:models.append(posterior(G/power,x,y))
            b,w=mixture(models);outputs.append(b);weights.append(w)
        return np.stack(outputs),np.stack(weights)
    def store(self,b,family):
        for i,j in [(0,0),(1,2),(2,4),(3+family,2)]:self.g[i]+=np.outer(b[j],b[j])
        self.recent.append(b[4].copy())
        if len(self.recent)>12:
            v=self.recent.pop(0)
            self.g[2]-=np.outer(v,v)

