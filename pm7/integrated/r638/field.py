import numpy as np

def fit(w,X,y,Q):
    n,d=Q.shape
    products=(X[:,:,None]*X[:,None,:]).reshape(len(y),-1)
    G=(w@products).reshape(-1,d,d)
    G+=.002*np.maximum(1e-10,w.sum(1))[:,None,None]*np.eye(d)
    h=w@(X*y[:,None])
    beta=np.linalg.solve(G,h[:,:,None])[:,:,0]
    return (beta.reshape(-1,n,d)*Q).sum(2)

class Field:
    def __init__(self,n):
        self.S=np.zeros((n,n));self.R=self.S.copy();self.t=0;self.total=0.
    def issue(self,x,I,y,H):
        X=x[I];Q=x[H];ij=np.ix_(H,I)
        s=self.S[ij]
        masks=np.vstack([s>.5,getattr(self,'frozen',self.S)[ij]>.5,self.R[ij]>.5,
                         np.ones_like(s),s.clip(min=0)])
        pred=fit(masks,X,y,Q)
        return np.vstack([pred,np.zeros(len(H)),4*Q@(X.T@y)/len(I)])
    def update(self,x,y):
        self.total=self.total*(191/192)+1;self.t+=1
        g=x*y[:,None]
        self.S+=(g@g.T-self.S)/self.total
        self.R+=(np.outer(y,y)-self.R)/self.total
        if self.t==768:self.frozen=self.S.copy()
