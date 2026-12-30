import numpy as np
class Reader:
    def __init__(self,width,num):
        self.G=np.eye(width);self.H=np.zeros((width,num));self.Y=np.zeros(num)
    def add(self,x,y):
        self.G+=2*x.T@x;self.H+=2*x.T@y;self.Y+=2*(y*y).sum(0)
    def read(self,z):
        w=np.linalg.solve(self.G,self.H)
        return z@w,-.5*(np.linalg.slogdet(self.G)[1]+self.Y-(self.H*w).sum(0))
def normmap(G,W):
    mu=G[0,1:]/G[0,0]
    c=G[1:,1:]/G[0,0]-np.outer(mu,mu)
    return mu,W/np.sqrt(np.trace(W.T@c@W))
def maps(bank,k):
    w=bank.fit(np.eye(72))[0][:,6:]
    return [normmap(bank.G[0],v) for v in [w,np.eye(72),np.random.default_rng([747,k,2]).normal(size=(72,24))]]
def inputs(z,m):
    a,b,c=[(z-mu)@w for mu,w in m]
    return [a,b,np.hstack([a,b])/np.sqrt(2),np.hstack([c,b])/np.sqrt(2)]
def read(nets,X):
    (a,u),(b,v),(c,_),(d,_)= [n.read(x) for n,x in zip(nets,X)]
    w=np.exp(u-np.logaddexp(u,v))
    return np.stack([a*w+b*(1-w),a,b,(a+b)/2,c,d],-1),w

