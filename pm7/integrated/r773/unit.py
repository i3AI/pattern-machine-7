import numpy as np
def group(x):
    n,h,w,c=x.shape
    return x.reshape(n,h//2,2,w//2,2,c).transpose(0,1,3,2,4,5).reshape(n,h//2,w//2,4*c)
def pca(X,d):
    return np.linalg.eigh(X.T@X)[1][:,-d:]
def neighbors(x):
    y=np.pad(x,((0,0),(1,1),(1,1),(0,0)))
    return np.concatenate([y[:,:-2,1:-1],y[:,2:,1:-1],y[:,1:-1,:-2],y[:,1:-1,2:]],3)
def fit(x,d,name,r):
    A=x.reshape(-1,x.shape[-1]);mu=A.mean(0);A=A-mu
    if name=='Variance':U=pca(A,d)
    elif name=='Random':U=np.linalg.qr(r.normal(size=(len(mu),d)))[0]
    else:
        Y=neighbors((x-mu)).reshape(len(A),-1);Y-=Y.mean(0)
        G=A.T@A;B=np.linalg.solve(G+.5*np.eye(len(mu)),A.T@Y)
        V=np.linalg.eigh(B.T@G@B)[1][:,-d:]
        U=np.linalg.qr(B@V)[0]
    return mu,U
class Unit:
    def __init__(self,k,name):
        self.name=name;self.k=k
    def train(self,x):
        if self.name=='Raw':return
        if self.name=='Global':
            self.layers=[]
            for z,d in [(x,32),(x[:,:8],16)]:
                X=z.reshape(len(z),-1);m=X.mean(0)
                self.layers.append((m,pca(X-m,d)))
            return
        self.layers=[];a=x[...,None];r=np.random.default_rng([773,self.k,2])
        for d in (3,6,8):
            a=group(a)
            m,U=fit(a,d,self.name,r);self.layers.append((m,U));a=(a-m)@U
    def encode(self,x):
        if self.name=='Raw':return x.reshape(len(x),-1)
        if self.name=='Global':
            m,U=self.layers[int(x.shape[1]==8)]
            return (x.reshape(len(x),-1)-m)@U
        a=x[...,None]
        for m,U in self.layers:a=(group(a)-m)@U
        return a.reshape(len(x),-1)
def read(X,Y,n):
    m=X[:n].mean(0);u=Y[:n].mean(0)
    A=X[:n]-m
    W=np.linalg.solve(A.T@A+.5*np.eye(X.shape[1]),A.T@(Y[:n]-u))
    return (X[256:]-m)@W+u
