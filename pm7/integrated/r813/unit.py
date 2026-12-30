from pm7.integrated.r812.unit import *

class Joint(Live):
    def __init__(self):
        self.h=np.zeros((3,16));self.codes=None;self.buffer=[]
    def refit(self,i):
        z,s,m=map(np.stack,zip(*self.buffer))
        current=learn(z,s,None if self.codes is None else self.codes[0][1])
        self.codes=[current]*3
        skip=128 if i<=2048 else 0
        A,D=links(m[skip:],s[skip:])
        B,_=links(send(z,s,current),s)
        self.D=np.stack([D,D*False,D*False])
        self.A=np.stack([A,B*0,B]);self.h*=self.D
        self.a,self.d,self.std=map(np.stack,zip(*self.codes))
    def step(self,z,s,x,y,t,q):
        if self.codes is None:return np.zeros((3,4,4))
        return super().step(z,s,x,y,t,q)
    def read(self,j,x):
        a=x@self.a[:,4+j].reshape(3,4,4)
        d=x@self.d[:,4+j].reshape(3,4,4)*self.std[:,4+j,None,None]
        return a,d,self.v[:,j],self.U[:,:,j]

class Ridge:
    def __init__(self,n):
        self.C=np.zeros((4,n,n));self.D=np.zeros((4,n,4))
        self.W=self.D.copy();self.count=np.zeros(4)
    def add(self,t,X,Y):
        self.C[t]+=X.T@X;self.D[t]+=X.T@Y;self.count[t]+=len(X)
    def fit(self):
        self.W=np.linalg.solve(self.C+.01*np.maximum(1,self.count)[:,None,None]*np.eye(self.C.shape[1]),self.D)
def features(x,y,q,obs=None):
    z=np.r_[x.ravel(),y.ravel()] if obs is None else np.r_[x.ravel(),y.ravel(),obs.ravel()]
    return np.column_stack([np.tile(z,(4,1)),q])
