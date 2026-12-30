import numpy as np
def vec(A,x):return np.einsum('bij,bj->bi',A,x)
def cap(x):return x/np.maximum(1,np.linalg.norm(x,axis=-1,keepdims=True)/2)
class Sensors:
    def __init__(self,n):
        self.p=np.tile(np.eye(8),(n,8,1,1))
        self.w=np.zeros((n,8,8));self.B=self.w.copy()
    def update(self,x,y):
        z=np.einsum('boij,bj->boi',self.p,x)
        den=.98+(z*x[:,None]).sum(-1,keepdims=True)
        g=z/den
        valid=np.isfinite(y)[:,:,None]
        self.w+=g*np.nan_to_num(y-vec(self.w,x))[:,:,None]
        self.p=np.where(valid[...,None],(self.p-z[:,:,:,None]*z[:,:,None,:]/den[...,None])/.98,self.p)
        self.B=self.w/np.maximum(1e-15,np.linalg.norm(self.w,axis=2,keepdims=True))

class System:
    def __init__(self,n):
        self.n=n;N=n*5
        self.sensors=Sensors(N);self.W=np.zeros((N,8,81));self.frozen=None
        self.G=np.tile(np.eye(81),(N,1,1));self.C=np.zeros((N,81,8))
        self.X=np.empty((N,64,81));self.Y=np.empty((N,64,8));self.lag=np.zeros((64,n,8))
        self.last=None;self.i=0
    def fit(self):
        j=self.i%64
        if j:
            x=self.X[:,:j].swapaxes(1,2)
            return np.linalg.solve(self.G+x@self.X[:,:j],self.C+x@self.Y[:,:j]).swapaxes(1,2)
        return self.W
    def tick(self,current,action,answer):
        n=self.n;i=self.i;j=i%64
        x=np.tile(np.nan_to_num(current),(5,1));a=np.tile(action,(5,1));y=np.tile(answer,(5,1))
        B=self.sensors.B
        z=vec(B.swapaxes(1,2),x)
        F=self.X[:,j]
        F[:,0]=1;F[:,1:9]=z;F[:,9:17]=a;F[:,17:]=(a[:,:,None]*z[:,None]).reshape(5*n,64)
        state=vec(self.W,F)
        forecast=vec(B,state)
        extra=state-vec(self.W[:,:,9:17],a)
        if self.frozen is not None:
            k=slice(2*n,3*n)
            extra[k]=vec(self.frozen,F[k])-vec(self.frozen[:,:,9:17],action)
        extra[:n]=0
        delay=extra[3*n:4*n].copy()
        extra[3*n:4*n]=self.lag[j];self.lag[j]=delay
        extra[4*n:]=vec(B[4*n:].swapaxes(1,2),x[4*n:] if self.last is None else .5*(x[4*n:]+self.last))
        self.last=x[4*n:].copy()
        teacher=a+cap(extra)
        self.Y[:,j]=vec(B.swapaxes(1,2),np.nan_to_num(y))*(8/6)
        self.sensors.update(teacher,y)
        self.i+=1
        if j==63:
            self.G+=self.X.swapaxes(1,2)@self.X;self.C+=self.X.swapaxes(1,2)@self.Y
            self.W=np.linalg.solve(self.G,self.C).swapaxes(1,2)
            if self.i==2048:self.frozen=self.W[2*n:3*n].copy()
        return forecast,teacher,state
