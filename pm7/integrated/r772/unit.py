import numpy as np
class Layer:
    def __init__(self,d,mode):
        self.mode=mode;self.last=None
        self.B=np.zeros((d,16))
        if mode=='Flat':self.P=2*np.eye(d)
        else:self.G=np.zeros((d,d));self.C=np.zeros_like(self.B)
        self.U=np.eye(16)[:,:4];self.mu=np.zeros(16)
    def block(self,x,y):
        X=np.column_stack([x,np.ones(len(x))]);p=(X@self.B).clip(0,1)
        if self.mode=='Flat':z=None
        elif self.mode=='Last':z=x[:,16:]
        else:
            a=p if self.mode=='Future' else (x[:,:16]+x[:,16:])*.5
            z=a if self.mode=='Mean' else (a-self.mu)@self.U@self.U.T+self.mu
        A=X[:-1];T=y[1:]
        if self.last is not None:A=np.vstack([self.last,A]);T=y
        self.last=X[-1].copy()
        if self.mode=='Flat':
            v=self.P@A.T;gain=np.linalg.solve(np.eye(len(A))+A@v,v.T).T
            self.B+=gain@(T-A@self.B)
            self.P-=gain@v.T;self.P=(self.P+self.P.T)*.5
        else:
            self.G+=A.T@A;self.C+=A.T@T
            self.B=np.linalg.solve(self.G+.5*np.eye(33),self.C)
            if self.mode in ('Evidence','Future'):
                n=self.G[-1,-1];self.mu=self.C[-1]/n
                S=self.B.T@(self.G-np.outer(self.G[-1],self.G[-1])/n)@self.B
                self.U=np.linalg.eigh((S+S.T)*.5)[1][:,-4:]
        return p,z
class Unit:
    def __init__(self,mode):
        self.mode=mode
        self.layers=[Layer(16*d+1 if mode=='Flat' else 33,mode) for d in (2,4,8,16,32)]
    def block(self,x):
        a=x;pred=[];messages=[]
        for j,l in enumerate(self.layers):
            d=2**(j+1)
            X=x.reshape(-1,d*16) if self.mode=='Flat' else a.reshape(-1,32)
            p,a=l.block(X,x.reshape(-1,d,16).mean(1))
            pred.append(p);messages.append(a)
        return pred,messages
