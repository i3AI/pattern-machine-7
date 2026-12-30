import numpy as np
class Site:
    def __init__(self,mode,r):
        self.mode=mode;self.G=np.zeros((33,33));self.C=np.zeros((33,16));self.Y=np.zeros((16,16))
        self.B=np.zeros((33,16));self.U=np.eye(16)[:,:4];self.mu=np.zeros(16)
        if mode=='Random':self.U=np.linalg.qr(r.normal(size=(16,4)))[0]
        if mode in ('Full','Wide'):self.U=np.eye(16)
        self.pending=None
    def apply(self,X,T):
        pred=(X@self.B).clip(0,1)
        m=X[:,16:32]
        if self.mode=='Mean':m=(m+X[:,:16])*.5
        if self.mode in ('Forecast','Wide'):m=pred
        msg=(m-self.mu)@self.U@self.U.T+self.mu
        A=X[:-1];Y=T[1:]
        if self.pending is not None:
            A=np.vstack([self.pending,A]);Y=T
        self.pending=X[-1].copy()
        self.G+=A.T@A;self.C+=A.T@Y;self.Y+=Y.T@Y
        self.B=np.linalg.solve(self.G+.5*np.eye(33),self.C)
        n=self.G[-1,-1];self.mu=self.C[-1]/n
        if self.mode!='Random' and self.mode not in ('Full','Wide'):
            if self.mode=='Vary':S=self.Y-n*np.outer(self.mu,self.mu)
            else:
                H=self.G-np.outer(self.G[-1],self.G[-1])/n
                S=self.B.T@H@self.B
            self.U=np.linalg.eigh((S+S.T)*.5)[1][:,-4:]
        return pred,msg
class Unit:
    def __init__(self,mode,k):
        r=np.random.default_rng([763,k])
        self.sites=[Site(mode,r) for _ in range(3)]
        self.last=np.zeros(16)
    def block(self,x):
        s=x;out=[];states=[]
        for j,l in enumerate(self.sites):
            X=np.column_stack([np.vstack([self.last,x[:-1]]),x]) if not j else s.reshape(-1,32)
            X=np.column_stack([X,np.ones(len(X))])
            states.append(np.column_stack([l.U@l.U.T,l.mu]))
            p,s=l.apply(X,x[2**j-1::2**j])
            out.append(p)
        self.last=x[-1].copy()
        return out,states
