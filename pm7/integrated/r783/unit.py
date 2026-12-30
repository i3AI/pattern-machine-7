import numpy as np
from pm7.integrated.r768.unit import Attention,choose

class Unit(Attention):
    def __init__(self):
        super().__init__()
        self.last=np.zeros((3,16))
        self.count=np.zeros((3,16,16));self.cross=np.zeros((3,16,16));self.sm=self.cross.copy()
        for l in self.actor.sites:
            l.A=np.zeros((16,33,33));l.pending=np.zeros(33)
    def forecasts(self,x,mask):
        s=x;out=[]
        for j,l in enumerate(self.actor.sites):
            z=s.reshape(-1,32) if j else np.column_stack([np.vstack([self.actor.last,x[:-1]]),x])
            X=np.column_stack([z,np.ones(len(z))])
            s=(z[:,16:]-l.mu)@l.U@l.U.T+l.mu
            p=(X@l.B).clip(0,1);d=2**j
            out.append(np.vstack([self.last[j],p])[np.arange(64)//d])
            self.last[j]=p[-1]
            a=np.vstack([l.pending,X[:-1]]);l.pending=X[-1]
            l.A+=a.T@(mask[d-1::d].T[:,:,None]*a)
            l.C+=a.T@x[d-1::d]
            l.B=np.linalg.solve(l.A+.5*np.eye(33),l.C.T[:,:,None])[:,:,0].T
            l.mu=l.C[-1]/np.maximum(1,l.A[:,-1,-1])
            l.G+=a.T@a
            H=l.G-np.outer(l.G[-1],l.G[-1])/max(1,l.G[-1,-1])
            S=l.B.T@H@l.B
            l.U=np.linalg.eigh((S+S.T)*.5)[1][:,-4:]
        self.actor.last=x[-1]
        return np.stack(out,2)

    def act(self,q,mode):
        N=np.maximum(1,self.count)
        mu=self.sm/N
        C=self.cross/N-mu*mu.transpose(0,2,1)
        e,u=np.linalg.eigh(C)
        C=(u*np.maximum(e,.002)[:,None,:])@u.transpose(0,2,1)
        self.phase=np.tile([0,1,0,2],16)
        self.C=C[self.phase]
        self.mean=np.diagonal(mu,axis1=1,axis2=2)[self.phase]
        if mode=='Random':return q[:,8:12]
        V=self.C.copy();rows=np.arange(64)
        target=q[:,4:8] if mode=='Decoy' else q[:,:4]
        opt=q[:,8:];ok=np.ones((64,8),bool);a=[]
        for _ in range(4):
            score=(V[rows[:,None,None],target[:,:,None],opt[:,None,:]]**2).sum(1)/np.where(ok,V[rows[:,None],opt,opt],1.)
            j=np.where(ok,score,-1).argmax(1);ok[rows,j]=False
            i=opt[rows,j];a.append(i)
            col=V[rows,i]
            V-=col[:,:,None]*col[:,None,:]/V[rows,i,i][:,None,None]
        return np.stack(a,1)
    def infer(self,q,a,values):
        ix=np.arange(64);x=np.zeros((64,16));mask=np.zeros_like(x,bool)
        x[ix[:,None],a]=values;mask[ix[:,None],a]=True
        v=self.forecasts(x,mask);prior=np.zeros_like(x)
        for j in range(3):
            d=j+1;ok=self.phase==j
            H=self.err[:,:d,:d]+.5*np.eye(d)
            w=np.linalg.solve(H,np.ones((16,d,1)))[...,0]
            prior[ok]=(v[ok,:,:d]*(w/w.sum(1,keepdims=True))).sum(2)
            m=mask[ok].astype(float);r=(x[ok]-prior[ok])*m
            self.count[j]+=m.T@m;self.cross[j]+=r.T@r;self.sm[j]+=r.T@m
        delta=(v[3::4]-x[3::4,:,None])*mask[3::4,:,None]
        self.err+=np.einsum('nik,nil->ikl',delta,delta)
        b=prior+self.mean
        K=self.C[ix[:,None,None],a[:,:,None],a[:,None,:]]
        L=self.C[ix[:,None,None],q[:,:4,None],a[:,None,:]]
        z=values-b[ix[:,None],a]
        return (b[ix[:,None],q[:,:4]]+(L@np.linalg.solve(K,z[...,None]))[...,0]).clip(0,1)
