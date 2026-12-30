import numpy as np
from pm7.integrated.r768.unit import Attention,choose

class Unit(Attention):
    def __init__(self):
        super().__init__()
        self.last=np.zeros((3,16))
        self.count=np.zeros((16,16));self.cross=np.zeros((3,16,16));self.sm=self.cross.copy()
        for l in self.actor.sites:
            l.A=np.zeros((16,33,33));l.pending=np.zeros(33)
    def forecasts(self,x,mask):
        s=x;out=[]
        for j,l in enumerate(self.actor.sites):
            z=s.reshape(-1,32) if j else np.column_stack([np.vstack([self.actor.last,x[:-1]]),x])
            X=np.column_stack([z,np.ones(len(z))])
            s=(z[:,16:]-l.mu)@l.U@l.U.T+l.mu
            p=(X@l.B).clip(0,1);d=2**j
            out.append(np.vstack([self.last[j],p])[np.arange(3,64,4)//d])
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
    def block(self,x,mask,q):
        assert not mask[7::8].any() and not x[~mask].any()
        v=self.forecasts(x,mask)
        H=self.err+.5*np.eye(3)
        w=np.linalg.solve(H,np.ones((16,3,1)))[...,0]
        prior=np.stack([(v*(w/w.sum(1,keepdims=True))).sum(2),v[:,:,0],np.zeros_like(v[:,:,0])],1)
        N=np.maximum(1,self.count)
        mu=self.sm/N
        C=self.cross/N-mu*mu.transpose(0,2,1)
        e,u=np.linalg.eigh(C)
        C=(u*np.maximum(e,.002)[:,None,:])@u.transpose(0,2,1)
        base=prior[1::2]+np.diagonal(mu,axis1=1,axis2=2)
        acts=[]
        for h in q:
            g=choose(C[0],h[:4],h[8:])
            acts.append([g,choose(C[0],h[4:8],h[8:]),h[8:12],choose(C[1],h[:4],h[8:]),choose(C[2],h[:4],h[8:]),g,g])
        m=mask[3::8].astype(float);y=x[3::8]
        self.count+=m.T@m
        r=(y[:,None]-prior[::2])*m[:,None]
        self.cross+=r.transpose(1,2,0)@r.transpose(1,0,2)
        self.sm+=r.transpose(1,2,0)@m
        err=(v[::2]-y[:,:,None])*m[:,:,None]
        self.err+=np.einsum('nik,nil->ikl',err,err)
        return np.array(acts),base,C

def read(acts,base,C,q,values):
    j=np.array([0,0,0,1,2,1,2])[None,:]
    b=base[:,j[0]]
    z=values-np.take_along_axis(b,acts,2)
    K=C[j[:,:,None,None],acts[:,:,:,None],acts[:,:,None,:]]
    targets=q[:,None,:4]
    L=C[j[:,:,None,None],targets[:,:,:,None],acts[:,:,None,:]]
    return (np.take_along_axis(b,targets,2)+(L@np.linalg.solve(K,z[...,None]))[...,0]).clip(0,1)
