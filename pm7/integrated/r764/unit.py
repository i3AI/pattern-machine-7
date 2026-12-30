import numpy as np
from pm7.integrated.r763.unit import Unit
class Fusion:
    def __init__(self):
        self.actor=Unit('Predict',0)
        self.err=np.zeros((16,3,3));self.G=np.eye(97)*.5;self.C=np.zeros((97,16))
        self.n=0;self.total=np.zeros((5,16));self.S=np.zeros((5,16,16))
        self.last=None
    def block(self,x,ix):
        out,_=self.actor.block(x)
        times=np.arange(3,64,4)
        if self.last is None:times=times[1:]
        votes=np.stack([np.vstack([self.last[j] if self.last is not None else np.zeros(16),q])[times//(2**j)] for j,q in enumerate(out)],2)
        self.last=[q[-1] for q in out]
        return votes
    def decide(self,votes,X,Y,ix):
        H=self.err+.5*np.eye(3)
        w=np.linalg.solve(H,np.ones((16,3,1)))[...,0];w/=w.sum(1,keepdims=True)
        u=1/np.diagonal(H,axis1=1,axis2=2);u/=u.sum(1,keepdims=True)
        prior=np.stack([(votes*w).sum(2),votes[:,:,0],votes.mean(2),(votes*u).sum(2),(X@np.linalg.solve(self.G,self.C)).clip(0,1)],1)
        mean=self.total/max(1,self.n);S=self.S-self.n*mean[:,:,None]*mean[:,None,:]+.5*np.eye(16)
        corrected=[]
        for p,y,a in zip(prior,Y,ix):
            v=a[:8];h=a[8:]
            r=y[v]-p[:,v]-mean[:,v]
            z=np.linalg.solve(S[:,v][:,:,v],r[:,:,None])
            corrected.append((p[:,h]+mean[:,h]+(S[:,h][:,:,v]@z)[...,0]).clip(0,1))
        res=Y[:,None]-prior;self.S+=np.einsum('nmi,nmj->mij',res,res)
        self.total+=res.sum(0);self.n+=len(Y)
        delta=votes-Y[:,:,None];self.err+=np.einsum('nik,nil->ikl',delta,delta)
        self.G+=X.T@X;self.C+=X.T@Y
        return np.array(corrected),prior,w
