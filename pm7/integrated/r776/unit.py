import numpy as np
from pm7.integrated.r775.unit import norm
class Sender:
    def __init__(self,start):
        self.w=start;self.a=np.zeros_like(start)
    def learn(self,x,reply):
        self.a=.9*self.a+np.einsum('...ti,...t->...i',x,reply)
        self.w=norm(self.a)
class Readout:
    def __init__(self,shape,n):
        self.power=np.zeros(shape);self.cross=np.zeros((*shape,n))
    def weights(self):
        return self.cross/(self.power[...,None]+.5)
    def learn(self,z,y):
        self.power=.9*self.power+(z*z).sum(-1)
        self.cross=.9*self.cross+z@y
        return norm(self.cross)@y.T
class Tree:
    def __init__(self,n,k):
        r=np.random.default_rng([776,k,n,1])
        self.leaf=Sender(np.repeat(norm(r.normal(size=(1,n,n))),5,0))
        self.relay=Sender(np.repeat(norm(r.normal(size=(1,n))),4,0))
        self.head=Readout((4,),n);self.short=Readout((n,),n)
        self.G=np.zeros((n*n,n*n));self.F=np.zeros((n*n,n))
    def step(self,x,y):
        L=self.leaf.w.copy();R=self.relay.w.copy()
        z=np.einsum('nti,mni->mnt',x,L)
        a=np.einsum('mnt,mn->mt',z[:4],R)
        H=self.head.weights();J=self.short.weights()
        X=x.transpose(1,0,2).reshape(len(y),-1)
        B=np.linalg.solve(self.G+.5*np.eye(len(self.G)),self.F)
        pred=np.concatenate([a[:,:,None]*H[:,None],(z[4].T@J)[None],(X@B)[None]])
        reply=self.head.learn(a,y)
        direct=self.short.learn(z[4],y)
        self.relay.learn(z[:4].transpose(0,2,1),reply)
        down=reply[:,None]*np.sign(self.relay.a)[:,:,None]
        down[[1,3]]=0
        feedback=np.concatenate([down,direct[None]])
        self.leaf.learn(x,feedback)
        self.leaf.w[[1,3]]=L[[1,3]]
        self.relay.w[[2,3]]=R[[2,3]]
        self.G=.9*self.G+X.T@X;self.F=.9*self.F+X.T@y
        return pred,L,R,H,J,B,z,a,reply,feedback
