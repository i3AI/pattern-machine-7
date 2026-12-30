import numpy as np

class Links:
    def __init__(self):
        self.S=np.zeros((2,12,25,50))
        self.error=np.ones((2,12,2));self.cov=np.zeros((12,9,9))
        self.W=np.zeros((2,12,25,25));self.W[:,:,0,0]=1
    def add(self,outer,middle):
        a=np.broadcast_to(outer,middle.shape)
        x=np.stack([a,middle]);y=x[::-1]
        raw=np.concatenate([a[:,:,:5],middle[:,:,1:5]],2)
        old=self.S[:,:,0,26:30]/self.S[:,:,0,0,None].clip(1)
        p=x@self.W[:,:,:,1:5]
        self.error[:,:,:,]+=np.stack([((p-y[:,:,:,1:5])**2).sum((2,3)),
                            ((old[:,:,None]-y[:,:,:,1:5])**2).sum((2,3))],-1)
        self.S+=x.swapaxes(-1,-2)@np.concatenate([x,y],3)
        self.cov+=raw.transpose(0,2,1)@raw
        self.W=np.linalg.solve(self.S[:,:,:,:25]+np.eye(25),self.S[:,:,:,25:])
        self.W[:,:,:,0]=0;self.W[:,:,0,0]=1
    def reliability(self,d):
        e=self.error[d]
        return 1-e[:,0]/e[:,1]
    def corr(self):
        v=self.cov;g=v[:,1:,1:]-v[:,1:,:1]*v[:,:1,1:]/v[:,:1,:1].clip(1)
        a=g.diagonal(axis1=1,axis2=2).clip(1e-12)
        return (g[:,:4,4:]**2/(a[:,:4,None]*a[:,None,4:])).sum((1,2))
    def mean(self):
        return self.S[1,0,0,26:30]/self.S[1,0,0,0]

