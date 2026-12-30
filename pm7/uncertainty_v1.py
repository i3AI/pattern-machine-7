"""Low-rank online residual second moments and independent evaluation controls."""
import numpy as np

class Factor:
    def __init__(self,n,d=8):
        self.L=np.zeros((n,d,2))
        self.diag=np.zeros((n,d))

    def column(self,j):
        i=np.arange(len(j))
        col=(self.L@self.L[i,j,:,None])[:,:,0]
        col[i,j]=self.diag[i,j]
        return col

    def learn(self,error):
        self.diag=.98*self.diag+.02*error**2
        a=np.concatenate((np.sqrt(.98)*self.L,np.sqrt(.02)*error[:,:,None]),2)
        u,s,_=np.linalg.svd(a,full_matrices=False)
        self.L=u[:,:,:2]*s[:,None,:2]
        assert ((self.L**2).sum(-1)<=self.diag+1e-10).all()

class Correction:
    methods=['factor','full','signal','prior','wrong']
    def __init__(self,n,d=8):
        self.factor=Factor(n,d)
        self.full=np.zeros((n,d,d))
        self.signal=np.zeros_like(self.full)
    def predict(self,prior,j,reading):
        i=np.arange(len(j))
        cols=np.stack((self.factor.column(j),self.full[i,j],self.signal[i,j]),1)
        cols[i,:,j]+=.0001
        gain=cols/(cols[i,:,j,None]+.05**2)
        delta=gain*(reading-prior[i,j])[:,None,None]
        return np.concatenate((prior[:,None]+delta,prior[:,None],prior[:,None]-delta[:,:1]),axis=1).clip(-1,1)
    def learn(self,prior,actual):
        error=actual-prior
        self.factor.learn(error)
        for moment,a in [(self.full,error),(self.signal,actual)]:
            moment*=.98
            moment+=.02*a[:,:,None]*a[:,None]
