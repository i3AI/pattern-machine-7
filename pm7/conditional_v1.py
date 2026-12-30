"""Contextual linear forecasting with bounded statistics."""
import numpy as np

def traces(x):
    pairs=x[:-1,:,None]*x[1:,None,:]
    sums=np.concatenate([np.zeros_like(pairs[:1]),pairs.cumsum(0)])
    m=(sums[63:]-sums[:-63])/63
    i,j=np.triu_indices(x.shape[1],1)
    return (m[:,i,j]-m[:,j,i])/2,(m[:,i,j]+m[:,j,i])/2

def bind(x,c):
    return (np.column_stack([x,np.ones(len(x))])[:,:,None]*np.column_stack([c,np.ones(len(x))])[:,None,:]).reshape(len(x),-1)

class Reader:
    def __init__(self):
        self.n=0
    def predict(self,x):
        return x@self.w if self.n else np.zeros((len(x),4))
    def update(self,x,y):
        if not self.n:
            self.xx=np.zeros((x.shape[1],x.shape[1]))
            self.xy=np.zeros((x.shape[1],y.shape[1]))
        self.xx+=x.T@x
        self.xy+=x.T@y
        self.n+=len(x)
        self.w=np.linalg.solve(self.xx+.001*self.n*np.eye(x.shape[1]),self.xy)
