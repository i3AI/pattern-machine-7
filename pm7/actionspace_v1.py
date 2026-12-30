"""Infer message combinations that follow a random action."""
import numpy as np

def space(z,actions):
    m=z[1:].T@(actions[:-1,None]*z[1:])/len(z[1:])
    np.fill_diagonal(m,0)
    w,v=np.linalg.eigh(m)
    return v[:,np.argsort(-abs(w))[:4]]

def project(z,basis):
    a=z@basis
    m=a[:,:,None]*a[:,None,:]-np.einsum('ni,ij,ik->njk',z*z,basis,basis)
    i,j=np.triu_indices(4)
    return m[:,i,j]*np.where(i==j,1,np.sqrt(2))
