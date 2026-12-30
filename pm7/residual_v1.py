"""Discover slowly changing directions in single-trial response updates."""
import numpy as np

def directions(x,r,rng):
    g=updates(x,r)
    mu=g.mean(0)
    g-=mu
    def lead(a):
        return np.linalg.eigh((a+a.T)/2)[1][:,-1]
    u=np.stack([lead(g[:-1].T@g[1:]),lead(g.T@g),lag_shuffled(g,rng,lead)],1)
    return mu,u,(g@u).std(0)

def lag_shuffled(g,rng,lead):
    b=rng.permutation(g)
    return lead(b[:-1].T@b[1:])

def updates(x,r):
    return (x[:,:,None]*r[:,None,:]).reshape(len(x),-1)

def message(x,r,params):
    mu,u,sd=params
    return (updates(x,r)-mu)@u/sd
