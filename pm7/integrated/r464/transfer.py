import numpy as np

def fit(x,y,penalty,prior):
    return np.linalg.solve(x.swapaxes(-2,-1)@x+penalty*np.eye(8),x.swapaxes(-2,-1)@y+penalty*prior)

def select(x,y,proposals):
    err=((x[:,None]@proposals-y[:,None])**2).sum((2,3))
    i=err.argmin(1)
    return proposals[np.arange(len(x)),i],i,err

def candidates(h,bank):
    return h[:,None]@np.stack([np.zeros((8,8)),*bank])

def propose(x,y,u,v,bank,snap,life):
    h=fit(x,y,.032,0)
    raw=x.swapaxes(-1,-2)@y/32
    options=candidates(h,bank)
    a,i,err=select(u,v,options)
    s,_,_=select(u,v,candidates(h,snap))
    r,_,_=select(u,v,candidates(raw,bank))
    z=np.roll(candidates(np.roll(h,3,axis=2),bank),-3,axis=3)
    b,_,_=select(u,v,z)
    return [a,h*0,h,h@life,s,r,b],i,err,options
