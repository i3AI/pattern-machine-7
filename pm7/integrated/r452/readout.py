import numpy as np
from ..r446.inference import revise

def readout(refs,maps,x,y):
    prior=np.zeros((9,8))
    if refs.window:
        xx,xy=map(sum,zip(*refs.window))
        prior=np.linalg.solve(xx+2*np.eye(9),xy)
    options=np.zeros((10,9,8))
    options[0,1:]=refs.previous
    options[1]=prior
    options[3:,1:]=maps
    u=np.column_stack([np.ones(len(x)),x])
    def choose(m):
        w=revise(m,np.ones(len(m))/len(m),u,y)
        center=np.einsum('i,ijk->jk',w,m)
        estimate=np.linalg.solve(u.T@u+24*np.eye(9),u.T@y+24*center)
        return estimate,center,w
    allfit,direct,p=choose(options)
    lower,_,q=choose(options[:3])
    return np.stack([allfit,direct,lower]),dict(options=options,p=p,q=q)
