import numpy as np
from pm7.integrated.r548.state import keys,Unit

def choose(B,w,last,m,goals):
    # Generator only receives observations of the visible pixels.
    B=B[[0,1,2,4,0]]
    V=B[:,:,m]
    read=V.swapaxes(1,2)@np.linalg.inv(V@V.swapaxes(1,2)+.05*np.eye(4))
    read[4]=0
    c=last@B.swapaxes(1,2)
    u=Unit(w@B.swapaxes(1,2))
    simple=Unit(w[:,m][None])
    prev=last[m]
    for q in goals:
        options=.8*c[:,None]+keys@u.w
        pixels=.8*prev+keys@simple.w[0]
        scores=np.vstack([(options@(B@q)[...,None])[...,0],4*(pixels@q[m])])
        a=((scores-.04)**2).argmin(1)
        ticket=u.issue(keys[a[:5],None],.8*c[:,None])
        tick=simple.issue(keys[a[5]][None,None],.8*prev[None,None])
        pred=ticket[2]
        z=yield a,scores,(pred@B)[:,0],tick[2][0,0]
        c=(pred+(z[:5,None]-pred@V)@read)[:,0]
        u.observe(ticket,c[:,None])
        prev=z[5];simple.observe(tick,prev[None,None])

