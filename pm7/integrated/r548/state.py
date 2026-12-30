import numpy as np
from pm7.integrated.r546.unit import Unit
keys=np.r_[np.eye(8),-np.eye(8)]
def subspace(X):
    return np.linalg.svd(X,full_matrices=False)[2][:4]
def discover(a,observations,shuffle):
    maps=np.zeros((2,16,784));counts=np.zeros((2,16))
    raw=np.zeros((16,784));prev=np.zeros(784)
    lower=Unit(np.zeros((1,8,784)))
    for t,(act,y) in enumerate(zip(a,observations)):
        z=y-.8*prev;raw[t%16]=z
        ticket=lower.issue(keys[act][None,None],.8*prev[None,None])
        lower.observe(ticket,y[None,None])
        for i,u in enumerate((act,shuffle[t])):
            j=8*(t//192)+u%8
            counts[i,j]+=1
            maps[i,j]+=((1 if u<8 else -1)*z-maps[i,j])/counts[i,j]
        prev=y
    return lower.w[0],np.stack([subspace(maps[0]),subspace(raw),subspace(maps[1])])
def track(B,initial,last,mask,a,visible):
    V=B[:,:,mask]
    L=V.swapaxes(1,2)
    read=L@np.linalg.inv(V@L+.05*np.eye(4))
    unit=Unit(initial@B.swapaxes(1,2))
    direct=Unit(initial[None])
    state=last@B.swapaxes(1,2)
    full=last.copy()
    for act,y in zip(a,visible):
        x=keys[act][None,None]
        ticket=unit.issue(np.broadcast_to(x,(len(B),1,8)),.8*state[:,None])
        pred=ticket[2]
        prior=(pred@B)[:,0]
        post=pred+(y-pred@V)@read
        state=post[:,0]
        unit.observe(ticket,post)
        tick=direct.issue(x,.8*full[None,None])
        full=tick[2][0,0].copy();full[mask]=y
        direct.observe(tick,full[None,None])
        yield np.vstack([(post@B)[:,0],prior,full,full*0]),pred[:,0],state

