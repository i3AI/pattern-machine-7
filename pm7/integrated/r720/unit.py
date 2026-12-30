from pm7.integrated.r719.unit import Unit,E,apply
import numpy as np
def posterior(p,h,y):
    joint=p[:,0,:,None]*p[:,1,None,:]*h[:,:,y].transpose(2,0,1)
    den=joint.sum((1,2),keepdims=True)
    joint=np.divide(joint,den,out=p[:,0,:,None]*p[:,1,None,:],where=den>0)
    return np.stack([joint.sum(2),joint.sum(1)],1)
def grid(u):return u.grid(0,u.links())
def update(u,h,j,data):
    if j==5:return
    a,d,x,y,z=data
    if j in (0,2,3,4):
        p=.5*grid(u)[x[:,:,0],x[:,:,1]]+.5/36
        q=p if j==2 else posterior(p,h,np.roll(y,1) if j==3 else y)
    u.c*=.8
    if j!=4:np.add.at(u.c,(*a.T,d),1)
    if j==6:np.add.at(u.c,(x[:,:,0],x[:,:,1],z),1)
    elif j!=1:np.add.at(u.c,(x[:,:,0],x[:,:,1]),q)
def predict(units,x,z,h):
    q=[grid(u)[x[:,::2],x[:,1::2]] for u in units]+[E[z]]
    return np.stack([apply(p,h) for p in q],1),np.stack(q,1)

