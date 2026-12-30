import numpy as np
from pm7.integrated.r591.steer import unit,emit,fit
def learn(A,Z,Q,estimated,x,y,u,noise):
    a=A[:2048,0];z=Z[:2048,0]
    def local(v):
        b=np.zeros((len(u),2,12));b[:,:,0]=1
        b[:,0,1:3]=v[:-1];b[:,0,3:5]=y[:-2];b[:,0,5:]=noise[:,0];b[:,1,1:3]=u[:,0]
        c=np.zeros((len(u),12));c[:,:2]=v[1:];c[:,2:4]=v[:-1];c[:,4:6]=y[:-2];c[:,6]=1
        return unit(np.concatenate([a,b]),np.vstack([z,c]),Q[0])
    models=[local(estimated),unit(a,z,Q[0]),local(np.vstack([estimated[0],estimated[:-1]])),local(x[:-1,0])]
    visible=unit(A[:2048,1],Z[:2048,1],Q[1])
    V=np.c_[np.ones(len(u)),estimated[:-1],x[:-2,1],y[:-2],u.reshape(-1,4)]
    T=np.c_[estimated[1:],x[1:-1,1]]
    return models,visible,fit(V[-512:],T[-512:])
