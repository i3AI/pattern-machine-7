"""Map a preferred product-space measurement into feasible actions."""
import numpy as np

def features(sensor,action):
    return (sensor[:,:,None]*action[:,None,:]).reshape(len(sensor),-1)

def select(sensor,action,basis):
    j=np.arange(len(action))%2
    v=basis.T.reshape(2,sensor.shape[1],action.shape[1])
    d=np.einsum('ni,nij->nj',sensor,v[j])
    norm=np.linalg.norm(d,axis=1)
    valid=norm>1e-12
    out=action.copy()
    out[valid]=d[valid]*(np.where(action[valid,0]<0,-1,1)*np.linalg.norm(action[valid],axis=1)/norm[valid])[:,None]
    return out
