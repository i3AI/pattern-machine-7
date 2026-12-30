import numpy as np
from itertools import product
patches=np.array(list(product(range(-1,2),repeat=2)))
moves=np.delete(patches,4,axis=0)
def indexes(ds):
    x,y=np.indices((14,14)).reshape(2,-1)
    return np.array([14*((x-i)%14)+(y-j)%14 for i,j in ds])
single=indexes(patches)
double=indexes((patches[:,None]+patches).reshape(-1,2))
def policies(u,rule):
    # Read-only evaluation of all commands. Lag is excluded.
    base=(np.arange(12)<u.low.size)/max(1,u.low.size)
    recent=u.window()
    rows=np.stack([u.high.W[u.high.last],u.pool,recent,np.stack([u.retrieval(c) for c in range(8)]),u.rule[rule]])
    den=rows.sum(-1,keepdims=True)
    return .85*np.where(den>0,rows/np.maximum(den,1e-200),base)+.15*base
def decide(a,target,P,stale,W,A,order,random):
    filters=np.concatenate([P,stale[None]])@W[:,:,0]@A.T
    F=np.concatenate([filters,np.delete(np.eye(9),4,axis=0)[order][None]])
    first=F@a.ravel()[single]
    # Each row of the 81×196 array is a composition of two local coordinates.
    second=(F[:,:,None,:,None]*F[:,None,:,None,:]).reshape(7,64,81)@a.ravel()[double]
    loss=np.square(second-target.ravel()).mean(2)
    decisions=loss.argmin(1)
    i=np.square(first[0]-target.ravel()).mean(1).argmin()
    greedy=8*i+loss[0,8*i:8*i+8].argmin()
    methods=np.array([0,0,1,2,3,5,0,4,6])
    choices=np.r_[decisions[0],greedy,decisions[1:4],decisions[5],random,decisions[4],decisions[6]]
    errors=np.square(first-first[-1]).mean((1,2))
    shifts=moves[order[choices//8]]+moves[order[choices%8]]
    return choices,shifts,second[methods,choices],second[-1,choices],errors[methods],first[methods,choices//8]
