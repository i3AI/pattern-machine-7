import numpy as np
from pm7.integrated.r641.correct import sufficient,solve

def evaluate(u,a,label,st,x,y,q,weights,goal):
    d=1-a
    mask=u.ties[a].routing()[0];_,idx,ok=u.ties[d].routing()
    estimates=np.stack([solve(mask.astype(float)@sufficient(x,v)) for v in y])
    m=u.mem[a];F=m.predictors(u.F[a],label)
    swap=F[0].copy()
    for j,h in enumerate(m.selected):
        slots=np.flatnonzero(m.last[j]>0)
        if h>=0 and len(slots)>1:
            nextid=slots[(np.where(slots==h)[0][0]+1)%len(slots)]
            swap[:,j]=m.F[j,nextid]
    allF=np.concatenate([F,swap[None]])
    future=(estimates[None,None,:,: ,None,:]@allF[:,:,None])[:,:,:,:,0,:]
    baseline=np.tile(st[1:,0,None,:],(1,2,1))
    z=np.concatenate([future.reshape(7,2,2,128),baseline[None]])
    sent=z@u.translate[d][0].W
    direct=np.stack([estimates.reshape(2,128)@u.maps[a,d,h].W for h in [1,8]])
    sent=np.concatenate([sent,direct[None]])
    projection=np.zeros((32,4))
    np.add.at(projection,idx,q*(weights*ok)[:,None])
    pred=sent@projection.ravel()
    return pred.transpose(1,0,2),estimates,allF[0],projection

