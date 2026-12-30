from pm7.integrated.r832.unit import *
def share(messages,raw,seen,perm):
    near=fixed(12,perm)[:,1:]
    last=np.zeros((12,16))
    scores=[];edges=[]
    for i,mask in enumerate(seen):
        allmean=messages[i,mask].mean(0)
        peer=np.zeros_like(last);simple=np.zeros_like(last);local=np.zeros_like(last)
        coef=np.zeros((12,12))
        for j in np.flatnonzero(~mask):
            friends=near[j][mask[near[j]]]
            local[j]=messages[i,friends].mean(0) if len(friends) else allmean
            ids=np.flatnonzero(seen[max(0,i-48):i,j])+max(0,i-48)
            if not len(ids):continue
            keep=np.arange(12)!=j
            x=messages[ids][:,keep].transpose(0,2,1).reshape(-1,11)
            y=messages[ids,j]
            w=np.linalg.solve(x.T@x+.0001*len(x)*np.eye(11),x.T@y.ravel())
            coef[j,keep]=w
            peer[j]=w@messages[i,keep]
            a=raw[ids][:,keep].reshape(len(ids),33)
            W=np.linalg.solve(a.T@a+.01*len(a)*np.eye(33),a.T@y)
            simple[j]=raw[i,keep].ravel()@W
        a=np.stack([peer,last,np.tile(allmean,(12,1)),local,np.roll(peer,1,axis=0),simple])
        a[:,mask]=messages[i,mask]
        last[mask]=messages[i,mask]
        scores.append(a);edges.append(coef)
    return np.stack(scores),np.stack(edges)
