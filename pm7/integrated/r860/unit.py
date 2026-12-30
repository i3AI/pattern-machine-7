import numpy as np
from pm7.integrated.r851.unit import predict,update
def neighbors(x):
    dist=((x[:,None]-x[None])**2).mean(2)
    np.fill_diagonal(dist,np.inf)
    return np.eye(len(x))[dist.argmin(1)]
def population(old,x,m,source):
    n=x.shape[1]
    def clone(name):return np.tile(old[name][1],(5,n,1,1)) if old[name][1].ndim==2 else np.tile(old[name][1],(5,n,1))
    W,U,t,h,last,s,up=map(clone,['fast','upper','tail','buf','last','prior','up'])
    summaries=[];rows=[];eye=np.eye(n);ones=np.ones((5,n,1))
    for i,(z,v) in enumerate(zip(x,m)):
        w=W.copy();u=U.copy()
        q=np.concatenate([h[:,:,-2:].reshape(5,n,24),ones,s,up],2)
        s=predict(U,q);frames=[]
        for j in range(8):
            f=np.concatenate([t[:,:,-2:].reshape(5,n,24),ones,last,s],2)
            if not j:q0=f
            last=predict(W,f);frames.append(last+.5)
            update(W,f,np.where(v[:,j],z[:,j]-.5-last,0))
            t[:,:,:-1]=t[:,:,1:];t[:,:,-1]=np.where(v[:,j],z[:,j]-.5,0)
        P=np.stack(frames,2)
        up=P.mean(2)-.5
        count=v.sum(1);mean=np.where(v,z-.5,0).sum(1)/np.maximum(1,count)
        update(U,q,(mean-s)*(count>0))
        h[:,:,:-1]=h[:,:,1:];h[:,:,-1]=mean
        summaries.append(np.stack([up[0],np.where(v,z-.5,0).mean(1)]))
        if len(summaries)>4:summaries.pop(0)
        a,b=np.mean(summaries,0)
        g=(source[i,:,None]==source[i,None,:])*1.-eye
        g[g.sum(1)==0]=eye[g.sum(1)==0]
        partners=np.stack([neighbors(a),neighbors(b),(1-eye)/(n-1),eye,g/g.sum(1,keepdims=True)])
        transport=.5*(partners+eye)
        W=w+np.einsum('bij,bjkl->bikl',transport,W-w)
        U=u+np.einsum('bij,bjkl->bikl',transport,U-u)
        rows.append((P,s+.5,partners,q0,q))
    return dict(zip('P S links q u'.split(),map(np.stack,zip(*rows))),fast=W,upper=U,tail=t,buf=h,last=last,prior=s,up=up)

