import numpy as np

def inspect(maps,x,observe,method):
    pred=x@maps
    if method=='Lower':pred=pred[:3]
    p=np.ones(len(pred))/len(pred)
    chosen=[]
    for _ in range(2):
        mean=np.einsum('i,ijk->jk',p,pred)
        scores=np.einsum('i,ijk->j',p,(pred-mean)**2)
        if method=='Energy':
            v=x[:,1:]
            if chosen:
                a=v[chosen[0]]
                v=v-np.outer(v@a,a)/(a@a+1e-12)
            scores=(v*v).sum(1)
        scores[chosen]=-np.inf
        j=int(np.argmax(scores))
        chosen.append(j);y=observe(j)
        err=((pred[:,j]-y)**2).sum(1)
        if len(chosen)==1:
            p=np.exp((err.min()-err)/.6);p/=p.sum()
    return chosen

def predictions(maps,x,y,q,idx):
    u=x[idx];v=y[idx]
    err=((u[:,None]@maps-v[:,None])**2).sum((2,3))
    p=np.exp((err.min(1,keepdims=True)-err)/.6)
    p/=p.sum(1,keepdims=True)
    center=np.einsum('bi,ijk->bjk',p,maps)
    t=u.transpose(0,2,1)
    fit=np.linalg.solve(t@u+24*np.eye(9),t@v+24*center)
    return q@fit
