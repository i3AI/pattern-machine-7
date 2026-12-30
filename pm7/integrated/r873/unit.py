import numpy as np

def past(a,n):
    g=np.vstack([np.zeros((1,a.shape[1])),a.cumsum(0)])[:-1]
    i=np.arange(len(a))
    return (g-g[np.maximum(0,i-n)])/np.maximum(1,np.minimum(i,n))[:,None]
def features(x,u,y):
    d=u-x
    q=[np.ones_like(x),abs(d),np.sqrt((d*d).mean(1,keepdims=True)),abs(x-.5)]
    e=np.stack([((x-y)**2).mean(1),((u-y)**2).mean(1),(d**2).mean(1)],1)
    for n in [1,32]:
        a,b,c=past(e,n).T
        w=np.clip((a+c-b)/(2*c+1e-9),0,1)
        q.extend([t[:,None] for t in [a,b,c,w]])
    return np.stack(np.broadcast_arrays(*q),2),a[:,None]/(a+b+1e-9)[:,None],w[:,None]
def private(x,y):
    q=[np.ones_like(x),x-.5,abs(x-.5),(x-.5)**2]
    r=y-x
    for n in [1,32]:
        a=past(np.stack([r.mean(1),(r**2).mean(1),x.mean(1),x.std(1)],1),n)
        q.extend([t[:,None] for t in a.T])
    return np.stack(np.broadcast_arrays(*q),2)
def fit(q,r):
    a=q.reshape(-1,12)
    return np.linalg.solve(a.T@a+len(a)*.0001*np.eye(12),a.T@r.ravel())
def predict(x,u,m,y,train,test):
    q,inv,cov=features(x,u,y);f=features(x,m,y)[0];g=private(x,y)
    d=u-x;b=m-x;r=y-x
    w=fit(q[train]*d[train,:,None],r[train])
    v=fit(f[train]*b[train,:,None],r[train])
    l=fit(g[train],r[train])
    s=np.clip((d[train]*r[train]).sum()/max((d[train]**2).sum(),1e-9),0,1)
    h=np.clip(q[test]@w,0,1)
    z=x[test];a=d[test]
    pred=np.stack([z+h*a,z+np.clip(f[test]@v,0,1)*b[test],z+g[test]@l,z,u[test],z+s*a,z+inv[test]*a,z+cov[test]*a],1)
    return dict(pred=np.clip(pred,0,1),h=h,w=w,v=v,l=l,s=s)

