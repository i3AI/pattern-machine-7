import numpy as np
def average(a,m,default=0):
    n=m.sum(1)
    return np.where(n,(a*m).sum(1)/np.maximum(n,1),default)
def summaries(x,m,ix,f,s):
    i=ix[:,None]+np.arange(-64,0)
    y=x[i];v=m[i]
    return np.hstack([average(y,v,.5),v.mean(1),average(np.diff(y,axis=1)**2,v[:,1:]&v[:,:-1]),f[ix],s[ix//8],average((y-f[i])**2,v)])
def labels(x,m,ix,length):
    i=ix[:,None]+np.arange(length)
    y=x[i];v=m[i];n=v.sum(1)
    avg=average(y,v)
    if length==8:
        q=v[:,1:]&v[:,:-1]
        z=average(np.diff(y,axis=1)**2,q)
        return np.c_[avg,z],np.c_[n>0,q.any(1)]
    return np.c_[avg,(((y-avg[:,None])**2)*v).sum(1)/np.maximum(n-1,1)],np.c_[n>0,n>1]
def standard(x,i):return (x-x[i].mean(0))/np.maximum(1e-6,x[i].std(0))
def fit(x,y,v,pen):
    out=[]
    for b,l in zip(y.T,v.T):
        a=x[l];q=a-a.mean(0)
        w=np.linalg.solve(q.T@q+pen*len(q)*np.eye(x.shape[1]),q.T@(b[l]-b[l].mean()))
        out.append(np.r_[w,b[l].mean()-a.mean(0)@w])
    return np.stack(out,1)
def encode(a,y,v,train):
    a=standard(a,train)
    states=[];bases=[]
    for sl,n in [(slice(None),72),(slice(0,12),72),(slice(12,24),72),(slice(None),36)]:
        b=y[train,sl];m=v[train,sl]
        mu=(b*m).sum(0)/m.sum(0)
        q=(b-mu)/np.sqrt(((b-mu)**2*m).sum(0)/m.sum(0)+1e-10)
        w=fit(a[train,:n],q,m,.01)[:-1]
        p=w@np.linalg.svd(a[train,:n]@w,False)[2][:4].T
        bases.append(np.pad(p,((0,72-n),(0,0))))
    bases.append(np.linalg.svd(a[train],False)[2][:4].T)
    return np.stack(bases),a
def study(a,basis,train,test,y,m):
    codes=[a@p for p in basis]+[a,a[:,:36],np.zeros((len(a),1))]
    preds=[];weights=[]
    for c in codes:
        z=standard(c,train)
        w=fit(z[train],y[train],m[train],.1)
        preds.append(z[test]@w[:-1]+w[-1]);weights.append(np.pad(w,((0,73-len(w)),(0,0))))
    return dict(pred=np.stack(preds,1),weights=np.stack(weights))
