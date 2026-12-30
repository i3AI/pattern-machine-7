import numpy as np
def fit(x,y):
    return np.linalg.solve(x.T@x+.25*np.eye(x.shape[1]),x.T@y)
def choose(H,u,y):
    err=u@H@u.T-y@y.T
    i,j=np.triu_indices(len(y),1)
    return np.mean(err[:,i,j]**2,axis=1)
def steps(x,y):
    H=np.zeros((6,8,8));C=H.copy();W=H.copy();count=np.zeros(6,int)
    pool=np.zeros((8,8))
    for t in range(32,len(x),8):
        u=x[t-8:t];v=y[t-8:t]
        a=fit(x[t-32:t],y[t-32:t]);b=fit(u,v)
        h=a@a.T;cov=v.T@v/8
        n=max(1,np.count_nonzero(count))
        err=choose(H[:n],u,v)
        sel=err.argmin()
        view=np.linalg.norm(C[:n]-cov,axis=(1,2)).argmin()
        pred=np.stack([H[sel],h,b@b.T,pool,H[view],W[sel]@W[sel].T])
        yield t,pred,H[:n].copy(),dict(w=a,short=b,raw=W[sel].copy(),err=err,selected=int(sel),view=int(view),counts=count.copy())
        if t%32==0:
            pool=pool+(h-pool)/(t//32)
            d=np.linalg.norm(H[:n]-h,axis=(1,2));j=d.argmin()
            if d[j]>.4*np.linalg.norm(h) and count[-1]==0:j=np.count_nonzero(count)
            count[j]+=1
            for arr,val in [(H,h),(W,a),(C,y[t-32:t].T@y[t-32:t]/32)]:
                arr[j]+=(val-arr[j])/count[j]
