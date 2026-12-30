import numpy as np

def predict(H,Y,slots):
    N,T,D=H.shape
    X=np.zeros((N,512,D));Z=np.zeros((N,512,32))
    P=np.tile(np.eye(D+1),(N,1,1));W=np.zeros((N,D+1,32))
    out=np.zeros((N,T,3,32))
    rows=np.arange(N)
    A=np.concatenate([H,np.ones((N,T,1))],-1)
    for i in range(4,T):
        t=i-4;j=slots[:,t];k=rows[j<512];m=min(t+1,512)
        X[k,j[k]]=H[k,t];Z[k,j[k]]=Y[k,t]
        a=A[:,t];z=np.einsum('bij,bj->bi',P,a)
        g=z/(1+(z*a).sum(1,keepdims=True))
        W+=g[:,:,None]*(Y[:,t]-np.einsum('bi,bij->bj',a,W))[:,None]
        P-=g[:,:,None]*z[:,None]
        d=X[:,:m]-H[:,i,None]
        dist=np.einsum('bki,bki->bk',d,d)
        n=min(m,12)
        # Stable slot order on ties.
        ind=dist.argsort(1,kind='stable')[:,:n]
        v=dist[rows[:,None],ind];w=np.exp((v[:,:1]-v)/2)
        out[:,i,0]=np.einsum('bi,bij->bj',w/w.sum(1,keepdims=True),Z[rows[:,None],ind])
        out[:,i,1]=Z[:,:m].mean(1)
        out[:,i,2]=np.einsum('bi,bij->bj',A[:,i],W)
    return out

def features(h,p,train,seed):
    def pc(x):
        v=x-x[train].mean(0)
        return v@np.linalg.eigh(v[train].T@v[train])[1][:,-4:]
    r=np.linalg.qr(np.random.default_rng([seed,484,1]).normal(size=(16,4)))[0]
    return [pc(p),pc(h),h@r,pc(p[:,:16]),h,p,h[:,:0]]

def read(x,y,tr):
    a=np.c_[x,np.ones(len(x))]
    return a@np.linalg.solve(a[tr].T@a[tr]+np.eye(a.shape[1]),a[tr].T@y[tr])
