import numpy as np

def fresh(r,n,blocked):
    out=[]
    for i in range(n):
        ban={i,*blocked[i]}
        row=[]
        while len(row)<4:
            j=int(r.integers(n))
            if j not in ban:row.append(j);ban.add(j)
        out.append(row)
    return np.array(out)
def fit(a,v,y):
    # (..., duration, features)
    q=a.swapaxes(-2,-1)*v[...,None,:]
    n=np.maximum(v.sum(-1,keepdims=True),1)
    u=q.sum(-1)/n;b=(v*y).sum(-1,keepdims=True)/n
    c=(q@a)/n[...,None]-u[...,None]*u[...,None,:]
    rhs=(q@y[...,None])[...,0]/n-u*b
    w=np.linalg.solve(c+.01*np.eye(a.shape[-1]),rhs[...,None])[...,0]
    return w,b-(w*u).sum(-1,keepdims=True)
def predict(a,wb):
    w,b=wb
    return np.clip((a@w[...,None])[...,0]+b,-.5,.5)
def score(z,v,h,idx,gain):
    y=z[:,None,:];mask=v[:,None,:]
    if gain:
        n=z.shape[1]//2
        a=np.stack([np.broadcast_to(h[:,None],idx.shape+(z.shape[1],)),h[idx],z[idx]],-1)
        err=0
        for size in [2,3]:
            p=predict(a[:,:,n:,:size],fit(a[:,:,:n,:size],mask[:,:,:n],y[:,:,:n]))
            err=err+(((p-y[:,:,n:])**2)*mask[:,:,n:]).sum(-1)
        return -err
    joint=mask*v[idx]
    count=np.maximum(joint.sum(-1,keepdims=True),1)
    def center(x):return joint*(x-(joint*x).sum(-1,keepdims=True)/count)
    a,b=center(y),center(z[idx])
    return abs((a*b).sum(-1))/np.sqrt((a*a).sum(-1)*(b*b).sum(-1)+1e-12)
def choose(z,v,h,idx,gain):
    return np.take_along_axis(idx,score(z,v,h,idx,gain).argsort(1)[:,-4:],1)
def features(z,h,idx):
    return np.concatenate([h[:,None],h[idx],z[idx]],1).transpose(0,2,1)
def runnet(x,m,seed):
    n=x.shape[1];r=np.random.default_rng(seed)
    z=np.where(m,x-.5,0).T.copy();v=m.T.astype(float)
    h=np.zeros_like(z);avg=np.zeros(n)
    for t in range(len(x)-1):
        avg+=.1*(z[:,t]-v[:,t]*avg)
        h[:,t+1]=np.where(m[t],z[:,t],avg)
    ring=(np.arange(n)[:,None]+[-2,-1,1,2])%n
    dense=np.stack([np.delete(np.arange(n),i) for i in range(n)])
    empty=ring[:,:0]
    gain=corr=frozen=ring
    pred=np.zeros((len(x),7,2,n),np.float32);links=[]
    for t in range(0,len(x),256):
        if t:
            sl=slice(max(0,t-512),t);test=slice(t,t+256)
            a,b,c=z[:,sl],v[:,sl],h[:,sl]
            gain=choose(a,b,c,np.c_[gain,fresh(r,n,gain)],True)
            corr=choose(a,b,c,np.c_[corr,fresh(r,n,corr)],False)
            if t<=4096:frozen=gain
            random=fresh(r,n,empty)
            for j,idx in enumerate([gain,corr,random,ring,empty,dense,frozen]):
                train=features(a,c,idx)
                q=features(z[:,test],h[:,test],idx)
                for l,size in enumerate([1+idx.shape[1],train.shape[2]]):
                    pred[test,j,l]=predict(q[:,:,:size],fit(train[:,:,:size],b,a)).T
        else:random=ring
        links.append(np.stack([gain,corr,random,ring,frozen]))
    return dict(pred=pred+.5,links=np.stack(links))

