import numpy as np

def graph(r,old,n,start):
    peers=[]
    for j in range(n):
        cap=12 if j<12 and start<=3584 else n
        chosen=[j] if old is None or j>=len(old) else old[j].tolist()
        while len(chosen)<9:
            a=int(r.integers(cap))
            if a not in chosen:chosen.append(a)
        peers.append(chosen)
    return np.array(peers)

def local(frames,index,taps):
    return np.concatenate([frames[t[:,None,None],index] for t in taps],axis=2)

def train(x,y,start,stop,h,n,pool,lags=2,kind='learn'):
    width=pool.shape[1] if kind=='all' else 4
    if stop==0:return pool[:,:width],np.zeros((n,width*lags)),np.full(n,.5)
    t=np.arange(max(start,lags-1),stop-h)
    a=x[t,:n]
    b=y[t+h,:n]
    if kind=='learn':
        u=a-a.mean(0);v=b-b.mean(0)
        res=v-u*((u*v).sum(0)/np.maximum((u*u).sum(0),1e-12))
        z=u[:,pool[:,1:]]
        score=np.abs(np.einsum('tjk,tj->jk',z,res))/np.sqrt(np.maximum(np.square(z).sum(0),1e-12))
        top=np.argsort(-score,axis=1,kind='stable')[:,:3]+1
        edges=np.column_stack([np.arange(n),np.take_along_axis(pool,top,axis=1)])
    else:edges=pool[:,:width]
    X=local(x,edges,[t-i for i in range(lags)])
    mu=X.mean(0)
    Z=(X-mu).transpose(1,0,2).copy()
    gram=Z.transpose(0,2,1)@Z+.01*len(t)*np.eye(width*lags)
    weight=np.linalg.solve(gram,Z.transpose(0,2,1)@b.T[:,:,None])[:,:,0]
    return edges,weight,b.mean(0)-(mu*weight).sum(1)

def issue(x,stop,fit,lags):
    edges,w,b=fit
    t=np.arange(stop,stop+128)
    z=local(x,edges,[np.maximum(t-i,0) for i in range(lags)])
    return np.clip(b+np.einsum('tji,ji->tj',z,w),0,1)

def fixed(n,perm):
    i=perm[:n]
    j=i[:,None]//12*12+(i[:,None]+[0,-1,1,2])%12
    return np.argsort(i)[j]

def run_stream(y,perm,r):
    N=len(y)
    short=np.zeros((3,N,24));long=np.zeros((6,N,24))
    mean=np.zeros_like(y)
    last=[None]*4
    log=[];candidates=[]
    for end in range(0,N,128):
        n=12 if end<3072 else 24
        # Keep pre-expansion data only for old receivers.
        def solve(x,h,p,lags=2,kind='learn'):
            lo=max(0,end-512-h)
            def part(j,start):
                return train(x,y,start,end,h,j,p[:j],lags,kind)
            if n==12 or lo>=3072:return part(n,lo)
            old=part(12,lo)
            if end==3072:
                new=(p[:,:(9 if kind=='all' else 4)],np.zeros((n,lags*(9 if kind=='all' else 4))),np.full(n,.5))
            else:new=part(n,3072+lags-1)
            return tuple(np.concatenate([a,b[12:]]) for a,b in zip(old,new))
        pools=[graph(r,old,n,end) for old in last]
        native=fixed(n,perm);shuffle=fixed(n,np.arange(n))
        lower=[solve(y,1,pools[0])]+[solve(y,1,p,kind='fixed') for p in [native,shuffle]]
        sl=slice(end,end+128)
        for j,f in enumerate(lower):short[j,sl,:n]=issue(y,end,f,2)
        mean[sl,:n]=y[sl,lower[0][0]].mean(2)
        upper=[solve(short[0],4,pools[1]),solve(short[1],4,native,kind='fixed'),
               solve(short[2],4,shuffle,kind='fixed'),solve(mean,4,pools[2]),
               solve(y,4,pools[3],3),solve(y,4,pools[3],3,'all')]
        for j,f in enumerate(upper):long[j,sl,:n]=issue([*short,mean,y,y][j],end,f,2 if j<4 else 3)
        last=[lower[0][0],upper[0][0],upper[3][0],upper[4][0]]
        log.append(np.stack([np.pad(f[0],((0,24-n),(0,9-f[0].shape[1])),constant_values=-1) for f in lower+upper]))
        candidates.append(np.stack([np.pad(p,((0,24-n),(0,0)),constant_values=-1) for p in pools]))
    return dict(short=short,long=long,mean=mean,edges=log,pools=candidates)
