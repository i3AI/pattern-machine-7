import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r829.unit import *
from itertools import permutations
def stream(k,n):
    r=np.random.default_rng([806,k,n]);p=np.array(list(permutations(range(4))))
    group=np.stack([r.permutation(np.repeat(np.arange(4),n//4)) for _ in range(2)])
    rules=p[r.random((2,n,24)).argsort(2)[:,:,:2]]
    configs=np.array([[(i>>j)&1 for j in range(4)] for i in range(16)])
    def sample(c,m):
        x=r.choice([-1.,1.],size=(m,2,n,4,4))
        if m==2:x[1]=2*np.eye(4)[r.integers(4,size=(2,n,4))]
        perm=rules[np.arange(m)[:,None],np.arange(n),c[group[:m]]]
        y=np.take_along_axis(x,perm[:,None,:,None],-1)+r.normal(0,.15,x.shape)
        return x,y
    X,Y=map(np.stack,zip(*(sample(c,2) for c in configs[configs.sum(1)==2] for _ in range(32))))
    def train(m):
        for _ in range(256*m):yield sample(configs[configs.sum(1)!=2][r.integers(10)],m)
    return X,Y,train,group,rules
def world(k,g,rules):
    r=np.random.default_rng([812,k]);n=8192
    order=r.permutation(4);changed=np.isin(np.arange(4),order[:2])
    flips=r.random((n,4))<.025;flips[:,order[3]]=False
    c=r.integers(2,size=(n,4))
    z=np.stack([c[:,g[0]],c[:,g[1]]^(flips.cumsum(0)%2)^r.integers(2,size=4)],1)
    p=rules[np.arange(2)[:,None],np.arange(4),z]
    for j in order[:2]:
        d=r.permutation(4)
        while (d==np.arange(4)).any():d=r.permutation(4)
        p[4096:,1,j]=p[4096:,1,j][:,d]
    x=r.choice([-1.,1.],size=(n,2,4,4,4))
    x[:,1]=2*np.eye(4)[r.integers(4,size=(n,4,4))]
    y=np.take_along_axis(x,p[...,None,:],-1)+r.normal(0,.15,x.shape)
    t=r.integers(4,size=n);s=(t+r.integers(1,4,size=n))%4
    q=2*np.eye(4)[r.integers(4,size=(n,4))]
    T=np.take_along_axis(q,p[np.arange(n),1,t][:,None],-1)+r.normal(0,.15,q.shape)
    return x,y,t,s,q,T,changed
def views(images):
    def parts(im):
        z=im.reshape(-1,2,7,2,7).transpose(0,1,3,2,4).reshape(-1,4,7,7)
        u=np.concatenate([z[:,:2,3:],z[:,2:,:4]],1)
        return np.concatenate([u[:,:,:,:3],np.ones(u.shape[:3]+(1,))],3),u[:,:,:,3:]
    mask=np.zeros((14,14),bool);mask[3:7,3:11]=True;mask[10:,3:11]=True
    return *parts(images*(~mask)),*parts(images.transpose(0,2,1)),mask
def digits(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    assert len(np.unique(d['indices']))==12*3072
    return np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,14,14)[k]/255
def jobs(k):
    _,_,_,g,rules=stream(k,4)
    X,Y,t,s,q,T,_=world(k,g,rules)
    yield X[:,0],Y[:,0],s,X[np.arange(len(s)),1,s],Y[np.arange(len(s)),1,s],t,q,T
    X,Y,U,V,_=views(digits(k))
    r=np.random.default_rng([813,k]);t=r.integers(4,size=len(X));s=(t+r.integers(1,4,size=len(X)))%4
    j=np.arange(len(X))
    yield X,Y,s,U[j,s],V[j,s],t,U[j,t],V[j,t]
def episodes(k):
    _,_,_,g,rules=stream(k,4)
    r=np.random.default_rng([818,k]);d=[]
    for j in range(4):
        p=r.permutation(4)
        while (p==np.arange(4)).any():p=r.permutation(4)
        d.append(p)
    lens=iter(lengths(k))
    for mask in [np.ones(4,int)]+[np.array([(j>>i)&1 for i in range(4)]) for j in range(16) if j.bit_count()==2]:
        n=next(lens) if mask.sum()==2 else 2048
        order=r.permutation(4)
        flips=r.random((n,4))<.025;flips[:,order[3]]=False
        c=r.integers(2,size=(n,4))
        z=np.stack([c[:,g[0]],c[:,g[1]]^(flips.cumsum(0)%2)^r.integers(2,size=4)],1)
        p=rules[np.arange(2)[:,None],np.arange(4),z]
        for j in np.flatnonzero(mask):p[:,1,j]=p[:,1,j][:,d[j]]
        x=r.choice([-1.,1.],size=(n,2,4,4,4))
        x[:,1]=2*np.eye(4)[r.integers(4,size=(n,4,4))]
        y=np.take_along_axis(x,p[...,None,:],-1)+r.normal(0,.15,x.shape)
        t=r.integers(4,size=n);s=(t+r.integers(1,4,size=n))%4
        q=2*np.eye(4)[r.integers(4,size=(n,4))]
        T=np.take_along_axis(q,p[np.arange(n),1,t][:,None],-1)+r.normal(0,.15,q.shape)
        yield mask,(x[:,0],y[:,0],s,x[np.arange(n),1,s],y[np.arange(n),1,s],t,q,T)
def series(k):
    A,B=jobs(k);seq=episodes(k);_,C=next(seq)
    return [np.concatenate([a[:3000],b[:2016],c[:2000],*middle,a[3000:3640],b[2016:2656]]) for a,b,c,*middle in zip(A,B,C,*[job for mask,job in seq])]
def lengths(k):return np.random.default_rng([820,k]).permutation([64,80,96,144,176,208])
def masks(k,n):
    j=np.arange(n)
    mix=(j>=7016)&(j<7784)
    return [(j>=a-512)&(j<a) for a in [3000,5016,7016]]+[mix,np.r_[np.zeros(7016,bool),np.concatenate([np.arange(l)>=l//2 for l in lengths(k)]),np.zeros(n-7784,bool)]]+[(j>=a-512)&(j<a) for a in [8424,9064]]+[(j>=a)&(j<a+128) for a in [7784,8424]]
def restore(k):
    X,Y,s,x,y,t,q,T=series(k)
    agent=Lasting();N=len(t)
    P=np.zeros((N,5,4,4));winner=np.full((N,5),-1,int);weight=np.zeros((N,5));share=weight.copy()
    checks=[]
    for i in range(1024,N):
        if i%512==0:agent.recruit(*(z[i-1024:i] for z in [X,Y,s,x,y]))
        P[i],w,L=agent.choose(X[i],Y[i],s[i],x[i],y[i],t[i],q[i])
        winner[i]=w.reshape(5,-1).argmax(1);weight[i]=w.max((1,2));share[i]=w[:,:,0].sum(1)
        pick=P[i,:,:,0].argmax(1)
        if (i+1)%512==0:agent.finish()
        if i%97==0:checks.append(np.pad(np.stack([w,L]),((0,0),(0,0),(0,16-w.shape[1]),(0,0))))
        agent.observe(pick,T[i,pick])
    assert np.array_equal(P,np.load(here.parent/f'820/out{k}.npy'))
    agent.total.fill(0);agent.track=False
    return agent
def environment(k,probe=False):
    n=608;r=np.random.default_rng([822,k]);_,_,_,g,rules=stream(k,4)
    pay=r.normal(size=(4,4));perm=r.permutation(4)
    edges=np.array([[a,b] for a in range(4) for b in range(a+1,4)])
    path=np.diff(edges).ravel()==1
    t=perm[np.vstack([edges[path][r.integers(3,size=224)],edges[~path][r.integers(3,size=384)]])]
    if probe:
        r=np.random.default_rng([823,k,4]);n=512;t=perm[edges[~path][r.integers(3,size=n)]]
    rev=r.integers(2,size=n).astype(bool);t[rev]=t[rev,::-1]
    s=np.array([r.choice(np.delete(np.arange(4),u)) for u in t])
    flips=r.random((n,4))<.025;flips[:,r.integers(4)]=False
    c=r.integers(2,size=(n,4));z=np.stack([c[:,g[0]],c[:,g[1]]^(flips.cumsum(0)%2)^r.integers(2,size=4)],1)
    p=rules[np.arange(2)[:,None],np.arange(4),z]
    X=r.choice([-1.,1.],size=(n,4,4,4))
    Y=np.take_along_axis(X,p[:,0,:,None],-1)+r.normal(0,.15,X.shape)
    x=2*np.eye(4)[r.integers(4,size=(n,4))]
    y=np.take_along_axis(x,p[np.arange(n),1,s,None],-1)+r.normal(0,.15,x.shape)
    Q=2*np.eye(4)[r.random((n,4,2)).argsort(1)]
    T=np.take_along_axis(Q,p[np.arange(n)[:,None],1,t][:,None],-1)+r.normal(0,.15,Q.shape)
    reward=product(T)@pay.flatten()
    return X,Y,s,x,y,t,Q,T,r.integers(4,size=n),reward,pay

def challenge(k):
    r=np.random.default_rng([826,k]);_,_,_,g,rules=stream(k,4)
    configs=np.array([[(i>>j)&1 for j in range(4)] for i in range(16)])
    two=configs.sum(1)==2
    c=np.concatenate([r.choice(configs[~two],2048),r.choice(configs[two],2048)])
    keep=c[:,r.permutation(4)].astype(bool)
    bits=np.stack([c,r.integers(2,size=c.shape)],1)
    flip=r.integers(2,size=c.shape)
    inv=np.stack([flip,np.where(keep,flip,r.integers(2,size=c.shape))],1)
    def mapping(h,z):return rules[h,np.arange(4),z]
    X=r.choice([-1.,1.],size=(4096,2,4,4,4))
    X[3072:]*=1.5
    Y=np.take_along_axis(X,mapping(0,bits[:,:,g[0]])[:,:,:,None],-1)+r.normal(0,.15,X.shape)
    T=np.take_along_axis(np.broadcast_to(2*np.eye(4),X.shape),mapping(1,bits[:,:,g[1]]^inv)[:,:,:,None],-1)+r.normal(0,.15,X.shape)
    return X,Y,T,keep,r.integers(4,size=len(X))
def changes(k):
    rng=np.random.default_rng([826,k])
    rng.choice(np.arange(10),2048);rng.choice(np.arange(6),2048)
    perm=rng.permutation(4)
    _,_,_,g,rules=stream(k,4)
    r=np.random.default_rng([827,k])
    configs=np.array([[(i>>j)&1 for j in range(4)] for i in range(16)])
    c=r.choice(configs[configs.sum(1)==2],6144)
    keep=c[:,perm].astype(bool)
    keep[:2048]=~keep[:2048]
    keep[2048:4096]=c[2048:4096,r.permutation(4)]
    bits=np.stack([c,r.integers(2,size=c.shape)],1)
    flip=r.integers(2,size=c.shape)
    inv=np.stack([flip,np.where(keep,flip,r.integers(2,size=c.shape))],1)
    def mapping(h,z):return rules[h,np.arange(4),z]
    X=r.choice([-1.,1.],size=(6144,2,4,4,4))
    Y=np.take_along_axis(X,mapping(0,bits[:,:,g[0]])[:,:,:,None],-1)+r.normal(0,.15,X.shape)
    T=np.take_along_axis(np.broadcast_to(2*np.eye(4),X.shape),mapping(1,bits[:,:,g[1]]^inv)[:,:,:,None],-1)+r.normal(0,.15,X.shape)
    return X,Y,T,keep,r.integers(4,size=len(X)),r.random(len(X))<.2
def clocks(k):
    r=np.random.default_rng([828,k]);_,_,_,g,rules=stream(k,4)
    configs=np.array([[(i>>j)&1 for j in range(4)] for i in range(16)])
    two=configs.sum(1)==2
    c=np.concatenate([r.choice(configs[~two],4096),r.choice(configs[two],4096)])
    delay=np.r_[r.choice([1,4,16],4096),r.permutation(np.repeat([1,4,8,16],1024))]
    long=c[:,r.permutation(4)].astype(bool)
    keep=long|(delay[:,None]==1)
    bits=np.stack([c,r.integers(2,size=c.shape)],1)
    flip=r.integers(2,size=c.shape)
    inv=np.stack([flip,np.where(keep,flip,r.integers(2,size=c.shape))],1)
    def mapping(h,z):return rules[h,np.arange(4),z]
    X=r.choice([-1.,1.],size=(8192,2,4,4,4))
    Y=np.take_along_axis(X,mapping(0,bits[:,:,g[0]])[:,:,:,None],-1)+r.normal(0,.15,X.shape)
    T=np.take_along_axis(np.broadcast_to(2*np.eye(4),X.shape),mapping(1,bits[:,:,g[1]]^inv)[:,:,:,None],-1)+r.normal(0,.15,X.shape)
    return X,Y,T,long,r.integers(4,size=len(X)),delay
def paired(k):
    rng=np.random.default_rng([828,k])
    rng.choice(10,4096);rng.choice(6,4096)
    rng.choice([1,4,16],4096);rng.permutation(np.repeat([1,4,8,16],1024))
    perm=rng.permutation(4)
    r=np.random.default_rng([829,k]);_,_,_,g,rules=stream(k,4)
    configs=np.array([[(i>>j)&1 for j in range(4)] for i in range(16)])
    c=r.choice(configs[configs.sum(1)==2],2048)
    long=c[:,perm].astype(bool)
    bits=np.stack([c,r.integers(2,size=c.shape)],1)
    flip=r.integers(2,size=c.shape)
    def mapping(h,z):return rules[h,np.arange(4),z]
    X=r.choice([-1.,1.],size=(2048,2,4,4,4))
    Y=np.take_along_axis(X,mapping(0,bits[:,:,g[0]])[:,:,:,None],-1)+r.normal(0,.15,X.shape)
    noise=r.normal(0,.15,X.shape)
    def outcomes(last):
        inv=np.stack([flip,last],1)
        return np.take_along_axis(np.broadcast_to(2*np.eye(4),X.shape),mapping(1,bits[:,:,g[1]]^inv)[:,:,:,None],-1)+noise
    return X,Y,[outcomes(np.where(long,flip,r.integers(2,size=c.shape))),outcomes(flip)],long,r.integers(4,size=len(X))

def run(k):
    model=restore(k);d=environment(k);Z=predictions(model,d)
    j=np.arange(96);p=d[8][128:224]
    train=(product(Z[j,0,p]),d[9][128+j,p,None])
    assert np.array_equal(classify(*train,product(Z[96:,0])).squeeze(-1),np.load(here.parent/f'822/out{k}.npy')[1,:,0])
    X,Y,T,keep,random=challenge(k)
    Z=[features(model,X[:,i],Y[:,i]) for i in range(2)]
    agent=Adaptive(model)
    initial=agent.run(*Z,T,random)
    frozen=np.load(here.parent/f'826/raw{k}.npz')
    for key in initial:assert np.array_equal(initial[key],frozen[key])
    F0=Z[0][0][:2048].reshape(2048,64);s0=random[:2048]
    X,Y,T,keep,random,probe=changes(k)
    Z=[features(model,X[:,i],Y[:,i]) for i in range(2)]
    D={h:np.array(z) for h,z in agent.deploy(Z,T,random,probe,F0,s0,frozen['train']).items()}
    previous=np.load(here.parent/f'827/raw{k}.npz')
    for h in D:assert np.array_equal(D[h],previous[h])
    del D,initial
    X,Y,T,long,s,delay=clocks(k)
    Z=[features(model,X[:,i],Y[:,i]) for i in range(2)]
    state,B,H,U=replay(agent,Z,T,s,delay)
    truth=T[np.arange(len(s)),1,s]
    fs=design(Z[0][0],Z[0][2],delay)
    a,b,c,d=[estimate(f,s,B,H,truth[:4096]) for f in fs]
    t=delay[4096:]
    W=np.column_stack([a,b,c,.9**t,np.ones(len(t)),np.zeros(len(t)),d])
    P=B[4096:,None]+W[:,:,None,None]*(H-B)[4096:,None]
    saved=np.load(here.parent/f'828/raw{k}.npz')
    for name,val in dict(B=B,H=H,U=U,W=W,P=P,M=Z[0][0]).items():assert np.array_equal(saved[name],val)
    default=B+(.9**delay)[:,None,None]*(H-B)
    gains=(((B-truth)**2-(default-truth)**2).mean((1,2)))[:4096]
    n=4096;f=fs[0][:n]
    train=s[:n]
    policy=np.stack([np.linalg.solve(x.T@x+.01*len(x)*np.eye(x.shape[1]),x.T@gains[train==j]) for j in range(4) for x in [f[train==j]]])
    X,Y,tests,long,random=paired(k)
    Z=[features(model,X[:,i],Y[:,i]) for i in range(2)]
    plans={}
    for age in (1,8):
        u=design(Z[0][0],Z[0][2],np.full(len(X),age))[0]
        val=estimate(np.vstack([f,np.repeat(u,4,axis=0)]),np.r_[train,np.tile(np.arange(4),len(X))],B,H,truth[:n])
        plans[age]=(val.reshape(-1,4),u@policy.T)
    cost=[];hit=[];data=[];raw={}
    for age,T in zip((8,1),tests):
        w,d=plans[age]
        D={h:np.array(z) for h,z in deploy(agent,state,Z,T,random,age,w,plans[1][0],d).items()}
        raw.update({h+str(age):z for h,z in D.items()})
        P,A=D['P'],D['A']
        err=((P-T[:,None,1])**2).mean((2,3,4))
        def ex(i):
            return dict(i=i,x=X[i],y=Y[i],m=Z[0][0][i],pred=P[i],truth=T[i,1],rank=D['R'][i],choice=A[i],observed=T[i,0,A[i]],prior=D['U'][i],age=age,w=D['W'][i])
        cost.append(err.mean(0));hit.append(long[np.arange(len(X))[:,None],A].mean(0))
        data.append([ex(0),ex(err[:,0].argmax())])
    np.savez(here/f'raw{k}.npz',**raw)
    cost=np.stack(cost)
    return dict(k=k,data=data,cost=cost,hit=hit,change=(raw['A8']!=raw['A1']).mean(0),win=cost[:,0]<cost[:,2]),cost
def stats(a):
    idx=np.random.default_rng([829,1]).integers(0,12,(50000,12))
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(np.stack([r['cost'] for r in rows])))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
