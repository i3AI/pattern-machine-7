import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r812.unit import *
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
def run(k):
    X,Y,train,g,rules=stream(k,4)
    u=Unit(4,np.random.default_rng([806,k,4,1]))
    old=np.load(here.parent/f'806/out{k}_4.npy')
    idx=0
    for m in (1,2):
        for x,y in train(m):u.observe(x,y)
        for s,t in ([(0,0)] if m==1 else [(0,0),(0,1),(1,0)]):
            assert np.array_equal(u.predict(s,t,X[:,s,0],Y[:,s,0],X[:,t,1]),old[idx]);idx+=1
    b=Bridge(u,np.random.default_rng([807,k,1]))
    x,y,t,s,q,T,changed=world(k,g,rules)
    model=Live(b);out=[];maps=[];dirs=[];means=[]
    for i in range(len(t)):
        if i and i%128==0:
            model.refit(i);maps.append(model.D.copy());dirs.append(model.d.copy());means.append(model.A.copy())
        a=x[i,1,s[i]];c=y[i,1,s[i]]
        z=halves(np.vstack([x[i,0],a[None]]),np.vstack([y[i,0],c[None]]))
        O=model.step(z,s[i],a,c,t[i],q[i])
        pick=O[:,:,0].argmax(1);model.add(z,s[i],t[i],q[i,pick,None],T[i,pick,None])
        out.append(O)
    P=np.stack(out)
    reg=T[:,:,0].max(1)[:,None]-np.take_along_axis(T[:,:,0],P[:,:,:,0].argmax(2),1)
    err=((P-T[:,None])**2).mean((2,3))
    data=[];cost=[]
    def ex(i):
        return dict(i=i,t=t[i],source=[s[i]]*6,x=x[i,0],y=y[i,0],a=x[i,1],b=y[i,1],q=q[i],truth=T[i],pred=P[i],links=np.array(maps[i//128-1]).astype(int))
    j=np.arange(len(t))
    for start,end in [(2048,4096),(4096,5120),(6144,8192)]:
        for flag in [True,False]:
            mask=(j>=start)&(j<end)&(changed[t]==flag)
            z=np.flatnonzero(mask)
            for V in [reg,err]:
                data.append([ex(z[0]),ex(z[V[mask][:,0].argmax()])]);cost.append(V[mask].mean(0))
    for name,arr in [('out',P),('maps',maps),('dirs',dirs),('means',means)]:np.save(here/f'{name}{k}.npy',arr)
    cost=np.stack(cost)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,3]),cost
def stats(a):
    idx=np.random.default_rng([812,1]).integers(0,12,(50000,12))
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(np.stack([r['cost'] for r in rows])))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
