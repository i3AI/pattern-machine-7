import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r811.unit import *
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
    r=np.random.default_rng([811,k]);n=8192
    size=r.permutation(4);kind=np.zeros((4,4),int)
    for j,l in enumerate(size):
        p=r.permutation(4);kind[j,p[:l]]=1;kind[j,p[l]]=2
    configs=(np.arange(64)[:,None]>>np.arange(6))&1
    even=configs[configs.sum(1)%2==0];odd=1*(configs[configs.sum(1)%2==1])
    blocks=np.concatenate([r.permutation(np.tile(a,(l,1))) for a,l in [(even,4),(even,2),(odd,2)]])
    flips=np.zeros((n,4,4),int)
    flips[:,kind==1]=blocks.repeat(32,0)
    flips[:,kind==2]=r.integers(2,size=(n,4))
    c=r.integers(2,size=(n,4,4))
    z=np.stack([c[:,:,g[0]],c[:,:,g[1]]^flips^r.integers(2,size=(4,4))],2)
    x=r.choice([-1.,1.],size=(n,4,2,4,4,4))
    x[:,:,1]=2*np.eye(4)[r.integers(4,size=(n,4,4,4))]
    p=rules[np.arange(2)[:,None],np.arange(4),z]
    y=np.take_along_axis(x,p[...,None,:],-1)+r.normal(0,.15,x.shape)
    t=r.integers(4,size=(n,4));s=(t+r.integers(1,4,size=t.shape))%4
    q=2*np.eye(4)[r.integers(4,size=(n,4,4))]
    T=np.take_along_axis(q,p[np.arange(n)[:,None],np.arange(4),1,t][...,None,:],-1)+r.normal(0,.15,q.shape)
    return x,y,t,s,q,T,kind,blocks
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
    x,y,t,s,q,T,kind,blocks=world(k,g,rules)
    ix=np.arange(8192)[:,None];j=np.arange(4)
    v=b.message(0,x[:,:,0],y[:,:,0])
    w=b.message(1,x[:,:,1],y[:,:,1])[ix,j,s]
    A,D,score=fit(v[:6144],w[:6144],s[:6144]);pop=Population(b,A,D)
    out=[]
    for l in range(6144,8192):
        P=pop.choose(v[l],s[l],x[l,j,1,s[l]],y[l,j,1,s[l]],t[l],q[l])
        pick=P[:,:,:,0].argmax(2)
        pop.observe(t[l],q[l],T[l,j[:,None],pick],pick);out.append(P)
    P=np.stack(out)
    reg=T[6144:,:,:,0].max(2)[:,:,None]-np.take_along_axis(T[6144:,:,:,0],P[:,:,:,:,0].argmax(3),2)
    err=((P-T[6144:,:,None])**2).mean((3,4))
    label=kind[j,t[6144:]];data=[];cost=[]
    def ex(index):
        a,h=divmod(index,4);l=a+6144
        return dict(i=l,bank=h,t=t[l,h],source=[s[l,h]]*6,x=x[l,h,0],y=y[l,h,0],a=x[l,h,1],b=y[l,h,1],q=q[l,h],truth=T[l,h],pred=P[a,h],kind=label[a,h])
    for mask in [label==1,label==0,label==2,label>=0]:
        z=np.flatnonzero(mask)
        for V in [reg,err]:
            data.append([ex(z[0]),ex(z[V[mask][:,0].argmax()])]);cost.append(V[mask].mean(0))
    for name,arr in [('out',P),('maps',D),('mean',A),('score',score)]:np.save(here/f'{name}{k}.npy',arr)
    cost=np.stack(cost)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1],sizes=(kind==1).sum(1),counts=(np.linalg.norm(D,axis=(3,4))>.5).sum(2)),cost
def stats(a):
    idx=np.random.default_rng([811,1]).integers(0,12,(50000,12))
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
