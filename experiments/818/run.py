import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r818.unit import *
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
    for mask in [np.ones(4,int)]+[np.array([(j>>i)&1 for i in range(4)]) for j in range(16) if j.bit_count()==2]:
        n=128 if mask.sum()==2 else 2048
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
def prepare(k):
    prior=Store('common');new=Store('common')
    domains=list(jobs(k));train=np.load(here.parent/f'816/trainout{k}.npy')
    n=0
    for job,L in zip(domains,[3072,2048]):
        for i in range(0,L,128):
            O=train_block(prior,[v[i:i+128] for v in job],n)
            assert np.array_equal(O,train[n][:,[0,4,5]])
            n+=1
    seq=episodes(k);_,job=next(seq)
    for i in range(0,2048,128):train_block(new,[v[i:i+128] for v in job],40+i//128)
    held=np.load(here.parent/f'816/probeout{k}.npy')
    cache={}
    for j,start in enumerate([3072,2048]):
        for i in range(start,start+512):
            X,Y,s,x,y,t,q,_=[v[i] for v in domains[j]]
            blocks=prior.fetch(cue(X),None);key=tuple(d['index'] for d in blocks)
            if key not in cache:cache[key]=Actor(blocks)
            u=cache[key];h=u.h.copy();O=u.step(X,Y,s,x,y,t,q)[0]
            assert np.array_equal(O[u.choice],held[j+2,i-start,0])
            u.h=h
    A=prior.fetch(np.array([0,1]),None);B=new.blocks
    assert len(A)==len(B)==16
    return seq,[Actor(A),Actor(B),Actor(A[-8:]+B[-8:])],np.stack([means(A),means(B)])
def run(k):
    seq,models,mu=prepare(k)
    preds=[];routes=[];losses=[];cases=[];layouts=[]
    for mask,job in seq:
        agent=Local(models,mu)
        for X,Y,s,x,y,t,q,T in zip(*job):
            P,R,E=agent.choose(X,Y,s,x,y,t,q,mask[t])
            pick=P[:,:,0].argmax(1);agent.observe(t,q[pick],T[pick])
            preds.append(P);routes.append(R);losses.append(E);layouts.append(mask);cases.append((X,Y,s,x,y,t,q,T))
    P=np.stack(preds);R=np.stack(routes);T=np.stack([z[-1] for z in cases])
    reg=T[:,:,0].max(1)[:,None]-T[np.arange(len(T))[:,None],P[:,:,:,0].argmax(2),0]
    err=((P-T[:,None])**2).mean((2,3))
    data=[];cost=[];acc=[]
    def ex(i):
        X,Y,s,x,y,t,q,T=cases[i]
        return dict(i=i,t=t,source=[s]*6,x=X,y=Y,a=[x]*4,b=[y]*4,q=q,truth=T,pred=P[i],layout=layouts[i],route=R[i])
    late=np.arange(len(P))%128>=32
    for mask in [late,~late,late&(R[:,4]==0),late&(R[:,4]==1)]:
        z=np.flatnonzero(mask);acc.append((R[z]==R[z,4,None]).mean(0))
        for V in [reg,err]:
            cost.append(V[z].mean(0));data.append([ex(z[0]),ex(z[V[z,0].argmax()])])
    for f,v in [('out',P),('route',R),('loss',losses),('mu',mu)]:np.save(here/f'{f}{k}.npy',np.stack(v))
    cost=np.stack(cost)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1],acc=acc),cost
def stats(a):
    idx=np.random.default_rng([818,1]).integers(0,12,(50000,12))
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
