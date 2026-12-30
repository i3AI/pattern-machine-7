import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r817.unit import *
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
def restore(k):
    import copy
    snapshots=[]
    domains=list(jobs(k));stores=[Store(m) for m in ['common','fifo','label']]
    history=[];trace=[];probes=[];records=[];truth=[]
    def process(task,start,n,practice):
        data=[v[start:start+n] for v in domains[task]]
        X,Y,S,U,V,t,q,T=data
        if history:
            W=fit_direct(*(np.concatenate([b[i] for b in history]) for i in range(5)))
        else:W=np.zeros((4,132,4))
        F=np.column_stack([X.reshape(n,-1),Y.reshape(n,-1)])
        pool=np.einsum('ij,ijk->ik',F,W[t,:128])[:,None]+q@W[t,128:]
        pred=[];info=[]
        for store in stores:
            actors={};out=[];loss=[];row=[]
            for i in range(n):
                if not practice or i==0:
                    blocks=store.fetch(cue(X[i]),task if store.mode=='label' else None)
                    key=tuple(d['index'] for d in blocks)
                    if key not in actors:actors[key]=Actor(blocks)
                    actor=actors[key]
                h=actor.h.copy()
                O,e=actor.step(X[i],Y[i],S[i],U[i],V[i],t[i],q[i])
                out.append(np.stack([O[actor.choice],*O]));loss.append(e)
                row.append([actor.choice,len(key),key[-1] if key else -1])
                if practice:actor.execute(t[i],q[i],T[i],O)
                else:actor.h=h
            if practice:
                d=dict(X=X,Y=Y,x=U,y=V,s=S,index=len(history),cue=cue(X),h=actor.h.copy(),
                    loss=np.mean(loss,0),basis=actor.code[1] if actor.ready else None)
                if store.mode=='label':d['task']=task
                store.add(d)
            pred.append(np.stack(out));info.append(np.stack(row))
        P=np.stack([pred[0][:,0],pred[1][:,0],pool,pred[2][:,0],pred[0][:,1],pred[0][:,2]],1)
        I=np.stack(info,1)
        if practice:history.append(data[:5]);trace.append((P,I,T))
        else:probes.append((P,I,T))
    for t,L in enumerate([3072,2048]):
        for i in range(0,L,128):process(t,i,128,True)
        snapshots.append(copy.deepcopy(stores))
        for h,j in enumerate([3072,2048]):process(h,j,512,False)
    probes.append(tuple(np.concatenate(x) for x in zip(*trace[20:24])))
    assert np.array_equal(np.stack([p[0] for p in probes]),np.load(here.parent/f'816/probeout{k}.npy'))
    return snapshots[0][0],snapshots[1][0],snapshots[1][2],fit_direct(*(np.concatenate([b[i] for b in history]) for i in range(5)))
def paired(k):
    _,_,_,g,rules=stream(k,4)
    rng=np.random.default_rng([812,k]);order=rng.permutation(4)
    flips=rng.random((8192,4))<.025;flips[:,order[3]]=False
    rng.integers(2,size=(8192,4))
    rel=(flips[:3072].sum(0)%2)^rng.integers(2,size=4)
    r=np.random.default_rng([817,k]);n=512
    c=r.integers(2,size=(n,4))
    X=r.choice([-1.,1.],size=(n,4,4,4))
    Y=np.take_along_axis(X,rules[0,np.arange(4),c[:,g[0]]][:,:,None],-1)+r.normal(0,.15,X.shape)
    t=r.integers(4,size=n);s=(t+r.integers(1,4,size=n))%4
    x,q=2*np.eye(4)[r.integers(4,size=(2,n,4))]
    e,f=r.normal(0,.15,size=(2,n,4,4))
    for branch in range(2):
        H=np.tile(rel,(n,1))
        if branch:H[:,order[:3]]=r.integers(2,size=(n,3))
        p=rules[1,np.arange(4),c[:,g[1]]^H]
        y=np.take_along_axis(x,p[np.arange(n),s,None],-1)+e
        T=np.take_along_axis(q,p[np.arange(n),t,None],-1)+f
        yield X,Y,s,x,y,t,q,T,t!=order[3],H
def run(k):
    pre,post,label,W=restore(k);cost=[];data=[];cache={};records=[]
    for X,Y,s,x,y,t,q,T,changing,H in paired(k):
        out=[];info=[]
        for i in range(len(t)):
            actors=[];row=[]
            for j,u in enumerate([post,pre,label]):
                blocks=u.fetch(cue(X[i]),0 if j==2 else None)
                key=(j,tuple(d['index'] for d in blocks))
                if key not in cache:cache[key]=Actor(blocks)
                actors.append(cache[key]);row.append([cache[key].choice,len(blocks),key[1][-1] if blocks else -1])
            def predict(j,mode='keep'):
                return response(actors[j],X[i],Y[i],s[i],x[i],y[i],t[i],q[i],mode)
            out.append([predict(0),predict(1),predict(0,'clear'),predict(0,'wrong'),predict(2),features(X[i],Y[i],q[i])@W[t[i]]])
            info.append(np.stack(row))
        P=np.array(out);records.append(P)
        reg=T[:,:,0].max(1)[:,None]-np.take_along_axis(T[:,:,0],P[:,:,:,0].argmax(2),1)
        err=((P-T[:,None])**2).mean((2,3))
        def ex(i):
            return dict(i=i,t=t[i],source=[s[i]]*5+[-1],x=X[i],y=Y[i],a=[x[i]]*4,b=[y[i]]*4,q=q[i],truth=T[i],pred=P[i],info=info[i])
        for mask in [np.ones(512,bool),changing,~changing]:
            ids=np.flatnonzero(mask)
            for V in (reg,err):
                cost.append(V[ids].mean(0));data.append([ex(ids[0]),ex(ids[V[ids,0].argmax()])])
    np.save(here/f'out{k}.npy',np.stack(records))
    cost=np.stack(cost)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,2]),cost
def stats(a):
    idx=np.random.default_rng([817,1]).integers(0,12,(50000,12))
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
