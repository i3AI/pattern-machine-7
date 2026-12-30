import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r805.unit import *
names=['Group','Independent','Global','Shift','Ridge','Oracle']
def sheets(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    raw=(here.parent/'618/corpus.txt').read_bytes()[25088*k:25088*(k+1)]
    return pix[k,:1024]/255,np.unpackbits(np.frombuffer(raw,np.uint8)).reshape(1024,14,14)
def actions(k,size):
    r=np.random.default_rng([797,k,size]);n=size+size//2+1
    order=r.permutation(n);pos=np.indices((8,8)).reshape(2,-1).T[r.permutation(64)]
    slides=np.array([[1,0],[-1,0],[0,1],[0,-1],[1,1],[1,-1],[-1,1],[-1,-1]])[:size]
    shifts=np.vstack([slides,slides[r.permutation(size)[:size//2]],np.zeros((1,2),int)])[order]
    return r,order,pos,shifts
def scene(k,size):
    r,order,pos,shifts=actions(k,size);n=len(order)
    def move(y,key):
        a,b=np.moveaxis(y,-1,0);op=order[key][...,None]
        z=np.stack([np.where(op>=size,b,a),np.where(op>=size,7-a,b)],-1)+shifts[key][...,None,:]
        return np.where((op==n-1)[...,None],np.stack([a,np.where(a%2,7-b,b)],-1),z)
    inv=np.full((28,28),-1);inv[tuple((pos+10).T)]=np.arange(64)
    def noise(x):return (x+r.normal(0,.04,x.shape)).clip(0,1)
    ink,text=[v.reshape(256,2,2,14,14).transpose(0,1,3,2,4).reshape(256,28,28) for v in sheets(k)]
    def cases(S,p,test=False):
        n=len(p);ix=np.arange(n) if test else r.integers(128,size=n)
        b=np.full((n,1,2),10) if test else r.integers(p.shape[-1],21-p.shape[-1],size=(n,1,2))
        x=noise(S[ix[:,None],*(b+pos).transpose(2,0,1)])
        y=np.broadcast_to(pos,p.shape[:2]+pos.shape)
        for key in p.transpose(2,0,1)[::-1]:y=move(y,key)
        row,col=np.moveaxis(y+b[:,None],-1,0)
        truth=S[ix[:,None,None],row,col]
        if test:return x,p,r.integers(64,size=n),truth,inv[row,col]
        return x,p,noise(truth)
    train=[];tests=[]
    for S in (ink[:128],text[128:]):
        train.append(tuple(cases(S,r.permutation(np.tile(np.arange(n),L))[:,None,None]) for L in [768,96]))
    for S in (ink[128:],text[:128]):
        p=r.integers(size,size=(128,4,6));p[:,:,0]=r.integers(size,n-1,size=(128,4));p[::2,:,1]=n-1
        p=np.take_along_axis(p,r.random(p.shape).argsort(2),2)
        tests.append(cases(S,order.argsort()[p],True))
    return train,tests,order,pos,r.permutation(n)

def move(y,key,order,shifts):
    a,b=np.moveaxis(y,-1,0);op=order[key][...,None]
    z=np.stack([np.where(op>=8,b,a),np.where(op>=8,7-a,b)],-1)+shifts[key][...,None,:]
    return np.where((op==12)[...,None],np.stack([a,np.where(a%2,7-b,b)],-1),z)
def jobs(k):
    r=np.random.default_rng([799,k]);_,order,pos,shifts=actions(k,8)
    ink,text=[v.reshape(256,2,2,14,14).transpose(0,1,3,2,4).reshape(256,28,28) for v in sheets(k)]
    for S in (ink[:128],text[128:]):
        for _ in range(4):
            n=512;p=r.integers(13,size=(n,4,6));q=r.integers(64,size=n)
            i=r.integers(128,size=n);base=r.integers(6,15,size=(n,1,2))
            x=(S[i[:,None],*(pos+base).transpose(2,0,1)]+r.normal(0,.04,(n,64))).clip(0,1)
            opt=r.random((n,64)).argsort(1);mask=r.random((n,6,64)).argsort(2)[:,:,:24];noise=r.normal(0,.04,mask.shape)
            z=pos[q,None,None]
            for key in p.transpose(2,0,1)[::-1]:z=move(z,key,order,shifts)
            T=S[i[:,None],*(z[:,:,0]+base).transpose(2,0,1)]
            yield S,i,base,x,p,q,T,opt,mask,noise
def trace(job,choice,first,order,pos,shifts):
    S,i,base,x,p,q,T,opt,mask,noise=job
    ix=np.arange(len(p));path=p[ix,choice]
    v=np.full((len(p),7,64),np.nan);v[ix[:,None],0,first]=x[ix[:,None],first]
    for t in range(6):
        y=pos[mask[:,t]]
        for key in path[:,:t+1].T[::-1]:y=move(y,key,order,shifts)
        vals=S[i[:,None],*(y+base).transpose(2,0,1)]
        v[ix[:,None],t+1,mask[:,t]]=(vals+noise[:,t]).clip(0,1)
    return path.ravel(),v[:,:-1].reshape(-1,64),v[:,1:].reshape(-1,64)
def restore(k):
    raw=np.load(here.parent/f'799/raw{k}.npy');states=np.load(here.parent/f'799/state{k}.npy')
    _,tests,order,pos,_=scene(k,8);shifts=actions(k,8)[3];u=Learner();cursor=0
    rng=np.random.default_rng([799,k,2])
    for j,job in enumerate(jobs(k)):
        b=raw[cursor:cursor+512,0];cursor+=512
        u.update(*trace(job,b[:,12:].argmax(1),b[:,4:8].astype(int),order,pos,shifts))
        assert np.array_equal(u.state(),states[j,0])
        if j%4==3:
            for x,p,q,y,_ in tests:
                R=decide([u,u],x,p,q,rng.random(x.shape).argsort(1))
                assert np.array_equal(raw[cursor:cursor+128,0],R[:,0]);cursor+=128
    return u,pos,order,shifts
def adapt_jobs(k):
    r=np.random.default_rng([805,k]);u,pos,order,sh=restore(k)
    keys=np.flatnonzero(order<8)
    group=np.r_[r.permutation(np.repeat(np.arange(4),2)),r.permutation(np.repeat(np.arange(4),8))]
    G=(group[:,None]==group)&~np.eye(40,dtype=bool)
    ctx=Context(40)
    S=sheets(k)[1].reshape(256,2,2,14,14).transpose(0,1,3,2,4).reshape(256,28,28)
    def sample(on,visible):
        world=sh.copy();world[keys[on[:8]]]*=-1
        b=r.integers(2,19,(len(visible),4,1,2));i=r.integers(128,256,(len(visible),4,1))
        def read(z):
            a=S[i,*np.moveaxis(b+z,-1,0)]
            j=r.random(a.shape).argsort(2)[:,:,:24]
            obs=np.full(a.shape,np.nan)
            np.put_along_axis(obs,j,(np.take_along_axis(a,j,2)+r.normal(0,.04,j.shape)).clip(0,1),2)
            return obs
        x=read(pos);y=read(pos+world[keys[visible],None,None])
        v=np.zeros(8);v[visible]=signs(u,keys[visible],x,y)
        flips=(r.random((32,9))<.1)^on[8:,None]
        bits=np.column_stack([r.integers(2,size=32),flips]).cumsum(1)%2
        return world,np.r_[v,clockvotes(bits[:,:9])],bits
    allowed=np.arange(13)
    configs=np.array([[bool(j&(1<<t)) for t in range(4)] for j in range(16)])
    practice=configs[configs.sum(1)!=2]
    history=[]
    for _ in range(96):
        _,v,_=sample(practice[r.integers(10)][group],np.arange(8))
        ctx.observe(v);history.append(v)
    def view(n,world,active=None):
        p=r.choice(allowed,size=(n,4,4)) if active is not None else r.integers(13,size=(n,4,4))

        q=r.integers(64,size=n);i=r.integers(128,256,size=n) if active is None else np.arange(n)
        b=r.integers(8,13,size=(n,1,2));x=(S[i[:,None],*(pos+b).transpose(2,0,1)]+r.normal(0,.04,(n,64))).clip(0,1)
        y=pos[q,None,None]
        for a in p.transpose(2,0,1)[::-1]:y=move(y,a,order,world)
        truth=S[i[:,None],*(y[:,:,0]+b).transpose(2,0,1)]
        return S,i,b,x,p,q,truth,r.random(x.shape).argsort(1),r.random((n,4,64)).argsort(2)[:,:,:24],r.normal(0,.04,(n,4,24))
    def tasks(world,active):
        inv=np.empty((8,8),int);inv[tuple(pos.T)]=np.arange(64);cases=[]
        while len(cases)<128:
            A=allowed[r.random((8,13)).argsort(1)[:,:3]]

            a=A[np.arange(8),r.integers(3,size=8)]
            y=pos
            for z in a[::-1]:y=move(y,z,order,world)
            ok=np.flatnonzero(((y>=0)&(y<8)).all(1))
            if len(ok)<2:continue
            f=r.choice(ok,2,replace=False);cases.append((A,f,inv[tuple(y[f].T)],a))
        return tuple(map(np.stack,zip(*cases)))
    for conf in np.vstack([configs[configs.sum(1)==2],configs[0]]):
        on=conf[group]
        world,v,bits=sample(on,np.arange(8))
        H=exchange(ctx,v,G)
        models=[condition(u,keys,h[:8]) for h in H]
        yield world,models,view(128,world,False),tasks(world,False),dict(group=group,v=v,H=H,G=G,learned=ctx.groups(),history=np.array(history),keys=keys,bits=bits,on=on,conf=conf,forecast=bits[:,8]^H[:,8:])
def test(models,job,task,pos,order,world):
    _,_,_,x,p,q,T,opt,_,_=job;A,f,t,w=task
    B=np.stack([brightness(u,x,p,q,opt) for u in models],1)
    pick=B[:,:,12:].argmax(2);reg=T.max(1)[:,None]-np.take_along_axis(T,pick,1)
    plans=[];pred=[]
    for u in models:
        if u.frame is None:a,est=A[:,:,0],np.ones(len(A))
        else:a,est=Planner(u,'Search').solve(A,f,t,None)
        plans.append(a);pred.append(est)
    P=np.stack(plans,1);pred=np.stack(pred,1)
    y=np.repeat(pos[f][:,None],len(models),1)
    for key in P.transpose(2,0,1)[::-1]:y=move(y,key,order,world)
    loss=np.minimum(1,np.linalg.norm(y-pos[t][:,None],axis=3)/7).mean(2)
    def ex(i):return dict(t=i,x=B[i,:,8:12],p=p[i],q=q[i],pred=B[i,:,12:],true=T[i],a=B[i,:,4:8].astype(int),src=B[i,:,:4].astype(int))
    def ex2(i):return dict(t=i,options=A[i],final=f[i],target=t[i],goal=pos[t[i]],plans=P[i],pred=pred[i],y=y[i],loss=loss[i])
    return [B,P,pred,y],[reg.mean(0),loss.mean(0)],[[ex(0),ex(reg[:,0].argmax())],[ex2(0),ex2(loss[:,0].argmax())]]
def run(k):
    _,order,pos,_=actions(k,8)
    cost=[];data=[];logs=[];contexts=[]
    for world,models,job,task,c in adapt_jobs(k):
        contexts.append(c)
        out,loss,samples=test(models,job,task,pos,order,world)
        loss.append((c['forecast']!=c['bits'][:,9]).mean(1))
        logs.append(out);cost.append(loss);data.extend(samples)
    for name,val in zip(['b','plans','pred','y'],zip(*logs)):np.save(here/f'{name}{k}.npy',np.stack(val))
    cost=np.vstack([np.mean(cost[:6],0),cost[-1]])
    return dict(k=k,data=data,cost=cost,contexts=contexts,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([805,1]).integers(0,12,(50000,12))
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
