import numpy as np,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r731.unit import System
def world(k):
    r=np.random.default_rng([731,k])
    def orth(n,d):return np.linalg.qr(r.normal(size=(n,d)))[0]
    a,m,b=orth(12,4),orth(6,4).T,orth(6,3)
    w=[np.vstack([r.normal(size=(12,8))/np.sqrt(12),np.zeros(8)]) for _ in range(6)]
    h=[np.vstack([r.normal(size=(8,6))/np.sqrt(8),np.zeros(6)]) for _ in range(6)]
    q=np.random.default_rng([731,k,1])
    return r,(a,m,b),w,h,q.normal(size=(2,512,12))
def outcome(x,i,params):
    a,m,b=params
    if not i:
        y=(abs(x@a)-np.sqrt(2/np.pi))/np.sqrt(1-2/np.pi)@m
        return y,y
    p=x[...,:3];v=x[...,3:6]
    for t in range(4):
        v=.84*v-.18*p
        if t==0:v=v+.5*np.tanh(x[...,6:]@b)
        p=p+v
        if t==0:y=np.concatenate([p,v],-1)
    return y,np.concatenate([p,v],-1)
def draw(r):
    x=r.normal(size=(8,256,4,12));g=r.normal(size=(8,256,6))
    return x,g/np.linalg.norm(g,axis=2,keepdims=True),.10*r.normal(size=(2,8,256,6)),r.random((2,8,16,16)).argsort(3)
def run(k):
    r,params,w,h,probe=world(k)
    systems=[System(j,w,h) for j in range(5)]
    states=np.zeros((5,256,6));q=np.arange(256)
    scores=[];cost=[];data=[];history=[];actions=[];tests=[]
    for visit,n in enumerate([256,256,64,64]):
        i=visit%2
        for s in systems:s.start(i)
        loss=[];cases=[];worst=-1
        for t in range(0,n,8):
            offers,g,noise,perm=draw(r)
            logs=[];slots=[]
            for j,s in enumerate(systems):
                trace=[]
                for f in range(8):
                    x=offers[f].copy()
                    if i:x[:,:,:6]=states[j,:,None]
                    p=s.issue(x,i);pick=(p*g[f,:,None]).sum(2).argmax(1)
                    y,z=outcome(x,i,params);v=(y*g[f,:,None]).sum(2)
                    if i:states[j]=z[q,pick]
                    trace.append((x,p,y,z,pick,v.max(1)-v[q,pick]))
                X,P,Y,Z,A,L=map(np.stack,zip(*trace))
                logs.append((X,P,Y,Z,A,L))
                def get(arr):return arr[np.arange(8)[:,None],q,A].reshape(8,16,16,-1)
                def teach(arr,j):
                    target=get(arr)+noise[j].reshape(8,16,16,6)
                    return np.take_along_axis(target,perm[j,...,None],axis=2)
                slots.append(s.learn(i,get(X),get(P),teach(Y,0),teach(Z,1)))
            X,P,Y,Z,A,L=map(lambda u:np.stack(u,2),zip(*logs))
            history.append(slots);actions.append(A);loss.append(L.mean(1))
            def ex(f,j):return dict(t=int(t+f),j=int(j),g=g[f,j],x=X[f,j],p=P[f,j],y=Y[f,j],z=Z[f,j],pick=A[f,j],loss=L[f,j])
            if t==n-8:cases.append(ex(0,0))
            f,j=np.unravel_index(L[:,:,0].argmax(),(8,256))
            if L[f,j,0]>worst:worst=L[f,j,0];bad=ex(f,j)
        loss=np.vstack(loss);scores.append(loss)
        x=probe[i];y,z=outcome(x,i,params)
        p=np.stack([s.issue(x,i) for s in systems],1)
        upper=systems[0].upper(x,p[:,0]);err=((upper-z[:,None])**2).mean(2)
        tests.append(err)
        cost.extend([loss[-40:].mean(0),((p-y[:,None])**2).mean((0,2))])
        def sample(t):return dict(t=int(t),x=x[t],p=p[t],y=y[t],z=z[t],upper=upper[t])
        data.append(dict(cases=cases+[bad],probe=[sample(0),sample(err[:,0].argmax())]))
    np.save(here/f'actions{k}.npy',np.vstack(actions).astype(np.uint8))
    tests=np.stack(tests);np.save(here/f'probe{k}.npy',tests)
    cost=np.array(cost)
    return dict(k=k,data=data,slots=history,cost=cost,upper=tests.mean(1),win=cost[:,0]<cost[:,1]),np.vstack(scores)
def stats(a):
    idx=np.random.default_rng([731,1]).integers(0,12,(50000,12))
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(np.stack([r['cost'] for r in rows]))),('upper',stats(np.stack([r['upper'] for r in rows])))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
