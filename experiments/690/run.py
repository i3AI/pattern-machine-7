from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r690.unit import Net
import copy
def world(k,n):
    r=np.random.default_rng([690,k,n]);a,b=r.permutation(n).reshape(2,-1)
    src=np.zeros(n,int);src[b]=1
    pairs=np.vstack([a[:n//4].reshape(-1,2),b[:n//4].reshape(-1,2),np.stack([a[n//4:],b[n//4:]],1)])
    mate=np.empty(n,int);mate[pairs]=pairs[:,::-1]
    flip=np.zeros(n,bool)
    for s in [a,b]:flip[r.choice(s,n//8,replace=False)]=True
    sign=r.choice([-1,1],n);state=r.choice([-1,1],(64,2))
    X=[];Y=[];x=r.integers(n,size=64)
    for t in range(32*n):
        while True:
            i=r.integers(n,size=64);bad=(i==x)|(i==mate[x])
            if not bad.any():break
            # Resample only illegal positions, preserving the uniform conditional law.
            while bad.any():
                i[bad]=r.integers(n,size=bad.sum());bad=(i==x)|(i==mate[x])
            break
        state=np.where(r.random((64,2))<[.04,.22],r.choice([-1,1],(64,2)),state)
        x=i;source=src[x]^(flip[x]&(t>=16*n))
        X.append(x);Y.append(state[np.arange(64),source]*sign[x]*np.where(r.random(64)<.9,1,-1))
    tests=[]
    for source in (src,src^flip,src^flip):
        u=r.choice([-1,1],(256,n,2))
        def obs(i):return u[:,np.arange(n),source[i]]*sign[i]*np.where(r.random((256,n))<.9,1,-1)
        tests.append((obs(np.arange(n)),obs(mate),.64*sign*sign[mate]*(source==source[mate])))
    return np.stack(X),np.stack(Y),mate,flip,tests
def trial(k,n):
    X,Y,mate,flip,tests=world(k,n);net=Net(k,n);records=[];cost=[];H=[]
    mask=flip|flip[mate]
    def test(j):
        x,y,true=tests[j];w=np.vstack([net.query(mate),true])
        p=.5*(1+x[:,None]*w)
        loss=((p-(y[:,None]>0))**2).mean(0)
        exact=.25*(1-true**2+(w-true)**2)
        H.append(np.stack([loss,exact]))
        cost.extend([loss.mean(1),loss[:,mask].mean(1),loss[:,~mask].mean(1),exact.mean(1)])
        records.append(dict(v=net.V.copy(),w=w,x=x[0],y=y[0],p=p[0],error=loss))
    for t in range(1,len(X)):
        if t==16*n:test(0);test(1)
        net.learn(X[t-1],Y[t-1],X[t],Y[t])
    test(2)
    return dict(mate=mate,flip=flip,records=records),np.stack(cost),np.stack(H)
def run(k):
    data,cost,H=zip(*(trial(k,n) for n in (24,192)));cost=np.vstack(cost)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),np.concatenate([h.transpose(0,1,2,3) for h in H],3)
def stats(rows):
    idx=np.random.default_rng([690,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

