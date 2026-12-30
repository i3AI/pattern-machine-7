from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r566.relay import Relay
def world(k,n,j):
    rng=np.random.default_rng([566,k,n])
    m=n+n//2
    z=rng.normal(size=(m,32))
    x=z@np.linalg.qr(rng.normal(size=(32,32)))[0]
    a=np.eye(8)
    if j==0:a=.9*a+.05*(np.roll(a,1,0)+np.roll(a,-1,0))
    else:
        for i,r in enumerate([.11,.23,.39,.62]):
            a[2*i:2*i+2,2*i:2*i+2]=[[np.cos(r),-np.sin(r)],[np.sin(r),np.cos(r)]]
    y=z[:,:8].copy()
    for _ in range(8):y=y@a
    y=y@np.linalg.qr(rng.normal(size=(8,8)))[0]
    fixed=np.linalg.qr(rng.normal(size=(32,8)))[0]
    ids=np.concatenate([rng.permutation(np.arange(n,m) if 12<=u<20 else n) for u in range(24)])
    signs=rng.choice([-1,1],size=len(ids))
    fast=signs[:,None]*x[ids]+rng.normal(0,.2,(len(ids),32))
    slow=signs[:,None]*y[ids]+rng.normal(0,.2,(len(ids),8))
    q=rng.normal(size=(128,8));q/=np.linalg.norm(q,axis=1,keepdims=True)
    return x,y,fixed,ids,signs,fast,slow,q
def score(p,y,q):
    values=np.concatenate([p,-p],1)@q.T
    truth=np.vstack([y,-y])@q.T
    choices=values.argmax(1)
    regret=truth.max(0)-truth[choices,np.arange(len(q))]
    return np.array([regret.mean(1),((p-y)**2).mean((1,2))]),choices,regret
def run(k,n,j):
    x,y,f,ids,s,u,v,q=world(k,n,j)
    r=Relay(len(x),f)
    ends=np.cumsum([n]*12+[n//2]*8+[n]*4)
    costs=[];examples=[]
    for t in range(len(ids)+1):
        r.tick(t,u[t-1] if t else None,v[t-8] if t>=8 and ids[t-8]<n else None)
        if t in ends:
            r.refresh()
            step=len(costs)+1;pair=[]
            for b,ix in enumerate([np.arange(n),np.arange(n,len(x))]):
                z,p=r.predict(ix,x[ix])
                c,a,reg=score(p,y[ix],q);pair.append(c)
                if (step,b) in [(20,1),(24,0)]:
                    for h in (0,int(reg[0].argmax())):
                        l=a[:,h];ii=l%len(ix);sg=np.where(l>=len(ix),-1,1)
                        i=ii[0];last=np.where(ids[:t]==ix[i])[0][-1]
                        examples.append(dict(step=step,q=q[h],choices=sg*(ii+1),pred=sg[:,None]*p[np.arange(7),ii],truth=sg[:,None]*y[ix[ii]],best=abs(y[ix]@q[h]).max(),button=int(i+1),fast=z[i],early=x[ix[i]],observed=s[last]*u[last],code=z[i]@r.P[0],out=p[:,i],target=y[ix[i]],broken=z[(i+1)%len(ix)]))
            costs.append(pair)
        if t<len(ids):r.press(t,ids[t],s[t],s[t]*x[ids[t]])
    return dict(seed=k,n=n,family=j,cost=costs,examples=examples,win=[costs[19][1][0,0]<costs[19][1][0,h] for h in [4,2,1]])
def estimate(rows):
    draws=np.random.default_rng([566,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        a=np.array([r['cost'] for r in rows[i:i+12]])
        effects=[]
        for t,b in [(12,0),(20,0),(24,0),(13,1),(16,1),(20,1)]:
            p=a[:,t-1,b]
            refs=[]
            for j in [0,1,3,6]:
                d=p-p[:,:,[j]]
                lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
                refs.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
            effects.append(refs)
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    rows=[run(k,n,j) for j in [0,1] for n in [48,192] for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

