from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r595.returning import decide
N=16384
def world(k):
    r=np.random.default_rng([595,k]);t=np.arange(N);context=t//512%2
    z=r.normal(size=(N,2,2));angle=2*np.pi/np.array([64,96])
    c=np.cos(angle);s=np.sin(angle)
    for i in range(1,N):
        a,b=z[i-1].T
        q=-s if context[i] and i//64%2 else s
        z[i]=.995*np.stack([c*a-q*b,q*a+c*b],1)+np.sqrt(1-.995**2)*z[i]
    clean=z.reshape(N,4)@np.linalg.qr(r.normal(size=(11,4)))[0].T
    high=(t+r.integers(128))%128>=64
    x=clean+r.normal(size=clean.shape)*np.where(high[:,None],.45,.04)
    R=np.array([[np.linalg.qr(r.normal(size=(12,8)))[0] for _ in range(2)] for _ in range(2)])
    v=r.normal(size=(N,8,11));v/=np.linalg.norm(v,axis=2,keepdims=True)
    return x,clean,R,v,context,high
def groups(c,h):
    return [np.ones(len(c),bool),h,~h]+[(c==a)&(h==b) for a in (0,1) for b in (1,0)]
def run(k):
    x,y,R,v,c,h=world(k);t=np.arange(4096,N-1)
    p,w,prior=decide(x,R,t)
    target=y[t+1];out=np.concatenate([p,target[:,None]],1)
    score=out@v[t].transpose(0,2,1);ids=score.argmax(2)
    actual=score[:,-1];reg=actual.max(1)[:,None]-actual[np.arange(len(t))[:,None],ids]
    loss=np.stack([np.mean((out-target[:,None])**2,2),reg],1)
    gs=groups(c[t],h[t]);cost=np.vstack([loss[g].mean(0) for g in gs])
    samples=[]
    for g in gs[3:]:
        a=np.where(g)[0]
        for i in [a[0],a[reg[g,0].argmax()]]:
            j=t[i]
            samples.append(dict(t=j,x=x[j-15:j+1],prior=prior[i],goal=v[j],target=target[i],observed=x[j+1],out=out[i],choices=ids[i],weights=w[i],regret=reg[i]))
    return dict(seed=k,cost=cost,weights=[w[g].mean(0) for g in gs],samples=samples,loss=loss,chosen=ids,win=[cost[1,0]<cost[1,j] for j in [1,3,5]])
def estimate(rows):
    draws=np.random.default_rng([595,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,1,5]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

