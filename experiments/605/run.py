from pathlib import Path
import sys,numpy as np,json,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r605.tree import stream
src=importlib.import_module('experiments.603.run')
visual=importlib.import_module('experiments.534.run')
def source(k):
    v,tag,_=src.world(k)
    ids=np.repeat([h[3] for _,h,_,_ in src.stream(v,tag[:48])],12,0)
    a,b=[[x[ids==i] for i in range(3)] for x in (v[:576],v[1:577])]
    G=np.array([x.T@x+np.eye(8) for x in a]);H=np.array([x.T@y for x,y in zip(a,b)])
    r=np.random.default_rng([605,k]);i=r.integers(27,size=8);j=r.integers(25,size=8)
    f=visual.world(k);u=np.stack([f[:,p:p+2,q:q+4].reshape(-1,8) for p,q in zip(i,j)],1)
    z=np.stack([4*(u-.5).reshape(6,192,8,8),v[576:1728].reshape(6,192,8,8)],1).reshape(-1,8,8)
    q=r.normal(size=(len(z)-1,8,8,8));q/=np.linalg.norm(q,axis=-1,keepdims=True)
    return z,q,G,H
def run(k):
    z,q,G,H=source(k)
    pred,w,win,prob,opts=map(np.stack,zip(*stream(z,G,H)))
    y=z[1:];scores=np.einsum('tisd,tmid->tmis',q,pred)
    pick=scores.argmax(-1);true=np.einsum('tisd,tid->tis',q,y)
    err=((pred-y[:,None])**2).mean(-1)
    reg=true.max(-1)[:,None]-np.take_along_axis(true[:,None],pick[...,None],axis=-1)[...,0]
    loss=np.stack([err.mean(2),reg.mean(2)],1)
    t=np.arange(len(y));dom=np.where(t//192%2,2,(t//384+k)%2)
    groups=[np.flatnonzero((dom==d)&(t>=768)&(t%192<limit)) for limit in (191,16) for d in range(3)]
    cost=np.array([loss[g].mean(0) for g in groups]);samples=[]
    for g in groups:
        for v in [-np.arange(len(g)*8).reshape(len(g),8),err[g,0]-err[g,4]]:
            h,i=np.unravel_index(v.argmax(),v.shape);a=g[h]
            samples.append(dict(t=a,site=i,x=z[a-1:a+1,i],target=y[a,i],pred=pred[a,:,i],options=opts[a,:,i],prob=prob[a,:,i],depth=w[a],winner=win[a-6:a,i],pick=pick[a,:,i],true=true[a,i]))
    return dict(seed=k,cost=cost,loss=loss,depth=[w[g].mean(0) for g in groups],samples=samples,win=cost[:3,0,0]<cost[:3,0,2])

def estimate(rows):
    a=np.array([r['cost'] for r in rows]);d=np.random.default_rng([605,2]).integers(0,12,(50000,12));effects=[]
    for j in [0,2,4]:
        v=a-a[...,[j]]
        def band(x):return np.quantile(x[d].mean(1),[.025,.975],axis=0)
        lo,hi=np.stack([band(u) for u in v.transpose(1,0,2,3)],1)
        effects.append(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1))
    return [dict(cost=a.mean(0),effects=effects)]
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
