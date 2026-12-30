from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r608.relation import forecast
src=importlib.import_module('experiments.603.run')
def run(k):
    z,tags,_=src.world(k);tags=np.repeat(tags,12,axis=0)
    r=np.random.default_rng([608,k]);R=np.linalg.qr(r.normal(size=(64,4)))[0]
    q=r.normal(size=(3072,8,8,8));q/=np.linalg.norm(q,axis=-1,keepdims=True)
    p,c=map(np.concatenate,zip(*forecast(z,tags,R)))
    t=np.arange(128,3072);y=z[t+1]
    pick=np.einsum('tisd,tmid->tmis',q[t],p).argmax(-1)
    true=np.einsum('tisd,tid->tis',q[t],y)
    err=((p-y[:,None])**2).mean(-1)
    reg=true.max(-1)[:,None]-np.take_along_axis(true[:,None],pick[...,None],axis=-1)[...,0]
    loss=np.stack([err.mean(2),reg.mean(2)],1)
    groups=[np.flatnonzero((t>=a*12)&(t<b*12)&(t%12>=j)) for j in (0,5) for a,b in [(128,160),(160,208),(208,256)]]
    cost=np.stack([loss[g].mean(0) for g in groups]);samples=[]
    for g in groups:
        for v in [-np.arange(len(g)*8).reshape(len(g),8),err[g,0]-err[g,6]]:
            h,i=np.unravel_index(v.argmax(),v.shape);a=g[h];u=t[a]
            samples.append(dict(t=u,site=i,x=z[u-4:u+1],target=y[a,i],pred=p[a,:,i],code=c[a,:,i],pick=pick[a,:,i],true=true[a,i],tag=tags[u,i]))
    return dict(seed=k,cost=cost,loss=loss,samples=samples,win=cost[:3,0,0]<cost[:3,0,6])
def estimate(rows):
    a=np.array([r['cost'] for r in rows]);d=np.random.default_rng([608,2]).integers(0,12,(50000,12));effects=[]
    for j in [0,1,7]:
        v=a-a[...,[j]]
        def band(x):return np.quantile(x[d].mean(1),[.025,.975],axis=0)
        lo,hi=np.stack([band(u) for u in v.transpose(1,0,2,3)],1)
        effects.append(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1))
    return [dict(cost=a.mean(0),effects=effects)]
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
