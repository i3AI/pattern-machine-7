from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r606.transfer import issue,read
src=importlib.import_module('experiments.605.run')
def run(k):
    z,q,G,H=src.source(k)
    signals=issue(z,G,H);p=np.stack(list(read(z,signals)))
    t=np.arange(768,len(z)-4);y=z[t+4]
    pick=np.einsum('tisd,tmid->tmis',q[t],p).argmax(-1)
    true=np.einsum('tisd,tid->tis',q[t],y)
    err=((p-y[:,None])**2).mean(-1)
    reg=true.max(-1)[:,None]-np.take_along_axis(true[:,None],pick[...,None],axis=-1)[...,0]
    old=((signals[:len(t)]-z[t+1,None])**2).mean((2,3))
    loss=np.stack([err.mean(-1),reg.mean(-1),old],1)
    dom=np.where(t//192%2,2,(t//384+k)%2)
    groups=[np.flatnonzero((dom==d)&(t>=784)&(t%192<limit)) for limit in (188,48) for d in range(3)]
    cost=np.stack([loss[g].mean(0) for g in groups])
    samples=[]
    for g in groups:
        for v in [-np.arange(len(g)*8).reshape(len(g),8),err[g,0]-err[g,4]]:
            h,i=np.unravel_index(v.argmax(),v.shape);a=g[h];u=t[a]
            samples.append(dict(t=u,site=i,x=z[u-1:u+1,i],target=y[a,i],pred=p[a,:,i],signal=signals[a,:,i],near=z[u+1,i],pick=pick[a,:,i],true=true[a,i]))
    return dict(seed=k,cost=cost,loss=loss,samples=samples,win=cost[:3,0,0]<cost[:3,0,2])
def estimate(rows):
    a=np.array([r['cost'] for r in rows]);d=np.random.default_rng([606,2]).integers(0,12,(50000,12));effects=[]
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
