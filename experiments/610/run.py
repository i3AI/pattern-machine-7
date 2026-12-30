from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
import importlib
from pm7.integrated.r610.continuous import network
src=importlib.import_module("experiments.605.run")
def run(k):
    z,q,_,_=src.source(k);p,a,b,c=map(np.concatenate,zip(*network(np.concatenate([z,z[-1:]]))))
    t=np.arange(192,2301);p=p[:len(t)];y=np.stack([z[t+1],z[t+3]],1)
    pick=np.einsum('tisd,thmid->thmis',q[t],p).argmax(-1)
    true=np.einsum('tisd,thid->this',q[t],y)
    err=((p-y[:,:,None])**2).mean(-1)
    reg=true.max(-1)[:,:,None]-np.take_along_axis(true[:,:,None],pick[...,None],axis=-1)[...,0]
    loss=np.stack([err.mean(-1),reg.mean(-1)],2)
    dom=np.where(t//192%2,2,(t//384+k)%2)
    groups=[np.flatnonzero((dom==d)&(t>=768)&(t%192<limit)) for limit in (189,16) for d in range(3)]
    cost=np.stack([loss[g].mean(0) for g in groups]);samples=[]
    for g in groups:
        for v in [-np.arange(len(g)*8).reshape(len(g),8),err[g,0,0]-err[g,0,4]]:
            h,i=np.unravel_index(v.argmax(),v.shape);r=g[h];u=t[r]
            samples.append(dict(t=u,site=i,x=z[u-4:u+1],target=y[r,:,i],pred=p[r,:,:,i],weights=a[r,:,i],code=b[r,:,i],local=c[r],pick=pick[r,:,:,i],true=true[r,:,i]))
    return dict(seed=k,cost=cost,loss=loss,samples=samples,win=cost[:3,0,0,0]<cost[:3,0,0,4])
def estimate(rows):
    a=np.array([r['cost'] for r in rows]);d=np.random.default_rng([610,2]).integers(0,12,(50000,12));effects=[]
    for j in [0,4,3]:
        v=a-a[...,[j]]
        def band(x):return np.quantile(x[d].mean(1),[.025,.975],axis=0)
        lo,hi=np.stack([band(u) for u in v.transpose(1,0,2,3,4)],1)
        effects.append(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1))
    return [dict(cost=a.mean(0),effects=effects)]
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
