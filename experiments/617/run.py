from pathlib import Path
import sys,numpy as np,json,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r617.trust import models
src=importlib.import_module('experiments.616.run')
def run(k):
    z,q,mask,perm=src.source(k)
    p,f,risk,inputs,win,err=models(z,perm,mask)
    t=4*np.arange(1,len(risk));y=risk[1:]
    pick=p.argmin(-1)
    regret=np.take_along_axis(y[:,None],pick[...,None],axis=3)[...,0]-y.min(2)[:,None]
    values=np.stack([((p-np.log1p(y[:,None]))**2).mean(3),regret],1)
    loss=values.mean(-1)
    quick=src.score(f,q,z[1:])[0]
    quick=np.take_along_axis(quick,mask[:,None,None,4:],axis=3).mean(3)
    groups=[np.flatnonzero((t>=512)&(t+4<1536)),np.flatnonzero((t-3>=2688)&(t+4<4225))]
    s=np.where(t<2688,t-1536,t-3073)
    valid=((t>=1536)&(t<2688)|(t>=4225))&(s%192>=3)&(s%192<188)
    d=np.where(s//192%2,2,(s//384+k)%2)
    groups.extend(np.flatnonzero(valid&(d==j)&(s>=a)) for a in [0,1152] for j in range(3))
    samples=[]
    for g in groups:
        for v in [-np.arange(len(g)*8).reshape(-1,8),regret[g,0]-regret[g,2]]:
            l,j=np.unravel_index(v.argmax(),v.shape);i=g[l];h=t[i]
            samples.append(dict(t=h,site=j,x=z[h-3:h+1,j],win=win[i,:,j],state=inputs[i,:,j],future=z[h+1:h+5,j],errors=err[i+1,:,j],target=y[i,j],pred=p[i,:,j],pick=pick[i,:,j],previous=risk[i,j]))
    cost=np.stack([loss[g].mean(0) for g in groups])
    return dict(seed=k,cost=cost,loss=loss,quick=quick,oracle=[y[g].min(2).mean() for g in groups],samples=samples,win=cost[1:5,1,0]<cost[1:5,1,2])
def estimate(rows):
    a=np.array([r['cost'] for r in rows]);d=np.random.default_rng([617,2]).integers(0,12,(50000,12));effects=[]
    for j in [0,2,3]:
        v=a-a[...,[j]]
        def band(x):return np.quantile(x[d].mean(1),[.025,.975],axis=0)
        lo,hi=np.stack([band(u) for u in v.transpose(1,0,2,3)],1)
        effects.append(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1))
    return [dict(cost=a.mean(0),effects=effects)]
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
