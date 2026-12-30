from pathlib import Path
import sys,numpy as np,json,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r612.complete import issue
src=importlib.import_module('experiments.605.run')
other=importlib.import_module('experiments.609.run')
def run(k):
    z,q,G,H=src.source(k);zz,group,qq=other.world(k)
    costs=[];samples=[];losses=[];extra=[]
    for mode,(x,u,g) in enumerate([(z,q,None),(zz,qq,group)]):
        rng=np.random.default_rng([612,k,mode]);order=np.stack([rng.permutation(8) for _ in u])
        p,gain,edge,prob,opts=map(np.stack,zip(*issue(x,G,H,g,order)))
        t=np.arange(192,len(u));y=x[t+1];hidden=order[t,4:]
        pick=np.einsum('tisd,tmid->tmis',u[t],p).argmax(-1)
        true=np.einsum('tisd,tid->tis',u[t],y)
        err=((p-y[:,None])**2).mean(-1)
        reg=true.max(-1)[:,None]-np.take_along_axis(true[:,None],pick[...,None],axis=-1)[...,0]
        loss=np.stack([np.take_along_axis(v,hidden[:,None],axis=2).mean(2) for v in (err,reg)],1)
        losses.append(loss)
        if not mode:
            dom=np.where(t//192%2,2,(t//384+k)%2)
            groups=[np.flatnonzero((dom==i)&(t%192<limit)&(t>=960)) for limit in (191,16) for i in range(3)]
        else:groups=[np.arange(l-192,r-192) for l,r in [(960,1024),(1024,1088),(1088,2048),(2048,2112),(2112,3072)]]
        for h,a in enumerate(groups+[np.arange(320,576)]):
            cases=[]
            for v in [-np.arange(len(a)*4).reshape(len(a),4),np.take_along_axis(err[a,0]-err[a,1],hidden[a],axis=1)]:
                l,j=np.unravel_index(v.argmax(),v.shape);r=a[l];i=hidden[r,j];tick=t[r]
                cases.append(dict(t=tick,site=i,x=x[tick-1:tick+1],target=y[r,i],pred=p[r,:,i],visible=order[tick,:4],seen=y[r,order[tick,:4]],gain=gain[r,:,i],peers=edge[r,i],prob=prob[r],opts=opts[r],pick=pick[r,:,i],true=true[r,i]))
            if h==len(groups):extra.append((loss[a].mean(0),cases))
            else:costs.append(loss[a].mean(0));samples.extend(cases)
    for v,cases in extra:costs.append(v);samples.extend(cases)
    cost=np.array(costs)
    return dict(seed=k,cost=cost,loss=losses,samples=samples,win=cost[[0,1,2,8,10],0,0]<cost[[0,1,2,8,10],0,1])
def estimate(rows):
    a=np.array([r['cost'] for r in rows]);d=np.random.default_rng([612,2]).integers(0,12,(50000,12));effects=[]
    for j in [0,1,8]:
        v=a-a[...,[j]]
        def band(x):return np.quantile(x[d].mean(1),[.025,.975],axis=0)
        lo,hi=np.stack([band(u) for u in v.transpose(1,0,2,3)],1)
        effects.append(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1))
    return [dict(cost=a.mean(0),effects=effects)]
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
