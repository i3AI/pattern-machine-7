from pathlib import Path
import sys,numpy as np,json,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r611.grow import grow
src=importlib.import_module('experiments.605.run')
other=importlib.import_module('experiments.609.run')
def run(k):
    z,q,G,H=src.source(k)
    zz,_,qq=other.world(k)
    costs=[];means=[];samples=[];losses=[];weights=[];early=[]
    for mode,(x,u) in enumerate([(z,q),(zz,qq)]):
        pred=np.stack([r[0][0] for r in src.stream(x,G,H)])
        early.append(np.mean((pred[:960]-x[1:961])**2,(1,2)))
        pad=np.vstack([x,x[-1:]]) if not mode else x
        p,w,a,c,d=map(np.stack,zip(*grow(pad,pred)))
        t=np.arange(960,len(pred));y=x[t+1]
        pick=np.einsum('tisd,tmid->tmis',u[t],p).argmax(-1)
        true=np.einsum('tisd,tid->tis',u[t],y)
        err=((p-y[:,None])**2).mean(-1)
        reg=true.max(-1)[:,None]-np.take_along_axis(true[:,None],pick[...,None],axis=-1)[...,0]
        loss=np.stack([err.mean(2),reg.mean(2)],1)
        losses.append(loss);weights.append(w)
        if not mode:
            dom=np.where(t//192%2,2,(t//384+k)%2)
            groups=[np.flatnonzero((dom==i)&(t%192<limit)) for limit in (191,16) for i in range(3)]
        else:groups=[np.arange(l-960,r-960) for l,r in [(960,1024),(1024,1088),(1088,2048),(2048,2112),(2112,3072)]]
        for g in groups:
            costs.append(loss[g].mean(0));means.append(w[g].mean(0))
            for v in [-np.arange(len(g)*8).reshape(len(g),8),err[g,0]-err[g,1]]:
                h,i=np.unravel_index(v.argmax(),v.shape);r=g[h];j=t[r]
                samples.append(dict(t=j,site=i,x=x[j-4:j+1],target=y[r,i],pred=p[r,:,i],gate=w[r],peers=a[r,i],code=c[r],corr=d[r,:,i],pick=pick[r,:,i],true=true[r,i]))
    cost=np.array(costs)
    return dict(seed=k,cost=cost,loss=losses,early=early,weights=weights,means=means,samples=samples,win=cost[[0,1,2,8,10],0,0]<cost[[0,1,2,8,10],0,1])
def estimate(rows):
    a=np.array([r['cost'] for r in rows]);d=np.random.default_rng([611,2]).integers(0,12,(50000,12));effects=[]
    for j in [0,1,4]:
        v=a-a[...,[j]]
        def band(x):return np.quantile(x[d].mean(1),[.025,.975],axis=0)
        lo,hi=np.stack([band(u) for u in v.transpose(1,0,2,3)],1)
        effects.append(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1))
    return [dict(cost=a.mean(0),effects=effects)]
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
