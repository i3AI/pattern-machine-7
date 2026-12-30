from pathlib import Path
import sys,numpy as np,json,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r613.learn import complete
from pm7.integrated.r610.continuous import network
src=importlib.import_module('experiments.605.run')
other=importlib.import_module('experiments.609.run')
loaded=json.load(open(here.parent/'612'/'results.json'))
def run(k):
    z,q,_,_=src.source(k);zz,_,qq=other.world(k)
    costs=[None]*13;samples=[None]*26;losses=[];diagnosis=[None]*13;counts=[]
    for mode,(x,u) in enumerate([(z,q),(zz,qq)]):
        rng=np.random.default_rng([612,k,mode]);order=np.stack([rng.permutation(8) for _ in u])
        pad=x if mode else np.vstack([x,x[-1:]])
        edge=np.concatenate([r[1][:,0]>0 for r in network(pad)])
        res=[complete(x,j,edge,order) for j in range(3)]
        p=np.concatenate([a for a,b in res],1)
        t=np.arange(192,len(u));y=x[t+1];hidden=order[t,4:]
        pick=np.einsum('tisd,tmid->tmis',u[t],p).argmax(-1)
        true=np.einsum('tisd,tid->tis',u[t],y)
        err=((p-y[:,None])**2).mean(-1)
        reg=true.max(-1)[:,None]-np.take_along_axis(true[:,None],pick[...,None],axis=-1)[...,0]
        loss=np.stack([np.take_along_axis(v,hidden[:,None],axis=2).mean(2) for v in (err,reg)],1)
        loss=np.concatenate([loss,np.array(loaded[k]['loss'][mode])[:,:,:2]],2)
        losses.append(loss)
        if not mode:
            dom=np.where(t//192%2,2,(t//384+k)%2)
            groups=[np.flatnonzero((dom==i)&(t%192<limit)&(t>=960)) for limit in (191,16) for i in range(3)]
        else:groups=[np.arange(l-192,r-192) for l,r in [(960,1024),(1024,1088),(1088,2048),(2048,2112),(2112,3072)]]
        counts.append(res[0][1][3])
        for h,a in list(enumerate(groups,mode*6))+[(11+mode,np.arange(320,576))]:
            costs[h]=loss[a].mean(0);diagnosis[h]=[]
            for _,(o,b,w,n,g) in res:
                ticks=t[a];v=w[ticks]
                best=o[ticks[:,None],v,np.arange(8)]
                diagnosis[h].append(dict(wins=np.bincount(v.flatten(),minlength=8),mass=b[ticks].mean((0,1)),best=((best-y[a])**2).mean()))
            for j,v in enumerate([-np.arange(len(a)*4).reshape(len(a),4),np.take_along_axis(err[a,0]-err[a,1],hidden[a],axis=1)]):
                l,r=np.unravel_index(v.argmax(),v.shape);i=hidden[a[l],r];m=a[l];tick=t[m]
                gates=[dict(opts=o[tick,:,i],prob=b[tick,i],n=n[tick],gain=g[tick,0,i],win=w[tick,order[tick,:4]]) for _,(o,b,w,n,g) in res]
                samples[2*h+j]=dict(t=tick,site=i,x=x[tick-1:tick+1],target=y[m,i],pred=p[m,:,i],visible=order[tick,:4],seen=y[m,order[tick,:4]],peers=edge[m,i],gates=gates,pick=pick[m,:,i],true=true[m,i])
    cost=np.array(costs)
    return dict(seed=k,cost=cost,loss=losses,counts=counts,diagnosis=diagnosis,samples=samples,win=cost[[0,1,2,8,10],0,0]<cost[[0,1,2,8,10],0,1])
def estimate(rows):
    a=np.array([r['cost'] for r in rows]);d=np.random.default_rng([613,2]).integers(0,12,(50000,12));effects=[]
    for j in [0,5,9]:
        v=a-a[...,[j]]
        def band(x):return np.quantile(x[d].mean(1),[.025,.975],axis=0)
        lo,hi=np.stack([band(u) for u in v.transpose(1,0,2,3)],1)
        effects.append(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1))
    return [dict(cost=a.mean(0),effects=effects)]
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
