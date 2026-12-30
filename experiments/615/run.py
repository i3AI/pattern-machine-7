from pathlib import Path
import sys,numpy as np,json,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r615.life import forecast
src=importlib.import_module('experiments.614.run')
vis=importlib.import_module('experiments.605.run')
def data(k):
    z,q,g,order,_,perm=src.data(k)
    b,u,_,_=vis.source(k)
    r=np.random.default_rng([614,k]);A=np.stack([np.linalg.qr(r.normal(size=(8,8)))[0] for _ in range(8)])
    b=np.einsum('tij,ijd->tid',b,A);u=u@A
    rng=np.random.default_rng([612,k,0]);mask=np.stack([rng.permutation(8) for _ in u])
    return (z,q,order),(b,u,mask),g,perm
def run(k):
    a,b,g,perm=data(k)
    def join(x,y):return np.concatenate([x[:1536],y[:1152],x[1536:],y[1152:]])
    def pad(x):return np.concatenate([x,x[-1:]])
    z=join(a[0],b[0]);q=join(pad(a[1]),pad(b[1]));mask=join(pad(a[2]),pad(b[2]))
    def collect(y,o):
        return tuple(map(np.stack,zip(*[(p,B,O,e) for p,B,O,e,T in forecast(y,perm,o)])))
    pa,ba,oa,ea=collect(a[0],a[2]);pb,bb,ob,eb=collect(b[0],b[2])
    ip,ib,io=[join(pad(x),pad(y))[:-1] for x,y in [(pa, pb),(ba,bb),(oa,ob)]]
    p,B,O,E=collect(z,mask)
    p=np.concatenate([p,ip[:,:2],z[:-1,None]],1);y=z[1:]
    pick=np.einsum('tisd,tmid->tmis',q[:-1],p).argmax(-1)
    true=np.einsum('tisd,tid->tis',q[:-1],y)
    err=((p-y[:,None])**2).mean(-1)
    reg=true.max(-1)[:,None]-np.take_along_axis(true[:,None],pick[...,None],axis=-1)[...,0]
    def extract(v):return np.take_along_axis(v,mask[:-1,None,4:],axis=2)
    loss=np.stack([extract(v).mean(2) for v in (err,reg)],1)
    best=extract(np.stack([((o-y[:,:,None])**2).mean(-1).min(2) for o in (O,io)],1)).mean(2)
    group=join(pad(g),np.zeros((len(b[0]),8),int))[:-1]
    hit=(E&(group[:,:,None]==group[:,None,:])).sum((1,2))/24
    groups=[np.arange(1088,1535),np.arange(1536,1600)+1152,np.arange(1600,2048)+1152,np.arange(2048,2112)+1152,np.arange(2112,3072)+1152]
    t=np.arange(1152,2303);dom=np.where(t//192%2,2,(t//384+k)%2)
    groups+=[t[(dom==d)&(t%192<limit)]+3073 for limit in (191,16) for d in range(3)]
    groups.append(np.array([j+1536 for j in range(384,1151) if j%192<191]))
    samples=[];diff=extract(err[:,[0,1]])
    for ids in groups:
        for v in [-np.arange(len(ids)*4).reshape(-1,4),diff[ids,0]-diff[ids,1]]:
            l,j=np.unravel_index(v.argmax(),v.shape);r=ids[l];i=mask[r,4+j];u=mask[r,:4]
            samples.append(dict(t=r,site=i,x=z[r-1:r+1],visible=u,seen=y[r,u],prob=B[r],opts=O[r],peers=E[r,i],target=y[r,i],pred=p[r,:,i],pick=pick[r,:,i],true=true[r,i],isolated=ib[r,i],other=io[r,i]))
    cost=np.array([loss[h].mean(0) for h in groups])
    return dict(seed=k,cost=cost,loss=loss,rate=[hit[h].mean() for h in groups[:5]],best=[best[h].mean(0) for h in groups],samples=samples,win=cost[[2,4,5,6,7],0,0]<cost[[2,4,5,6,7],0,1])
def estimate(rows):
    a=np.array([r['cost'] for r in rows]);d=np.random.default_rng([615,2]).integers(0,12,(50000,12));effects=[]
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
