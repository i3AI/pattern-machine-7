from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r609.edges import network
def world(k):
    g=np.random.default_rng([603,k]);W=np.stack([np.linalg.qr(g.normal(size=(8,8)))[0] for _ in range(3)])
    r=np.random.default_rng([609,k]);order=r.permutation(8)
    group=np.tile((order>=4).astype(int),(3072,1));group[1024:2048]^=(order%4<2).astype(int)
    rules=r.integers(3,size=(192,2))[np.arange(3072)[:,None]//16,group]
    z=[r.normal(size=(8,8))]
    for i,n in enumerate(r.normal(size=(3072,8,8))):z.append(.98*np.einsum('ij,ijk->ik',z[-1],W[rules[i]])+np.sqrt(1-.98**2)*n)
    q=r.normal(size=(3072,8,8,8));q/=np.linalg.norm(q,axis=-1,keepdims=True)
    return np.array(z),group,q
def run(k):
    z,group,q=world(k);p,a,b,c=map(np.concatenate,zip(*network(z,group)))
    t=np.arange(192,3069);p=p[:len(t)];y=np.stack([z[t+1],z[t+3]],1)
    pick=np.einsum('tisd,thmid->thmis',q[t],p).argmax(-1)
    true=np.einsum('tisd,thid->this',q[t],y)
    err=((p-y[:,:,None])**2).mean(-1)
    reg=true.max(-1)[:,:,None]-np.take_along_axis(true[:,:,None],pick[...,None],axis=-1)[...,0]
    loss=np.stack([err.mean(-1),reg.mean(-1)],2)
    hit=((a[:len(t),:3]>0)&(a[:len(t),5:6]>0)).sum((2,3))/24-1/3
    groups=[np.flatnonzero((t>=i)&(t<j)) for i,j in [(512,1024),(1024,1088),(1088,2048),(2048,2112),(2112,3069)]]
    cost=np.stack([loss[g].mean(0) for g in groups]);samples=[]
    for g in groups:
        for v in [-np.arange(len(g)*8).reshape(len(g),8),err[g,0,0]-err[g,0,4]]:
            h,i=np.unravel_index(v.argmax(),v.shape);r=g[h];u=t[r]
            samples.append(dict(t=u,site=i,x=z[u-4:u+1],target=y[r,:,i],pred=p[r,:,:,i],weights=a[r,:,i],code=b[r,:,i],local=c[r],pick=pick[r,:,:,i],true=true[r,:,i]))
    return dict(seed=k,cost=cost,loss=loss,hit=hit,rate=[hit[g].mean(0) for g in groups],samples=samples,win=cost[::2,0,0,0]<cost[::2,0,0,4])
def estimate(rows):
    a=np.array([r['cost'] for r in rows]);d=np.random.default_rng([609,2]).integers(0,12,(50000,12));effects=[]
    for j in [0,1,5]:
        v=a-a[...,[j]]
        def band(x):return np.quantile(x[d].mean(1),[.025,.975],axis=0)
        lo,hi=np.stack([band(u) for u in v.transpose(1,0,2,3,4)],1)
        effects.append(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1))
    return [dict(cost=a.mean(0),effects=effects)]
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
