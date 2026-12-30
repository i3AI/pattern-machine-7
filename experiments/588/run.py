from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r588.send import models,lift
def world(k,D):
    r=np.random.default_rng([588,k,D])
    Q=np.stack([np.linalg.qr(r.normal(size=(D,D)))[0] for _ in range(2)])
    R=np.stack([np.linalg.qr(r.normal(size=(D,8)))[0] for _ in range(2)])
    W=r.normal(size=(16,4))/4
    z=r.normal(size=(32768+2048,2,D));z[:,:,4:]*=1.3
    y=lift(z[:,:,:4])[:,8:]@W
    x=np.stack([z[:,j]@Q[j] for j in range(2)],1)+r.normal(0,.25,z.shape)
    return x[:32768],y[:32768]+r.normal(0,.1,(32768,4)),R,Q.transpose(0,2,1)[:,:,:4],x[32768:],y[32768:].reshape(128,16,4),r.normal(size=(128,4))
def run(k,D):
    x,y,R,G,v,truth,g=world(k,D);rows=[]
    dist=np.mean((truth-g[:,None])**2,2)
    for n in [2048,32768]:
        codes=[];out=[];angles=[]
        for P,M in models(x[:n],y[:n],R,G):
            u=np.einsum('bjd,jdf->bjf',v,P)
            out.append((lift(u)@M).reshape(128,16,4));codes.append(u.reshape(128,16,2,4))
            angles.append(np.sum((G.transpose(0,2,1)@P)**2,(1,2))/4)
        out=np.stack(out+[truth],axis=1)
        ids=((out-g[:,None,None])**2).mean(3).argmin(2)
        reg=dist[np.arange(128)[:,None],ids]-dist.min(1)[:,None]
        err=((out-truth[:,None])**2).mean((2,3))
        cost=np.stack([reg.mean(0),err.mean(0)])
        samples=[dict(t=i,menu=np.arange(32).reshape(16,2),goal=g[i],dims=4,actual=truth[i],preds=out[i],codes=[u[i] for u in codes],inputs=v[16*i:16*i+16],choices=ids[i],regret=reg[i]) for i in (0,reg[:,0].argmax())]
        rows.append(dict(seed=k,D=D,n=n,cost=cost,reg=reg,error=err,angles=angles,samples=samples,choices=ids,win=[cost[0,0]<cost[0,j] for j in [1,2,3]]))
    return rows
def estimate(rows):
    draws=np.random.default_rng([588,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,4]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    lives=[run(k,d) for d in (12,48) for k in range(12)]
    rows=[r[j] for i in (0,12) for j in (0,1) for r in lives[i:i+12]]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

