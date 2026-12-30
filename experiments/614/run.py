from pathlib import Path
import sys,numpy as np,json,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r614.private import issue
src=importlib.import_module('experiments.609.run')
def data(k):
    z,g,q=src.world(k);r=np.random.default_rng([614,k])
    A=np.stack([np.linalg.qr(r.normal(size=(8,8)))[0] for _ in range(8)])
    perm=np.array([np.r_[r.permutation(6),6,7] for _ in range(8)])
    s=np.random.default_rng([609,k]);s.permutation(8)
    tags=s.integers(3,size=(192,2))[np.arange(3072)[:,None]//16,g]
    m=np.random.default_rng([612,k,1]);order=np.stack([m.permutation(8) for _ in tags])
    return np.einsum('tij,ijd->tid',z,A),q@A,g,order,tags,perm
def run(k):
    z,q,g,order,tags,perm=data(k);hidden=order[:,4:];samples={};loss=[];rate=[];best=[]
    groups=[(960,1024),(1024,1088),(1088,2048),(2048,2112),(2112,3072),(512,768)]
    for t,(p,b,o,e,T) in enumerate(issue(z,perm,order,g,tags)):
        if t<512:continue
        y=z[t+1];v=order[t,:4];h=hidden[t]
        true=(q[t]@y[...,None])[...,0];act=(q[t]@p[...,None])[...,0].argmax(-1)
        reg=true.max(-1)-true[np.arange(8),act];err=((p-y)**2).mean(2)
        loss.append(np.stack([err[:,h].mean(1),reg[:,h].mean(1)]))
        rate.append((e&(g[t,:,None]==g[t])).sum()/24)
        best.append(((o[h]-y[h,None])**2).mean(-1).min(1).mean())
        for j,(l,r) in enumerate(groups):
            if l<=t<r:
                for a,d in enumerate([np.full(4,-t),err[0,h]-err[1,h]]):
                    m=d.argmax();i=h[m];val=d[m]
                    if (j,a) not in samples or val>samples[j,a]['val']:
                        samples[j,a]=dict(val=val,t=t,site=i,x=z[t-1:t+1],visible=v,seen=y[v],prob=b,opts=o,peers=e[i],target=y[i],pred=p[:,i],pick=act[:,i],true=true[i],tables=T[i,v],group=g[t])
    sl=[slice(l-512,r-512) for l,r in groups]
    cost=np.stack([np.mean(loss[s],0) for s in sl])
    return dict(seed=k,cost=cost,loss=loss,rate=[np.mean(rate[s]) for s in sl],best=[np.mean(best[s]) for s in sl],samples=[samples[j,a] for j in range(6) for a in range(2)],win=cost[[2,4,5],0,0]<cost[[2,4,5],0,1])
def estimate(rows):
    a=np.array([r['cost'] for r in rows]);d=np.random.default_rng([614,2]).integers(0,12,(50000,12));effects=[]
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
