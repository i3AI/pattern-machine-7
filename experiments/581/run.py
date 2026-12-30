from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r581.expect import evaluate
import importlib
source=importlib.import_module("experiments.581.source")
load,schedule=source.load,source.schedule
images,meta=load()
def run(k,h):
    x=images[k]/255;y,cycle=schedule(k);w=h*14
    assert np.array_equal(y,meta['labels'][k])
    follow=np.empty(10,int);follow[cycle]=np.roll(cycle,-1)
    valid=y[1024:]==follow[y[1020:-4]]
    loss=[];alpha=[];samples={};best={};last=None
    for t,out,scores,p,shift,a,theta,P in evaluate(x,y,w):
        previous=last;last=P
        if t<1024:continue
        errors=np.mean((out-x[t:t+32,None,w:])**2,2)
        loss.append(np.stack([errors,scores.argmax(2)!=y[t:t+32,None]],1))
        alpha.append(a)
        for r in range(32):
            l=t+r;ok=bool(valid[l-1024])
            for j,val in enumerate([-l,errors[r,0]-errors[r,1],errors[r,1]-errors[r,0]]):
                if val>best.get((ok,j),-np.inf):
                    best[ok,j]=val
                    samples[ok,j]=dict(t=l,actual=x[l],old=x[l-4],previous=x[l-1],prior=p[r],shift=shift[r],code=x[l-4,w:]@(P if r>=3 else previous),weights=a[r],theta=theta,out=out[r],scores=scores[r],label=y[l],expected=follow[y[l-4]])
    loss=np.vstack(loss);alpha=np.vstack(alpha)
    groups=[np.ones(len(valid),bool),valid,~valid]
    cost=np.vstack([loss[g].mean(0) for g in groups])
    return dict(seed=k,height=h,loss=loss,counts=[g.sum() for g in groups],weights=[alpha[g].mean(0) for g in groups],cost=cost,samples=[samples[b,j] for b in (True,False) for j in range(3)],win=[cost[i,0]<cost[i,1] for i in (0,1)])

def estimate(rows):
    draws=np.random.default_rng([581,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,1,3,6,7]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    rows=[run(k,d) for d in (4,7) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

