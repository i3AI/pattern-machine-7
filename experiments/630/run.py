from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,sys,importlib,json
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r630.motion import *
src=importlib.import_module('experiments.529.run')
def run(k):
    y,visits=src.world(k)
    x,examples,counts=features(y,k)
    truth=np.stack([np.array([any(np.array_equal(d,v[-2:]) for v in visit) for d in directions]) for visit in visits])
    p=np.stack([read(v,truth) for v in x],1)
    val=np.stack([measure(s,b) for s,b in zip(p,truth)])
    part=[np.arange(24,40),np.arange(40,48),np.arange(48,60)]
    cost=np.stack([val[a].mean(0) for a in part])
    cases=[]
    for ids in part:
        for i in [ids[0],ids[(val[ids,0,4]-val[ids,0,3]).argmax()]]:
            cases.append(dict(visit=i,frames=y[i*24:i*24+4],features=[a[i] for a in x],truth=truth[i],pred=p[i],**examples[i]))
    return dict(k=k,cost=cost,samples=cases,win=cost[:,0,3]>cost[:,0,4]),dict(pred=p,truth=truth,values=val,counts=counts,delta=x[7],align=x[8])
def stats(rows):
    idx=np.random.default_rng([630,2]).integers(0,12,(50000,12))
    m=np.array([r['cost'] for r in rows])[:,0,0]
    out=[]
    for j in [0,3]:
        v=m[:,j:j+1]-np.column_stack([m,np.full(12,.5)])
        lo,hi=np.percentile(v[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],1))
    return np.array(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,raw=zip(*pool.map(run,range(12)))
    for name in raw[0]:np.save(here/(name+'.npy'),np.stack([r[name] for r in raw]))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
