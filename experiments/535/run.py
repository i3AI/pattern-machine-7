from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r535.horizons import network
sys.path.insert(0,str(here.parent/'525'))
from source import load
images,_=load()
import importlib
world=importlib.import_module('experiments.534.run').world
def split(k):
    a=np.arange(192).reshape(6,32)
    d,w=a[k%2::2],a[1-k%2::2]
    return [*d,*w,d[1:].ravel(),w[1:].ravel(),d[1:,:4].ravel(),w[1:,:4].ravel()]
def run(k):
    y=world(k);values=[];samples=[];worst=-1
    for t,levels in network(y,k):
        if t%24 not in (4,8,12,16):continue
        cost=np.array([((p-y[t+h])**2).mean((1,2)) for h,(p,u,w) in zip((1,3,7),levels)])
        values.append(cost)
        e=dict(t=t,x=y[t-3:t+1],levels=[dict(out=p,upper=u,weights=w,target=y[t+h],cost=loss) for h,(p,u,w),loss in zip((1,3,7),levels,cost)])
        if t%192==12:samples.append(e)
        if t>=384 and cost[2,0]-cost[2,1]>worst:worst=cost[2,0]-cost[2,1];fail=e
    cost=np.concatenate([np.array(values)[g].mean(0) for g in split(k)])
    return dict(seed=k,cost=cost,values=values,samples=samples[k%2::2]+samples[1-k%2::2]+[fail],win=cost[[20,23],0]<cost[[20,23],1])
def estimate(rows):
    idx=np.random.default_rng([535,2]).integers(0,12,(50000,12))
    def stat(v):
        lo,hi=np.quantile(v[idx].mean(1),[.025,.975])
        return [v.mean(),lo,hi,int(sum(v>0)),v.min(),int(v.argmin())]
    c=np.array([r['cost'] for r in rows])
    return dict(cost=c.mean(0),effects=[[stat(100*(1-x[:,0]/v)) for v in x.T] for x in c.transpose(1,0,2)])
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))




