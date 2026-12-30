from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r530.feedback import receive
world=importlib.import_module('experiments.529.run').world
def run(k):
    y,_=world(k);values=[];samples=[];worst=-1
    for t,u,p,w in receive(y,k):
        if t%24 not in (4,8,12,16):continue
        loss=((p-y[t+7])**2).mean((1,2))
        values.append(loss)
        e=dict(t=t,x=y[t],prev=y[t-1],u=u,out=p,w=w,target=y[t+7],cost=loss)
        if t in (436,584,968,1160):samples.append(e)
        if 576<=t<960 and loss[0]-loss[-1]>worst:worst=loss[0]-loss[-1];fail=e
    a=np.array(values)
    cost=np.stack([v.mean(0) for v in [a,a[:96],a[96:160],a[160:192],a[192:],a[96:]]])
    return dict(seed=k,values=a,cost=cost,samples=samples+[fail],win=cost[-1,:5]<cost[-1,-1])
def estimate(rows):
    idx=np.random.default_rng([530,2]).integers(0,12,(50000,12))
    def stat(v):
        lo,hi=np.quantile(v[idx].mean(1),[.025,.975])
        return [v.mean(),lo,hi,int(sum(v>0)),v.min(),int(v.argmin())]
    c=np.array([r['cost'] for r in rows])
    return dict(cost=c.mean(0),effects=[[[stat(100*(1-x[:,i]/v)) for v in x.T] for i in (0,1,4)] for x in c.transpose(1,0,2)])
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

