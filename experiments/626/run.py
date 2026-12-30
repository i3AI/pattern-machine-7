from pathlib import Path
import sys,importlib,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r626.local import *
world=importlib.import_module('experiments.529.run').world
def run(k):
    y,_=world(k);scores=[];samples=[];worst=-np.inf
    for t,p,x,V,a,b,W in stream(y):
        if t<576 or t%24>15:continue
        target=targets(y,t+5,4,corners).reshape(49,4)
        err=((p-target)**2).mean(-1)
        scores.append(err.mean(1))
        d=err[0]-err[4];i=d.argmax()
        if t in [579,963,1155] or d[i]>worst:
            s=dict(t=t,i=i,frames=y[t-3:t+1],future=y[t+5],x=x[i],target=target[i],pred=p[:,i],child=x[i].reshape(8,8)@a,varChild=x[i].reshape(8,8)@b,code=[x[i]@v for v in V],cost=err.mean(1))
            if t in [579,963,1155]:samples.append(s)
            if d[i]>worst:worst=d[i];failure=s
    scores=np.array(scores)
    cost=np.stack([g.mean(0) for g in [scores[:64],scores[64:96],scores[96:],scores]])
    return dict(k=k,cost=cost,samples=samples+[failure],win=cost[:,0]<cost[:,4]),scores
def stats(rows):
    a=np.stack([r['cost'] for r in rows]);idx=np.random.default_rng([626,2]).integers(0,12,(50000,12))
    out=[]
    for period in a.transpose(1,0,2):
        x=period-period[:,0:1]
        lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    rows,scores=zip(*(run(k) for k in range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for name,value in [('results',rows),('estimates',stats(rows))]:
        (here/(name+'.json')).write_text(json.dumps(value,default=lambda v:v.tolist(),allow_nan=False))
