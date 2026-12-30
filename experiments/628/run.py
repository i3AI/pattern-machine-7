from pathlib import Path
import sys,importlib,json,numpy as np
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r628.returning import *
src=importlib.import_module('experiments.627.run')
def run(k):
    y=src.world(k);samples=[];scores=[];worst=-np.inf
    for t,out,target,guess,bits,mask,q,h,p,W,fast,label in stream(4*(y-.5),k):
        if t%24>15:continue
        e=((out-target)**2).mean(-1)/16
        b=((guess-bits)**2)[:,mask].mean(1)
        scores.append(np.r_[e.mean((1,2)),b,((fast-label)**2).mean()/16])
        a=e[0]-e[4];j,l=np.unravel_index(a.argmax(),a.shape)
        if t%192==3 or (t>=384 and a[j,l]>worst):
            s=dict(t=t,j=j,l=l,frames=y[t-3:t+1],future=y[t+3],recent=y[t+1:t+3],q=q.reshape(49,8,4)[j],h=[v[j] for v in h],p=p[:,j,l],W=W,bits=bits[j,l],mask=mask[j,l],guess=guess[:,j,l],pred=out[:,j,l]/4+.5,target=target[j,l]/4+.5)
            if t%192==3:samples.append(s)
            if t>=384 and a[j,l]>worst:worst=a[j,l];failure=s
    a=np.stack(scores);cost=np.stack([a[g].mean(0) for g in src.groups(k)])
    return dict(k=k,cost=cost,samples=samples+[failure],win=cost[6:,0]<cost[6:,4]),a
def stats(rows):
    a=np.stack([r['cost'] for r in rows]);idx=np.random.default_rng([628,2]).integers(0,12,(50000,12))
    out=[]
    for v in a[:,6:,:16].transpose(1,0,2):
        x=v-v[:,[0]*11+[11]*5]
        lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
