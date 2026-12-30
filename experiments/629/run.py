from pathlib import Path
import sys,importlib,json,numpy as np
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r629.loop import *
src=importlib.import_module('experiments.627.run')
def run(k):
    y=src.world(k);z=4*(y-.5);samples=[];scores=[];worst=-np.inf
    for t,p,q,c,h,alt,paths in stream(z,k):
        if t%24>15:continue
        truth=low(z,t)
        err=((p-truth)**2).mean(2)/16
        scores.append(np.r_[err.mean(1),((c-q)**2).mean((1,2)),(alt!=q[0]).mean()])
        a=err[0]-err[1];i=a.argmax();j=i//8
        if t%192==3 or (t>=384 and a[i]>worst):
            s=dict(t=t,j=j,l=i%8,frames=y[t-3:t+1],future=y[t-1+2*int(i%8>=4)],x=inputs(z,t)[j],c=c[:,i],allbits=q.reshape(6,49,8,4)[:,j],code=[paths[v].code[j] for v in (0,1,3)],next=h[:,j],alt=alt[i],pred=p[:,i]/4+.5,target=truth[i]/4+.5)
            if t%192==3:samples.append(s)
            if t>=384 and a[i]>worst:failure=s;worst=a[i]
    scores=np.stack(scores);cost=np.stack([scores[g].mean(0) for g in src.groups(k)])
    return dict(k=k,cost=cost,win=cost[6:,0]<cost[6:,1],samples=samples+[failure]),scores
def stats(rows):
    a=np.stack([r['cost'] for r in rows]);idx=np.random.default_rng([629,2]).integers(0,12,(50000,12))
    out=[]
    for v in a[:,6:,:7].transpose(1,0,2):
        x=np.column_stack([v-v[:,:1],v[:,2]-v[:,1]])
        lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
