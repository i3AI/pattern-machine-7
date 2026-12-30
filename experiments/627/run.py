from pathlib import Path
import sys,importlib,json,numpy as np
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r627.credit import *
world=importlib.import_module('experiments.534.run').world
def groups(k):
    a=np.arange(192).reshape(6,32);d=a[k%2::2];w=a[1-k%2::2]
    return [*d,*w,d[1:].ravel(),w[1:].ravel()]
def run(k):
    y=world(k);z=4*(y-.5);scores=[];samples=[];worst=-np.inf
    for t,p,x,L,U,F in stream(z,k):
        if t%24>15:continue
        truth=[low(z,t),targets(z,t+2,4,sides).reshape(-1,4),targets(z,t+5,4,corners).reshape(-1,4)]
        e=[((a-b)**2).mean(-1)/16 for a,b in zip(p,truth)]
        scores.append(np.concatenate([a.mean(1) for a in e]))
        d=e[2][0]-e[2][2];j=d.argmax()
        if t%192==3 or (t>=384 and d[j]>worst):
            s=dict(t=t,j=j,frames=y[t-3:t+1],future=y[t+5],x=x[j],child=[u[8*j:8*j+8] for u in L],code=[u[j] for u in U],out=[a[:,h]/4+.5 for a,h in zip(p,[8*j,j,j])],target=[a[h]/4+.5 for a,h in zip(truth,[8*j,j,j])],firstW=F[0].W)
            if t%192==3:samples.append(s)
            if t>=384 and d[j]>worst:failure=s;worst=d[j]
    a=np.stack(scores);cost=np.stack([a[g].mean(0) for g in groups(k)])
    return dict(k=k,cost=cost,samples=samples+[failure],win=cost[6:,11]<cost[6:,13]),a
def stats(rows):
    a=np.stack([r['cost'] for r in rows])
    idx=np.random.default_rng([627,2]).integers(0,12,(50000,12))
    out=[]
    for i in [6,7]:
        v=a[:,i];d=v-v[:,[0]*4+[4]*7+[11]*7]
        q=v[:,[0]*4+[4]*7+[11]*7]-v[:,[3]*4+[7]*7+[14]*7]
        x=np.column_stack([d,q[:,[0,4,11]]])
        lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
