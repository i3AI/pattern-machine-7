from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r582.route import route
images=importlib.import_module('experiments.581.source').load()[0]
lag=np.repeat([4,8,4],1024)
def data(k,d):
    if not d:
        z=images[k]/255
        z[1024:2048]=z[1024:2048].reshape(2,512,196).transpose(1,0,2).reshape(1024,196).copy()
        return z
    rng=np.random.default_rng([582,k]);u=rng.normal(size=(3072,8))
    for i in range(4,len(u)):u[i]=.93*u[i-lag[i]]+np.sqrt(1-.93**2)*u[i]
    return (.5+u@rng.normal(size=(8,196))*(.12/np.sqrt(8))+rng.normal(0,.1,(3072,196))).clip(0,1)
windows=[(512,1024),(1024,1280),(1536,2048),(2048,2304),(2560,3072)]
groups=[np.arange(a,b) for a,b in windows]
groups.append(np.concatenate(groups[::2]))
def run(k,d):
    x=data(k,d);loss=np.zeros((len(x),6));sel=np.zeros(len(x),int);samples=[];trace=[]
    for t,l,b,j,late,risk in route(x):
        tgt=x[t:t+32,56:]
        preds=np.stack([b[:,j],l,b.mean(1),b[:,3],b[:,lag[t]-1],late],1)
        out=.75*l[:,None]+.25*preds
        loss[t:t+32]=np.mean((out-tgt[:,None])**2,2)
        sel[t:t+32]=j+1;trace.append(risk)
    # Replay only selected examples after finding worst losses.
    ids=[i for a,g in enumerate(groups[:5]) for i in (g[0],g[np.argmax(loss[g,0]-loss[g,1])])]
    for t,l,b,j,late,risk in route(x):
        for i in ids:
            if t<=i<t+32:
                m=i-t;v=l[m]
                p=np.stack([b[m,j],v,b[m].mean(0),b[m,3],b[m,lag[i]-1],late[m]])
                samples.append(dict(t=i,actual=x[i],past=x[i-13:i][::-1],bank=b[m],risk=risk,out=.75*v+.25*p,chosen=j+1,truth=lag[i]))
    cost=np.array([loss[g].mean(0) for g in groups])
    return dict(seed=k,domain=d,loss=loss[96:],sel=sel[96::32],trace=trace,cost=cost,accuracy=[np.mean(sel[g]==lag[g]) for g in groups],samples=samples,win=[cost[-1,0]<cost[-1,j] for j in [1,2]])
def estimate(rows):
    draws=np.random.default_rng([582,2]).integers(0,12,(50000,12))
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
    rows=[run(k,d) for d in (0,1) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

