from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r583.recall import recall
source=importlib.import_module('experiments.582.run')
def data(k):
    x=np.array([source.data(k,d) for d in (k%2,1-k%2)])
    return x.reshape(2,3,1024,196).transpose(1,0,2,3).reshape(-1,196)
def groups(k,d):
    return [np.arange(i+a,i+b) for i in range(1024*((k+d)%2),6144,2048) for a,b in [(128 if i<1024 else 0,256),(512,1024)]]
def run(k):
    x=data(k);loss=np.zeros((6144,6));selected=[];lags=[]
    for t,out,w,j,_,_ in recall(x):
        loss[t:t+32]=np.mean((out-x[t:t+32,None,56:])**2,2);selected.append(w);lags.append(j)
    ids={}
    for d in (0,1):
        for g in groups(k,d):
            for i in [g[0],g[np.argmax(loss[g,0]-loss[g,1])]]:ids[i]=d
    samples={}
    for t,out,w,j,c,o in recall(x):
        for i in ids:
            if t<=i<t+32:
                samples[i]=dict(t=i,actual=x[i],past=x[i-12:i][::-1],out=out[i-t],chosen=w,live=j,old=o,bank=[(a,b,r,p[i-t]) for a,b,r,p in c])
    result=[]
    for d in (0,1):
        gs=groups(k,d);cost=np.array([loss[g].mean(0) for g in gs])
        result.append(dict(seed=k,domain=d,cost=cost,loss=loss[96:] if not d else [],sel=selected,lags=lags,samples=[samples[i] for g in gs for i in [g[0],g[np.argmax(loss[g,0]-loss[g,1])]]],win=[cost[4,0]<cost[4,j] for j in [1,3]]))
    return result
def estimate(rows):
    draws=np.random.default_rng([583,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,2]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    lives=[run(k) for k in range(12)]
    rows=[r[d] for d in (0,1) for r in lives]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

