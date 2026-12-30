from pathlib import Path
import json,sys,importlib,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r594.teach import patches,predict
old=importlib.import_module('experiments.534.run')
def tile(y):return y.reshape(-1,14,2,14,2).transpose(0,1,3,2,4).reshape(-1,196,4)
def image(z):return z.reshape(-1,14,14,2,2).transpose(0,1,3,2,4).reshape(-1,28,28)
def groups(k):return [np.arange(i*64,(i+1)*64)-128 for i in [2+k%2,3-k%2,4+k%2,5-k%2]]
def run(k):
    frames=old.world(k).reshape(-1,3,28,28);v=frames-.5
    x=patches(v[:,:2]).reshape(384,2,196,12).transpose(0,2,1,3)
    y=tile(v[:,2]);b=y.mean(2).reshape(-1,14,14);b[256:]=np.roll(b[256:],4,axis=2)
    rng=np.random.default_rng([594,k]);order=np.stack([rng.permutation(196) for i in range(384)])
    R=np.stack([np.linalg.qr(rng.normal(size=(12,8)))[0] for i in range(2)])
    loss=[];accept=[];teacher=[];samples={};copy=tile(v[:,1])
    for t,p,ok,d,W in predict(x,y,b,R,order):
        ids=order[t,8:];out=np.concatenate([p,copy[t:t+1]])
        loss.append(np.mean((out[:,ids]-y[t,ids])**2,(1,2)));accept.append(ok)
        teacher.append(np.mean((d[ids]-y[t,ids])**2))
        for j,val in enumerate([-t,loss[-1][0]-loss[-1][2]]):
            key=(t//64,j)
            if key not in samples or val>samples[key]['val']:
                samples[key]=dict(val=val,t=t,input=frames[t,:2],target=frames[t,2],coarse=b[t]+.5,decoded=image(d)[0]+.5,mask=order[t,:8],ok=ok,out=image(out)+.5)
    gs=groups(k);loss=np.array(loss);cost=np.stack([loss[g].mean(0) for g in gs])
    return dict(seed=k,cost=cost,loss=loss,accept=accept,teacher=teacher,rates=[np.mean(np.array(accept)[g]) for g in gs],samples=[samples[(g[0]+128)//64,j] for g in gs for j in (0,1)],win=[cost[i,0]<cost[i,j] for i,j in [(0,2),(1,2),(2,1),(3,1)]])
def estimate(rows):
    draws=np.random.default_rng([594,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,5,2]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

