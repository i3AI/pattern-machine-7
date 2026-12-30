from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r585.peer import peer
source=importlib.import_module('experiments.583.run')
def groups(k,d):
    gs=source.groups(k,d)
    return gs+[np.concatenate(gs[1::2])]
def run(k):
    x=source.data(k);loss=np.zeros((6144,9));selected=[];samples={}
    R=np.linalg.qr(np.random.default_rng([584,k]).normal(size=(140,8)))[0]
    gs=sum([groups(k,d)[:6] for d in (0,1)],[])
    split=np.random.default_rng([585,k]).permutation(140).reshape(2,70);other=source.data((k+2)%12);flags=[]
    for t,out,w,a in peer(x,other,R,split):
        flags.extend(a)
        loss[t:t+32]=np.mean((out-x[t:t+32,None,56:])**2,2);selected.append(w)
        for g in gs:
            if g[0]<=t<=g[-1]:
                h=g[g<t+32]
                for i in [g[0],h[np.argmax(loss[h,0]-loss[h,1])]]:
                    if i>=t:samples[i]=dict(t=i,actual=x[i],past=x[i-13:i][::-1],out=out[i-t],chosen=w,votes=a[i-t],other=other[i])
    result=[]
    for d in (0,1):
        gs=groups(k,d);cost=np.array([loss[g].mean(0) for g in gs])
        result.append(dict(seed=k,domain=d,cost=cost,loss=loss[96:] if not d else [],sel=selected,split=split,flags=flags,samples=[samples[i] for g in gs[:6] for i in [g[0],g[np.argmax(loss[g,0]-loss[g,1])]]],win=[cost[6,0]<cost[6,j] for j in [1,4]]))
    return result
def estimate(rows):
    draws=np.random.default_rng([585,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,5,6]:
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

