from pathlib import Path
import sys,json,importlib,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r597.circuits import compete,pairs
prev=importlib.import_module('experiments.596.run')
src=importlib.import_module('experiments.589.run')
def world(k,c):
    if not c:return prev.world(k)
    x,b,target,Y,y,*_=src.world(k)
    r=np.random.default_rng([597,k]);n=16384
    perm=r.permutation(4);known=[pairs.index(tuple(np.where(perm//2==j)[0])) for j in (0,1)]
    P=np.stack([np.linalg.qr(r.normal(size=(12,8)))[0] for j in range(4)])
    Q=np.stack([[np.linalg.qr(r.normal(size=(12,8)))[0] for _ in range(2)] for j in range(3)])
    V=r.normal(size=(n,8,2));V/=np.linalg.norm(V,axis=2,keepdims=True)
    dom=np.repeat([0,1,0],[4096,8192,4096])
    truth=np.where(dom[:,None],target[:n,:2],x[:n,0,:2])
    def lag(v,d):return np.vstack([np.full((d,v.shape[1]),np.nan),v[:-d]])
    return x[:n,perm],lag(Y.reshape(n,24),6).reshape(n,2,12),lag(truth+y[:,:2]-target[:n,:2],18),Q,P,dom,known,truth,V
def windows(c):
    b=12288 if c else 20480
    return [(2048,4096),(b-2048,b),(b,b+128),(b+128,b+512),(b+2048,b+4096)]
def run(k,c):
    *a,target,V=world(k,c);pred=[];logs=[];samples={}
    # Specialist in matched uses direct at delay 18 in A and motor wiring throughout.
    for t,out,log,issued,H in compete(*a,matched=c):
        logs.append(log);pred.append(out)
        for j,(l,u) in enumerate(windows(c)):
            v=max(l,t);w=min(u,t+512)
            if v>=w:continue
            err=np.mean((out[v-t:w-t,0]-target[v:w])**2,1)
            for m,i in enumerate([v,v+err.argmax()]):
                if (j,m) not in samples or m and err[i-v]>samples[j,m]['err']:
                    samples[j,m]=dict(t=i,err=err[i-v],x=a[0][i],out=out[i-t],target=target[i],v=V[i],messages=H[:,i-t],issued=issued[:,i-t])
    p=np.vstack(pred);ids=(p@V.transpose(0,2,1)).argmax(2)
    actual=np.einsum('bni,bi->bn',V,target)
    regret=actual.max(1)[:,None]-actual[np.arange(len(p))[:,None],ids]
    loss=np.stack([np.mean((p-target[:,None])**2,2),regret],1)
    cost=np.vstack([loss[l:u].mean(0) for l,u in windows(c)])
    return dict(seed=k,c=c,cost=cost,log=logs,loss=loss.reshape(-1,128,2,7).mean(1),samples=[samples[i,j] for i in range(5) for j in range(2)],win=[cost[7,0]<cost[7,j] for j in [1,3,4]])
def estimate(rows):
    draws=np.random.default_rng([597,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,5,3]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    rows=[run(k,c) for c in [0,1] for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

