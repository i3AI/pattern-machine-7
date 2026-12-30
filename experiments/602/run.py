from pathlib import Path
import sys,importlib,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r602.recall import Recall,zones
src=importlib.import_module('experiments.594.run')
def run(k):
    f=src.old.world(k).reshape(-1,3,28,28)
    last,y=[src.tile(f[:,i]) for i in (1,2)]
    rng=np.random.default_rng([601,k]);ids=np.array([rng.permutation(196)[:8] for _ in f])
    R=np.array([np.linalg.qr(rng.normal(size=(12,8)))[0] for _ in range(2)])
    label=(np.arange(len(f))//64+k)%2
    losses=[[] for _ in range(4)];rates=[[] for _ in losses];samples={}
    for t in [128,192,256,320]:
        bank=Recall(f[:t],last[:t],y[:t],ids[:t],label[:t],R)
        for mix in range(1+int(t%128==0)):
            z=f[t:t+8].copy()
            if mix:
                digit,wave=[f[t+i:t+i+8] for i in (64*(k%2),64*(1-k%2))]
                z=np.where((np.arange(28)>=14)==(np.arange(8)[:,None,None,None]%2),digit,wave)
            tags=np.array([((np.arange(196)%14>=7)+i)%2 if mix else np.full(196,label[t]) for i in range(8)])
            out,rate=bank.query(z,src.tile(z[:,1]),tags)
            err=((out-src.tile(z[:,2])[:,None])**2).mean(-1)
            for i in range(8):
                for d in np.unique(tags[i]):
                    a=int(d)+2*mix
                    mask=tags[i]==d
                    if mix:mask&=~np.isin(np.arange(196)%14,[0,6,7,13])
                    v=err[i][:,mask].mean(-1);losses[a].append(v)
                    rates[a].append(rate[i,tags[i,[0,7,98,105]]==d].mean(0))
                    for j,val in enumerate([-(t+i),v[0]-v[4]]):
                        if (a,j) not in samples or val>samples[a,j]['val']:
                            samples[a,j]=dict(val=val,t=t+i,input=z[i,:2],target=z[i,2],out=src.image(out[i]),rate=rate[i],mask=mask)
    cost=np.mean(losses,1)
    return dict(seed=k,cost=cost,loss=losses,rates=rates,samples=[samples[i,j] for i in range(4) for j in (0,1)],win=cost[:,0]<cost[:,4])
def estimate(rows):
    a=np.array([r['cost'] for r in rows]);d=np.random.default_rng([602,2]).integers(0,12,(50000,12));effects=[]
    for j in [0,6,4]:
        v=a-a[...,[j]]
        lo,hi=np.quantile(v[d].mean(1),[.025,.975],axis=0)
        effects.append(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1))
    return [dict(cost=a.mean(0),effects=effects)]
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
