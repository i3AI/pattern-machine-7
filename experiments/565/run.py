from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r565.near import predict
old=importlib.import_module('experiments.563.run')
def aggregate(values,flags,k):
    a=np.arange(192).reshape(6,32)
    cost=[];counts=[]
    for j in range(2):
        b=a[(k+j)%2::2]
        for ids in (b[1:].ravel(),b[1],b[2]):
            v=values[ids].transpose(0,2,3,1)
            for n in (-1,1,2,3):
                keep=flags[ids]>0 if n<0 else flags[ids]==n
                counts.append(keep.sum())
                cost.append(v[keep].mean(0) if keep.any() else None)
    return cost,counts
def run(k,ref):
    y=old.old.world(k);g=old.coarse(y);values=[];flags=[];examples={};best={}
    for t,p,out,X in predict(y):
        if t%24 not in (4,8,12,16):continue
        j=(t//192+k)%2
        quiet=abs(g[t]-g[t-2])<=.01
        onset=quiet&(abs(g[t+2]-g[t])>=.035)
        f=np.where(onset,1,np.where(quiet,2,3))
        v=(out-g[t+2])**2
        np.testing.assert_allclose(((p-g[t+4])**2).mean(),ref['values'][len(values)][0][2],atol=1e-11)
        values.append(v);flags.append(f)
        if t<384:continue
        e=dict(t=t,x=y[t-3:t+1],group=p,later=g[t+4],out=out,target=g[t+2],flag=f)
        for l,score in enumerate([onset.sum(),(v[0]-v[4]).mean(),(v[4]-v[0]).mean()]):
            if score>best.get((j,l),-np.inf):examples[j,l]=e;best[j,l]=score
    c,n=aggregate(np.array(values),np.array(flags),k)
    return dict(seed=k,values=values,flags=flags,cost=c,counts=n,samples=[examples[j,l] for j in range(2) for l in range(3)],win=[c[i] is not None and c[i][0]<c[i][4] for i in (0,1,12,13)])
def estimate(rows):
    rng=np.random.default_rng([565,2])
    draws={n:rng.integers(0,n,(50000,n)) for n in range(12,0,-1)}
    def stat(v,ids):
        return [v.mean(),*np.percentile(v[draws[len(v)]].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(ids[v.argmin()])]
    groups=[[r for r in rows if r['cost'][i] is not None] for i in range(24)]
    c=[np.array([r['cost'][i] for r in g]) for i,g in enumerate(groups)]
    def fx(j):return [[stat(a-x[:,j],[r['seed'] for r in g]) for a in x.T] if g else None for x,g in zip(c,groups)]
    return dict(cost=[x.mean(0) if len(x) else None for x in c],effects=fx(0),raw=fx(1),recent=fx(3),flat=fx(5),counts=np.sum([r['counts'] for r in rows],0),support=list(map(len,groups)))
if __name__=='__main__':
    refs=json.loads((here.parent/'563/results.json').read_text())
    rows=[run(k,r) for k,r in enumerate(refs)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

