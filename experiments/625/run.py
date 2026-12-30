from pathlib import Path
import sys,numpy as np,json,importlib,itertools
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r625.choice import stream
data=importlib.import_module('experiments.620.run').data
def plan(k,n):
    rng=np.random.default_rng([625,k])
    triples=rng.permutation(np.array(list(itertools.combinations(range(8),3))))
    return triples[rng.integers(28,size=n)+28*(np.arange(n)%4==3)],rng.random(n)<.2,rng.integers(5,size=n)
def run(k):
    z,p,m,g=data(k,True);n=len(m)//8
    goals,explore,coin=plan(k,n)
    groups=[np.where(np.isin(np.arange(n*8),a).reshape(n,8).all(1)&(np.arange(n)%4==3))[0] for a in g[:5]+g[6:]]
    lookup=np.full(n,-1)
    for l,h in enumerate(groups):lookup[h]=l
    cases={};raw=[]
    for i,(j,v,pick,base,cost,gain,ex) in enumerate(stream(z,p,m,goals,explore,coin)):
        scores=cost.mean(1);chosen=base.mean()-gain.mean(1)
        loss=np.r_[chosen,base.mean(),scores.mean(1),scores.min(1)]
        raw.append(np.r_[loss,pick,gain.ravel(),ex['scores'].ravel(),scores.ravel()])
        l=lookup[i]
        if l<0:continue
        delta=chosen[0]-base.mean()
        if l not in cases or delta>cases[l][0]:
            sample=dict(i=i,targets=j,allowed=v,pick=pick,loss=loss,base=base,cost=cost,**ex)
            cases[l]=(delta,sample if l not in cases else cases[l][1],sample)
    raw=np.stack(raw)
    cost=np.stack([raw[h,:10].mean(0) for h in groups])
    use=np.array([[np.bincount(raw[h,10+i].astype(int),minlength=8) for i in range(3)] for h in groups])
    samples=[a for i in range(7) for a in cases[i][1:]]
    return dict(k=k,cost=cost,count=list(map(len,groups)),use=use,samples=samples,win=cost[:,0]<cost[:,2]),raw
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        out=[]
        for r in pool.map(run,range(12)):
            print(r[0]['k'],flush=True);out.append(r)
    rows,scores=zip(*out)
    np.save(here/'scores.npy',np.stack(scores))
    (here/'results.json').write_text(json.dumps(rows,default=lambda v:v.tolist(),allow_nan=False))
