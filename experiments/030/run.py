"""Paired objective audit at a known population distribution."""
from pathlib import Path
import json,importlib.util
import numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('model',here.parent/'029/run.py')
model=importlib.util.module_from_spec(spec)
spec.loader.exec_module(model)
def lookup(d):
    n=np.arange(12288)
    return np.r_[0.,np.cumsum(np.log(n+1/d))],np.r_[0.,np.cumsum(np.log(n+1.))]
from functools import lru_cache
model.lookup=lru_cache(None)(lookup)
model.check()
def run(seed):
    rng=np.random.default_rng(seed)
    pictures=rng.choice(65536,64,replace=False)
    ids=rng.permutation(64).reshape(16,4)
    place=np.argsort(ids.flatten())//4
    A=(place[None,:]==(place[:,None]+1)%16)/4
    x=rng.integers(64,size=12288)
    y=ids[(place[x]+1)%16,rng.integers(4,size=len(x))]
    random=rng.integers(64,size=len(x))
    draws=rng.random(len(x))
    cases={}
    for k,e in [('clean',0),('a40',.4),('a60',.6)]:
        true=A*(1-e)+e/64
        obs=np.where(draws<e,random,y)
        entropy=-(true*np.log(np.maximum(true,1e-15))).sum()/64
        points=[]
        for n in [1536,12288]:
            h=np.zeros((64,64),dtype=int)
            np.add.at(h,(x[:n],obs[:n]),1)
            scores={}
            for name,c in dict(learned=model.merge(h),place=place,raw=np.arange(64),all=np.zeros(64,dtype=int)).items():
                m=np.zeros((max(c)+1,64),dtype=int)
                np.add.at(m,c,h)
                train=-model.evidence(m).sum()/n
                q=model.norm(m+1/64)[c]
                fresh=-(true*np.log(q)).sum()/64
                assert fresh>=entropy-1e-10
                scores[name]=dict(**model.quality(c,place),train=train,fresh=fresh,excess=fresh-entropy,
                                  keys=c[:4].tolist(),output=q[:4].tolist())
            points.append(dict(n=n,scores=scores))
        cases[k]=dict(entropy=entropy,actual=true[:4].tolist(),points=points)
    return dict(seed=seed,images=[f'{v:016b}' for v in pictures[:4]],**cases)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(560,580)],separators=(',',':'))+'\n')
