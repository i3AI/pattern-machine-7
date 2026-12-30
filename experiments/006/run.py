"""Paired learning under partial information. The cue is supplied, not inferred."""
from pathlib import Path
import importlib.util
import json
import numpy as np
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('mixed',HERE.parent/'003/run.py')
mixed=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mixed)
base=mixed.base

def observe(tex,pairs,probe,query,offset,missing):
    x,q,y=mixed.observe(tex,pairs,probe,query,offset,missing)
    x[missing,-1]=np.where(pairs[missing,1]<2,-1,1)
    return x,q,y

def incomplete(tex,p):
    pairs=np.repeat(base.NEW,8,axis=0)
    query=np.tile(np.arange(4),128)
    stats=[]
    for offset in range(13):
        x,q,y=observe(tex,pairs,np.tile(np.repeat([-1,1],4),64),query,
                      np.full(512,offset),np.ones(512,dtype=bool))
        # For every paint, first command and cue, each possible rule gives
        # exactly the same set of input images across all camera offsets.
        prob,_,_=base.forward(p,x,q,False)
        low=np.where(x[:,-1]<0,1,3)
        ideal=np.zeros_like(prob)
        for gain in (low,low+1):
            ideal[np.arange(512),8+gain*base.ACTIONS[query]]=.5
        stats.append([*base.metrics(prob,y),.5*np.abs(prob-ideal).sum(1).mean(),
                      (prob*(ideal==0)).sum(1).mean()])
    result=dict(zip(['accuracy','nll','tv','impossible'],np.mean(stats,axis=0)))
    assert result['accuracy']<=.50000001
    return result

def train(seed):
    rng=np.random.default_rng(seed)
    tex=rng.uniform(.15,1.,(48,5,5))
    weights=[mixed.init(seed,2) for _ in range(3)]
    moments=[[[np.zeros_like(w) for w in p] for _ in range(2)] for p in weights]
    counts=[None,np.full((4,17),.5),np.full((8,17),.5)]
    for step in range(1,2001):
        x,q,y=observe(tex,base.PAIRS[rng.integers(128,size=64)],
                      rng.choice([-1,1],64),rng.integers(4,size=64),
                      rng.integers(13,size=64),rng.random(64)<.25)
        missing=x[:,-1]!=0
        cmd=q[missing].argmax(1)
        for j,p in enumerate(weights):
            prob,_,cache=base.forward(p,x,q,False)
            if j:
                key=cmd if j==1 else cmd+4*(x[missing,-1]>0)
                previous=counts[j][key]
                target=previous/previous.sum(1,keepdims=True)
                prob[missing]+=np.eye(17)[y[missing]]-target
            mixed.update(p,*moments[j],step,base.backward(p,cache,prob,y))
            if j:
                np.add.at(counts[j],(key,y[missing]),1)
    return [dict(seed=seed,mode='continuous',condition=method,
                 visible=mixed.evaluate(tex,p,False,False),masked=incomplete(tex,p))
            for method,p in zip(['single','global','cue'],weights)]

if __name__=='__main__':
    rows=[]
    for seed in range(20,30):
        rs=train(seed)
        print(seed,[round(float(r['masked']['tv']),3) for r in rs],flush=True)
        rows.extend(rs)
    (HERE/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
