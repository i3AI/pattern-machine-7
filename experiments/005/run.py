"""Paired online learning with immediate versus accumulated targets."""
from pathlib import Path
import json
import importlib.util
import numpy as np
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('mixed',HERE.parent/'003/run.py')
mixed=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mixed)
base=mixed.base

def train(seed):
    rng=np.random.default_rng(seed)
    tex=rng.uniform(.15,1.,(48,5,5))
    weights=[mixed.init(seed,2) for _ in range(2)]
    assert all(np.array_equal(a,b) for a,b in zip(*weights))
    moments=[[[np.zeros_like(w) for w in p] for _ in range(2)] for p in weights]
    counts=np.full((4,17),.5)
    streams=[[],[]]
    for step in range(1,2001):
        x,q,y=mixed.observe(tex,base.PAIRS[rng.integers(128,size=64)],
                            rng.choice([-1,1],64),rng.integers(4,size=64),
                            rng.integers(13,size=64),rng.random(64)<.25)
        missing=x[:,-1].astype(bool)
        cmd=q[missing].argmax(1)
        target=counts[cmd]/counts[cmd].sum(1,keepdims=True)
        if step==1:
            assert missing.any() and np.allclose(target,1/17)
        for j,p in enumerate(weights):
            prob,_,cache=base.forward(p,x,q,False)
            streams[j].append(base.metrics(prob,y))
            # backward subtracts the observed one-hot target. Cancel it on
            # missing trials and substitute the previous empirical distribution.
            delta_input=prob.copy()
            if j:
                delta_input[missing]+=np.eye(17)[y[missing]]-target
            mixed.update(p,*moments[j],step,base.backward(p,cache,delta_input,y))
        np.add.at(counts,(cmd,y[missing]),1)
    rows=[]
    for j,p in enumerate(weights):
        masked=mixed.evaluate(tex,p,False,True)
        assert masked['accuracy']==.25
        rows.append(dict(seed=seed,condition=['single','pooled'][j],
                         mode='continuous',visible=mixed.evaluate(tex,p,False,False),
                         masked=masked,stream=np.mean(np.reshape(streams[j],(10,200,2)),axis=1).tolist()))
    return rows

if __name__=='__main__':
    results=[]
    for seed in range(10,20):
        rows=train(seed)
        print(seed,[(round(r['visible']['tv'],4),round(r['masked']['tv'],4)) for r in rows],flush=True)
        results.extend(rows)
    (HERE/'results.json').write_text(json.dumps(results,indent=2)+'\n')
