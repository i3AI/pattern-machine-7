"""Controlled input substitutions for 003, without editing earlier experiments."""
from pathlib import Path
import json
import importlib.util
from unittest.mock import patch
import numpy as np
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('mixed',HERE.parent/'003/run.py')
mixed=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mixed)
original=mixed.observe

def intervention(condition):
    def observe(tex,pairs,probe,query,offset,missing):
        x,q,y=original(tex,pairs,probe,query,offset,missing)
        if condition in ('blank','both'):
            x[missing,:130]=0
        if condition in ('shift','both'):
            images=x[~missing,:130].reshape(-1,2,5,13)
            a,b=images[:,0],images[:,1]
            scores=np.stack([np.einsum('ijk,ijk->i',np.roll(a,d,axis=2),b)
                             for d in range(-4,5)],axis=1)
            move=scores.argmax(axis=1)-4
            assert np.array_equal(move,(probe*(pairs[:,1]+1))[~missing])
            x[~missing,:130]=0
            x[~missing,0]=move/4
        return x,q,y
    return observe

if __name__=='__main__':
    previous=json.loads((HERE.parent/'003/results.json').read_text())
    rows=[]
    for seed in range(5):
        for mode in ['continuous','three']:
            for condition in ['raw','blank','shift','both']:
                with patch.object(mixed,'observe',intervention(condition)):
                    r=mixed.train(seed,mode)
                if condition=='raw':
                    assert r==next(v for v in previous if v['seed']==seed and v['mode']==mode)
                r['condition']=condition
                print(seed,mode,condition,*[round(r[k]['tv'],3) for k in ['visible','masked']],flush=True)
                rows.append(r)
    (HERE/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
