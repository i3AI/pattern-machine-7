"""Exploratory crossed substitution on frozen tasks, no new trials."""
import json,runpy,numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here/'run.py'))
out=[]
for r in json.loads((here/'results.json').read_text()):
    m=r['maps'];truth=np.array(m['given'][7]);t=np.array(m['timing'][0])
    methods={'trueTiming':a['combine'](list(map(np.array,m['movement'])),truth)[0],'trueEndings':a['combine'](list(map(np.array,m['given'][:7])),t)[0]}
    scores={}
    for k,ms in methods.items():
        vals=[]
        for row in r['reverse']:
            v=(np.array(row['actions'])==(np.array(row['rewards'])==1)).astype(int)
            p,ll=map(np.array,zip(*(a['infer'](g,np.tile(row['train'],4),v,row['test']) for g in ms)))
            w=np.exp(ll-ll.max());q=w@p/w.sum()
            vals.append(np.where(abs(q-.5)<1e-12,.5,(q>.5)==row['target']).mean())
        scores[k]=np.mean(vals)
    out.append(scores)
print({k:np.mean([s[k] for s in out]) for k in methods})
