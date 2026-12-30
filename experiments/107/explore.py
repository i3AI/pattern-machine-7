"""Exploratory use of the one-step predictor without an upper learner."""
from pathlib import Path
import json,numpy as np
source=Path(__file__).with_name('run.py').read_text().split("if __name__")[0]
assert source.count("for k in [*inputs,'physics']:")==1
exec(source.replace("for k in [*inputs,'physics']:","for k in [*inputs,'physics','copy']:").replace("p=physics if","p=values['repeat'].reshape(-1,3,4)[:,1:] if k=='copy' else physics if"))
rows=json.loads(Path(__file__).with_name('results.json').read_text())
for z in rows:
    a=run(z['seed'])
    for h in ['shift','same']:z[h]['models']['copy']=a[h]['models']['copy']
    assert a==z
for h in ['shift','same']:
    print(h,[(k,np.mean([z[h]['models']['copy'][k] for z in rows])) for k in ('accuracy','error','success')])
