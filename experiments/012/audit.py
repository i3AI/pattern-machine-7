"""Exploratory. Remove the four background outputs at inference only."""
import run as m
import json
from pathlib import Path
import numpy as np
original=m.train
out=[]
def audit(p,x,y,test,actual,stops):
    result=original(p,x,y,test,actual,stops)
    if not test[:,:16].any():
        clean=test.copy()
        clean[:,-4:]=0
        assert (clean.sum(1)==1).all()
        assert np.array_equal(clean[:,16:28], m.clips(None)[:,3,:12])
        prob=m.predict(p,clean)[1]
        score=(prob[:,:12].argmax(1)==actual[:,:12].argmax(1)).mean()
        out.append(dict(seed=seed,original=result[-1]['acc'],masked=score))
    return result
m.train=audit
d=Path(__file__).parent
for row in json.loads((d/'results.json').read_text()):
    seed=row['seed']
    assert m.run(seed)==row
print(np.mean([r['masked'] for r in out]),len(out))
(d/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
