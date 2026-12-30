"""Post hoc reference using the true transition probabilities, without foresight."""
import runpy,json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'311/run.py'))
rows=json.loads((here/'results.json').read_text())
for mode,k in enumerate(['structured','independent']):
    scores=[]
    for row in rows:
        s=row['seed']
        w=base['rules'](np.random.default_rng(s))
        cycle=np.random.default_rng([s,mode]).permutation(4)
        suc=np.empty(4,int);suc[cycle]=np.roll(cycle,-1)
        x,y,d,e=base['data'](s,mode)
        t=np.flatnonzero(np.r_[True,np.diff(e)!=0])[399:]
        a,b=d[t[:-1]],d[t[1:]]
        goals=np.random.default_rng([s,312,mode]).normal(size=(200,6))
        goals/=np.linalg.norm(goals,axis=1,keepdims=True)
        assert np.allclose(goals[0],row[k]['examples'][0]['goal'])
        p=(1-np.eye(4)[a])/3 if mode else (1-np.eye(4)[a])*.075+np.eye(4)[suc[a]]*.775
        u=np.einsum('tra,ta->tr',np.einsum('tk,kij->tij',p,w),goals)
        idx=np.abs(u).argmax(1)
        score=(w[b,idx]*goals).sum(1)*np.sign(u[np.arange(200),idx])
        scores.append(score.mean())
    print(k,np.mean(scores))
