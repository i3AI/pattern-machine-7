from pathlib import Path
import sys,numpy as np,json
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.factors_v1 import Factors
g=np.random.default_rng(330)
f=Factors(g.normal(size=(2,8,6)),'adaptive')
x,u,y=g.normal(size=(2,31,8)),g.normal(size=(2,31,8)),g.normal(size=(31,32))
f.step(x,u,y)
def error():
    _,a,b=f.read(x)
    return (((a-u)**2).sum()+((b-y)**2).sum())/62
for p,d in zip(f.p,f.gradients(x,u,y)):
    for i in np.ndindex(p.shape):
        old=p[i]
        p[i]=old+1e-5
        above=error()
        p[i]=old-1e-5
        below=error()
        p[i]=old
        assert np.isclose((above-below)/2e-5,d[i],atol=1e-7)
R=json.loads((here/'results.json').read_text())
for key in ('signs','phase'):
    rows=[r[key] for r in R]
    w=np.array([r['windows'] for r in rows])
    print(key,w.mean(0).round(5))
    print('paired',np.std(w[:,-1,0,0]-w[:,-1,0,3],ddof=1))
    print(np.sum([r['gates'] for r in rows],0))
    for j in [0,2]:print('misses',j,[i for i,r in enumerate(rows) if not r['passes'][j]])
    for row in rows:
        r,s=row['windows'][-1]
        for j in range(4):
            assert row['passes'][j]==(r[j]<=min(.12,r[3]+.05,.5*r[1]) and row['lag']==row['delays'][j] and s[j]<=1.1*s[3])
        for e in row['examples']:
            val=np.dot(e['goal'],e['truth'])
            for j,p in enumerate(e['pred']):
                assert (np.dot(e['goal'],p)>=0)==(e['pick'][j]==1)
                assert np.isclose(e['loss'][j],abs(val)-e['pick'][j]*val)
