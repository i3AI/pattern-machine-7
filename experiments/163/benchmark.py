"""Exploratory wall-clock timings, excludes scoring and simulator access."""
import numpy as np,runpy,time,json,statistics
from pathlib import Path
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here/'run.py'))
def fit(k,c):
    identity=np.arange(64)
    if k=='raw':maps=[identity]*7
    if k=='first':maps=[identity]+[a['cluster'](a['prob'](c).reshape(64,-1))]*6
    if k=='repeat':maps=a['learn'](c)[0]
    tables={}
    for u,g in zip(maps,maps[1:]):
        key=(u.tobytes(),g.tobytes())
        if key not in tables:tables[key]=a['prob'](a['pool'](a['compress'](c,u),g)).reshape(2*(g.max()+1),-1)
    return [tables[u.tobytes(),g.tobytes()] for u,g in zip(maps,maps[1:])]
def plan(tables,x):
    actions=[]
    for t in tables:
        q=(x@t.T).reshape(len(x),-1,2)
        actions.append(q.argmax(2));x=q.max(2)
    return actions
def clock(fn,n):
    fn();start=time.perf_counter()
    for _ in range(n):fn()
    return 1000*(time.perf_counter()-start)/n
if __name__=='__main__':
    results=[]
    for row in json.loads((here/'results.json').read_text()):
        c=np.zeros((64,2,64));np.add.at(c,(row['stream'][:-1],row['actions'],row['stream'][1:]),1)
        goals=np.random.default_rng(row['seed']).random((256,64))
        for k in ['raw','first','repeat']:
            tables=fit(k,c)
            results.append(dict(seed=row['seed'],key=k,setup=clock(lambda:fit(k,c),5),one=clock(lambda:plan(tables,goals[:1]),100),batch=clock(lambda:plan(tables,goals),20)))
    (here/'timings.json').write_text(json.dumps(results))
    for k in ['raw','first','repeat']:
        print(k,*[statistics.median(r[m] for r in results if r['key']==k) for m in ['setup','one','batch']])
