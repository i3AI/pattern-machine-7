from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('prev436',here.parent/'436/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r437.memory import fork

def run(a,b,c):
    seed=a['seed']
    assert seed==b['seed']==c['seed']
    net,delta=prev.prefix(a,b)
    nets=[fork(net,k) for k in (False,True)]
    log=[];examples=[]
    for i,(j,visit) in enumerate(prev.extension(seed)):
        for k,y in enumerate(visit):
            row=c['log'][len(log)]
            assert row[:3]==[i,j,k]
            values,d=zip(*(prev.observe(m,y,k in (0,1,len(visit)-1)) for m in nets))
            for m,v in zip(nets,values):
                assert abs(v[2]-row[5])<1e-10 and v[3]<=28
                if not m.fast.reader.events:assert np.allclose(v,row[7:11],atol=1e-10,rtol=0)
            log.append([*row,*np.ravel(values)])
            if d[0] is not None:
                old=c['examples'][len(examples)]
                for u in d:assert np.array_equal(u['target'],old['models'][0]['target'])
                examples.append(dict(visit=i,kind=j,t=k,models=old['models']+list(d)))
    events=[m.fast.reader.events for m in nets]
    v=[np.array([r[3:] for r in log if r[0]==i]).reshape(-1,5,4) for i in range(20)]
    late=np.stack([z[-8:].mean(0) for z in v])
    early=np.stack([z[1:4].mean(0) for z in v])
    first=np.stack([z[0] for z in v])
    checks=[];recall=[]
    for m in (3,4):
        tests=[bool(events[m-3])]
        for z in (late[:8],late[10:18]):
            tests.append(z[:,m,0].mean()<=1.10*z[:,1,0].mean()+.01)
        tests.extend(late[18:,m,0]<=1.20*late[18:,0,0]+.005)
        tests.extend(early[18:,m,0]<=1.20*early[18:,1,0]+.005)
        checks.append(tests)
        recall.append(early[10:18,m,0].mean()<=.8*early[10:18,2,0].mean())
    return dict(seed=seed,delta=delta,entry=c['entry'],events=events,log=log,examples=examples,
                first=first,early=early,late=late,checks=checks,oldest=all(checks[0]),pool=all(checks[1]),recall=recall)

if __name__=='__main__':
    data=[json.loads((here.parent/str(n)/'results.json').read_text()) for n in (434,435,436)]
    out=[]
    for args in zip(*data):
        r=run(*args);out.append(r);print(r['seed'],r['oldest'],r['pool'],flush=True)
    (here/'results.json').write_text(json.dumps(out,default=lambda x:x.tolist(),allow_nan=False))
