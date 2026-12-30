from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s444',here.parent/'444/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r445.consolidate import Continual

def run(r):
    banks=[Continual(p) for p in (False,True)]
    log=[];examples=[];delta=0
    for idx,(i,j,k,n,x,y,a,b,z,law) in enumerate(prev.world(r['seed'])):
        h=prev.design(a,b);baseline=r['log'][idx]
        assert [i,j,k,n]==baseline[:4]
        row=baseline[:11];d=[]
        for bank in banks:
            p,maps,g=bank.predict(h)
            out=x@p;loss=((out-y)**2).mean((1,2))
            stop=2 if bank.events else 3
            delta=max(delta,abs(loss[:stop]-baseline[4:4+stop]).max())
            best=((x@maps[1:]-y)**2).mean((1,2)).min() if len(maps)>1 else loss[1]
            if k in (0,1,n-1):
                d.append(dict(x=x[0],target=y[0],pred=out[2,0],matrix=p[2],stored=maps,weights=g))
            accepted=bank.learn(h,x,y,z,maps)
            row.extend([loss[2],best,len(bank.saved),int(accepted),sum(q[2] for q in bank.stats)])
        if d:examples.append(dict(prior=r['examples'][len(examples)],models=d))
        log.append(row)
    assert delta<1e-9
    l=np.array(log)
    scores=l[:,[4,5,6,7,8,9,10,11,12,16,17]]
    late=np.stack([scores[(l[:,1]==j)&(l[:,2]>=l[:,3]-8)].mean(0) for j in range(3)])
    early=scores[(l[:,0]>=3)&(l[:,2]>=1)&(l[:,2]<=3)].mean(0)
    tests=[[*(late[:,k]<=1.3*late[:,3]+.02),early[k]<=1.5*early[3]+.02,early[k]<=.8*early[0],early[k]<=.8*early[1]] for k in (7,9)]
    return dict(seed=r['seed'],log=log,events=[b.events for b in banks],delta=delta,examples=examples,early=early,late=late,
                tests=tests,oldest=all(tests[0]),pool=all(tests[1]),gain=early[9]<=.8*early[7],viable=bool(max(late[:,3])<.4))
if __name__=='__main__':
    out=[]
    for r in json.loads((here.parent/'444/results.json').read_text()):
        v=run(r);out.append(v);print(v['seed'],v['oldest'],v['pool'],flush=True)
    (here/'results.json').write_text(json.dumps(out,default=lambda x:x.tolist(),allow_nan=False))
