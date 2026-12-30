from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s451',here.parent/'451/run.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
from pm7.integrated.r452.readout import readout

def score(log):
    domains=np.stack([np.vstack([log[j][-32:],log[j+2][-32:]]).mean(0) for j in (0,1)])
    early=np.stack([z[2:10].mean(0) for z in log[4:]])
    late=np.stack([z[-16:].mean(0) for z in log[4:]])
    tests=[[domains[0,h]<=1.15*domains[0,5]+.01,domains[1,h]<=1.15*domains[1,6]+.01,
            *(early[:,h]<=1.15*early[:,3]+.01),*(late[:,h]<=1.15*late[:,3]+.01)] for h in (0,1)]
    t=np.vstack([domains,late])
    return dict(domains=domains,early=early,late=late,tests=tests,revised=all(tests[0]),direct=all(tests[1]),gain=t[:,0]<=.90*t[:,2])

def run(a,b,r):
    seed=r['seed'];assert a['seed']==b['seed']==seed
    u,last,delta=old.prefix(seed,a['original'],b['original'])
    refs=old.Comparisons(u);log=[];examples=[];events=[]
    for i,visit in enumerate(old.stream(seed,last)):
        rows=[]
        for k,(x,y) in enumerate(visit):
            m,_,_,maps,event=u.step(x[:32],y[:32])
            est,d=readout(refs,maps,x[:16],y[:16])
            controls=refs.step(x[:32],y[:32])
            mats=np.stack([*est,np.vstack([np.zeros(8),m]),controls[1],controls[4],controls[6]])
            ins=np.column_stack([np.ones(16),x[32::2]])
            pred=ins@mats
            loss=((pred-y[32::2])**2).mean((1,2))
            delta=max(delta,abs(loss[3:]-np.array(r['visits'][i][k])[[0,2,5,7]]).max())
            if event is not None:events.append([i,k,*event])
            rows.append(np.r_[loss,d['p'][3:].sum()])
            if k in (0,2,len(visit)-1):
                prior=r['examples'][len(examples)]
                examples.append(dict(i=i,k=k,x=ins[0],target=y[32],pred=pred[:,0],seen=x[:16],truth=y[:16],history=prior['history'],**d))
        log.append(np.stack(rows))
    assert delta<1e-9 and np.allclose(events,r['events'])
    return dict(seed=seed,initial=last,log=log,examples=examples,delta=delta,events=events,**score(log))
if __name__=='__main__':
    out=[run(*args) for args in zip(*[json.loads((here.parent/str(n)/'results.json').read_text()) for n in (448,450,451)])]
    (here/'results.json').write_text(json.dumps(out,default=lambda x:x.tolist(),allow_nan=False))
