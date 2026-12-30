from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s449',here.parent/'449/run.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
from pm7.integrated.r450.durable import Durable
prev=old.prev;base=old.base

def rebuild(seed,key,r):
    d=np.array(r['d'])
    stream=base.world(seed) if key=='original' else prev.world(seed,d)
    bank=prev.prev.old.Continual(True);geo=prev.Geometry()
    for i,j,k,n,x,y,a,b,z,_ in stream:
        if i==6:break
        h=base.design(a,b)
        _,m,_=bank.predict(h)
        bank.learn(h,x,y,z,m);geo.observe(x,y)
    assert np.max(abs(np.stack(bank.saved)-r['weights']))<1e-9 and np.max(abs(geo.estimate()-r['hat']))<1e-9
    return bank

def run(seed,key,r,c):
    bank=rebuild(seed,key,r)
    seq=old.stream(seed,np.array(r['d']));a,b,_=next(seq)
    unit=Durable(bank,np.array(r['hat']),a,b)
    events=[];examples=[];log=[];delta=0.
    for t,(x,y) in enumerate(seq):
        baseline=c['log'][t//48][t%48]
        record=t%48 in (0,16,47)
        if record:history=[unit.a,unit.b]
        m,without,p,maps,event=unit.step(x[:32],y[:32])
        pred=x[32::2]@np.stack([m,without])
        loss=((pred-y[32::2])**2).mean((1,2))
        if not events:delta=max(delta,abs(loss[0]-baseline[2]))
        if event is not None:events.append([t,*event])
        log.append([*baseline[:6],*loss,p[-1],sum(v[2] for v in unit.stats)])
        if record:
            prior=c['examples'][len(examples)]
            assert np.array_equal(x[32],prior['x']) and np.array_equal(y[32],prior['target'])
            examples.append(dict(t=t,prior=prior,history=history,pred=pred[:,0],weights=p,maps=maps))
    assert delta<1e-9
    l=np.array(log).reshape(6,48,-1)
    early=l[[2,4],:8].mean((0,1));late=l[1:,-16:].mean(1)
    tests=[bool(events and events[0][0]<96),early[6]<=.7*early[2],early[6]<=.9*early[5],early[6]<=1.35*early[4]+.02,*(late[:,6]<=1.15*late[:,2]+.01)]
    return dict(log=l,events=events,examples=examples,delta=delta,tests=tests,passes=all(tests),stored=early[7]<=.75*early[2],viable=early[4]<=.75*early[5])
if __name__=='__main__':
    data=[json.loads((here.parent/str(n)/'results.json').read_text()) for n in (448,449)]
    rows=[]
    for r,c in zip(*data):
        assert r['seed']==c['seed']
        rows.append(dict(seed=r['seed'],**{key:run(r['seed'],key,r[key],c[key]) for key in ('original','unequal')}))
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
