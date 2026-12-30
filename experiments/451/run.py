from pathlib import Path
import importlib.util,json,numpy as np
from copy import deepcopy
here=Path(__file__).resolve().parent
def prior(n):
    spec=importlib.util.spec_from_file_location('s'+str(n),here.parent/str(n)/'run.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m
old=prior(450);mixed=prior(440)
from pm7.integrated.r451.baselines import Comparisons
names=['Durable','Frozen','Local','Zero','Copy','Previous','Mean','Pooled','Paused']

def prefix(seed,r,b):
    bank=old.rebuild(seed,'original',r)
    seq=old.old.stream(seed,np.array(r['d']));a,c,_=next(seq)
    u=old.Durable(bank,np.array(r['hat']),a,c)
    delta=0
    for t,(x,y) in enumerate(seq):
        m,n,*_=u.step(x[:32],y[:32])
        loss=((x[32::2]@np.stack([m,n])-y[32::2])**2).mean((1,2))
        delta=max(delta,abs(loss-b['log'][t//48][t%48][6:8]).max())
    assert delta<1e-9
    return u,y[-1],delta

def stream(seed,last):
    for s in (seed,43200+(seed-43200+10)%20):
        for data in mixed.extension(s,np.zeros(8))[5:7]:
            pairs=[]
            for y in data.reshape(-1,64,8):
                pairs.append((np.vstack([last,y[:-1]]),y));last=y[-1]
            yield pairs
    r=np.random.default_rng([seed,451])
    orth=mixed.prior.orth
    fixed,new=[orth(np.random.default_rng([seed,j])) for j in (444,449)]
    a,b=orth(r),orth(r)
    for j in (3,1,0,2):
        pairs=[]
        for _ in range(48):
            u,_,v=np.linalg.svd([b@fixed,a@b,b@a,b@new][j])
            a,b=b,u@v
            y=r.normal(size=(64,8))*np.sqrt(.19)
            start=last
            for k in range(64):y[k]+=.9*(last@b);last=y[k]
            pairs.append((np.vstack([start,y[:-1]]),y))
        yield pairs

def evaluate(visits):
    domains=np.stack([np.vstack([visits[j][-32:],visits[j+2][-32:]]).mean(0) for j in (0,1)])
    early=np.stack([z[2:10].mean(0) for z in visits[4:]])
    late=np.stack([z[-16:].mean(0) for z in visits[4:]])
    comp=(domains[:,0]<=1.10*domains[:,2]+.01)&(domains[:,0]<=.90*domains[:,3])
    gain=domains[:,0]<=.90*domains[:,1]
    retain=np.stack([z[:,0]<=1.20*z[:,8]+.01 for z in (early,late)])
    return dict(domains=domains,early=early,late=late,comp=comp,gain=gain,retain=retain,kept=bool(retain.all()),passes=bool(comp.all() and retain.all()))

def run(r,b,h):
    seed=r['seed'];assert seed==b['seed']==h['seed']
    u,last,delta=prefix(seed,r['original'],b['original'])
    paused=deepcopy(u);refs=Comparisons(u)
    visits=[];examples=[];events=[]
    for i,blocks in enumerate(stream(seed,last)):
        errors=[]
        for k,(x,y) in enumerate(blocks):
            record=k in (0,2,len(blocks)-1)
            if record:history=[u.a,u.b]
            m,_,p,maps,event=u.step(x[:32],y[:32])
            estimates=[np.vstack([np.zeros(8),m]),*refs.step(x[:32],y[:32])]
            if i>=4:estimates.append(np.vstack([np.zeros(8),paused.step(x[:32],y[:32])[0]]))
            ins=np.column_stack([np.ones(16),x[32::2]])
            pred=ins@np.stack(estimates)
            errors.append(((pred-y[32::2])**2).mean((1,2)))
            if event is not None:events.append([i,k,*event])
            if record:
                examples.append(dict(i=i,k=k,x=ins[0],y=y[32],pred=pred[:,0],est=estimates,
                    history=history,maps=maps,p=p,seen=x[:16],truth=y[:16]))
        visits.append(np.stack(errors))
    return dict(seed=seed,initial=last,delta=delta,visits=visits,examples=examples,events=events,historical=np.array(h['scores'])[5:7,6],**evaluate(visits))
if __name__=='__main__':
    rows=[]
    for args in zip(*[json.loads((here.parent/str(n)/'results.json').read_text()) for n in (448,450,440)]):
        r=run(*args);rows.append(r);print(r['seed'],r['comp'],r['kept'],flush=True)
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
