from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s470',here.parent/'470/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r471.passive import Passive,Direct,EventLoop,EventStore
from types import SimpleNamespace
load=prev.prev.prev.load
names=['Once','Frozen','Local','Direct','Copy','Exact','Aligned']

def world(seed):
    rng=np.random.default_rng([seed,471])
    draw=lambda:np.linalg.qr(rng.normal(size=(8,8)))[0]
    D=draw();w=draw();dur=np.r_[52,rng.integers(36,69,20)]
    a=[rng.normal(size=8)]
    for n,m in zip(dur,[np.eye(8)]+[D]*8+[draw() for _ in range(4)]+[D]*8):
        w=w@m
        for _ in range(n):a.append(np.sqrt(.96)*a[-1]@w+.2*rng.normal(size=8))
    return np.array(a),dur,D,rng.permutation(8)

def prefix(r,v,z):
    ch,_=prev.prev.prev.prefix(r,v)
    m=EventLoop(EventStore(ch,'Once'),'Once')
    for x,y,p in zip(z['x'],z['y'],z['pred']):
        x=np.asarray(x)
        assert np.array_equal(m.predict(x),p[2])
        m.observe(x,np.asarray(y))
    assert np.array_equal(m.maps(),z['banks'][2])
    return m.store

def stream(ch,a,dur,D,perm):
    cut=sum(dur[:13])
    s=a.copy();s[cut+1:]=a[cut+1:,perm]
    exact=SimpleNamespace(stored=lambda:[D])
    models=[EventLoop(EventStore(ch,'Once'),'Once'),prev.prev.Loop(ch,'Frozen'),prev.prev.Loop(ch,'Local'),Direct(ch),prev.prev.Loop(exact,'Frozen')]
    readers=[Passive(m,s[0]) for m in models]
    preds=[];events=[]
    for i,y in enumerate(s[1:]):
        if i==cut:exact.stored=lambda:[D[perm][:,perm]]
        row=[m.predict() for m in readers]
        row.insert(4,s[i]);preds.append(row)
        for j,m in enumerate(readers):
            mass,_,ev=m.observe(y)
            if mass>.5 or ev is not None:events.append([i,j if j<4 else 5,mass,ev is not None])
    return s,np.array(preds),events,models[0].maps()

def score(s,p,dur,level,old):
    loss=((s[1:,None]-p)**2).mean(2)
    parts=np.split(loss,np.cumsum(dur[:-1]))[1:]
    early=np.stack([z[1:8].mean(0) for z in parts])
    means=np.stack([early[4:8].mean(0),early[8:12].mean(0),early[12:].mean(0),loss[52:].mean(0),np.mean([z[0] for z in parts],0),early[12],parts[12][0]])
    def good(k,j,f):return means[k,j]<=f*min(means[k,1:5])
    tests=[good(0,0,.8),good(2,0,.8),good(3,0,.95),means[1,0]<=1.2*means[1,2]+.01,*(level<=1.2*old+.01)]
    return dict(means=means,early=early,tests=tests,passed=all(tests),opportunity=good(0,5,.8) and good(2,5,.8))
def run(r,v,z):
    seed=z['seed'];ch=prefix(r,v,z)
    a,dur,D,perm=world(seed);conditions=[]
    old=np.array(z['level'])[:,2]
    for order in [np.arange(8),perm]:
        s,p,events,bank=stream(ch,a,dur,D,order)
        if not conditions:base=p[:,0].copy()
        aligned=base.copy();cut=sum(dur[:13]);aligned[cut:]=base[cut:,order]
        p=np.concatenate([p,aligned[:,None]],axis=1)
        level=np.array([prev.prev.probe(bank,np.array(q['u']),np.array(q['v']))[2].mean() for q in z['probes']])
        conditions.append(dict(signal=s,pred=p,events=events,bank=bank,level=level,**score(s,p,dur,level,old)))
    return dict(seed=seed,dur=dur,perm=perm,old=old,conditions=conditions)
if __name__=='__main__':
    data=[run(*t) for t in zip(load(463),load(465),load(470))]
    (here/'results.json').write_text(json.dumps(data,default=lambda x:x.tolist() if hasattr(x,'tolist') else int(x),allow_nan=False))
