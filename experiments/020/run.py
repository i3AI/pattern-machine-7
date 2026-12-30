"""Predict delayed outcomes online with two frozen resolutions."""
from pathlib import Path
import importlib.util,json
import numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('grouping',here.parent/'017/run.py')
prev=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)
names=['ongoing','beforeMiddle','beforeLast','restore']
def stream(x,p,y,codes):
    def empty():
        return [np.zeros((max(c)+1,2)) for c in codes]
    h=empty()
    window=[]
    def tick(i,out):
        keys=[int(c[i]) for c in codes]
        q=[(1+v[k,1])/(2+v[k].sum()) for v,k in zip(h,keys)]
        choice=int(sum(window)>0)
        loss=-np.log(q if out else 1-np.array(q))
        window.append(loss[0]-loss[1])
        if len(window)>32:window.pop(0)
        for v,k in zip(h,keys):
            v*=.97
            v[k,out]+=1
        return dict(keys=keys,forecasts=q,choice=choice,output=q[choice])
    for t in range(512):tick(x[t],y[t])
    saved=[v.copy() for v in h]
    old=window.copy()
    results={}
    for name in names:
        h=empty() if name=='beforeMiddle' else [v.copy() for v in saved]
        window=[] if name=='beforeMiddle' else old.copy()
        for t in range(512,1024):tick(x[t],y[t])
        if name in ('beforeLast','restore'):
            h=empty()
            window=[]
            if name=='restore':h[0]=saved[0].copy()
        cases=[tick(x[t],y[t]) for t in range(1024,1536)]
        q=np.array([c['output'] for c in cases])
        loss=-np.log(np.where(y[1024:],q,1-q))
        acc=(q>=.5)==y[1024:]
        err=np.abs(q-p[1024:])
        results[name]=dict(examples=[cases[i] for i in [0,1,7,31,63,511]],history=[
            dict(n=n,acc=acc[:n].mean(),error=err[:n].mean(),loss=loss[:n].mean()) for n in [1,8,32,64,512]])
    return dict(metrics=results,examples=[dict(t=t,picture=int(x[t]),truth=p[t],actual=int(y[t])) for t in [1024,1025,1031,1055,1087,1535]])
def run(seed):
    rng=np.random.default_rng(seed)
    imgs=rng.choice(65536,64,replace=False)
    ids=rng.permutation(64).reshape(16,4)
    place=np.argsort(ids.flatten())//4
    region=place//4
    a,b=rng.integers(64,size=(2,1024))
    ay=ids[(place[a]+1)%16,rng.integers(4,size=len(a))]
    by=ids[4*((region[b]+1)%4)+rng.integers(4,size=len(b)),place[b]%4]
    pa=prev.table(a,ay,64)
    fine=prev.group(pa)
    pb=prev.table(fine[b],fine[by],len(set(fine)))
    broad=prev.group(pb)[fine]
    x=rng.integers(64,size=1536)
    normal=(rng.permutation(4)<2)[region[x]]
    flip=np.concatenate([rng.permutation(4)<2 for _ in range(4)])[place[x]]
    noise=rng.random(len(x))<.05
    changed=normal^(flip&(np.arange(len(x))//512==1))
    results={k:stream(x,.05+.9*v,(v^noise).astype(int),[broad,fine]) for k,v in [('change',changed),('inverse',changed^(np.arange(len(x))>=1024))]}
    demo=np.array([e['picture'] for e in results['change']['examples']])
    btrue=np.array([((region==(region[i]+1)%4)&(np.argsort(ids.flatten())%4==place[i]%4))/4 for i in demo])
    return dict(seed=seed,images=[f'{v:016b}' for v in imgs],a=pa[demo].tolist(),atrue=((place[None,:]==(place[demo,None]+1)%16)/4).tolist(),
        b=pb[fine[demo]].tolist(),btrue=(btrue@np.eye(len(pb))[fine]).tolist(),**results)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(s) for s in range(360,380)],indent=2)+'\n')
