"""Predict delayed outcomes online with two frozen resolutions."""
from pathlib import Path
import importlib.util,json
import numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('grouping',here.parent/'017/run.py')
prev=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)
names=['individual','protected','uniform','full','erase']
def stream(x,p,y,codes):
    results={}
    for name in names:
        n=4
        keys=codes*(n//2)
        h=[np.zeros((max(c)+1,2)) for c in keys]
        w=np.ones(n)/n
        cases=[]
        prob=[]
        for t,(i,out) in enumerate(zip(x,y)):
            if name=='erase' and t==512:
                for a in h:a.fill(0)
                w[:]=1/n
            idx=[int(k[i]) for k in keys]
            q=np.array([(1+v[k,1])/(2+v[k].sum()) for v,k in zip(h,idx)])
            prior=.98*w+.02/n
            prob.append(float(prior@q))
            if t in [0,511,512,1023,1024,1025,1031,1055,1087,1535]:
                cases.append(dict(keys=idx[:2],forecasts=q.tolist(),weights=prior.tolist(),output=prob[-1]))
            w=prior*(q if out else 1-q)
            w/=w.sum()
            for j,(a,k) in enumerate(zip(h,idx)):
                if j<2:a*=.97
                amount=1.
                if j>=2:
                    if name=='protected':amount=w[j%2::2].sum()
                    elif name=='uniform':amount=.25
                    elif name in ('individual','erase'):amount=w[j]
                a[k,out]+=amount
        q=np.array(prob)
        loss=-np.log(np.where(y,q,1-q))
        acc=(q>=.5)==y
        err=np.abs(q-p)
        results[name]=dict(mass=[v.sum() for v in h[2:]],examples=cases,total=loss.mean(),history=[
            dict(acc=acc[u:v].mean(),error=err[u:v].mean(),loss=loss[u:v].mean())
            for u,v in [(0,512),(768,1024),(1024,1056),(1024,1088),(1280,1536)]])
    return dict(metrics=results,examples=[dict(t=t,picture=int(x[t]),truth=p[t],actual=int(y[t])) for t in [0,511,512,1023,1024,1025,1031,1055,1087,1535]])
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
    order=rng.permutation(4)
    normal=(order<2)[region[x]]
    flip=np.concatenate([rng.permutation(4)<2 for _ in range(4)])[place[x]]
    noise=rng.random(len(x))<.05
    changed=normal^(flip&(np.arange(len(x))//512==1))
    same=normal^(np.isin(order[region[x]],[0,2])&(np.arange(len(x))//512==1))
    results={k:stream(x,.05+.9*v,(v^noise).astype(int),[broad,fine]) for k,v in [('change',changed),('same',same),('novel',same^(np.arange(len(x))>=1024))]}
    demo=np.array([e['picture'] for e in results['change']['examples']])
    btrue=np.array([((region==(region[i]+1)%4)&(np.argsort(ids.flatten())%4==place[i]%4))/4 for i in demo])
    return dict(seed=seed,images=[f'{v:016b}' for v in imgs],a=pa[demo].tolist(),atrue=((place[None,:]==(place[demo,None]+1)%16)/4).tolist(),
        b=pb[fine[demo]].tolist(),btrue=(btrue@np.eye(len(pb))[fine]).tolist(),**results)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(s) for s in range(420,440)],indent=2)+'\n')
