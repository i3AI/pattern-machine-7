"""Predict delayed outcomes online with two frozen resolutions."""
from pathlib import Path
import importlib.util,json
import numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('grouping',here.parent/'017/run.py')
prev=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)
names=['lifeRegion','lifePlace','region','place','cumulative','recent','mix']
def stream(x,p,y,codes):
    counts=[np.zeros((max(c)+1,2)) for c in codes*2]
    history=[]
    examples=[]
    gap=0.
    window=[]
    for t,(i,out) in enumerate(zip(x,y)):
        keys=[c[i] for c in codes*2]
        prob=[(1+h[j,1])/(2+h[j].sum()) for h,j in zip(counts,keys)]
        choices=[int(gap>0),int(sum(window)>0)]
        prob=np.array(prob+[prob[2+u] for u in choices]+[(prob[2]+prob[3])/2])
        loss=-np.log(prob if out else 1-prob)
        history.append((loss,(prob>=.5)==out,np.abs(prob-p[t]),choices))
        if t%512 in [0,1,32,256,511]:
            examples.append(dict(t=t,picture=int(i),keys=list(map(int,keys[:2])),actual=int(out),truth=p[t],
                                 output=prob.tolist(),choices=choices))
        diff=loss[2]-loss[3]
        gap+=diff
        window=(window+[diff])[-32:]
        for j,(h,k) in enumerate(zip(counts,keys)):
            if j>=2:h*=.97
            h[k,out]+=1
    loss,acc,error,choice=map(np.array,zip(*history))
    metrics={}
    for j,k in enumerate(names):
        phases=[]
        for start in range(0,1536,512):
            good=np.flatnonzero(acc[start:start+512,j].reshape(-1,32).mean(1)>=.85)
            phase=dict(recovery=int(32*(good[0]+1)) if len(good) else 513)
            for label,slice_ in [('early',slice(start,start+64)),('late',slice(start+256,start+512))]:
                phase[label]=dict(acc=acc[slice_,j].mean(),error=error[slice_,j].mean(),loss=loss[slice_,j].mean(),
                  fine=choice[slice_,j-4].mean() if j in (4,5) else None)
            phases.append(phase)
        metrics[k]=dict(loss=loss[:,j].mean(),acc=acc[:,j].mean(),phases=phases)
    return dict(metrics=metrics,examples=examples)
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
    results={k:stream(x,.05+.9*v,(v^noise).astype(int),[broad,fine]) for k,v in [('change',changed),('stable',normal)]}
    demo=np.array([e['picture'] for e in results['change']['examples']])
    btrue=np.array([((region==(region[i]+1)%4)&(np.argsort(ids.flatten())%4==place[i]%4))/4 for i in demo])
    return dict(seed=seed,images=[f'{v:016b}' for v in imgs],a=pa[demo].tolist(),atrue=((place[None,:]==(place[demo,None]+1)%16)/4).tolist(),
        b=pb[fine[demo]].tolist(),btrue=(btrue@np.eye(len(pb))[fine]).tolist(),**results)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(s) for s in range(340,360)],indent=2)+'\n')
