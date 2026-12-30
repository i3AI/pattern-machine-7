from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'277/run.py'))
def full(P):
    g=np.arange(len(P))%2
    while True:
        _,h=np.unique(np.column_stack((g,g[P])),axis=0,return_inverse=True)
        if len(set(h))==len(set(g)):return g
        g=h
def conflicts(P,B,j):
    seen={(1,0)};queue=[(1,0,'')];first={}
    for x,z,s in queue:
        y=int(x>>j&1)
        if z in first and first[z][0]!=y:return [first[z],[y,s]]
        first[z]=[y,s]
        for i in range(3):
            pair=P[x,i],B[z,i]
            if pair not in seen:seen.add(pair);queue.append((*pair,s+str(i)))
def run(seed,n):
    old=base['run'](seed,n)['models']
    _,P=base['device'](np.random.default_rng([seed,n]),n)
    rng=np.random.default_rng([seed,n,278])
    train=[rng.integers(3,size=rng.integers(21)) for _ in range(16)]
    test=rng.integers(3,size=(2048,32))
    def apply(B,start=0):
        a=[]
        for s in train:
            x=start
            for c in s:x=B[x,c]
            a.append(x)
        b=np.full(len(test),start)
        for c in test.T:b=B[b,c]
        return np.array(a),b
    u,v=apply(P,1)
    scores=np.stack([np.cumprod(test[:,::-1][:,:len(s)]==s[::-1],axis=1).sum(1) for s in train],1)
    ties=scores==scores.max(1,keepdims=True)
    g=full(P);reps=[np.where(g==i)[0][0] for i in range(max(g)+1)]
    order=[g[1]]+[i for i in range(max(g)+1) if i!=g[1]]
    ideal=np.argsort(order)[g[P[np.array(reps)[order]]]]
    assert base['check'](P,ideal,np.array(reps)[order]%2) is None
    goals=[]
    for j in range(1,n):
        a=u>>j&1;b=v>>j&1
        def summary(p,seen=None):
            e=(p-b)**2
            r=dict(loss=e.mean(),pred=p[:6])
            if seen is not None:r.update(unseen=(~seen).mean(),seenLoss=(e*seen).mean(),missingLoss=(e*~seen).mean())
            return r
        models=dict(mean=summary(np.full(len(b),a.mean())),ending=summary((ties*a).sum(1)/ties.sum(1)))
        for k,m in dict(**old,physical=dict(B=P,queries=0)).items():
            B=m['B'];i,t=apply(B) if k!='physical' else (u,v)
            count=np.bincount(i,minlength=len(B));sums=np.bincount(i,weights=a,minlength=len(B))
            p=np.where(count[t]>0,sums[t]/np.maximum(count[t],1),a.mean())
            models[k]=dict(**summary(p,count[t]>0),queries=m['queries'],states=len(B),conflict=conflicts(P,B,j) if k!='physical' else None)
        pair=conflicts(P,ideal,j)
        if pair:assert all(models[k]["conflict"] for k in old if old[k]["exact"])
        goals.append(dict(ideal=pair,labels=a,target=b[:6],models=models))
    return dict(train=train,test=test[:6],goals=goals,loss={k:np.mean([r['models'][k]['loss'] for r in goals]) for k in models})
if __name__=='__main__':
    rows=[dict(seed=i,**{str(n):run(i,n) for n in (2,3,4)}) for i in range(17800,17820)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
