from pathlib import Path
import importlib.util,json
import numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'051/run.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
P=m.P
blank=lambda:m.m.blank(0)
def update(c,j,x,a,y):
    np.add.at(c,(m.inputs(x,a,j),P[j,y]),1)
def fit(j,buffer):
    c=blank()
    for event in buffer:update(c,j,*event)
    return c
def predict(c,x,a,j):
    return m.probs(c,x,a,j)[:,P[j]]/2
def weights(history,active):
    score=-sum(history,np.zeros(4))
    score[active:]=-np.inf
    p=np.exp(score-score.max())
    return p/p.sum()
def world(seed,change):
    base=m.world(seed,change,True)
    rng=np.random.default_rng(seed)
    order=rng.permutation(3)
    z=rng.integers(2,size=32)
    side=rng.choice([-1,1])
    order[1]+=3
    render=np.array([[np.flatnonzero(p==j) for j in range(2)] for p in P])
    x=render[order[0],z,rng.integers(2,size=32)]
    buffer=[];history=[];selected=0
    current=blank();snap=blank()
    initial=[blank() for _ in range(3)]
    values={n:[] for n in ['preserve','erase','rolling','reset']}
    demos={e['step']:e for e in base['examples']}
    for step in range(384):
        a=int(rng.integers(2))
        j,k=map(int,(order[step//128],order[min(2,(step+1)//128)]))
        qs=np.stack([predict(current,x,a,selected),predict(fit(selected,buffer),x,a,selected),
                     predict(snap,x,a,selected),predict(snap,x,a,selected+3)])
        wt=weights(history,4 if step>=64 else 2)
        q=dict(preserve=np.einsum('i,ijk->jk',wt,qs),erase=np.einsum('i,ijk->jk',weights(history,2),qs),rolling=qs[1],reset=qs[0])
        direction=-side if change and 127<=step<255 else side
        z=np.roll(z,direction)^(z&np.roll(z,-direction))^a
        y=render[k,z,rng.integers(2,size=32)]
        truth=(P[k][None,:]==z[:,None])*.5
        actual=np.eye(4)[y]
        for n,p in q.items():
            values[n].append([((p-truth)**2).sum(1).mean()/2,((p-actual)**2).sum(1).mean()/2,wt[2:].sum()])
        if step in demos:
            e=demos[step]
            assert np.array_equal(e['x'],x) and np.array_equal(e['y'],y)
            e['pred']={**{n:p[:4].round(6).tolist() for n,p in q.items()},'reuse':e['pred']['reuse']}
            e['weights']=wt.tolist()
            e['candidates']=qs[:,:4].round(6).tolist()
            e['choice']=selected
        buffer=(buffer+[(x,a,y)])[-4:]
        new=m.m.choose(buffer[-2:])
        if new!=selected:
            current=blank()
            history=[]
            qs[:2]=.25
            qs[2:]=[predict(snap,x,a,h) for h in [new,new+3]]
        history=(history+[((qs-actual)**2).sum((1,2))/2])[-2:]
        selected=new
        update(current,selected,x,a,y)
        if step<64:
            for l in range(3):update(initial[l],l,x,a,y)
            if step==63:
                snap=initial[selected]
                del initial
                history=[]
        x=y
    metrics=dict(reuse=base['metrics']['reuse'])
    for n,d in values.items():
        v=np.array(d)
        windows=[v[:8],v[63:127],v[127:135],v[191:255],v[255:263],v[320:384]]
        metrics[n]=dict(windows=[w.mean(0).tolist() for w in windows],early=np.concatenate(windows[2::2]).mean(0).tolist(),
            late=np.concatenate(windows[3::2]).mean(0).tolist(),trace=v[:,0].round(6).tolist())
    assert metrics['reset']['trace']==base['metrics']['reset']['trace']
    return dict(metrics=metrics,examples=list(demos.values()))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,stable=world(i,False),change=world(i,True)) for i in range(1000,1020)]))
