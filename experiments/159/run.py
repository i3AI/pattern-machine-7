from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
alg=runpy.run_path(str(here.parent/'155/run.py'))
base=runpy.run_path(str(here.parent/'156/run.py'))['run']
infer,cluster,add,canon=[alg[k] for k in ('infer','cluster','add','canon')]
def combine(ms,t):
    m=ms[:];add(m,t);split=len(m)
    for g in ms:add(m,g*64+t)
    return m,split
def run(seed):
    z=base(seed,True);r=np.random.default_rng(seed+80000)
    m=z['maps'];x=z['stream'][:4097]
    C=np.bincount(x[:-1]*2+(x[:-1]!=x[1:]),minlength=128).reshape(64,2)
    t=cluster(C);truth=(z['true']>.6).astype(int);end=m['given'][4]
    J,s=combine(m['change'],t)
    models=dict(movement=(m['change'],len(m['change'])),timing=([t],1),separate=(J[:s],s),joint=(J,s),flat=combine(m['jump'],t),given=combine(m['given'],truth),shuffled=combine(m['change'],r.permutation(t)))
    out=dict(seed=seed,stream=x,counts=C,maps={k:v[0] for k,v in models.items()},simple=[],reverse=[])
    for b in range(32):
        train,test=np.split(r.permutation(64),2);u=np.tile(train,4)
        a=r.integers(2,size=128);noise=r.random(128)<.2
        y=r.permutation([0,0,1,1])[np.unique(end,return_inverse=True)[1]]
        for w,target,g in [('simple',y,end),('reverse',y^truth,canon(end*64+truth))]:
            v=target[u]^noise
            row=dict(train=train,test=test,actions=a,rewards=(v==a).astype(int),target=target[test],oracle=g)
            for n in [32,128]:
                cache={};result={}
                for k,(maps,split) in dict(models,oracle=([g],1)).items():
                    for h in maps:
                        if h.tobytes() not in cache:cache[h.tobytes()]=infer(h,u[:n],v[:n],test)
                    probs,ll=map(np.array,zip(*(cache[h.tobytes()] for h in maps)))
                    weights=np.exp(ll-ll.max());weights/=weights.sum();p=weights@probs
                    acc=np.where(abs(p-.5)<1e-12,.5,(p>.5)==target[test]).mean()
                    result[k]=dict(accuracy=acc,error=((p-target[test])**2).mean(),reward=.2+.6*acc,mass=weights[split:].sum(),weights=weights,pred=p)
                row[str(n)]=result
            out[w].append(row)
    out['mean']={w:{k:np.mean([row['128'][k]['accuracy'] for row in out[w]]) for k in result} for w in ['simple','reverse']}
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(6100,6120)],default=lambda x:x.tolist(),allow_nan=False))
