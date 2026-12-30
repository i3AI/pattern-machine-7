from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'163/run.py'))
learn=a['learn']
prob,pool,compress=[a[k] for k in ("prob","pool","compress")]
def plan(c,maps,true,goals,swap,exception):
    v=actual=goals;steps=[]
    for before,g in zip(maps,maps[1:]):
        p=prob(pool(compress(c,before),g))
        src,col,dest=np.nonzero(p)
        q=np.zeros((len(v),len(p),2))
        for i,a,j in zip(src,col,dest):q[:,i,a]+=p[i,a,j]*v[:,j]
        act=q.argmax(2);v=q.max(2)
        real=(actual@true.reshape(-1,64).T).reshape(len(v),64,2)
        actual=np.take_along_axis(real,(act[:,g]^swap)[:,:,None],axis=2)[:,:,0]
        full=compress(true[np.arange(64)[:,None],np.arange(2)[None,:]^swap[:,None]],before)
        closure=max(np.abs(full[g==j,None]-full[g==j][None]).sum(3).max()/2 for j in range(len(p)))
        src,col,dest=np.nonzero(p)
        steps.append(dict(local=actual[:,exception].mean(),groups=len(p),actions=2*len(p),terms=len(src),edges=np.stack([src,col,dest,p[src,col,dest]],1),closure=closure,q=q[:3],actual=actual[:3],reward=actual.mean(),error=abs(v[:,g]-actual).mean()))
    return dict(swap=swap,maps=maps,steps=steps,actions=sum(s['actions'] for s in steps),terms=sum(s['terms'] for s in steps),reward=actual.mean())
def run(seed):
    r=np.random.default_rng(seed);p=r.permutation(64);inv=np.argsort(p);exception=r.integers(64)
    actions=r.integers(2,size=8192);initial=r.integers(64);noise=r.random(len(actions))<.2;goals=r.random((256,64));raw=[np.arange(64)]*7
    models={};out=dict(seed=seed,goals=goals[:3],actions=actions,exception=exception,models=models)
    for changed in [False,True]:
        true=np.zeros((64,2,64));rev=(np.arange(64)==exception)&changed
        for u in range(64):
            for button in [0,1]:
                for e in [0,1]:true[p[u],button,p[(u*2)%64+((u%2)^button^e^int(rev[p[u]]))]]=[.8,.2][e]
        x=[initial]
        for button,e in zip(actions,noise):
            u=inv[x[-1]];x.append(p[(u*2)%64+((u%2)^button^int(e)^int(rev[x[-1]]))])
        c=np.zeros_like(true);np.add.at(c,(x[:-1],actions,x[1:]),1);maps,sizes=learn(c);zero=np.zeros(64,int)
        if not changed:
            out['ordinary']=x
            sets=dict(ordinary=(c,maps,zero),reference=(true,raw,zero));oracle='reference'
        else:
            out['stream']=x;swap=(c[:,0].argmax(1)>c[:,1].argmax(1)).astype(int)
            aligned=c[np.arange(64)[:,None],np.arange(2)[None,:]^swap[:,None]];mapping,_=learn(aligned)
            sets=dict(raw=(c,raw,zero),first=(c,maps[:1]+[maps[1]]*6,zero),repeat=(c,maps,zero),given=(c,maps[:1]+[inv%2**max(6-i,1) for i in range(1,7)],zero),align=(aligned,mapping,swap),missing=(aligned,mapping,zero),oracle=(true,raw,zero));oracle='oracle'
        for k,(counts,g,code) in sets.items():models[k]=plan(counts,g,true,goals,code,exception)
        for k in sets:
            model=models[k];model['regret']=models[oracle]['reward']-model['reward']
            for t,o in zip(model['steps'],models[oracle]['steps']):
                t['regret']=o['reward']-t['reward'];t['local_regret']=o['local']-t['local']
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(6600,6620)],default=lambda x:x.tolist(),allow_nan=False))
